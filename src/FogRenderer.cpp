#include "PCH.h"

#include <future>

#include "FogRenderer.h"

#include "RaymarchShaders.h"
#include "NoiseVolume.h"
#include "ShaderCache.h"
#include "WindSim.h"
#include "GpuTimer.h"
#include "Settings.h"
#include "StateGuard.h"
#include "ComputeGuard.h"
#include "FogConditions.h"
#include "FogLight.h"
#include "GameFog.h"
#include "PlacementRules.h"
#include "WeatherFog.h"
#include "Terrain.h"
#include "GridMath.h"
#include "SceneRatio.h"
#include "WindField.h"
#include "ShaderJobs.h"
#include "WorldspaceRules.h"
#include "RegionRules.h"
#include "EditorID.h"
#include "FogSight.h"
#include "IndoorField.h"
#include "IndoorPresets.h"
#include "IndoorProbe.h"
#include "IndoorVariation.h"
#include "InteriorGate.h"
#include "StylizedTextures.h"

namespace FogRenderer
{
	namespace
	{
		struct IndoorDrawParams
		{
			bool               active{ false };
			RE::TESObjectCELL* cell{ nullptr };
			GateRule::Kind     kind{ GateRule::Kind::kDungeon };
			int                resolution{ 0 };
			float              minZ{ 0.0f };
			float              maxZ{ 0.0f };
			float              thickness{ 90.0f };
			float              upperHeight{ 0.0f };
			float              ambLum{ 0.0f };
			float              fade{ 1.0f };
			float              densityVar{ 1.0f };
		};

		std::chrono::steady_clock::time_point g_indoorFadeStart{};
		std::uint32_t                         g_indoorFadeCell{ 0 };
		std::uint32_t                         g_indoorLightLoggedCell{ 0 };
		std::uint32_t                         g_indoorVarLoggedCell{ 0 };
		std::atomic<bool>                     g_lastExtResetReq{ false };
		float                                 g_lastExtWeatherFactor{ 1.0f };
		float                                 g_lastExtAirCold{ 0.0f };
		bool                                  g_lastExtHasCold{ false };
		bool                                  g_lastExtHasWeather{ false };
		bool                                  g_lastExtRainy{ false };
		bool                                  g_lastExtSnow{ false };
		bool                                  g_lastExtCloudy{ false };
		bool                                  g_lastExtPleasant{ false };
		bool                                  g_lastDrawInterior{ false };   // resets temporal history on indoor<->outdoor switch (Claude review #6)
		// This frame's camera, lighting and field facts, filled in Draw and read by the raymarch and the logs.
		struct FrameParams
		{
			float viewProj[16];
			float posAdjust[4];
			float depthParams[4];      // x = proj _33, y = proj _43, z = proj _22
			float fogColor[4];         // rgb lit fog colour
			float fogShade[4];         // rgb the sky-lit (sun-shaded) fog colour (SunShadow), w = how far the sun reaches the layer x day (0 - 1)
			float distFog[4];          // x = near, y = far, z = power, w = max
			float distFogColorNear[4];
			float distFogColorFar[4];
			float fluid[4];            // x, y = wind/fog field origin, z = extent (units), w = 1 if the field is ready
		};

		// Why the raymarch drew nothing this frame. Each reason is logged once (warn), not every frame; the
		// draw is tried again on every later frame, so a transient failure (a target lost on resize) recovers.
		enum class NoDraw
		{
			kResources,   // raymarch shaders or constant buffer missing
			kDepth,       // the main depth has no shader resource view
			kTarget,      // the reduced-resolution target could not be created
			kMatrix,      // the camera matrix cannot be inverted
			kNothing,     // no wind field (or no known ground) while far fog and height fog are off
			kMap,         // the constant buffer could not be written
			kCount
		};
		std::array<bool, static_cast<std::size_t>(NoDraw::kCount)> g_noDrawLogged{};

		void LogNoDraw(NoDraw a_why, const char* a_text)
		{
			auto& logged = g_noDrawLogged[static_cast<std::size_t>(a_why)];
			if (!logged) {
				logged = true;
				logger::warn("fog not drawn: {} (logged once per loaded game; tried again every frame)", a_text);
			}
		}

		// Periodic state lines are for diagnosis only: off in a normal play session.
		bool kDiagLogs() { return Settings::selfTest || Settings::profiler; }

		// Skyrim VR's shadow state has its own layout: two eyes, members at other offsets. Reading the flat one there
		// (or eye 1 through the flat one) is wrong, so every read goes through this.
#if defined(ENABLE_SKYRIM_VR) && !defined(EXCLUSIVE_SKYRIM_VR)
#error GroundFog builds either for SE/AE or for VR alone (GF_VR): a combined build would read the flat shadow state in VR.
#endif
#if defined(EXCLUSIVE_SKYRIM_VR)
		auto& ShadowData(RE::BSGraphics::RendererShadowState* a_state) { return a_state->GetVRRuntimeData(); }
#else
		auto& ShadowData(RE::BSGraphics::RendererShadowState* a_state) { return a_state->GetRuntimeData(); }
#endif

		ID3D11BlendState*         g_blend{ nullptr };
		ID3D11RasterizerState*    g_raster{ nullptr };
		ID3D11DepthStencilState*  g_depthOff{ nullptr };
		ID3D11SamplerState*       g_linear{ nullptr };
		ID3D11SamplerState*       g_wrapSampler{ nullptr };
		ID3D11Texture3D*          g_noiseTex{ nullptr };
		ID3D11ShaderResourceView* g_noiseSrv{ nullptr };
		// [Render] (outdoor) and [Interior] (indoor) StylizedMaskStrength / StylizedLutStrength: GroundFogTextures/*.png (t26, t27), loaded on first use and
		// re-checked (file times) when the ini is re-read; render thread only.
		StylizedTextures::Set     g_stylized;
		unsigned                  g_stylizedGen{ 0 };        // Settings::Generation() at the last check
		bool                      g_stylizedChecked{ false };
		// [Render] NoiseType, FlowNoise, TopClumps (roxorvic fog-v3 port, 2026-11-27): per noise kind (0 = the value volume in
		// g_noiseTex, 1 = Perlin-Worley) its statistics and correlation table (NoiseVolume::Stats, NoiseCorr t18) and, for
		// kind 1, its volume. Built on a worker thread the first time a setting asks for them; render thread only.
		struct NoiseKind
		{
			ID3D11Texture3D*          tex{ nullptr };   // kind 1 only (kind 0's is g_noiseTex)
			ID3D11ShaderResourceView* srv{ nullptr };
			ID3D11Texture2D*          corrTex{ nullptr };
			ID3D11ShaderResourceView* corrSrv{ nullptr };
			NoiseVolume::Stats        stats;
			bool                      hasRGBA{ false };
			bool                      haveStats{ false };
			bool                      failed{ false };
			bool                      corrFailed{ false };
			bool                      jobNeedVol{ false };
			bool                      jobNeedStats{ false };
			bool                      jobNeedCorr{ false };
			std::future<std::pair<NoiseVolume::Volume, NoiseVolume::Stats>> job;
			std::chrono::steady_clock::time_point started{};
		};
		NoiseKind g_noiseKinds[4];   // 0=value 2-fetch, 1=PW 2-fetch, 2=value one-fetch, 3=PW one-fetch
		int WantedNoiseKind() { return (Settings::noiseType == 1 ? 1 : 0) + (Settings::noiseOneFetch ? 2 : 0); }
		// The noise kind bound this frame: wanted slot once its volume is ready, else fall back to legacy 2-fetch slot.
		int BoundNoiseKind()
		{
			const int want = WantedNoiseKind();
			if (want == 0) return 0;
			if (g_noiseKinds[want].srv) return want;
			const int base = want & 1;
			return (base == 1 && g_noiseKinds[1].srv) ? 1 : 0;
		}
		bool BoundNoiseIsOneFetch() { return BoundNoiseKind() >= 2; }
		bool BoundNoiseHasRGBA()
		{
			const int k = BoundNoiseKind();
			return k > 0 && g_noiseKinds[k].hasRGBA;
		}
		ID3D11ShaderResourceView* BoundNoiseSrv()
		{
			const int k = BoundNoiseKind();
			return k == 0 ? g_noiseSrv : g_noiseKinds[k].srv;
		}
		ID3D11ShaderResourceView* BoundNoiseCorr() { return g_noiseKinds[BoundNoiseKind()].corrSrv; }
		ID3D11VertexShader*       g_rayVs{ nullptr };
		ID3D11PixelShader*        g_rayMarch[2]{};   // GF_INDOOR: 0 = outdoor, 1 = indoor
		ID3D11PixelShader*        g_rayComposite[2]{};   // GF_INDOOR: 0 = outdoor, 1 = indoor
		ID3D11Buffer*             g_rayCb{ nullptr };
		ID3D11Texture2D*          g_lowTex{ nullptr };
		ID3D11RenderTargetView*   g_lowRtv{ nullptr };
		ID3D11ShaderResourceView* g_lowSrv{ nullptr };
		// [Render] FogBlurRadius > 0: the blurred copy of the low-res march (kBlurPS), made on first use
		ID3D11PixelShader*        g_rayBlur{ nullptr };
		bool                      g_rayBlurFailed{ false };
		// [Render] LocalLightHalfRes: the lights' glow at the march resolution (kGlowPS), made on first use
		ID3D11PixelShader*        g_rayGlow[2]{};   // GF_INDOOR: 0 = outdoor, 1 = indoor
		// AutoBench's no-match count (kNoMatchPS): the shader, a blend state that writes nothing, and one occlusion query per
		// slot (0 = the baseline's first A frame, 1 = the B frame of "edge tolerance 0.15"). Created on first use.
		ID3D11PixelShader*        g_noMatchPs{ nullptr };
		ID3D11BlendState*         g_noWriteBlend{ nullptr };
		ID3D11Query*              g_noMatchQuery[2]{};
		bool                      g_noMatchFailed{ false };
		int                       g_noMatchNow{ 0 };          // set by BenchTick for the coming frame: slot + 1, 0 = none
		bool                      g_noMatchPending[2]{};      // issued, result not read yet
		std::int64_t              g_noMatchCount[2]{ -1, -1 };   // pixels kept; -1 = not counted this cycle
		std::uint64_t             g_noMatchTotal[2]{};        // pixels drawn (the viewport)
		bool                      g_rayGlowFailed{ false };
		// [Render] CompositeSplit: the light pass (kCompositeSplitAPS), the full pass for the rest (kCompositeSplitBPS), our own
		// depth-stencil target at the main target's size (its stencil marks the pixels the light pass drew) and the two
		// stencil states. Made on first use; any failure leaves the one pass for the session (logged once).
		ID3D11PixelShader*        g_splitPsA[2]{};   // GF_INDOOR: 0 = outdoor, 1 = indoor
		ID3D11PixelShader*        g_splitPsAFar[2]{};   // GF_INDOOR: 0 = outdoor, 1 = indoor
		ID3D11PixelShader*        g_splitPsB[2]{};   // GF_INDOOR: 0 = outdoor, 1 = indoor
		ID3D11DepthStencilState*  g_splitMark{ nullptr };   // stencil ALWAYS, REPLACE with 1
		ID3D11DepthStencilState*  g_splitTest{ nullptr };   // stencil EQUAL 0, no writes
		ID3D11Texture2D*          g_splitTex{ nullptr };
		ID3D11DepthStencilView*   g_splitDsv{ nullptr };
		UINT                      g_splitW{ 0 };
		UINT                      g_splitH{ 0 };
		bool                      g_splitFailed{ false };
		bool                      g_splitLogged{ false };   // "the composite runs in two passes" logged once
		bool                      g_splitTargetLogged{ false };   // "the main target does not suit it" logged once
		std::uint64_t             g_splitFrames{ 0 };       // frames drawn in two passes (AutoBench skips "composite split off" when none)
		ID3D11Texture2D*          g_glowTex{ nullptr };
		ID3D11RenderTargetView*   g_glowRtv{ nullptr };
		ID3D11ShaderResourceView* g_glowSrv{ nullptr };
		UINT                      g_glowW{ 0 };
		UINT                      g_glowH{ 0 };
		bool                      g_glowThisFrame{ false };   // the glow target holds this frame's glow (the composite and the probe read it)
		bool                      g_glowOffLogged{ false };   // "the setting is on but the path is off" was logged
		std::uint64_t             g_glowFrames{ 0 };          // frames the half-resolution glow pass ran (AutoBench skips its phase when 0)
		// [Render] FarFogHalfRes (2026-11-30): far layer + far pools at march resolution (kFarFogPS, MRT: RT0 premul RGBA16F, RT1 lit R16F)
		ID3D11PixelShader*        g_rayFar{ nullptr };
		bool                      g_rayFarFailed{ false };
		ID3D11Texture2D*          g_farTex{ nullptr };
		ID3D11RenderTargetView*   g_farRtv{ nullptr };
		ID3D11ShaderResourceView* g_farSrv{ nullptr };
		ID3D11Texture2D*          g_farLitTex{ nullptr };
		ID3D11RenderTargetView*   g_farLitRtv{ nullptr };
		ID3D11ShaderResourceView* g_farLitSrv{ nullptr };
		UINT                      g_farW{ 0 };
		UINT                      g_farH{ 0 };
		bool                      g_farThisFrame{ false };
		bool                      g_farOffLogged{ false };
		std::uint64_t             g_farFrames{ 0 };
		std::uint64_t             g_heightTexRev{ 0 };        // bumped whenever g_heightTex is recreated or updated on the GPU
		std::uint64_t             g_landCacheHitsBase{ 0 };
		std::uint64_t             g_landCacheMissesBase{ 0 };
		std::uint64_t             g_wallCacheHitsBase{ 0 };
		std::uint64_t             g_wallCacheMissesBase{ 0 };
		ID3D11Texture2D*          g_blurTex{ nullptr };
		ID3D11RenderTargetView*   g_blurRtv{ nullptr };
		ID3D11ShaderResourceView* g_blurSrv{ nullptr };
		UINT                      g_blurW{ 0 };
		UINT                      g_blurH{ 0 };
		// [Render] TemporalBlend > 0: two history targets of the low-res march per eye, used in turn (kTemporalPS), made on first use
		ID3D11PixelShader*        g_rayTemporal{ nullptr };
		bool                      g_rayTemporalFailed{ false };
		ID3D11Texture2D*          g_histTex[2][2]{};
		ID3D11RenderTargetView*   g_histRtv[2][2]{};
		ID3D11ShaderResourceView* g_histSrv[2][2]{};
		UINT                      g_histW{ 0 };
		UINT                      g_histH{ 0 };
		int                       g_histEyes{ 0 };          // 1 on SE/AE, 2 on VR
		int                       g_histLast[2]{ 0, 0 };    // the target last frame wrote, per eye
		bool                      g_histValid[2]{ false, false };   // g_histTex[eye][g_histLast[eye]] holds last frame's result
		// SunShadow: per field texel the optical depth toward the sun at four heights (RaymarchShaders::kSunColsCS)
		ID3D11ComputeShader*       g_sunCs{ nullptr };
		ID3D11Buffer*              g_sunCb{ nullptr };
		ID3D11Texture2D*           g_sunTex{ nullptr };
		ID3D11ShaderResourceView*  g_sunSrv{ nullptr };
		ID3D11UnorderedAccessView* g_sunUav{ nullptr };
		UINT                       g_sunRes{ 0 };
		bool                       g_sunValid{ false };
		std::uint64_t              g_sunColRev{ 0 };
		ID3D11ShaderResourceView*  g_sunColSrv{ nullptr };
		ID3D11ShaderResourceView*  g_sunUpperSrv{ nullptr };
		RaymarchShaders::SunColsCB g_sunLastCb{};
		bool                       g_sunFailed{ false };   // the kernel did not compile: SunShadow stays off, logged once
		bool                       g_sunDirOk{ false };    // FillGlow found this frame's sun direction
		bool                       g_sunTexLogged{ false };
		constexpr float            kSunLowestSlant = 0.05f;   // sin of 2.9 degrees: a lower sun counts as this high (no infinite slant)
		// The game's sun shadow map (t13) and its comparison sampler (s1); the SRV is the game's own, not ours to release.
		ID3D11ShaderResourceView*  g_shadowSrv{ nullptr };
		ID3D11SamplerState*        g_shadowCmp{ nullptr };
		bool                       g_shadowLogged{ false };
		bool                       g_shadowMatLogged{ false };
		constexpr float            kShadowBias = 0.002f;   // depth bias, as roxorvic's fog and CS's height fog
		bool                      g_thinOffLogged{ false }; // "ThinFogStart not used while DepthPick" logged once
		bool                      g_blurOffLogged{ false }; // the same for FogBlurRadius

		// FogBlurRadius, or 0 while DepthPick is on: the blur would mix each texel's nearest and farthest pixel back
		// together and keep its own distance, so the composite could not undo it (reviewer 2026-11-16)
		int BlurRadiusInUse()
		{
			if (Settings::depthPick && Settings::fogBlurRadius > 0) {
				if (!g_blurOffLogged) {
					g_blurOffLogged = true;
					logger::info("[Render] FogBlurRadius {} is not used while DepthPick = 1", Settings::fogBlurRadius);
				}
				return 0;
			}
			return Settings::fogBlurRadius;
		}
		std::uint64_t             g_histFrame[2]{ 0, 0 };   // g_frame of that write, per eye
		float                     g_prevViewProj[2][16]{};
		float                     g_prevAdjust[2][3]{};
		UINT                      g_lowW{ 0 };
		UINT                      g_lowH{ 0 };
		// GrassCover (ini [Render] GrassCover > 0 only, RaymarchShaders.h kCoverPS / kCoverFlagPS): the continuation target at the
		// march's resolution and the ground-like flags at full resolution. Missing shaders or targets leave GrassCover off.
		ID3D11PixelShader*        g_coverPs{ nullptr };
		ID3D11PixelShader*        g_coverFlagPs{ nullptr };
		ID3D11Texture2D*          g_coverTex{ nullptr };
		ID3D11RenderTargetView*   g_coverRtv{ nullptr };
		ID3D11ShaderResourceView* g_coverSrv{ nullptr };
		ID3D11Texture2D*          g_flagTex{ nullptr };
		ID3D11RenderTargetView*   g_flagRtv{ nullptr };
		ID3D11ShaderResourceView* g_flagSrv{ nullptr };
		UINT                      g_coverW{ 0 };
		UINT                      g_coverH{ 0 };
		UINT                      g_flagW{ 0 };
		UINT                      g_flagH{ 0 };
		ID3D11Texture2D*          g_heightTex{ nullptr };
		ID3D11ShaderResourceView* g_heightSrv{ nullptr };
		int                       g_heightSize{ 0 };
		GpuTimer                  g_timer;
		GpuTimer                  g_windTimer;   // wind + fog field step and the column build
		GpuTimer                  g_benchTimer;      // AutoBench: the fog draw, reset at each phase
		GpuTimer                  g_benchWindTimer;  // AutoBench: the wind step, reset at each phase
		GpuTimer                  g_passTimer[6];    // AutoBench: march, temporal, blur, composite, glow pass, far pass
		constexpr std::uint32_t   kBenchNoTag = 0xFFFFFFFFu;
		bool                      g_benchActive{ false };   // an AutoBench cycle runs or waits for its last results
		std::uint32_t             g_benchTag{ kBenchNoTag };   // this frame's AutoBench tag: phase x 2 + (1 = the B frame)
		std::vector<GpuTimer::Sample> g_benchSamples[8];   // fog draw, wind step, then the six passes
		std::chrono::steady_clock::time_point g_lastGpuLog{};
		WindField::Stats                      g_windBase{};   // the [WIND] line's counts start here (kept current while the profiler is off)
		IndoorField::LightMaskStats           g_lightMaskBase{};
		std::size_t                           g_lastIndoorUsedLights{ 0 };
		std::size_t                           g_lastIndoorPassedLights{ 0 };
		std::size_t                           g_lastIndoorActiveLights{ 0 };
		std::vector<std::uintptr_t>           g_prevIndoorLightIds;
		const RE::TESObjectCELL*              g_prevIndoorCell{ nullptr };
		// EnableProfiler=1: time this plugin holds the game's render thread (its driver calls included, the GPU's work not).
		struct CpuStat
		{
			double        sum{ 0.0 };
			double        max{ 0.0 };
			std::uint32_t n{ 0 };
			void   Add(double a_ms) { sum += a_ms; max = std::max(max, a_ms); ++n; }
			double Average() const { return n ? sum / n : 0.0; }
			void   Reset() { *this = {}; }
		};
		CpuStat g_cpuDraw;      // one Draw call that got as far as the terrain work
		CpuStat g_cpuTerrain;   // the height queries inside it
		CpuStat g_cpuPlace;     // UpdatePlacement
		CpuStat g_cpuWind;      // WindField::Update (CPU + D3D dispatch overhead)
		CpuStat g_cpuCols;      // WindField::BuildColumns
		CpuStat g_cpuSight;     // FogSight::UpdateSnapshot
		CpuStat g_cpuLights;    // FillLocalLights
		CpuStat g_cpuRay;       // DrawRaymarchGuarded
		struct CpuScope
		{
			CpuStat&                              stat;
			bool                                  on;
			bool                                  count{ false };
			std::chrono::steady_clock::time_point t0{ std::chrono::steady_clock::now() };
			~CpuScope()
			{
				if (on && count) stat.Add(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
			}
		};
		bool                      g_created{ false };
		bool                      g_failed{ false };
		Stats                     g_stats{};
		bool                      g_logCamera{ false };
		std::uint64_t             g_frame{ 0 };
		float g_benchNoFar = 0.0f;     // AutoBench: 1 = no far layer this frame (its share of the composite)
		float g_benchNoPools = 0.0f;   // AutoBench: 1 = no far pools this frame
		float g_benchNoDetail = 0.0f;   // AutoBench switches for the march (RayCB tune2.w): 1 = no detail noise read
		float g_benchNoStop = 0.0f;     // 1 = no early stop behind opaque fog
		float g_benchNoChurn = 0.0f;    // 1 = no churn (wind velocity) read
		// Projection jitter at the fog's draw (projMat _31, _32), paused and unpaused frames counted apart; logged and
		// cleared with the 5 s diagnosis lines (2026-11-16: does the upscaler's jitter stop while the game is paused?).
		struct JitterLog
		{
			bool  have{ false };
			float a{ 0.0f }, b{ 0.0f };
			int   frames[2]{ 0, 0 };    // [0] unpaused, [1] paused
			int   changed[2]{ 0, 0 };
			float maxAbs[2]{ 0.0f, 0.0f };
		};
		JitterLog g_jitterLog{};
		float                     g_mainNear43{ 0.0f };
		bool                      g_haveMainCamera{ false };
		std::chrono::steady_clock::time_point g_lastRejectLog{};
		std::chrono::steady_clock::time_point g_lastTerrainLog{};
		constexpr float           kMainCameraMaxDistance = 3000.0f;  // camera to player, game units
		std::uint64_t             g_drawnFrame{ ~0ull };
		float                     g_weatherFactor{ 1.0f };   // WeatherFog::CurrentFactor of this frame
		FogConditions::Result     g_cond{};                   // this frame's conditions
		// The [Worldspaces] rule of the player's worldspace (WorldspaceRules.h); looked up when the worldspace changes
		// and after a load. Render thread only.
		WorldspaceRules::Rule     g_regionRule{};
		std::string               g_regionText{ "none" };   // for the log and the self test
		const RE::TESWorldSpace*  g_regionSpace{ nullptr };
		bool                      g_regionKnown{ false };
		std::vector<WorldspaceRules::Entry> g_regionIni;
		bool                      g_regionIniRead{ false };
		// The [Regions] value of the player's weather region (RegionRules.h), eased over a few seconds when the region
		// changes. Render thread only.
		constexpr float           kGeoEaseSeconds = 2.0f;     // time constant: 95% of the way in about 6 s
		constexpr float           kGeoGapSeconds = 1.0f;      // no drawn frame for this long (loading screen, interior, a
		                                                      // worldspace set to off): take the new value at once
		float                     g_geoTarget{ 0.0f };
		float                     g_geo{ 0.0f };            // this frame's value, added to the placement multiplier
		float                     g_geoFarTarget{ 0.0f };
		float                     g_geoFar{ 0.0f };         // this frame's value for the far fog (RegionRules::Entry::far)
		const RE::TESRegion*      g_geoRegion{ nullptr };
		bool                      g_geoKnown{ false };      // false: look the region up again and take its value at once
		std::string               g_geoText{ "none" };      // for the log and the self test
		std::vector<RegionRules::Entry> g_geoIni;
		bool                      g_geoIniRead{ false };
		std::chrono::steady_clock::time_point g_geoTime{};
		// The last region the sky named, and the worldspace it was in. A forced weather (console fw, quests, weather
		// mods) clears Sky::region; the place has not changed, so its value stays until the sky names a region again or
		// the player leaves the worldspace. Limit: walking into another region under a forced weather keeps the old one.
		const RE::TESRegion*      g_geoHeld{ nullptr };
		const RE::TESWorldSpace*  g_geoHeldSpace{ nullptr };
		RE::NiPoint3              g_geoHeldPos{};         // where the player was when the sky last named it
		bool                      g_geoWasHeld{ false };  // the value in use came from the kept region (for the log line)
		// A kept region is dropped once the player is this far from where the sky last named it: a fast travel or a
		// door under a forced weather must not carry the old place along (reviewer 2026-11-11). Two exterior cells.
		constexpr float           kGeoHeldMaxDistance = 8192.0f;
		FogConditions::Sky        g_condSky{};                // their inputs, for logs
		float                     g_condWind{ -1.0f };        // low-passed Sky::windSpeed for the conditions (< 0: take the next)
		std::chrono::steady_clock::time_point g_condWindTime{};
		std::chrono::steady_clock::time_point g_condWindSnapUntil{};   // until then the conditions take the raw wind
		ID3D11Texture2D*          g_placeTex{ nullptr };      // PlacementRules grid, height-grid size, RGBA32F
		ID3D11ShaderResourceView* g_placeSrv{ nullptr };
		ID3D11Texture2D*          g_coarseTex{ nullptr };    // coarse pools: ground, depth (RG32F)
		ID3D11ShaderResourceView* g_coarseSrv{ nullptr };
		std::array<float, 4>      g_coarseGrid{ 0.0f, 0.0f, 0.0f, 0.0f };   // uploaded coarse texture: origin x, y, cell, size
		ID3D11Texture2D*          g_landTex{ nullptr };      // far layer's land table: ground, slope share (RG32F)
		ID3D11ShaderResourceView* g_landSrv{ nullptr };
		std::array<float, 4>      g_landGrid{ 0.0f, 0.0f, 0.0f, 0.0f };   // uploaded land table: origin x, y, cell, size
		std::uint32_t             g_landGen{ 0 };            // Terrain::LandGeneration of the uploaded table
		std::uint64_t             g_landUploadFrame{ 0 };    // g_frame of the last upload
		std::vector<float>        g_landRg;                  // upload buffer (ground, share per vertex)
		int                       g_placeSize{ 0 };
		std::chrono::steady_clock::time_point g_placeBuilt{};
		float                     g_placeOriginX{ 0.0f };   // grid origin the placement texture was built for
		float                     g_placeOriginY{ 0.0f };
		std::uint32_t             g_placeGeneration{ 0 };   // Terrain::Generation() at the last build
		bool                      g_placeForce{ true };     // rebuild on the next frame (ini reloaded)
		float                     g_placeFill{ -1.0f };     // PlacementRules poolFill baked into the last build
		std::vector<float>        g_poolEased;              // eased pool depths of the last build (PlacementRules::EasePools)
		bool                      g_poolSettling{ false };  // eased depths still off their targets: rebuild again (throttled)
		std::array<float, 3>      g_placeMax{ 1.0f, 0.0f, 0.0f };   // largest x, y, z in the last build (probe W bound)
		std::array<std::uint32_t, 8> g_placeCounts{};        // cells per kind in the last build
		PlacementRules::ShoreSummary g_placeShore{};         // bank land against the water beside it, last build (diagnostic log only)
		// Mean x of the last applied build, for the log. Cells with unknown height count with their 1.0, and the cell
		// counts beside it in the log line are taken when a build is requested, so the two can be one build apart.
		float                        g_placeMean{ 0.0f };
		float                        g_rawDaylight{ 0.0f };         // SunReach x day before weather attenuation (for FillLocalLights)
		float                        g_sunWeatherShare{ 1.0f };     // interpolated direct-sun transmission from sky weather flags
		bool                         g_placeBuiltWaterOnly{ false }; // whether uploaded g_placeTex was built with waterAndMarshOnly
		bool                         g_waterOnlyDisabledWarned{ false };
		std::array<float, 4>         g_glowLog{};            // last glow: direction toward the sun, strength (for the log)
		bool WaterOnlyActive()
		{
			if (!Settings::placeWaterAndMarshOnly || g_regionRule.kind == WorldspaceRules::Kind::kAlways) {
				if (!Settings::placeWaterAndMarshOnly) g_waterOnlyDisabledWarned = false;
				return false;
			}
			if (!Settings::placement) {
				if (!g_waterOnlyDisabledWarned) {
					g_waterOnlyDisabledWarned = true;
					logger::warn("[Placement] WaterAndMarshOnly = 1 ignored because [Placement] Enable = 0");
				}
				return false;
			}
			return true;
		}
		void DropPlaceJob();   // waits for and drops a running placement build (defined with UpdatePlacement)
		// Height fog base: the player's height, smoothed so climbing a hill does not visibly lift the fog.
		float                     g_heightFogBase{ 0.0f };
		bool                      g_heightFogBaseSet{ false };
		std::chrono::steady_clock::time_point g_heightFogBaseTime{};
		constexpr float           kHeightFogBaseSeconds = 8.0f;   // time constant of that smoothing

		// Probe (ini Probe=1): GPU readback of 63 screen points every 2 s, logged as [PROBE] lines (kProbeCS).
		constexpr int  kProbeRing = 3;
		constexpr auto kProbeInterval = std::chrono::seconds(2);
		constexpr int  kProbePoints = RaymarchShaders::kProbeCols * RaymarchShaders::kProbeRows;
		constexpr int  kProbeSlots = RaymarchShaders::kProbeSlots;
		constexpr int  kProbeRecords = kProbePoints * kProbeSlots + RaymarchShaders::kProbeExtra;
		struct ProbeMeta
		{
			bool          pending{ false };
			int           id{ 0 };
			std::uint64_t frame{ 0 };
			std::uint64_t framesSince{ 0 };
			UINT          presentsSince{ 0 };
			std::uint64_t drawsSince{ 0 };
			float         wMax{ 0.0f };   // CSColumn W bound at capture (radiation part plus steam columns; see the capture site)
			int           sweepStep{ -1 };
			float         sweepPitch{ 0.0f };
			float         playerPitch{ 0.0f };
			bool          haveNi{ false };
			float         niCol0[3]{};
			float         niRow0[3]{};
			std::string   header;   // CPU-side camera and target facts at capture time
		};
		ID3D11ComputeShader*                  g_probeCs{ nullptr };
		ID3D11Buffer*                         g_probeCb{ nullptr };
		ID3D11Buffer*                         g_probeBuf{ nullptr };
		ID3D11UnorderedAccessView*            g_probeUav{ nullptr };
		std::array<ID3D11Buffer*, kProbeRing> g_probeStaging{};
		std::array<ProbeMeta, kProbeRing>     g_probeMeta{};
		int                                   g_probeNext{ 0 };
		int                                   g_probeId{ 0 };
		std::chrono::steady_clock::time_point g_lastProbe{};
		bool                                  g_probeRequested{ false };   // RequestProbe (grass probe): for the next Draw call only
		bool                                  g_probeThisDraw{ false };    // that request, moved into the Draw call running now

		// Moves a pending request into the Draw call that starts and discards it when that call ends, so a request is
		// served by the draw of the RenderEffects call that made it or by none (never by a later draw of the frame).
		struct ProbeRequestScope
		{
			ProbeRequestScope() { g_probeThisDraw = std::exchange(g_probeRequested, false); }
			~ProbeRequestScope() { g_probeThisDraw = false; }
			ProbeRequestScope(const ProbeRequestScope&) = delete;
			ProbeRequestScope& operator=(const ProbeRequestScope&) = delete;
		};
		std::uint64_t                         g_probeLastFrame{ 0 };
		UINT                                  g_probeLastPresents{ 0 };
		std::uint64_t                         g_probeLastDraws{ 0 };

		// Probe=2: the plugin turns the player's look pitch itself and probes once per step (Actor::SetLooking on
		// the main thread through the SKSE task queue), then puts the pitch back. The logged dir.z shows which sign
		// looks down.
		constexpr float         kSweepPitch[] = { -0.25f, 0.0f, 0.35f, 0.7f, 1.05f, 1.4f, 0.7f, 0.0f };
		constexpr int           kSweepSteps = static_cast<int>(std::size(kSweepPitch));
		constexpr auto          kSweepHold = std::chrono::milliseconds(2500);
		constexpr auto          kSweepProbeAt = std::chrono::milliseconds(1500);
		constexpr std::uint64_t kSweepWaitDraws = 300;
		struct Sweep
		{
			int                                   step{ -1 };
			bool                                  done{ false };
			bool                                  probed{ false };
			float                                 original{ 0.0f };
			std::uint64_t                         startAt{ 0 };   // g_stats.draws at which the sweep starts
			std::chrono::steady_clock::time_point stepStart{};
			std::chrono::steady_clock::time_point lastUpdate{};
		};
		Sweep g_sweep;
		// A game load bumps the generation (queued pitch tasks of the old one do nothing) and re-arms the sweep.
		std::atomic<std::uint32_t> g_sweepGen{ 0 };
		std::atomic<bool>          g_sweepLoaded{ false };
		constexpr auto             kSweepMaxGap = std::chrono::seconds(1);      // no fog draw this long: abort
		constexpr auto             kSweepMaxWait = std::chrono::seconds(4);     // a step's probe still missing: abort

		template <class T>
		void SafeRelease(T*& a_p)
		{
			if (a_p) {
				a_p->Release();
				a_p = nullptr;
			}
		}

		ID3DBlob* Compile(const char* a_body, const char* a_target, int a_indoor = -1)
		{
			const std::string source = ShaderJobs::RaymarchSource(a_body, a_indoor);
			ID3DBlob*  code = nullptr;
			ID3DBlob*  errors = nullptr;
			const auto hr = ShaderCache::Compile(source, "main", a_target, "GroundFogRay", &code, &errors);
			if (FAILED(hr)) {
				logger::error("raymarch shader {} GF_INDOOR={} compile failed (hr {:08X}): {}", a_target, a_indoor, static_cast<std::uint32_t>(hr),
					errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
				SafeRelease(errors);
				SafeRelease(code);
				return nullptr;
			}
			SafeRelease(errors);
			return code;
		}

		void ReleaseAll()
		{
			IndoorField::Release();
			SafeRelease(g_blend);
			SafeRelease(g_raster);
			SafeRelease(g_depthOff);
			SafeRelease(g_linear);
			SafeRelease(g_wrapSampler);
			SafeRelease(g_noiseSrv);
			SafeRelease(g_noiseTex);
			g_stylized.Release();
			g_stylizedChecked = false;
			for (auto& k : g_noiseKinds) {
				if (k.job.valid()) k.job.wait();   // a worker still building: its result is dropped
				k.job = {};
				SafeRelease(k.srv);
				SafeRelease(k.tex);
				SafeRelease(k.corrSrv);
				SafeRelease(k.corrTex);
				k.haveStats = false;
				k.failed = false;
				k.corrFailed = false;
				k.jobNeedVol = false;
				k.jobNeedStats = false;
				k.jobNeedCorr = false;
			}
			SafeRelease(g_rayVs);
			for (auto*& shader : g_rayMarch) SafeRelease(shader);
			for (auto*& shader : g_rayComposite) SafeRelease(shader);
			SafeRelease(g_rayCb);
			SafeRelease(g_lowSrv);
			SafeRelease(g_lowRtv);
			SafeRelease(g_lowTex);
			SafeRelease(g_rayBlur);
			g_rayBlurFailed = false;
			for (auto*& shader : g_rayGlow) SafeRelease(shader);
			g_rayGlowFailed = false;
			SafeRelease(g_noMatchPs);
			SafeRelease(g_noWriteBlend);
			for (auto*& q : g_noMatchQuery) SafeRelease(q);
			g_noMatchFailed = false;
			for (auto*& shader : g_splitPsA) SafeRelease(shader);
			for (auto*& shader : g_splitPsAFar) SafeRelease(shader);
			for (auto*& shader : g_splitPsB) SafeRelease(shader);
			SafeRelease(g_splitMark);
			SafeRelease(g_splitTest);
			SafeRelease(g_splitDsv);
			SafeRelease(g_splitTex);
			g_splitW = g_splitH = 0;
			g_splitFailed = false;
			g_splitLogged = false;
			g_splitTargetLogged = false;
			g_noMatchNow = 0;
			g_noMatchPending[0] = g_noMatchPending[1] = false;
			SafeRelease(g_glowSrv);
			SafeRelease(g_glowRtv);
			SafeRelease(g_glowTex);
			g_glowW = g_glowH = 0;
			g_glowThisFrame = false;
			SafeRelease(g_rayFar);
			g_rayFarFailed = false;
			SafeRelease(g_farSrv);
			SafeRelease(g_farRtv);
			SafeRelease(g_farTex);
			SafeRelease(g_farLitSrv);
			SafeRelease(g_farLitRtv);
			SafeRelease(g_farLitTex);
			g_farW = g_farH = 0;
			g_farThisFrame = false;
			g_farOffLogged = false;
			SafeRelease(g_blurSrv);
			SafeRelease(g_blurRtv);
			SafeRelease(g_blurTex);
			g_blurW = g_blurH = 0;
			SafeRelease(g_rayTemporal);
			g_rayTemporalFailed = false;
			for (int e = 0; e < 2; ++e) {
				for (int k = 0; k < 2; ++k) {
					SafeRelease(g_histSrv[e][k]);
					SafeRelease(g_histRtv[e][k]);
					SafeRelease(g_histTex[e][k]);
				}
				g_histValid[e] = false;
			}
			g_histW = g_histH = 0;
			g_histEyes = 0;
			SafeRelease(g_coverPs);
			SafeRelease(g_coverFlagPs);
			SafeRelease(g_coverSrv);
			SafeRelease(g_coverRtv);
			SafeRelease(g_coverTex);
			SafeRelease(g_flagSrv);
			SafeRelease(g_flagRtv);
			SafeRelease(g_flagTex);
			g_coverW = g_coverH = g_flagW = g_flagH = 0;
			SafeRelease(g_heightSrv);
			SafeRelease(g_heightTex);
			g_heightSize = 0;
			DropPlaceJob();
			SafeRelease(g_placeSrv);
			SafeRelease(g_placeTex);
			g_placeSize = 0;
			g_placeShore = {};
			SafeRelease(g_coarseSrv);
			SafeRelease(g_coarseTex);
			g_coarseGrid = { 0.0f, 0.0f, 0.0f, 0.0f };
			SafeRelease(g_landSrv);
			SafeRelease(g_landTex);
			g_landGrid = { 0.0f, 0.0f, 0.0f, 0.0f };
			SafeRelease(g_probeCs);
			SafeRelease(g_probeCb);
			SafeRelease(g_probeUav);
			SafeRelease(g_probeBuf);
			for (auto*& b : g_probeStaging) SafeRelease(b);
			for (auto& m : g_probeMeta) m.pending = false;
			SafeRelease(g_shadowCmp);
			g_shadowSrv = nullptr;
			g_shadowLogged = false;
			g_shadowMatLogged = false;
			SafeRelease(g_sunCs);
			SafeRelease(g_sunCb);
			SafeRelease(g_sunUav);
			SafeRelease(g_sunSrv);
			SafeRelease(g_sunTex);
			g_sunRes = 0;
			g_sunValid = false;
			g_sunColRev = 0;
			g_sunColSrv = nullptr;
			g_sunUpperSrv = nullptr;
			g_sunFailed = false;
			g_sunTexLogged = false;
			g_timer.Release();
			g_windTimer.Release();
			g_benchTimer.Release();
			g_benchWindTimer.Release();
			for (auto& t : g_passTimer) t.Release();
		}

		// Any failure here leaves the fog pass off for the session (Ready() does not try again); it is logged once.
		bool CreateResources(ID3D11Device* a_device)
		{
			{
				ID3DBlob* vsb = Compile(RaymarchShaders::kVS, "vs_5_0");
				bool ok = vsb && SUCCEEDED(a_device->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &g_rayVs));
				SafeRelease(vsb);
				for (int indoor = 0; indoor < 2 && ok; ++indoor) {
					ID3DBlob* mb = Compile(RaymarchShaders::kMarchPS, "ps_5_0", indoor);
					ID3DBlob* cb = Compile(RaymarchShaders::kCompositePS, "ps_5_0", indoor);
					ok = mb && cb &&
					     SUCCEEDED(a_device->CreatePixelShader(mb->GetBufferPointer(), mb->GetBufferSize(), nullptr, &g_rayMarch[indoor])) &&
					     SUCCEEDED(a_device->CreatePixelShader(cb->GetBufferPointer(), cb->GetBufferSize(), nullptr, &g_rayComposite[indoor]));
					SafeRelease(mb);
					SafeRelease(cb);
				}
				g_stats.shadersCompiled = ok;
				if (!ok) {
					logger::error("raymarch shaders are not available; the fog pass is off");
					return false;
				}
				// GrassCover's two passes: not needed for the fog itself, so a failure only leaves that setting off.
				ID3DBlob* cvb = Compile(RaymarchShaders::kCoverPS, "ps_5_0");
				ID3DBlob* cfb = Compile(RaymarchShaders::kCoverFlagPS, "ps_5_0");
				if (!cvb || !cfb || FAILED(a_device->CreatePixelShader(cvb->GetBufferPointer(), cvb->GetBufferSize(), nullptr, &g_coverPs)) ||
					FAILED(a_device->CreatePixelShader(cfb->GetBufferPointer(), cfb->GetBufferSize(), nullptr, &g_coverFlagPs))) {
					SafeRelease(g_coverPs);
					SafeRelease(g_coverFlagPs);
					logger::warn("GrassCover shaders are not available; GrassCover stays off");
				}
				SafeRelease(cvb);
				SafeRelease(cfb);
				D3D11_BUFFER_DESC rd{ sizeof(RaymarchShaders::RayCB), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
				if (FAILED(a_device->CreateBuffer(&rd, nullptr, &g_rayCb))) {
					logger::error("raymarch constant buffer creation failed; the fog pass is off");
					return false;
				}
			}

			D3D11_BLEND_DESC blend{};
			auto&            rt = blend.RenderTarget[0];
			rt.BlendEnable = TRUE;
			rt.SrcBlend = D3D11_BLEND_SRC_ALPHA;
			rt.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
			rt.BlendOp = D3D11_BLEND_OP_ADD;
			rt.SrcBlendAlpha = D3D11_BLEND_ZERO;
			rt.DestBlendAlpha = D3D11_BLEND_ONE;  // keep the scene's alpha channel as it was
			rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
			rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
			if (FAILED(a_device->CreateBlendState(&blend, &g_blend))) {
				logger::error("fog blend state creation failed");
				return false;
			}

			D3D11_RASTERIZER_DESC raster{};
			raster.FillMode = D3D11_FILL_SOLID;
			raster.CullMode = D3D11_CULL_NONE;
			raster.DepthClipEnable = TRUE;
			if (FAILED(a_device->CreateRasterizerState(&raster, &g_raster))) {
				logger::error("fog rasterizer state creation failed");
				return false;
			}

			D3D11_DEPTH_STENCIL_DESC depth{};
			depth.DepthEnable = FALSE;
			depth.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
			depth.DepthFunc = D3D11_COMPARISON_ALWAYS;
			if (FAILED(a_device->CreateDepthStencilState(&depth, &g_depthOff))) {
				logger::error("fog depth state creation failed");
				return false;
			}
			D3D11_SAMPLER_DESC sd{};
			sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
			sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
			sd.MaxLOD = D3D11_FLOAT32_MAX;
			if (FAILED(a_device->CreateSamplerState(&sd, &g_linear))) {
				logger::error("fog sampler creation failed");
				return false;
			}
			if (!NoiseVolume::Create(a_device, g_noiseTex, g_noiseSrv, g_wrapSampler)) {
				logger::warn("3D noise volume creation failed; FluffAmount stays without 3D clumps");
			}
			{
				// Probe resources; a failure only disables Probe=1.
				ID3DBlob* pb = Compile(RaymarchShaders::kProbeCS, "cs_5_0");
				bool      pok = pb && SUCCEEDED(a_device->CreateComputeShader(pb->GetBufferPointer(), pb->GetBufferSize(), nullptr, &g_probeCs));
				SafeRelease(pb);
				D3D11_BUFFER_DESC pcb{ 16, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
				pok = pok && SUCCEEDED(a_device->CreateBuffer(&pcb, nullptr, &g_probeCb));
				D3D11_BUFFER_DESC sb{ kProbeRecords * 16u, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
				pok = pok && SUCCEEDED(a_device->CreateBuffer(&sb, nullptr, &g_probeBuf));
				pok = pok && SUCCEEDED(a_device->CreateUnorderedAccessView(g_probeBuf, nullptr, &g_probeUav));
				D3D11_BUFFER_DESC st{ kProbeRecords * 16u, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
				for (auto*& b : g_probeStaging) {
					pok = pok && SUCCEEDED(a_device->CreateBuffer(&st, nullptr, &b));
				}
				if (!pok) {
					logger::error("probe resources failed; Probe=1 does nothing");
					SafeRelease(g_probeCs);
					SafeRelease(g_probeCb);
					SafeRelease(g_probeUav);
					SafeRelease(g_probeBuf);
					for (auto*& b : g_probeStaging) SafeRelease(b);
				}
			}

			g_timer.Create(a_device);
			g_windTimer.Create(a_device);
			g_benchTimer.Create(a_device);
			g_benchWindTimer.Create(a_device);
			for (auto& t : g_passTimer) t.Create(a_device);
			g_benchTimer.SetSink(&g_benchSamples[0]);
			g_benchWindTimer.SetSink(&g_benchSamples[1]);
			for (int i = 0; i < 6; ++i) g_passTimer[i].SetSink(&g_benchSamples[2 + i]);
			logger::info("fog pass resources ready");
			return true;
		}

		bool Create(ID3D11Device* a_device)
		{
			const auto start = std::chrono::steady_clock::now();
			if (CreateResources(a_device)) {
				const auto [cached, asked] = ShaderCache::PrecompileCount();
				const auto disk = ShaderCache::Disk();
				logger::info("fog resources created in {:.1f} ms on the render thread (background compile {:.0f} ms, {} of {} shaders cached; shipped files read {}; disk cache: {} read, {} written, {} not written, {} old files deleted)",
					std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), ShaderCache::PrecompileMs(), cached, asked,
					disk.shipped, disk.hits, disk.writes, disk.failures, disk.pruned);
				return true;
			}
			ReleaseAll();
			return false;
		}

		// Self-test probe: every VS/PS texture slot and PS constant buffer slot, wider than the guard,
		// so a binding the fog pass knocked out anywhere (e.g. D3D auto-unbinding an SRV) shows up.
		struct Probe
		{
			std::array<ID3D11ShaderResourceView*, D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT> vsSrv{};
			std::array<ID3D11ShaderResourceView*, D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT> psSrv{};
			std::array<ID3D11Buffer*, D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT>       psCb{};

			void Capture(ID3D11DeviceContext* a_ctx)
			{
				a_ctx->VSGetShaderResources(0, static_cast<UINT>(vsSrv.size()), vsSrv.data());
				a_ctx->PSGetShaderResources(0, static_cast<UINT>(psSrv.size()), psSrv.data());
				a_ctx->PSGetConstantBuffers(0, static_cast<UINT>(psCb.size()), psCb.data());
			}
			[[nodiscard]] bool SameAs(const Probe& a_o) const { return vsSrv == a_o.vsSrv && psSrv == a_o.psSrv && psCb == a_o.psCb; }
			void Release()
			{
				for (auto*& p : vsSrv) SafeRelease(p);
				for (auto*& p : psSrv) SafeRelease(p);
				for (auto*& p : psCb) SafeRelease(p);
			}
		};

		bool EnsureHeightTexture(ID3D11Device* a_device, int a_size)
		{
			if (g_heightTex && g_heightSize == a_size) {
				return true;
			}
			SafeRelease(g_heightSrv);
			SafeRelease(g_heightTex);
			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = static_cast<UINT>(a_size);
			desc.Height = static_cast<UINT>(a_size);
			desc.MipLevels = 1;
			desc.ArraySize = 1;
			desc.Format = DXGI_FORMAT_R32_FLOAT;
			desc.SampleDesc.Count = 1;
			desc.Usage = D3D11_USAGE_DEFAULT;
			desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &g_heightTex)) ||
				FAILED(a_device->CreateShaderResourceView(g_heightTex, nullptr, &g_heightSrv))) {
				logger::error("ground height texture {}x{} creation failed", a_size, a_size);
				SafeRelease(g_heightTex);
				return false;
			}
			g_heightSize = a_size;
			++g_heightTexRev;
			return true;
		}

		bool Ready(ID3D11Device* a_device)
		{
			if (g_failed) {
				return false;
			}
			if (!g_created) {
				// the background compile still runs: no fog this frame, the game goes on (2026-11-22: waiting here held the
				// main menu back for 8 to 12 minutes at every start)
				static bool waitLogged = false;
				if (!ShaderCache::Ready()) {
					if (!waitLogged) {
						waitLogged = true;
						logger::info("shaders are still being prepared in the background: the fog appears when they are ready (the game is not held)");
					}
					return false;
				}
				g_created = Create(a_device);
				g_failed = !g_created;
				if (g_created) {
					WindField::Reset();   // impacts queued while the shaders were being prepared are old now (Codex 2026-11-22)
				}
			}
			return g_created;
		}

		// Fog colours in the space the scene is lit in. Settings::colorSpace 1 = Community Shaders Linear Lighting:
		// the installed CS converts weather colours with the piecewise sRGB EOTF (Common/TransferFunctions.hlsli,
		// ColorManagement.hlsli SRGBToWorking), each colour on its own before any mixing. 0 = the colours as given.
		float ToWorking(float a_c)
		{
			if (!std::isfinite(a_c) || a_c <= 0.0f) {
				return 0.0f;
			}
			const int space = Settings::colorSpace >= 0 ? Settings::colorSpace : WeatherFog::AutoColorSpace();
			if (space != 1) {
				return a_c;
			}
			return a_c <= 0.04045f ? a_c / 12.92f : std::pow((a_c + 0.055f) / 1.055f, 2.4f);
		}

		RE::NiColor SanitizeColour(const RE::NiColor& a_c, bool* a_bad = nullptr)
		{
			auto clean = [&](float a_v) {
				if (!std::isfinite(a_v) || a_v < 0.0f) {
					if (a_bad) *a_bad = true;
					return 0.0f;
				}
				return std::min(a_v, 64.0f);
			};
			return { clean(a_c.red), clean(a_c.green), clean(a_c.blue) };
		}

		RE::NiColor ToWorking(const RE::NiColor& a_c) { return { ToWorking(a_c.red), ToWorking(a_c.green), ToWorking(a_c.blue) }; }

		void CopyColour(float (&a_out)[4], const RE::NiColor& a_c, float a_scale)
		{
			auto clean = [](float a_v) { return std::isfinite(a_v) && a_v > 0.0f ? a_v : 0.0f; };
			a_out[0] = clean(a_c.red * a_scale);
			a_out[1] = clean(a_c.green * a_scale);
			a_out[2] = clean(a_c.blue * a_scale);
			a_out[3] = 1.0f;
		}

		std::array<float, 2> g_lightLog{};   // sun elevation (degrees), sun weight in the fog colour: for the state line
		std::array<float, 3> g_lightAmbLog{};   // raw ambient RGB for diagnostics
		std::array<float, 3> g_lightSunLog{};   // raw sunlight RGB for diagnostics
		std::array<float, 3> g_lightOutLog{};   // final fogColor RGB for diagnostics
		float                g_lightGainLog{ 1.0f };
		RE::FormID           g_lightClampLoggedWeather{ 0 };
		bool                 g_lightBadLogged{ false };
		std::array<float, 3> g_sunShadowLog{};   // SunShadow in effect this frame: strength, blend, 1 if SunCols was built (state line)

		// Sun elevation in degrees (0 when unknown) and how much of a day it is (0 at night, 1 by day). The sun's light
		// points from the sun into the scene; Community Shaders' Sky Sync turns it to the moon at night, so the clock
		// decides day and night (as FillGlow).
		void SunHeight(float& a_elevationDeg, float& a_day)
		{
			a_elevationDeg = 0.0f;
			a_day = 0.0f;
			auto* sky = RE::Sky::GetSingleton();
			if (!sky || !sky->sun || !sky->sun->light) {
				return;
			}
			const auto& d = sky->sun->light->GetWorldDirection();
			const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
			if (!(len > 1e-3f) || !std::isfinite(len)) {
				return;
			}
			float hour = 12.0f;
			if (auto* cal = RE::Calendar::GetSingleton()) {
				hour = cal->GetHour();
			}
			auto smooth = [](float a_e0, float a_e1, float a_x) {
				const float t = std::clamp((a_x - a_e0) / (a_e1 - a_e0), 0.0f, 1.0f);
				return t * t * (3.0f - 2.0f * t);
			};
			a_day = smooth(5.0f, 7.0f, hour) * (1.0f - smooth(18.5f, 20.5f, hour));
			a_elevationDeg = std::asin(std::clamp(-d.z / len, -1.0f, 1.0f)) * 57.29578f;
		}

		float WeatherSunShareOf(const RE::TESWeather* a_w)
		{
			if (!a_w) return 1.0f;
			const auto f = a_w->data.flags;
			return FogLight::WeatherSunShare(
				f.any(RE::TESWeather::WeatherDataFlag::kRainy),
				f.any(RE::TESWeather::WeatherDataFlag::kSnow),
				f.any(RE::TESWeather::WeatherDataFlag::kCloudy),
				f.any(RE::TESWeather::WeatherDataFlag::kPleasant),
				true);
		}

		float WeatherSunShareNow(const RE::Sky* a_sky)
		{
			if (!a_sky) return 1.0f;
			const RE::TESWeather* cur = a_sky->currentWeather;
			const RE::TESWeather* last = a_sky->lastWeather;
			if (!cur && !last) return 1.0f;
			const float now = cur ? WeatherSunShareOf(cur) : WeatherSunShareOf(last);
			const float prev = last ? WeatherSunShareOf(last) : now;
			const float pct = std::clamp(std::isfinite(a_sky->currentWeatherPct) ? a_sky->currentWeatherPct : 1.0f, 0.0f, 1.0f);
			return prev + (now - prev) * pct;
		}

		void FillLighting(FrameParams& a_cb)
		{
			auto* sky = RE::Sky::GetSingleton();
			if (!sky) {
				g_rawDaylight = 0.0f;
				g_sunWeatherShare = 1.0f;
				a_cb.fogColor[0] = a_cb.fogColor[1] = a_cb.fogColor[2] = ToWorking(0.6f) * Settings::brightness;
				a_cb.distFog[0] = 1.0e6f;
				a_cb.distFog[1] = 2.0e6f;
				return;
			}
			using Color = RE::TESWeather::ColorTypes;
			// Colour from the light that reaches the fog (FogLight.h): the sky's and the sun's chromaticities, the sun's
			// by its share of the light at this sun height where it reaches the layer, attenuated under cloudy/snowy/rainy
			// skies. Brightness is kept as it was tuned in game: luminance of ambient x 0.65 + sunlight x 0.35.
			bool        badAmb = false;
			bool        badSun = false;
			bool        badFogNear = false;
			const auto& rawAmb = sky->skyColor[Color::kAmbient];
			const auto& rawSun = sky->skyColor[Color::kSunlight];
			const auto  ambient = ToWorking(SanitizeColour(rawAmb, &badAmb));
			const auto  sun = ToWorking(SanitizeColour(rawSun, &badSun));
			const auto  fogNearW = ToWorking(SanitizeColour(sky->skyColor[Color::kFogNear], &badFogNear));
			const bool  badColour = badAmb || badSun;
			constexpr float kBrightSun = 0.35f;
			const FogLight::Rgb skyRgb{ ambient.red, ambient.green, ambient.blue };
			const FogLight::Rgb sunRgb{ sun.red, sun.green, sun.blue };
			const FogLight::Rgb fogNearRgb{ fogNearW.red, fogNearW.green, fogNearW.blue };
			const float luminance = FogLight::Luminance(skyRgb) * (1.0f - kBrightSun) + FogLight::Luminance(sunRgb) * kBrightSun;
			// Pass a negative marker to FogLight::Colour when a raw channel was negative/non-finite so its chroma falls back to neutral grey.
			const FogLight::Rgb skyIn = badAmb ? FogLight::Rgb{ -1.0f, 0.0f, 0.0f } : skyRgb;
			const FogLight::Rgb sunIn = badSun ? FogLight::Rgb{ -1.0f, 0.0f, 0.0f } : sunRgb;
			float       elevation = 0.0f;
			float       day = 0.0f;
			SunHeight(elevation, day);
			const float weatherSun = WeatherSunShareNow(sky);
			const float rawDaylight = FogLight::SunReach(elevation) * std::clamp(day, 0.0f, 1.0f);
			g_rawDaylight = rawDaylight;
			g_sunWeatherShare = weatherSun;
			const float weight = FogLight::SunWeight(elevation, day, Settings::sunMix, weatherSun);
			const int   space = Settings::colorSpace >= 0 ? Settings::colorSpace : WeatherFog::AutoColorSpace();
			const float maxGain = space == 1 ? FogLight::kMaxChromaGainLinear : FogLight::kMaxChromaGain;
			float       gainMain = 1.0f;
			float       gainShade = 1.0f;
			const auto  rgbBase = FogLight::Colour(skyIn, sunIn, weight, luminance, &gainMain, maxGain);
			const auto  rgb = FogLight::ApplyColorOptions(rgbBase, fogNearRgb, badFogNear, Settings::fogColorMatch, Settings::colorSaturation, maxGain);
			g_lightLog = { elevation, weight };
			g_lightAmbLog = { rawAmb.red, rawAmb.green, rawAmb.blue };
			g_lightSunLog = { rawSun.red, rawSun.green, rawSun.blue };
			CopyColour(a_cb.fogColor, RE::NiColor{ rgb[0], rgb[1], rgb[2] }, Settings::brightness);
			g_lightOutLog = { a_cb.fogColor[0], a_cb.fogColor[1], a_cb.fogColor[2] };
			// SunShadow's shaded colour: the sky's hue, darker by the sun's share (ShadeBrightness at its full share)
			const auto shadeBase = FogLight::Colour(skyIn, sunIn, 0.0f, luminance * (1.0f - weight * (1.0f - Settings::shadeBrightness)), &gainShade, maxGain);
			const auto shade = FogLight::ApplyColorOptions(shadeBase, fogNearRgb, badFogNear, Settings::fogColorMatch, Settings::colorSaturation, maxGain);
			CopyColour(a_cb.fogShade, RE::NiColor{ shade[0], shade[1], shade[2] }, Settings::brightness);
			a_cb.fogShade[3] = rawDaylight * weatherSun;
			g_lightGainLog = std::max(gainMain, gainShade);
			const RE::FormID wid = sky->currentWeather ? sky->currentWeather->GetFormID() : 0;
			if (badColour && !g_lightBadLogged) {
				g_lightBadLogged = true;
				logger::warn("[Render] fog light sanitized bad weather colour (weather {:08X}, ColorSpace {}): raw ambient ({:.3f},{:.3f},{:.3f}), raw sun ({:.3f},{:.3f},{:.3f}) -> fog ({:.3f},{:.3f},{:.3f})",
					wid, space, rawAmb.red, rawAmb.green, rawAmb.blue, rawSun.red, rawSun.green, rawSun.blue,
					a_cb.fogColor[0], a_cb.fogColor[1], a_cb.fogColor[2]);
			} else if (g_lightGainLog > maxGain * 1.5f && wid != g_lightClampLoggedWeather) {
				g_lightClampLoggedWeather = wid;
				logger::info("[Render] fog light chroma clamped (weather {:08X}, ColorSpace {}, gain {:.1f} > {:.1f}): raw ambient ({:.3f},{:.3f},{:.3f}), raw sun ({:.3f},{:.3f},{:.3f}) -> fog ({:.3f},{:.3f},{:.3f})",
					wid, space, g_lightGainLog, maxGain, rawAmb.red, rawAmb.green, rawAmb.blue, rawSun.red, rawSun.green, rawSun.blue,
					a_cb.fogColor[0], a_cb.fogColor[1], a_cb.fogColor[2]);
			}
			CopyColour(a_cb.distFogColorNear, fogNearW, 1.0f);
			CopyColour(a_cb.distFogColorFar, ToWorking(SanitizeColour(sky->skyColor[Color::kFogFar])), 1.0f);
			// GameFogScale stretches the weathers' fog distances; undo what was applied to the current weather so our
			// colour ramp keeps the record's own (weathers another mod changed are not scaled, GameFog::ScaleFor = 1).
			const float scale = std::max(GameFog::ScaleFor(sky->currentWeather), 0.01f);
			const float rawNear = std::isfinite(sky->fogNear) ? sky->fogNear : 0.0f;
			const float rawFar = std::isfinite(sky->fogFar) ? sky->fogFar : rawNear + 1.0f;
			a_cb.distFog[0] = rawNear / scale;
			a_cb.distFog[1] = std::max(rawFar, rawNear + 1.0f) / scale;
			a_cb.distFog[2] = Settings::fogPower;
			a_cb.distFog[3] = Settings::fogMax;
		}

		// Indoor 1a lighting (DESIGN-indoor-1a-draw.md section 4.1):
		//   1. BSShaderManager::State::directionalAmbientTransform (translate + 0.3 * rotate[:,2])
		//   2. Fallback when luminance <= 1e-5: cell->GetLighting() / lightingTemplate ambient
		//   3. Tint from ShadowSceneNode::fogProperty->nearColor (when luminance >= 1e-4), else KindPreset::neutralTint.
		void FillIndoorLighting(FrameParams& a_cb, RE::TESObjectCELL* a_cell, GateRule::Kind a_kind, float& a_outAmbLum)
		{
			const auto& kindP = IndoorPresets::ForKind(a_kind);
			auto&       state = RE::BSShaderManager::State::GetSingleton();
			const auto& m = state.directionalAmbientTransform;
			const RE::NiColor rawDalc{ m.translate.x + 0.3f * m.rotate.entry[0][2], m.translate.y + 0.3f * m.rotate.entry[1][2],
				m.translate.z + 0.3f * m.rotate.entry[2][2] };
			bool        badAmb = false;
			RE::NiColor rawAmb = SanitizeColour(rawDalc, &badAmb);
			const float dalcLum = FogLight::Luminance({ rawAmb.red, rawAmb.green, rawAmb.blue });
			if ((badAmb || dalcLum <= 1.0e-5f) && a_cell) {
				const RE::INTERIOR_DATA* src = a_cell->GetLighting();
				const auto*              tmpl = a_cell->GetRuntimeData().lightingTemplate;
				if (src && tmpl && (src->lightingTemplateInheritanceFlags.underlying() & 0x1u) != 0) {
					src = &tmpl->data;
				}
				if (src) {
					bool        badCell = false;
					const auto  cellAmb = SanitizeColour(RE::NiColor{ static_cast<float>(src->ambient.red) / 255.0f,
						static_cast<float>(src->ambient.green) / 255.0f, static_cast<float>(src->ambient.blue) / 255.0f }, &badCell);
					if (!badCell && FogLight::Luminance({ cellAmb.red, cellAmb.green, cellAmb.blue }) > 1.0e-5f) {
						rawAmb = cellAmb;
						badAmb = false;
					}
				}
			}
			const auto  amb = ToWorking(rawAmb);
			const float ambLum = FogLight::Luminance({ amb.red, amb.green, amb.blue });
			a_outAmbLum = ambLum;

			// Tint: ShadowSceneNode::fogProperty->nearColor if non-black, else per-Kind neutral fallback
			RE::NiColor tint = ToWorking(RE::NiColor{ kindP.neutralTint[0], kindP.neutralTint[1], kindP.neutralTint[2] });
			const char* tintSrc = "neutral";
			if (auto* ssn = state.shadowSceneNode[0]) {
				if (const auto* fog = ssn->GetRuntimeData().fogProperty.get()) {
					const auto  rawNear = SanitizeColour(fog->nearColor);
					const float nearLum = FogLight::Luminance({ rawNear.red, rawNear.green, rawNear.blue });
					if (nearLum >= 1.0e-4f) {
						const auto  wNear = ToWorking(rawNear);
						const float wLum = std::max(FogLight::Luminance({ wNear.red, wNear.green, wNear.blue }), 1.0e-4f);
						float       tr = wNear.red / wLum, tg = wNear.green / wLum, tb = wNear.blue / wLum;
						const float peak = std::max({ tr, tg, tb, 1.0f });
						if (peak > FogLight::kMaxChromaPeak) {
							const float sc = FogLight::kMaxChromaPeak / peak;
							tr *= sc; tg *= sc; tb *= sc;
						}
						tint = { tr, tg, tb };
						tintSrc = "fogNear";
					}
				}
			}
			const float ts = std::clamp(kindP.tintStrength, 0.0f, 1.0f);
			const FogLight::Rgb clampedCol = FogLight::ClampChroma({
				amb.red * (1.0f + (tint.red - 1.0f) * ts),
				amb.green * (1.0f + (tint.green - 1.0f) * ts),
				amb.blue * (1.0f + (tint.blue - 1.0f) * ts)
			}, badAmb);
			const RE::NiColor baseCol{ clampedCol[0], clampedCol[1], clampedCol[2] };
			CopyColour(a_cb.fogColor, baseCol, Settings::interiorBrightness);
			for (int c = 0; c < 4; ++c) a_cb.fogShade[c] = 0.0f;
			a_cb.distFog[0] = 1.0e6f;
			a_cb.distFog[1] = 2.0e6f;
			a_cb.distFog[2] = 1.0f;
			a_cb.distFog[3] = 0.0f;

			const std::uint32_t cid = a_cell ? a_cell->GetFormID() : 0u;
			if (cid != 0 && cid != g_indoorLightLoggedCell) {
				g_indoorLightLoggedCell = cid;
				const int cs = Settings::colorSpace >= 0 ? Settings::colorSpace : WeatherFog::AutoColorSpace();
				logger::info("[Indoor] light {:08X} (kind {}): rawDALC ({:.4f},{:.4f},{:.4f}) colorSpace={} workingAmb ({:.4f},{:.4f},{:.4f}) lum={:.4f} tint={} fogCol ({:.4f},{:.4f},{:.4f})",
					cid, GateRule::KindText(a_kind), rawDalc.red, rawDalc.green, rawDalc.blue, cs, amb.red, amb.green, amb.blue, ambLum, tintSrc,
					a_cb.fogColor[0], a_cb.fogColor[1], a_cb.fogColor[2]);
			}
		}

		// The blur pass's shader (compiled on first use, once: a failure leaves FogBlurRadius without effect) and its target.
		// The glow pass's shader (first use, once) and its target at the march's size. RGBA16F: light values, no distances;
		// R11G11B10F would band a dim smooth halo.
		bool EnsureNoMatch(ID3D11Device* a_device)
		{
			if (g_noMatchFailed) return false;
			if (g_noMatchPs) return true;
			ID3DBlob* b = Compile(RaymarchShaders::kNoMatchPS, "ps_5_0");
			D3D11_BLEND_DESC bd{};
			bd.RenderTarget[0].RenderTargetWriteMask = 0;
			D3D11_QUERY_DESC qd{ D3D11_QUERY_OCCLUSION, 0 };
			const bool ok = b && SUCCEEDED(a_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_noMatchPs)) &&
			                SUCCEEDED(a_device->CreateBlendState(&bd, &g_noWriteBlend)) && SUCCEEDED(a_device->CreateQuery(&qd, &g_noMatchQuery[0])) &&
			                SUCCEEDED(a_device->CreateQuery(&qd, &g_noMatchQuery[1]));
			SafeRelease(b);
			if (!ok) {
				SafeRelease(g_noMatchPs);
				SafeRelease(g_noWriteBlend);
				for (auto*& q : g_noMatchQuery) SafeRelease(q);
				g_noMatchFailed = true;
				logger::warn("AutoBench: the no-match count is not available (shader or query creation failed)");
			}
			return ok;
		}

		// CompositeSplit: the shaders and states once, the depth-stencil target at the main target's size and sample count
		// (D3D11 binds a DSV with an RTV only at equal dimensions). False: the one pass this frame (and for the session if
		// something could not be made).
		bool EnsureSplit(ID3D11Device* a_device, ID3D11RenderTargetView* a_rtv)
		{
			if (g_splitFailed || !a_rtv) return false;
			auto fail = [](const char* a_what) {
				g_splitFailed = true;
				logger::warn("CompositeSplit: {}; the composite stays one pass", a_what);
				return false;
			};
			ID3D11Resource* res = nullptr;
			a_rtv->GetResource(&res);
			ID3D11Texture2D* rt = nullptr;
			if (res) res->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&rt));
			SafeRelease(res);
			D3D11_TEXTURE2D_DESC          rd{};
			D3D11_RENDER_TARGET_VIEW_DESC vd{};
			if (rt) {
				rt->GetDesc(&rd);
				SafeRelease(rt);
				a_rtv->GetDesc(&vd);
			}
			// one mip-0, single-sample 2D view: anything else (not a 2D texture, an array slice, MSAA) takes the one pass
			if (!rd.Width || vd.ViewDimension != D3D11_RTV_DIMENSION_TEXTURE2D || vd.Texture2D.MipSlice != 0 || rd.SampleDesc.Count != 1) {
				if (!g_splitTargetLogged) {
					g_splitTargetLogged = true;
					logger::info("CompositeSplit: the main target is not a single-sample 2D texture view (dimension {}, samples {}); one pass",
						static_cast<int>(vd.ViewDimension), rd.SampleDesc.Count);
				}
				return false;
			}
			if (!g_splitPsA[0]) {
				bool ok = true;
				for (int indoor = 0; indoor < 2 && ok; ++indoor) {
					ID3DBlob* a = Compile(RaymarchShaders::kCompositeSplitAPS, "ps_5_0", indoor);
					ID3DBlob* af = Compile(RaymarchShaders::kCompositeSplitAFarPS, "ps_5_0", indoor);
					ID3DBlob* b = Compile(RaymarchShaders::kCompositeSplitBPS, "ps_5_0", indoor);
					ok = a && af && b &&
					     SUCCEEDED(a_device->CreatePixelShader(a->GetBufferPointer(), a->GetBufferSize(), nullptr, &g_splitPsA[indoor])) &&
					     SUCCEEDED(a_device->CreatePixelShader(af->GetBufferPointer(), af->GetBufferSize(), nullptr, &g_splitPsAFar[indoor])) &&
					     SUCCEEDED(a_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_splitPsB[indoor]));
					SafeRelease(a);
					SafeRelease(af);
					SafeRelease(b);
				}
				D3D11_DEPTH_STENCIL_DESC d{};
				d.DepthEnable = FALSE;
				d.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
				d.DepthFunc = D3D11_COMPARISON_ALWAYS;
				d.StencilEnable = TRUE;
				d.StencilReadMask = d.StencilWriteMask = 0xFF;
				d.FrontFace = { D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_REPLACE, D3D11_COMPARISON_ALWAYS };
				d.BackFace = d.FrontFace;
				D3D11_DEPTH_STENCIL_DESC t = d;
				t.StencilWriteMask = 0;
				t.FrontFace = { D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_COMPARISON_EQUAL };
				t.BackFace = t.FrontFace;
				if (!ok || FAILED(a_device->CreateDepthStencilState(&d, &g_splitMark)) || FAILED(a_device->CreateDepthStencilState(&t, &g_splitTest))) {
					for (auto*& shader : g_splitPsA) SafeRelease(shader);
					for (auto*& shader : g_splitPsAFar) SafeRelease(shader);
					for (auto*& shader : g_splitPsB) SafeRelease(shader);
					SafeRelease(g_splitMark);
					SafeRelease(g_splitTest);
					return fail("its shaders or stencil states could not be made");
				}
			}
			if (g_splitTex && g_splitW == rd.Width && g_splitH == rd.Height) return true;
			SafeRelease(g_splitDsv);
			SafeRelease(g_splitTex);
			g_splitW = g_splitH = 0;
			D3D11_TEXTURE2D_DESC td{};
			td.Width = rd.Width;
			td.Height = rd.Height;
			td.MipLevels = td.ArraySize = 1;
			td.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
			td.SampleDesc.Count = 1;
			td.Usage = D3D11_USAGE_DEFAULT;
			td.BindFlags = D3D11_BIND_DEPTH_STENCIL;
			if (FAILED(a_device->CreateTexture2D(&td, nullptr, &g_splitTex)) || FAILED(a_device->CreateDepthStencilView(g_splitTex, nullptr, &g_splitDsv))) {
				SafeRelease(g_splitDsv);
				SafeRelease(g_splitTex);
				return fail("its depth-stencil target could not be made");
			}
			g_splitW = rd.Width;
			g_splitH = rd.Height;
			logger::info("CompositeSplit: stencil target {}x{} (the main target's size)", rd.Width, rd.Height);
			return true;
		}

		bool EnsureGlow(ID3D11Device* a_device, UINT a_w, UINT a_h)
		{
			if (g_rayGlowFailed) {
				return false;
			}
			if (!g_rayGlow[0]) {
				bool ok = true;
				for (int indoor = 0; indoor < 2 && ok; ++indoor) {
					ID3DBlob* b = Compile(RaymarchShaders::kGlowPS, "ps_5_0", indoor);
					ok = b && SUCCEEDED(a_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_rayGlow[indoor]));
					SafeRelease(b);
				}
				if (!ok) {
					for (auto*& shader : g_rayGlow) SafeRelease(shader);
					g_rayGlowFailed = true;
					logger::warn("the half-resolution glow shaders are not available; the lights' glow is computed in the composite");
					return false;
				}
			}
			if (g_glowTex && g_glowW == a_w && g_glowH == a_h) {
				return true;
			}
			SafeRelease(g_glowSrv);
			SafeRelease(g_glowRtv);
			SafeRelease(g_glowTex);
			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = a_w;
			desc.Height = a_h;
			desc.MipLevels = desc.ArraySize = 1;
			desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
			desc.SampleDesc.Count = 1;
			desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
			if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &g_glowTex)) || FAILED(a_device->CreateRenderTargetView(g_glowTex, nullptr, &g_glowRtv)) ||
				FAILED(a_device->CreateShaderResourceView(g_glowTex, nullptr, &g_glowSrv))) {
				SafeRelease(g_glowSrv);
				SafeRelease(g_glowRtv);
				SafeRelease(g_glowTex);
				return false;   // the next frame tries again; the glow is computed in the composite meanwhile
			}
			g_glowW = a_w;
			g_glowH = a_h;
			return true;
		}

		bool EnsureFarFog(ID3D11Device* a_device, UINT a_w, UINT a_h)
		{
			if (g_rayFarFailed) {
				return false;
			}
			if (!g_rayFar) {
				ID3DBlob* b = Compile(RaymarchShaders::kFarFogPS, "ps_5_0", 0);
				if (!b || FAILED(a_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_rayFar))) {
					SafeRelease(g_rayFar);
					g_rayFarFailed = true;
					logger::warn("the half-resolution far-fog shader is not available; far fog stays at full resolution");
				}
				SafeRelease(b);
				if (!g_rayFar) {
					return false;
				}
			}
			if (g_farTex && g_farLitTex && g_farW == a_w && g_farH == a_h) {
				return true;
			}
			SafeRelease(g_farSrv);
			SafeRelease(g_farRtv);
			SafeRelease(g_farTex);
			SafeRelease(g_farLitSrv);
			SafeRelease(g_farLitRtv);
			SafeRelease(g_farLitTex);
			g_farW = g_farH = 0;
			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = a_w;
			desc.Height = a_h;
			desc.MipLevels = desc.ArraySize = 1;
			desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
			desc.SampleDesc.Count = 1;
			desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
			D3D11_TEXTURE2D_DESC litDesc = desc;
			litDesc.Format = DXGI_FORMAT_R16_FLOAT;
			if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &g_farTex)) || FAILED(a_device->CreateRenderTargetView(g_farTex, nullptr, &g_farRtv)) ||
				FAILED(a_device->CreateShaderResourceView(g_farTex, nullptr, &g_farSrv)) || FAILED(a_device->CreateTexture2D(&litDesc, nullptr, &g_farLitTex)) ||
				FAILED(a_device->CreateRenderTargetView(g_farLitTex, nullptr, &g_farLitRtv)) ||
				FAILED(a_device->CreateShaderResourceView(g_farLitTex, nullptr, &g_farLitSrv))) {
				SafeRelease(g_farSrv);
				SafeRelease(g_farRtv);
				SafeRelease(g_farTex);
				SafeRelease(g_farLitSrv);
				SafeRelease(g_farLitRtv);
				SafeRelease(g_farLitTex);
				return false;
			}
			g_farW = a_w;
			g_farH = a_h;
			return true;
		}

		bool EnsureBlur(ID3D11Device* a_device, UINT a_w, UINT a_h)
		{
			if (g_rayBlurFailed) {
				return false;
			}
			if (!g_rayBlur) {
				ID3DBlob* b = Compile(RaymarchShaders::kBlurPS, "ps_5_0");
				if (!b || FAILED(a_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_rayBlur))) {
					SafeRelease(g_rayBlur);
					g_rayBlurFailed = true;
					logger::warn("fog blur shader is not available; FogBlurRadius stays without effect");
				}
				SafeRelease(b);
				if (!g_rayBlur) {
					return false;
				}
			}
			if (g_blurTex && g_blurW == a_w && g_blurH == a_h) {
				return true;
			}
			SafeRelease(g_blurSrv);
			SafeRelease(g_blurRtv);
			SafeRelease(g_blurTex);
			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = a_w;
			desc.Height = a_h;
			desc.MipLevels = desc.ArraySize = 1;
			desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;   // as the march target: distances exceed fp16
			desc.SampleDesc.Count = 1;
			desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
			if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &g_blurTex)) ||
				FAILED(a_device->CreateRenderTargetView(g_blurTex, nullptr, &g_blurRtv)) ||
				FAILED(a_device->CreateShaderResourceView(g_blurTex, nullptr, &g_blurSrv))) {
				SafeRelease(g_blurSrv);
				SafeRelease(g_blurRtv);
				SafeRelease(g_blurTex);
				return false;   // the next frame tries again; the fog is drawn unblurred meanwhile
			}
			g_blurW = a_w;
			g_blurH = a_h;
			return true;
		}

		// The temporal pass's shader (first use, once) and its two history targets; a new size drops the history.
		bool EnsureTemporal(ID3D11Device* a_device, UINT a_w, UINT a_h)
		{
			if (g_rayTemporalFailed) {
				return false;
			}
			if (!g_rayTemporal) {
				ID3DBlob* b = Compile(RaymarchShaders::kTemporalPS, "ps_5_0");
				if (!b || FAILED(a_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_rayTemporal))) {
					SafeRelease(g_rayTemporal);
					g_rayTemporalFailed = true;
					logger::warn("fog temporal shader is not available; TemporalBlend stays without effect");
				}
				SafeRelease(b);
				if (!g_rayTemporal) {
					return false;
				}
			}
			const int eyes = REL::Module::IsVR() ? 2 : 1;
			if (g_histTex[0][0] && g_histTex[0][1] && g_histEyes == eyes && g_histW == a_w && g_histH == a_h) {
				return true;
			}
			for (int e = 0; e < 2; ++e) {
				g_histValid[e] = false;
				for (int k = 0; k < 2; ++k) {
					SafeRelease(g_histSrv[e][k]);
					SafeRelease(g_histRtv[e][k]);
					SafeRelease(g_histTex[e][k]);
				}
			}
			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = a_w;
			desc.Height = a_h;
			desc.MipLevels = desc.ArraySize = 1;
			desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;   // as the march target: distances exceed fp16
			desc.SampleDesc.Count = 1;
			desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
			for (int e = 0; e < eyes; ++e) {
				for (int k = 0; k < 2; ++k) {
					if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &g_histTex[e][k])) ||
						FAILED(a_device->CreateRenderTargetView(g_histTex[e][k], nullptr, &g_histRtv[e][k])) ||
						FAILED(a_device->CreateShaderResourceView(g_histTex[e][k], nullptr, &g_histSrv[e][k]))) {
						for (int ej = 0; ej < 2; ++ej) {
							for (int j = 0; j < 2; ++j) {
								SafeRelease(g_histSrv[ej][j]);
								SafeRelease(g_histRtv[ej][j]);
								SafeRelease(g_histTex[ej][j]);
							}
						}
						g_histEyes = 0;
						return false;   // the next frame tries again; the fog is drawn without the history meanwhile
					}
				}
			}
			g_histW = a_w;
			g_histH = a_h;
			g_histEyes = eyes;
			return true;
		}

		bool EnsureLowTarget(ID3D11Device* a_device, UINT a_w, UINT a_h)
		{
			if (g_lowTex && g_lowW == a_w && g_lowH == a_h) {
				return true;
			}
			SafeRelease(g_lowSrv);
			SafeRelease(g_lowRtv);
			SafeRelease(g_lowTex);
			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = a_w;
			desc.Height = a_h;
			desc.MipLevels = desc.ArraySize = 1;
			desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;  // distances exceed the fp16 range (65504)
			desc.SampleDesc.Count = 1;
			desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
			if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &g_lowTex)) ||
				FAILED(a_device->CreateRenderTargetView(g_lowTex, nullptr, &g_lowRtv)) ||
				FAILED(a_device->CreateShaderResourceView(g_lowTex, nullptr, &g_lowSrv))) {
				// Logged once by the caller (NoDraw::kTarget); the next frame tries again.
				SafeRelease(g_lowSrv);
				SafeRelease(g_lowRtv);
				SafeRelease(g_lowTex);
				return false;
			}
			g_lowW = a_w;
			g_lowH = a_h;
			return true;
		}

		// GrassCover's targets: the continuation (RGBA32F: its end distance exceeds the fp16 range) at the march's size and
		// the ground-like flags (R8) at full size. False when either cannot be made (GrassCover is then skipped this frame).
		bool EnsureCoverTargets(ID3D11Device* a_device, UINT a_lowW, UINT a_lowH, UINT a_fullW, UINT a_fullH)
		{
			auto make = [&](UINT a_w, UINT a_h, DXGI_FORMAT a_format, ID3D11Texture2D*& a_tex, ID3D11RenderTargetView*& a_rtv, ID3D11ShaderResourceView*& a_srv,
							UINT& a_curW, UINT& a_curH) {
				if (a_tex && a_curW == a_w && a_curH == a_h) {
					return true;
				}
				SafeRelease(a_srv);
				SafeRelease(a_rtv);
				SafeRelease(a_tex);
				a_curW = a_curH = 0;
				D3D11_TEXTURE2D_DESC desc{};
				desc.Width = a_w;
				desc.Height = a_h;
				desc.MipLevels = desc.ArraySize = 1;
				desc.Format = a_format;
				desc.SampleDesc.Count = 1;
				desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
				if (FAILED(a_device->CreateTexture2D(&desc, nullptr, &a_tex)) || FAILED(a_device->CreateRenderTargetView(a_tex, nullptr, &a_rtv)) ||
					FAILED(a_device->CreateShaderResourceView(a_tex, nullptr, &a_srv))) {
					SafeRelease(a_srv);
					SafeRelease(a_rtv);
					SafeRelease(a_tex);
					return false;
				}
				a_curW = a_w;
				a_curH = a_h;
				return true;
			};
			return make(a_lowW, a_lowH, DXGI_FORMAT_R32G32B32A32_FLOAT, g_coverTex, g_coverRtv, g_coverSrv, g_coverW, g_coverH) &&
			       make(a_fullW, a_fullH, DXGI_FORMAT_R8_UNORM, g_flagTex, g_flagRtv, g_flagSrv, g_flagW, g_flagH);
		}

		// General 4x4 inverse (cofactors), row-major. Returns false for a singular matrix.
		bool Invert4x4(const float (&m)[16], float (&out)[16])
		{
			float inv[16];
			inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
			inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
			inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
			inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
			inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
			inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
			inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
			inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
			inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
			inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
			inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
			inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
			inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
			inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
			inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
			inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
			const float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
			if (std::fabs(det) < 1e-20f || !std::isfinite(det)) {
				return false;
			}
			for (int i = 0; i < 16; ++i) {
				out[i] = inv[i] / det;
			}
			return true;
		}

		void SetLookPitch(float a_pitch)
		{
			const std::uint32_t gen = g_sweepGen.load();
			if (const auto* tasks = SKSE::GetTaskInterface()) {
				tasks->AddTask([a_pitch, gen]() {
					if (g_sweepGen.load() != gen) {
						return;   // a game was loaded since: leave its pitch alone
					}
					if (auto* p = RE::PlayerCharacter::GetSingleton()) {
						p->SetLooking(a_pitch);
					}
				});
			}
		}

		void AbortSweep(const char* a_why)
		{
			if (g_sweepLoaded.load()) {
				return;   // a game was loaded: its pitch is not ours to restore; UpdateSweep re-arms
			}
			if (g_sweep.step >= 0 && !g_sweep.done) {
				SetLookPitch(g_sweep.original);
				g_sweep.done = true;
				logger::warn("[PROBE] sweep stopped at step {} ({}); look pitch put back to {:.3f}", g_sweep.step, a_why, g_sweep.original);
			}
		}

		// Advances the Probe=2 pitch sweep; called once per drawn frame before the fog draw. A step moves on only
		// after its probe was submitted; a pause in the fog draw or a missing probe stops the sweep and puts the
		// pitch back.
		void UpdateSweep(RE::PlayerCharacter* a_player)
		{
			if (g_sweepLoaded.exchange(false)) {
				g_sweep = {};   // the loaded game has its own pitch; arm again
			}
			if (Settings::probe != 2) {
				AbortSweep("Probe is no longer 2");
				g_sweep = {};
				return;
			}
			if (g_sweep.done) {
				return;
			}
			const auto now = std::chrono::steady_clock::now();
			if (g_sweep.step >= 0 && now - g_sweep.lastUpdate > kSweepMaxGap) {
				AbortSweep("the fog draw paused over 1 s: indoors, a menu or loading");
				return;
			}
			g_sweep.lastUpdate = now;
			if (g_sweep.step < 0) {
				if (g_sweep.startAt == 0) {
					g_sweep.startAt = g_stats.draws + kSweepWaitDraws;
					logger::info("[PROBE] sweep armed: starts after {} more drawn frames; do not move the mouse", kSweepWaitDraws);
				}
				if (g_stats.draws < g_sweep.startAt) {
					return;
				}
				g_sweep.original = a_player->GetAngleX();
				g_sweep.step = 0;
				g_sweep.stepStart = now;
				g_sweep.probed = false;
				logger::info("[PROBE] sweep start: look pitch {:.3f} saved, {} steps of {} ms", g_sweep.original, kSweepSteps,
					static_cast<long long>(kSweepHold.count()));
			} else if (now - g_sweep.stepStart >= kSweepHold) {
				if (!g_sweep.probed) {
					if (now - g_sweep.stepStart >= kSweepHold + kSweepMaxWait) {
						AbortSweep("no probe for this step");
					}
					return;   // keep holding this pitch until its probe is in
				}
				if (++g_sweep.step >= kSweepSteps) {
					SetLookPitch(g_sweep.original);
					g_sweep.done = true;
					logger::info("[PROBE] sweep done, look pitch put back to {:.3f}", g_sweep.original);
					return;
				}
				g_sweep.stepStart = now;
				g_sweep.probed = false;
			}
			SetLookPitch(kSweepPitch[g_sweep.step]);
		}

		UINT PresentCount()
		{
			auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
			auto* chain = renderer ? reinterpret_cast<IDXGISwapChain*>(renderer->GetRuntimeData().renderWindows[0].swapChain) : nullptr;
			UINT  count = 0;
			if (!chain || FAILED(chain->GetLastPresentCount(&count))) {
				return 0;
			}
			return count;
		}

		// CPU facts for a probe: the viewport the game had bound at the hook, the targets, both camera sources.
		std::string ProbeHeader(ID3D11DeviceContext* a_ctx, RE::BSGraphics::RenderTargetData& a_main,
			RE::BSGraphics::DepthStencilData& a_depth, const FrameParams& a_cb, ProbeMeta& a_meta)
		{
			UINT           vpCount = D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE;
			D3D11_VIEWPORT vps[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE]{};
			a_ctx->RSGetViewports(&vpCount, vps);
			D3D11_TEXTURE2D_DESC dd{};
			D3D11_TEXTURE2D_DESC sd{};
			if (a_depth.texture) reinterpret_cast<ID3D11Texture2D*>(a_depth.texture)->GetDesc(&dd);
			if (a_main.texture) reinterpret_cast<ID3D11Texture2D*>(a_main.texture)->GetDesc(&sd);
			D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
			if (a_depth.depthSRV) reinterpret_cast<ID3D11ShaderResourceView*>(a_depth.depthSRV)->GetDesc(&srvDesc);

			auto*        shadow = RE::BSGraphics::RendererShadowState::GetSingleton();
			const auto&  view = ShadowData(shadow).cameraData.getEye();
			const float* v = reinterpret_cast<const float*>(&view.viewMat);
			const float* pr = reinterpret_cast<const float*>(&view.projMat);

			std::string skyFog = "none";
			if (auto* sky = RE::Sky::GetSingleton()) {
				using Color = RE::TESWeather::ColorTypes;
				const auto& fn = sky->skyColor[Color::kFogNear];
				const auto& ff = sky->skyColor[Color::kFogFar];
				skyFog = std::format("raw near ({:.3f}, {:.3f}, {:.3f}) far ({:.3f}, {:.3f}, {:.3f}), shader near ({:.3f}, {:.3f}, {:.3f}) far ({:.3f}, {:.3f}, {:.3f}), fog near {:.0f} far {:.0f}, ColorSpace {}",
					fn.red, fn.green, fn.blue, ff.red, ff.green, ff.blue, a_cb.distFogColorNear[0], a_cb.distFogColorNear[1], a_cb.distFogColorNear[2],
					a_cb.distFogColorFar[0], a_cb.distFogColorFar[1], a_cb.distFogColorFar[2], sky->fogNear, sky->fogFar, Settings::colorSpace);
			}
			std::string ni = "none";
			a_meta.haveNi = false;
			if (auto* cam = RE::Main::WorldRootCamera()) {
				const auto& t = cam->world.translate;
				const auto& r = cam->world.rotate;
				const auto& fr = cam->GetRuntimeData2().viewFrustum;
				for (int k = 0; k < 3; ++k) {
					a_meta.niCol0[k] = r.entry[k][0];
					a_meta.niRow0[k] = r.entry[0][k];
				}
				a_meta.haveNi = true;
				ni = std::format("pos ({:.1f}, {:.1f}, {:.1f}) col0 ({:.3f}, {:.3f}, {:.3f}) row0 ({:.3f}, {:.3f}, {:.3f}) frustum l {:.3f} r {:.3f} t {:.3f} b {:.3f} near {:.2f} far {:.0f} ortho {}",
					t.x, t.y, t.z, r.entry[0][0], r.entry[1][0], r.entry[2][0], r.entry[0][0], r.entry[0][1], r.entry[0][2],
					fr.fLeft, fr.fRight, fr.fTop, fr.fBottom, fr.fNear, fr.fFar, fr.bOrtho);
			}
			return std::format("hookVP {}: ({:.0f}, {:.0f}, {:.0f} x {:.0f}, depth {:.2f}..{:.2f}) | depth tex {}x{} fmt {} samples {} srvFmt {} srvDim {} | scene tex {}x{} fmt {} | posAdjust ({:.1f}, {:.1f}, {:.1f}) | NiCamera {} | viewMat fwd col2 ({:.3f}, {:.3f}, {:.3f}) row3 ({:.1f}, {:.1f}, {:.1f}) | proj _11 {:.4f} _22 {:.4f} _31 {:.5f} _32 {:.5f} _33 {:.7f} _34 {:.3f} _43 {:.4f} _44 {:.3f} | used viewProj row2 ({:.4f}, {:.4f}, {:.4f}, {:.4f}) | sky fog {}",
				vpCount, vps[0].TopLeftX, vps[0].TopLeftY, vps[0].Width, vps[0].Height, vps[0].MinDepth, vps[0].MaxDepth,
				dd.Width, dd.Height, static_cast<int>(dd.Format), dd.SampleDesc.Count, static_cast<int>(srvDesc.Format), static_cast<int>(srvDesc.ViewDimension),
				sd.Width, sd.Height, static_cast<int>(sd.Format),
				a_cb.posAdjust[0], a_cb.posAdjust[1], a_cb.posAdjust[2], ni,
				v[2], v[6], v[10], v[12], v[13], v[14],
				pr[0], pr[5], pr[8], pr[9], pr[10], pr[11], pr[14], pr[15],
				a_cb.viewProj[8], a_cb.viewProj[9], a_cb.viewProj[10], a_cb.viewProj[11], skyFog);
		}

		// One probe dispatch (phase 0 before the composite, 1 after). Targets are unbound so the scene and the
		// low-res march can be read; the caller's StateGuard restores them, ComputeGuard restores the compute
		// bindings. Debug only.
		bool RunProbe(ID3D11DeviceContext* a_ctx, float a_phase, ID3D11ShaderResourceView* a_depthSrv, ID3D11ShaderResourceView* a_sceneSrv,
			ID3D11ShaderResourceView* a_landSrv, ID3D11ShaderResourceView* a_marchSrv, bool a_bindLightMask = false, bool a_bindSideBits = false, bool a_bindCarry = false, bool a_bindCascade = false,
			bool a_bindStylized = false)
		{
			const ComputeGuard guard(a_ctx);
			a_ctx->OMSetRenderTargets(0, nullptr, nullptr);
			D3D11_MAPPED_SUBRESOURCE mapped{};
			if (FAILED(a_ctx->Map(g_probeCb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
				return false;
			}
			const float phase[4]{ a_phase, 0.0f, 0.0f, 0.0f };
			std::memcpy(mapped.pData, phase, sizeof(phase));
			a_ctx->Unmap(g_probeCb, 0);
			// RayCB poolFar.x = 0 switches the far pools off; the land table comes with RayCB landGrid (both or neither).
			// t8, t9: GrassCover's targets (read only while RayCB colorLow.w > 0; null until GrassCover has run once)
			ID3D11ShaderResourceView* srv[10]{ a_depthSrv, WindField::ColumnSrv(), a_marchSrv, a_sceneSrv, WindField::UpperSrv(), g_coarseSrv, a_landSrv,
				WindField::ReliefSrv(), g_coverSrv, g_flagSrv };
			ID3D11Buffer*             cbs[2]{ g_rayCb, g_probeCb };
			a_ctx->CSSetShader(g_probeCs, nullptr, 0);
			a_ctx->CSSetConstantBuffers(0, 2, cbs);
			a_ctx->CSSetShaderResources(0, 10, srv);
			a_ctx->CSSetSamplers(0, 1, &g_linear);
			a_ctx->CSSetUnorderedAccessViews(0, 1, &g_probeUav, nullptr);
			// t12..t16: SunShadow (t12, t13), NoiseVol (t14), VelCols (t15), FogField (t16); s1 shadow cmp, s2 linear wrap.
			// ComputeGuard keeps t0..t9 and s0, so the extra slots are saved and restored here.
			ID3D11ShaderResourceView* savedExtra[5]{};
			ID3D11SamplerState*       savedSamp[2]{};
			a_ctx->CSGetShaderResources(12, 5, savedExtra);
			a_ctx->CSGetSamplers(1, 2, savedSamp);
			ID3D11ShaderResourceView* extraIn[5]{ g_sunSrv, g_shadowSrv, BoundNoiseSrv(), WindField::VelSrv(), WindField::FogSrv() };
			ID3D11SamplerState*       sampIn[2]{ g_shadowCmp, g_wrapSampler };
			a_ctx->CSSetShaderResources(12, 5, extraIn);
			a_ctx->CSSetSamplers(1, 2, sampIn);
			ID3D11ShaderResourceView* savedGlow = nullptr;   // t17: the half-resolution glow, so the probe's composite value is the screen's
			a_ctx->CSGetShaderResources(17, 1, &savedGlow);
			ID3D11ShaderResourceView* glowIn = g_glowThisFrame ? g_glowSrv : nullptr;
			a_ctx->CSSetShaderResources(17, 1, &glowIn);
			ID3D11ShaderResourceView* savedCorr = nullptr;   // t18: NoiseCorr (FlowNoise), so the probe's fog is the screen's
			a_ctx->CSGetShaderResources(18, 1, &savedCorr);
			ID3D11ShaderResourceView* corrIn = BoundNoiseCorr();
			a_ctx->CSSetShaderResources(18, 1, &corrIn);
			ID3D11ShaderResourceView* savedFar[2]{};   // t19..t20: FarTex / FarLitTex (FarFogHalfRes), so probe b+5 matches the screen
			a_ctx->CSGetShaderResources(19, 2, savedFar);
			ID3D11ShaderResourceView* farIn[2]{ g_farThisFrame ? g_farSrv : nullptr, g_farThisFrame ? g_farLitSrv : nullptr };
			a_ctx->CSSetShaderResources(19, 2, farIn);
			ID3D11ShaderResourceView* savedLightMask = nullptr;   // t21: IndoorLightMask (bound only when active indoors, matching PS)
			if (a_bindLightMask) {
				a_ctx->CSGetShaderResources(21, 1, &savedLightMask);
				ID3D11ShaderResourceView* lmIn = IndoorField::LightMaskSrv();
				a_ctx->CSSetShaderResources(21, 1, &lmIn);
			}
			ID3D11ShaderResourceView* savedFlowGrad = nullptr;   // t22: precomputed FlowGradient (CSFlowGrad), matching PS
			a_ctx->CSGetShaderResources(22, 1, &savedFlowGrad);
			ID3D11ShaderResourceView* fgIn = WindField::FlowGradSrv();
			a_ctx->CSSetShaderResources(22, 1, &fgIn);
			ID3D11ShaderResourceView* savedSideBits = nullptr;   // t23: IndoorSideBits (bound independently of LightMask, matching PS)
			if (a_bindSideBits) {
				a_ctx->CSGetShaderResources(23, 1, &savedSideBits);
				ID3D11ShaderResourceView* sbIn = IndoorField::SideBitsSrv();
				a_ctx->CSSetShaderResources(23, 1, &sbIn);
			}
			ID3D11ShaderResourceView* savedCarry = nullptr;   // t24: same reference map as the pixel passes
			if (a_bindCarry) {
				a_ctx->CSGetShaderResources(24, 1, &savedCarry);
				ID3D11ShaderResourceView* carryIn = WindField::CarrySrv();
				a_ctx->CSSetShaderResources(24, 1, &carryIn);
			}
			ID3D11ShaderResourceView* savedCascade = nullptr;   // t25: cliff/ledge spillover curtain, matching PS
			if (a_bindCascade) {
				a_ctx->CSGetShaderResources(25, 1, &savedCascade);
				ID3D11ShaderResourceView* casIn = WindField::CascadeSrv();
				a_ctx->CSSetShaderResources(25, 1, &casIn);
			}
			ID3D11ShaderResourceView* savedStylized[2]{};   // t26 / t27: GroundFogTextures, matching PS (MarchPixel and CompositeOut read them)
			if (a_bindStylized) {
				a_ctx->CSGetShaderResources(26, 2, savedStylized);
				ID3D11ShaderResourceView* styIn[2]{ g_stylized.MaskSrv(), g_stylized.LutSrv() };
				a_ctx->CSSetShaderResources(26, 2, styIn);
			}
			a_ctx->Dispatch(1, 1, 1);
			if (a_bindStylized) {
				a_ctx->CSSetShaderResources(26, 2, savedStylized);
				SafeRelease(savedStylized[0]);
				SafeRelease(savedStylized[1]);
			}
			if (a_bindCascade) {
				a_ctx->CSSetShaderResources(25, 1, &savedCascade);
				SafeRelease(savedCascade);
			}
			if (a_bindCarry) {
				a_ctx->CSSetShaderResources(24, 1, &savedCarry);
				SafeRelease(savedCarry);
			}
			if (a_bindSideBits) {
				a_ctx->CSSetShaderResources(23, 1, &savedSideBits);
				SafeRelease(savedSideBits);
			}
			a_ctx->CSSetShaderResources(22, 1, &savedFlowGrad);
			SafeRelease(savedFlowGrad);
			if (a_bindLightMask) {
				a_ctx->CSSetShaderResources(21, 1, &savedLightMask);
				SafeRelease(savedLightMask);
			}
			a_ctx->CSSetShaderResources(19, 2, savedFar);
			SafeRelease(savedFar[0]);
			SafeRelease(savedFar[1]);
			a_ctx->CSSetShaderResources(18, 1, &savedCorr);
			SafeRelease(savedCorr);
			a_ctx->CSSetShaderResources(17, 1, &savedGlow);
			SafeRelease(savedGlow);
			a_ctx->CSSetShaderResources(12, 5, savedExtra);
			a_ctx->CSSetSamplers(1, 2, savedSamp);
			for (auto*& p : savedExtra) SafeRelease(p);
			for (auto*& p : savedSamp) SafeRelease(p);
			return true;
		}

		float AngleDeg(const float* a_a, const float* a_b)
		{
			const float la = std::sqrt(a_a[0] * a_a[0] + a_a[1] * a_a[1] + a_a[2] * a_a[2]);
			const float lb = std::sqrt(a_b[0] * a_b[0] + a_b[1] * a_b[1] + a_b[2] * a_b[2]);
			if (la < 1e-6f || lb < 1e-6f) {
				return -1.0f;
			}
			const float c = std::clamp((a_a[0] * a_b[0] + a_a[1] * a_b[1] + a_a[2] * a_b[2]) / (la * lb), -1.0f, 1.0f);
			return std::acos(c) * 57.29578f;
		}

		void LogProbe(const ProbeMeta& a_meta, const std::vector<float>& a_v)
		{
			auto rec = [&](int a_point, int a_slot) { return &a_v[static_cast<std::size_t>((a_point * kProbeSlots + a_slot) * 4)]; };
			const float* extra = &a_v[static_cast<std::size_t>(kProbePoints * kProbeSlots * 4)];
			logger::info("[PROBE] #{} sweep step {} commanded pitch {:.3f} player angleX {:.3f}", a_meta.id, a_meta.sweepStep,
				a_meta.sweepPitch, a_meta.playerPitch);
			logger::info("[PROBE] #{} frame {} (+{} frames, +{} presents, +{} draws since the last probe) {}",
				a_meta.id, a_meta.frame, a_meta.framesSince, a_meta.presentsSince, a_meta.drawsSince, a_meta.header);
			logger::info("[PROBE] #{} eyeRel ({:.2f}, {:.2f}, {:.2f}) box z {:.0f}..{:.0f} maxDist {:.0f} steps {:.0f} opacity {:.3f}",
				a_meta.id, extra[0], extra[1], extra[2], extra[3], extra[4], extra[5], extra[6], extra[7]);

			const float        opacity = extra[7];
			const float        wMax = a_meta.wMax;
			int                overBound = 0;
			int                farSky = 0;      // sky points: the composite gives them no far layer
			int                farFogged = 0;   // points the far layer fogs, as the composite has it
			float              maxErr = 0.0f;
			std::vector<float> heights;
			for (int i = 0; i < kProbePoints; ++i) {
				const float* r0 = rec(i, 0);
				const float* r1 = rec(i, 1);
				const float* r2 = rec(i, 2);
				const float* r3 = rec(i, 3);
				const float* r4 = rec(i, 4);
				const float* r5 = rec(i, 5);
				const float* r6 = rec(i, 6);
				const float* r7 = rec(i, 7);
				const float* r8 = rec(i, 8);
				const float  a = r5[3];
				float        err = 0.0f;
				for (int c = 0; c < 3; ++c) {
					err = std::max(err, std::fabs(r7[c] - (a * r5[c] + (1.0f - a) * r6[c])));
				}
				maxErr = std::max(maxErr, err);
				// Most fog a steep ray can collect in one column: Opacity * Wmax / |dir.z|. Only judged where |dir.z| >= 0.3:
				// shallow rays cross many columns of different ground height, where one column is no limit (bound 1).
				const float bound = std::fabs(r1[2]) >= 0.3f ? 1.0f - std::exp(-opacity * wMax / std::fabs(r1[2])) : 1.0f;
				if (r4[0] > bound + 0.02f) {   // near field alone; the far and height tiers add on top
					++overBound;
				}
				const bool  known = r2[3] > -1e8f;   // in the column field, ground known, scene point finite (shader)
				const float h = known ? r2[2] - r2[3] : 0.0f;
				if (known) {
					heights.push_back(h);
				}
				logger::info("[PROBE] #{} p{:02} px ({:.0f}, {:.0f}) d {:.7f} dist {:.0f} dir ({:.3f}, {:.3f}, {:.3f}) z {:.0f} ground {:.0f} h {} | col H {:.0f} W {:.2f} k {:.2f} | march {:.3f} comp {:.3f} bound {:.3f} | src ({:.2f}, {:.2f}, {:.2f}) before ({:.3f}, {:.3f}, {:.3f}) after ({:.3f}, {:.3f}, {:.3f}) blendErr {:.3f} | far sky {:.0f} tau {:.3f} share {:.2f} heightTau {:.3f} poolTau {:.3f}",
					a_meta.id, i, r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r2[2], r2[3], known ? std::format("{:.0f}", h) : std::string("unknown"),
					r3[0], r3[1], r3[3], r4[0], a, bound, r5[0], r5[1], r5[2], r6[0], r6[1], r6[2], r7[0], r7[1], r7[2], err,
					r8[0], r8[1], r8[2], r8[3], r1[3]);
				if (r8[0] > 0.5f) {
					++farSky;
				}
				if (r8[1] > 1e-3f) {   // 0 on the sky (shader)
					++farFogged;
				}
			}
			float median = 0.0f;
			if (!heights.empty()) {
				std::nth_element(heights.begin(), heights.begin() + static_cast<std::ptrdiff_t>(heights.size() / 2), heights.end());
				median = heights[heights.size() / 2];
			}
			constexpr int kCentre = (RaymarchShaders::kProbeRows / 2) * RaymarchShaders::kProbeCols + RaymarchShaders::kProbeCols / 2;
			const float*  centreDir = rec(kCentre, 1);
			const float   angCol = a_meta.haveNi ? AngleDeg(centreDir, a_meta.niCol0) : -1.0f;
			const float   angRow = a_meta.haveNi ? AngleDeg(centreDir, a_meta.niRow0) : -1.0f;
			logger::info("[PROBE] #{} summary: comp alpha over the one-column bound at {} of {} points (|dir.z| >= 0.3 only), blend error max {:.3f}, scene height above ground median {:.0f} units over {} points, centre ray vs NiCamera col0 {:.1f} deg / row0 {:.1f} deg; far layer: {} points sky (none there), {} fogged",
				a_meta.id, overBound, kProbePoints, maxErr, median, heights.size(), angCol, angRow, farSky, farFogged);
		}

		// Reads back finished probes without stalling (DO_NOT_WAIT); called from every Draw.
		void CollectProbes(ID3D11DeviceContext* a_ctx)
		{
			for (int k = 0; k < kProbeRing; ++k) {
				auto& meta = g_probeMeta[k];
				if (!meta.pending || !g_probeStaging[k]) {
					continue;
				}
				D3D11_MAPPED_SUBRESOURCE mapped{};
				const HRESULT hr = a_ctx->Map(g_probeStaging[k], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
				if (hr == DXGI_ERROR_WAS_STILL_DRAWING) {
					continue;
				}
				meta.pending = false;
				if (FAILED(hr)) {
					logger::warn("[PROBE] #{} readback failed (hr {:08X})", meta.id, static_cast<std::uint32_t>(hr));
					continue;
				}
				std::vector<float> values(static_cast<std::size_t>(kProbeRecords) * 4);
				std::memcpy(values.data(), mapped.pData, values.size() * sizeof(float));
				a_ctx->Unmap(g_probeStaging[k], 0);
				LogProbe(meta, values);
			}
		}

		void UpdateRegion(const RE::TESWorldSpace* a_space)
		{
			if (g_regionKnown && a_space == g_regionSpace) {
				return;
			}
			if (a_space != g_regionSpace) {
				// The region kept for a forced weather belongs to the worldspace just left: coming back to another part of
				// it must not bring that region back (GPT review 2026-11-11). Interiors return before this function, so a
				// visit indoors keeps it.
				g_geoHeld = nullptr;
				g_geoHeldSpace = nullptr;
			}
			g_regionSpace = a_space;
			g_regionKnown = true;
			if (!g_regionIniRead) {
				g_regionIniRead = true;
				for (const auto& [key, value] : Settings::Section("Worldspaces")) {
					WorldspaceRules::Rule rule;
					if (!WorldspaceRules::ParseRule(value, rule)) {
						logger::warn("[Worldspaces] {} = '{}' is not off, default, a number >= 0 or 'always <number>'; skipped", key, value);
						continue;
					}
					g_regionIni.push_back({ WeatherRules::NormalizeOverrideKey(key), rule });
				}
			}
			constexpr std::size_t kMaxParents = 8;   // parent links are one or two deep in the game's data; a loop would not end
			std::vector<WorldspaceRules::Space> chain;
			for (const auto* w = a_space; w && chain.size() < kMaxParents; w = w->parentWorld) {
				WorldspaceRules::Space s;
				s.editorID = EditorIDOf(w);
				if (const auto* file = w->GetFile(0)) {
					s.plugin = std::string(file->GetFilename());
				}
				s.localFormID = w->GetLocalFormID();
				chain.push_back(std::move(s));
			}
			std::string how;
			g_regionRule = WorldspaceRules::Resolve(chain, g_regionIni, WorldspaceRules::BuiltIn(), &how);
			const std::string name = chain.empty() ? std::string("(none)") : chain.front().editorID.empty() ? WeatherRules::FormKey(chain.front().plugin, chain.front().localFormID) : chain.front().editorID;
			g_regionText = std::format("{}: {}{} from {}", name, WorldspaceRules::KindName(g_regionRule.kind),
				g_regionRule.kind == WorldspaceRules::Kind::kScale || g_regionRule.kind == WorldspaceRules::Kind::kAlways ? std::format(" {:.2f}", g_regionRule.value) : std::string(), how);
			logger::info("worldspace {}", g_regionText);
		}

		// The region the sky is taking its weather from (Sky::region) and its [Regions] value. Once per drawn frame.
		void UpdateGeo()
		{
			const auto* sky = RE::Sky::GetSingleton();
			const RE::TESRegion* region = sky ? sky->region : nullptr;
			bool held = false;
			const auto* player = RE::PlayerCharacter::GetSingleton();
			const RE::NiPoint3 pos = player ? player->GetPosition() : RE::NiPoint3{};
			if (region) {
				g_geoHeld = region;
				g_geoHeldSpace = g_regionSpace;
				g_geoHeldPos = pos;
			} else if (g_geoHeld && g_geoHeldSpace == g_regionSpace) {
				const float dx = pos.x - g_geoHeldPos.x, dy = pos.y - g_geoHeldPos.y;
				if (player && dx * dx + dy * dy <= kGeoHeldMaxDistance * kGeoHeldMaxDistance) {
					region = g_geoHeld;
					held = true;
				} else {
					g_geoHeld = nullptr;   // moved away without the sky naming a region: the old one no longer describes the place
				}
			}
			const auto now = std::chrono::steady_clock::now();
			// Also after a gap without drawn frames: fast travel, a door or a load screen put the player in another region
			// at once, and easing from the old value showed as fog thinning for seconds after arriving (reviewer 2026-11-11).
			const bool first = !g_geoKnown || std::chrono::duration<float>(now - g_geoTime).count() > kGeoGapSeconds;
			if (first || region != g_geoRegion || held != g_geoWasHeld) {
				g_geoRegion = region;
				g_geoWasHeld = held;
				g_geoKnown = true;
				if (!g_geoIniRead) {
					g_geoIniRead = true;
					for (const auto& [key, value] : Settings::Section("Regions")) {
						float add = 0.0f;
						bool  clamped = false;
						if (!RegionRules::ParseAdd(value, add, &clamped)) {
							logger::warn("[Regions] {} = '{}' is not a number or 'default'; skipped", key, value);
							continue;
						}
						if (clamped) {
							logger::warn("[Regions] {} = '{}' is outside {} .. {}; using {}", key, value, RegionRules::kMinAdd, RegionRules::kMaxAdd, add);
						}
						g_geoIni.push_back(RegionRules::IniEntry(key, add));
					}
				}
				std::string how = "none";
				std::string name = "(no region)";
				g_geoTarget = 0.0f;
				g_geoFarTarget = 0.0f;
				if (region) {
					RegionRules::Region r;
					r.editorID = EditorIDOf(region);
					if (const auto* file = region->GetFile(0)) {
						r.plugin = std::string(file->GetFilename());
					}
					r.localFormID = region->GetLocalFormID();
					g_geoTarget = RegionRules::AddFor(r, g_geoIni, RegionRules::BuiltIn(), &how, &g_geoFarTarget);
					name = r.editorID.empty() ? WeatherRules::FormKey(r.plugin, r.localFormID) : r.editorID + " (" + WeatherRules::FormKey(r.plugin, r.localFormID) + ")";
				}
				g_geoText = std::format("{}{}: {:+.2f} (far fog {:+.2f}) from {}", name, held ? " (kept: the sky names none now)" : "", g_geoTarget,
					g_geoFarTarget, how);
				logger::info("weather region {}", g_geoText);
			}
			if (first) {
				g_geo = g_geoTarget;   // a loaded game or a changed ini starts at its own value
				g_geoFar = g_geoFarTarget;
			} else {
				const float dt = std::min(std::chrono::duration<float>(now - g_geoTime).count(), 1.0f);
				const float k = 1.0f - std::exp(-std::max(dt, 0.0f) / kGeoEaseSeconds);
				g_geo += (g_geoTarget - g_geo) * k;
				g_geoFar += (g_geoFarTarget - g_geoFar) * k;
			}
			g_geoTime = now;
		}

		// The region value in use: none in an "always" worldspace, whose amount is fixed (and where the sky may still hold
		// the region the player came from: which one is not known, reviewer 2026-11-11).
		float GeoNow() { return (g_regionRule.kind == WorldspaceRules::Kind::kAlways || WaterOnlyActive()) ? 0.0f : g_geo; }
		float GeoFarNow() { return (g_regionRule.kind == WorldspaceRules::Kind::kAlways || WaterOnlyActive()) ? 0.0f : g_geoFar; }

		// This frame's fog conditions from the clock, the sky and (when installed) Survival Mode Improved.
		void UpdateConditions()
		{
			g_cond = {};
			if (!Settings::conditions) {
				return;
			}
			FogConditions::Sky in;
			if (auto* cal = RE::Calendar::GetSingleton()) {
				in.hour = cal->GetHour();
				in.month = static_cast<int>(cal->GetMonth());
				in.year = static_cast<int>(cal->GetYear());
				in.day = static_cast<int>(cal->GetDay());
				in.hasCalendarDate = true;
			}
			if (auto* sky = RE::Sky::GetSingleton()) {
				// Gusts (Sky::windSpeed changes every few seconds) must not pump the fog: wind thins radiation fog over
				// minutes as it mixes the layer (in game 2026-11-08: global 0.49..0.93 between log lines 5 s apart, the fog
				// came and went within seconds). Low-pass with kConditionWindSeconds; the wind field still moves with the
				// raw wind.
				// A load (Reset) or a gap of more than 2 s (the loading screen of a door or worldspace change, conditions switched
				// off) starts again from the current wind (GPT review 2026-11-08: the old calm value took about 28 s to
				// let a windy save's wind thin the fog).
				constexpr float kConditionWindSeconds = 60.0f;
				const auto  now = std::chrono::steady_clock::now();
				const float gap = std::chrono::duration<float>(now - g_condWindTime).count();
				g_condWindTime = now;
				const float raw = std::isfinite(sky->windSpeed) ? sky->windSpeed : 0.0f;
				// For 10 s after that it follows the raw wind: the sky reports 0 for the first frames after a load and
				// then the weather's wind (in game 2026-11-08: the filter started at 0 and took over a minute to rise).
				constexpr float kConditionWindSnapSeconds = 10.0f;
				if (g_condWind < 0.0f || !(gap >= 0.0f && gap <= 2.0f)) {
					g_condWindSnapUntil = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<float>(kConditionWindSnapSeconds));
				}
				if (now < g_condWindSnapUntil) {
					g_condWind = raw;
				} else {
					g_condWind += (raw - g_condWind) * (1.0f - std::exp(-gap / kConditionWindSeconds));
				}
				in.windSpeed = g_condWind;
				if (const auto* w = sky->currentWeather) {
					const auto f = w->data.flags;
					in.pleasant = f.any(RE::TESWeather::WeatherDataFlag::kPleasant);
					in.cloudy = f.any(RE::TESWeather::WeatherDataFlag::kCloudy);
					in.rainy = f.any(RE::TESWeather::WeatherDataFlag::kRainy);
					in.snow = f.any(RE::TESWeather::WeatherDataFlag::kSnow);
				}
			}
			if (Settings::condUseSurvival) {
				// Survival Mode Improved writes its ambient temperature here (NeedCold.h; blizzard = 450).
				// SMI stops updating it while survival mode is off, so the value only counts when Survival_ModeEnabled
				// (the Creation Club global SMI reads, Utility.h IsSurvivalEnabled) is 1.
				static RE::TESGlobal* const smi = RE::TESForm::LookupByEditorID<RE::TESGlobal>("SMI_CurrentAmbientTemp");
				static RE::TESGlobal* const enabled = RE::TESForm::LookupByEditorID<RE::TESGlobal>("Survival_ModeEnabled");
				if (smi && enabled && enabled->value == 1.0f && std::isfinite(smi->value)) {
					in.survivalCold = std::clamp(smi->value / 450.0f, 0.0f, 1.0f);
				}
			}
			FogConditions::Params p;
			p.nightLevel = Settings::condNight;
			p.morningPeak = Settings::condMorningPeak;
			p.afternoonLevel = Settings::condAfternoon;
			p.windLow = Settings::condWindLow;
			p.windHigh = Settings::condWindHigh;
			p.windSuppress = Settings::condWindSuppress;
			p.evaporation = Settings::condEvaporation;
			p.nightCold = Settings::condNightCold;
			p.randomDayChance = Settings::condRandomDayChance;
			g_condSky = in;
			g_cond = FogConditions::Compute(in, p);
			g_lastExtResetReq.store(false, std::memory_order_relaxed);
			g_lastExtAirCold = g_cond.air;
			g_lastExtHasCold = true;
			g_lastExtRainy = in.rainy;
			g_lastExtSnow = in.snow;
			g_lastExtCloudy = in.cloudy;
			g_lastExtPleasant = in.pleasant;
			g_lastExtHasWeather = in.rainy || in.snow || in.cloudy || in.pleasant;
			if (g_regionRule.kind == WorldspaceRules::Kind::kAlways) {
				g_cond = {};   // a fixed amount: no time of day, wind or season, no steam over cold water (hot springs keep theirs)
			}
		}

		IndoorVariation::Result ComputeIndoorVariation(RE::TESObjectCELL* a_cell, GateRule::Kind a_kind)
		{
			if (g_lastExtResetReq.exchange(false, std::memory_order_acquire)) {
				g_lastExtWeatherFactor = 1.0f;
				g_lastExtAirCold = 0.0f;
				g_lastExtHasCold = false;
				g_lastExtHasWeather = false;
				g_lastExtRainy = false;
				g_lastExtSnow = false;
				g_lastExtCloudy = false;
				g_lastExtPleasant = false;
			}
			IndoorVariation::Input in;
			in.cellFormId = a_cell ? a_cell->GetFormID() : 0u;
			in.kind = a_kind;
			in.randomVariation = Settings::interiorRandomVariation;
			in.weatherCoupling = Settings::interiorWeatherCoupling;
			if (auto* cal = RE::Calendar::GetSingleton()) {
				in.year = static_cast<int>(cal->GetYear());
				in.month = static_cast<int>(cal->GetMonth());
				in.day = static_cast<int>(cal->GetDay());
				in.hour = cal->GetHour();
				in.hasCalendarDate = true;
			}
			// Prefer live Sky weather flags when available indoors; fall back to latched exterior weather/cold.
			bool liveFlags = false;
			if (auto* sky = RE::Sky::GetSingleton()) {
				if (const auto* w = sky->currentWeather) {
					const auto f = w->data.flags;
					in.pleasant = f.any(RE::TESWeather::WeatherDataFlag::kPleasant);
					in.cloudy = f.any(RE::TESWeather::WeatherDataFlag::kCloudy);
					in.rainy = f.any(RE::TESWeather::WeatherDataFlag::kRainy);
					in.snow = f.any(RE::TESWeather::WeatherDataFlag::kSnow);
					liveFlags = in.pleasant || in.cloudy || in.rainy || in.snow;
				}
			}
			if (!liveFlags && g_lastExtHasWeather) {
				in.pleasant = g_lastExtPleasant;
				in.cloudy = g_lastExtCloudy;
				in.rainy = g_lastExtRainy;
				in.snow = g_lastExtSnow;
			}
			in.exteriorWeatherFactor = g_lastExtWeatherFactor;
			if (g_lastExtHasCold) {
				in.airCold = g_lastExtAirCold;
			} else if (in.hasCalendarDate) {
				FogConditions::Params cp;
				const int             mi = ((in.month % 12) + 12) % 12;
				in.airCold = in.snow ? 1.0f : cp.airCold[static_cast<std::size_t>(mi)];
			}
			const auto res = IndoorVariation::Compute(in);
			if (in.cellFormId != 0 && in.cellFormId != g_indoorVarLoggedCell) {
				g_indoorVarLoggedCell = in.cellFormId;
				logger::info("[Indoor] variation {:08X} (kind {}): density x{:.2f} (rand {:.2f}, weather {:.2f}, breath {:.2f}) height x{:.2f} (wisp {:.2f}, bank {:.2f})",
					in.cellFormId, GateRule::KindText(a_kind), res.densityScale, res.randomMul, res.weatherMul, res.breathMul,
					res.heightScale, Settings::interiorWispStrength, Settings::interiorBankAmount);
			}
			return res;
		}

		// Radiation-fog strength after evaporation (global, wind included): the pooled fog's density scale, and its
		// lid fill (0 = at the basin floor, 1 = at the rim) clamped to 0..1.
		float RadiationStrength() { return std::max(g_cond.global - g_cond.evaporation, 0.0f); }
		float PoolFill() { return std::clamp(RadiationStrength(), 0.0f, 1.0f); }
		// Pool density this frame, near and far: PoolDensity x strength, held to the visibility floor. CSColumn scales the
		// near pools by up to 1 + 0.6 x WispAmount, so the floor counts that peak (GPT review 2026-11-08: 40 m without it);
		// the far pools take the same density, so the two still meet at the field's edge.
		float PoolDensityNow()
		{
			if (WaterOnlyActive()) return 0.0f;
			return PlacementRules::LimitPoolDensity(Settings::placePoolDensity * std::min(RadiationStrength(), 2.0f),
				Settings::opacity * g_weatherFactor * (1.0f + 0.6f * Settings::wispAmount), RaymarchShaders::kUpperSteepnessCpp, Settings::placePoolMinVisibility);
		}

		// The placement grid is built on a worker thread (PlacementRules::Build with pools took 2.2 ms on the render
		// thread). One job at a time on copies of the inputs; requests made while it runs merge into the next one. The
		// texture keeps the grid origin it was built for (PlaceGrid in PlaceCB), so CSColumn reads it at the right
		// world spots while a newer build is on its way.
		struct PlaceJob
		{
			std::vector<std::array<float, 4>> grid;
			float                             originX{ 0.0f };
			float                             originY{ 0.0f };
			float                             cell{ 64.0f };
			int                               size{ 0 };
			std::uint32_t                     generation{ 0 };
			std::uint32_t                     settingsGen{ 0 };
			float                             fill{ 1.0f };
			bool                              waterOnly{ false };
			PlacementRules::ShoreSummary      shore;   // filled by a build made with the diagnostic logs on (not by easing-only steps)
			// Coarse pools (wide valleys), built in the same job when its inputs are set (coarseSize > 0).
			std::vector<std::array<float, 4>> coarse;   // x = ground (or unknown), w = pool depth
			float                             coarseOriginX{ 0.0f };
			float                             coarseOriginY{ 0.0f };
			int                               coarseSize{ 0 };
			std::uint32_t                     coarseGeneration{ 0 };
		};
		std::future<PlaceJob> g_placeJob;            // the running build, if any
		float                 g_placeReqOriginX{ 0.0f };   // inputs of the last requested build
		float                 g_placeReqOriginY{ 0.0f };
		std::uint32_t         g_placeReqGeneration{ 0 };
		std::uint32_t         g_placeReqSettingsGen{ 0 };
		std::uint32_t         g_ltexOverrideGen{ 0 };
		std::unordered_map<std::string, float> g_ltexOverrides;
		std::array<float, 4>  g_placeGrid{ 0.0f, 0.0f, 0.0f, 0.0f };   // uploaded texture: origin x, y, cell, size
		std::uint32_t             g_coarseGen{ 0 };          // Terrain::CoarseGeneration of the uploaded coarse texture
		std::vector<float>        g_coarseEased;             // eased coarse depths
		std::vector<std::array<float, 4>> g_coarseTarget;    // last applied coarse build before easing (easing-only steps)
		float                     g_coarseOriginTX{ 0.0f };  // its origin
		float                     g_coarseOriginTY{ 0.0f };
		std::uint32_t             g_coarseGenT{ 0 };
		float                     g_coarseTop{ -1.0e30f };   // highest coarse pool top inside the field (march box)
		float                     g_coarseLidMax{ -1.0e30f };   // highest coarse pool top anywhere (far pools)

		bool PlaceJobRunning() { return g_placeJob.valid(); }
		std::vector<std::array<float, 4>> g_placeTarget;   // last applied build before easing (for easing-only steps)

		// The uploaded placement belongs to this terrain (a worldspace change or reset bumps the generation; until a
		// new build lands, nothing from the old world is used; GPT review 2026-11-08).
		bool PlaceUsable() { return Settings::placement && g_placeSrv && g_placeGrid[2] > 0.0f && g_placeGeneration == Terrain::Generation(); }

		// The region value for the field around the player. Its built-in number has the water-and-terrain overlap taken
		// out; without a usable placement grid ([Placement] Enable = 0, or not built yet) nothing overlaps, so the far
		// value applies there too (GPT review 2026-11-11).
		float GeoNearNow() { return PlaceUsable() ? GeoNow() : GeoFarNow(); }

		// Takes a finished build: eases its pools from the last uploaded ones (shifted by the grid move between the two
		// builds) and uploads it with its own origin.
		void ApplyPlaceJob(ID3D11DeviceContext* a_ctx, PlaceJob& a_job, std::chrono::steady_clock::time_point a_now)
		{
			// A job without a coarse part (coarse build deferred) keeps easing the last coarse target, so the coarse pools do
			// not stop half way (GPT review 2026-11-08).
			if (a_job.coarseSize == 0 && !g_coarseTarget.empty() && g_coarseGenT == Terrain::CoarseGeneration()) {
				a_job.coarse = g_coarseTarget;
				a_job.coarseOriginX = g_coarseOriginTX;
				a_job.coarseOriginY = g_coarseOriginTY;
				a_job.coarseSize = Terrain::kCoarseSize;
				a_job.coarseGeneration = g_coarseGenT;
			}
			g_placeTarget = a_job.grid;
			if (a_job.coarseSize > 0) {
				g_coarseTarget = a_job.coarse;
				g_coarseOriginTX = a_job.coarseOriginX;
				g_coarseOriginTY = a_job.coarseOriginY;
				g_coarseGenT = a_job.coarseGeneration;
			}
			// At most one throttle period per step: time spent settled before a new target must not count toward it
			// (GPT review 2026-11-08: after 10 s at rest the first step took 63% of a change at once). Taken once, before
			// the build time is updated (the coarse part read it after and always got 0; GPT review 2026-11-08).
			const float dt = std::min(std::chrono::duration<float>(a_now - g_placeBuilt).count(), 0.5f);
			{
				constexpr float kPoolEaseSeconds = 2.0f;
				const bool  same = g_placeSize == a_job.size && g_placeGeneration == a_job.generation && g_poolEased.size() == a_job.grid.size();
				const int   dx = same ? static_cast<int>(std::lround((a_job.originX - g_placeOriginX) / a_job.cell)) : 0;
				const int   dy = same ? static_cast<int>(std::lround((a_job.originY - g_placeOriginY) / a_job.cell)) : 0;
				if (!same) g_poolEased.clear();
				const float left = PlacementRules::EasePools(g_poolEased, a_job.size, dx, dy, a_job.grid, 1.0f - std::exp(-std::max(dt, 0.0f) / kPoolEaseSeconds));
				g_poolSettling = left > 1.0f;
			}
			a_ctx->UpdateSubresource(g_placeTex, 0, nullptr, a_job.grid.data(), static_cast<UINT>(a_job.size * sizeof(float) * 4), 0);
			g_placeMax = { 0.0f, 0.0f, 0.0f };
			double      sum = 0.0;
			std::size_t used = 0;
			for (const auto& c : a_job.grid) {
				for (std::size_t ch = 0; ch < 3; ++ch) g_placeMax[ch] = std::max(g_placeMax[ch], c[ch]);
				if (c[0] > 0.0f) {
					sum += c[0];
					++used;
				}
			}
			g_placeMean = used ? static_cast<float>(sum / static_cast<double>(used)) : 0.0f;
			g_placeBuilt = a_now;
			g_placeOriginX = a_job.originX;
			g_placeOriginY = a_job.originY;
			g_placeGeneration = a_job.generation;
			g_placeFill = a_job.fill;
			g_placeBuiltWaterOnly = a_job.waterOnly;
			if (a_job.shore.valid) g_placeShore = a_job.shore;
			g_placeGrid = { a_job.originX, a_job.originY, a_job.cell, static_cast<float>(a_job.size) };
			if (a_job.coarseSize > 0 && g_coarseTex) {
				const bool  same = g_coarseGen == a_job.coarseGeneration && g_coarseEased.size() == a_job.coarse.size();
				const int   dx = same ? static_cast<int>(std::lround((a_job.coarseOriginX - g_coarseGrid[0]) / Terrain::kCoarseCell)) : 0;
				const int   dy = same ? static_cast<int>(std::lround((a_job.coarseOriginY - g_coarseGrid[1]) / Terrain::kCoarseCell)) : 0;
				if (!same) g_coarseEased.clear();
				const float coarseLeft = PlacementRules::EasePools(g_coarseEased, a_job.coarseSize, dx, dy, a_job.coarse, 1.0f - std::exp(-std::max(dt, 0.0f) / 2.0f));
				g_poolSettling = g_poolSettling || coarseLeft > 1.0f;
				std::vector<float> rg(a_job.coarse.size() * 2);
				for (std::size_t i = 0; i < a_job.coarse.size(); ++i) {
					const bool knownCell = Terrain::IsKnown(a_job.coarse[i][0]);
					rg[i * 2] = knownCell ? a_job.coarse[i][0] : Terrain::kUnknown;   // CSColumn needs all four corners known
					rg[i * 2 + 1] = knownCell ? a_job.coarse[i][3] : 0.0f;
				}
				a_ctx->UpdateSubresource(g_coarseTex, 0, nullptr, rg.data(), static_cast<UINT>(a_job.coarseSize * sizeof(float) * 2), 0);
				g_coarseGrid = { a_job.coarseOriginX, a_job.coarseOriginY, Terrain::kCoarseCell, static_cast<float>(a_job.coarseSize) };
				g_coarseGen = a_job.coarseGeneration;
				// Highest pool top inside the near field (the march box must hold it: a coarse lid can come from rims
				// outside the field, above every fine height there).
				g_coarseTop = -1.0e30f;
				g_coarseLidMax = -1.0e30f;
				const float fx0 = g_placeGrid[0], fy0 = g_placeGrid[1], fx1 = fx0 + g_placeGrid[2] * (g_placeGrid[3] - 1.0f), fy1 = fy0 + g_placeGrid[2] * (g_placeGrid[3] - 1.0f);
				// The shader mixes the four corners' lids (ground + depth, also of corners without a pool) wherever the mix
				// has a pool, so every cell next to a pooled one counts (GPT review 2026-11-08).
				const int cs = a_job.coarseSize;
				auto pooled = [&](int a_x, int a_y) {
					return a_x >= 0 && a_y >= 0 && a_x < cs && a_y < cs && rg[(static_cast<std::size_t>(a_y) * cs + a_x) * 2 + 1] >= 1.0f;
				};
				for (int y = 0; y < cs; ++y) {
					for (int x = 0; x < cs; ++x) {
						const float wx = a_job.coarseOriginX + x * Terrain::kCoarseCell, wy = a_job.coarseOriginY + y * Terrain::kCoarseCell;
						bool touches = false;
						for (int dy2 = -1; dy2 <= 1 && !touches; ++dy2)
							for (int dx2 = -1; dx2 <= 1 && !touches; ++dx2) touches = pooled(x + dx2, y + dy2);
						const std::size_t i = static_cast<std::size_t>(y) * cs + x;
						if (!touches || !Terrain::IsKnown(rg[i * 2])) continue;
						const float top = rg[i * 2] + rg[i * 2 + 1];
						// Far pools mix only corners with a pool (CoarsePoolAt: weight x saturate(depth), so a fading depth
						// between 0 and 1 counts too; GPT review 2026-11-08), so those cells bound them (a neighbour without a
						// pool can be a ridge; reviewer 2026-11-08).
						if (rg[i * 2 + 1] > 0.0f) g_coarseLidMax = std::max(g_coarseLidMax, top);
						if (wx < fx0 - Terrain::kCoarseCell || wx > fx1 + Terrain::kCoarseCell || wy < fy0 - Terrain::kCoarseCell || wy > fy1 + Terrain::kCoarseCell) continue;
						g_coarseTop = std::max(g_coarseTop, top);
					}
				}
			}
		}

		bool CoarseUsable() { return Settings::coarsePools && PlaceUsable() && g_coarseSrv && g_coarseGrid[2] > 0.0f && g_coarseGen == Terrain::CoarseGeneration(); }

		// Waits for a running build and drops it (resource release, reset).
		void DropPlaceJob()
		{
			if (g_placeJob.valid()) {
				g_placeJob.wait();
				g_placeJob = {};
			}
		}

		// The coarse pool texture (created once).
		bool EnsureCoarseTexture(ID3D11Device* a_device)
		{
			if (g_coarseTex) return true;
			D3D11_TEXTURE2D_DESC d{};
			d.Width = d.Height = static_cast<UINT>(Terrain::kCoarseSize);
			d.MipLevels = d.ArraySize = 1;
			d.Format = DXGI_FORMAT_R32G32_FLOAT;
			d.SampleDesc.Count = 1;
			d.Usage = D3D11_USAGE_DEFAULT;
			d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			if (FAILED(a_device->CreateTexture2D(&d, nullptr, &g_coarseTex)) || FAILED(a_device->CreateShaderResourceView(g_coarseTex, nullptr, &g_coarseSrv))) {
				logger::error("coarse pool texture creation failed; wide-valley pools off");
				SafeRelease(g_coarseTex);
				return false;
			}
			return true;
		}

		// The far layer's land table texture (created once).
		bool EnsureLandTexture(ID3D11Device* a_device)
		{
			if (g_landTex) return true;
			D3D11_TEXTURE2D_DESC d{};
			d.Width = d.Height = static_cast<UINT>(Terrain::kLandSize);
			d.MipLevels = d.ArraySize = 1;
			d.Format = DXGI_FORMAT_R32G32_FLOAT;
			d.SampleDesc.Count = 1;
			d.Usage = D3D11_USAGE_DEFAULT;
			d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			if (FAILED(a_device->CreateTexture2D(&d, nullptr, &g_landTex)) || FAILED(a_device->CreateShaderResourceView(g_landTex, nullptr, &g_landSrv))) {
				static bool logged = false;   // called every frame: one line, not sixty a second (reviewer 2026-11-13)
				if (!logged) logger::error("land table texture creation failed; the far layer lies on the level under the player");
				logged = true;
				SafeRelease(g_landSrv);
				SafeRelease(g_landTex);
				return false;
			}
			return true;
		}

		// Uploads the land table when it changed: ground (unknown and failed both -1e30) and the slope share worked out
		// from the known heights (GridMath::BuildLandTable, the whole table: a new vertex changes neighbours 4 away). While
		// it fills (dirty every frame) at most every kLandUploadFrames frames: the uploaded table keeps its own origin, so a
		// late upload is only late, never misplaced. 193 x 193 x 8 bytes = 298 KB an upload.
		void UploadLand(ID3D11DeviceContext* a_ctx)
		{
			constexpr std::uint64_t kLandUploadFrames = 8;
			if (!g_landTex || (!Terrain::LandDirty() && g_landGrid[2] > 0.0f)) return;
			const auto& lg = Terrain::LandGrid();
			const auto  heights = Terrain::LandHeights();
			if (lg.size != Terrain::kLandSize || heights.size() != static_cast<std::size_t>(lg.size) * lg.size) return;
			if (g_landGrid[2] > 0.0f && g_landGen == Terrain::LandGeneration() && g_frame - g_landUploadFrame < kLandUploadFrames) return;
			g_landRg.resize(heights.size() * 2);
			GridMath::BuildLandTable(heights, lg.size, lg.cell, Terrain::kUnknown, g_landRg);
			a_ctx->UpdateSubresource(g_landTex, 0, nullptr, g_landRg.data(), static_cast<UINT>(lg.size * sizeof(float) * 2), 0);
			g_landGrid = { lg.originX, lg.originY, lg.cell, static_cast<float>(lg.size) };
			g_landGen = Terrain::LandGeneration();
			g_landUploadFrame = g_frame;
			Terrain::ClearLandDirty();
		}

		// The uploaded land table belongs to the current terrain (a reset or worldspace change bumps the generation).
		bool LandUsable() { return g_landSrv && g_landGrid[2] > 0.0f && g_landGen == Terrain::LandGeneration(); }

		// Rebuilds the placement grid from the terrain kinds and heights (at most twice a second while they change).
		void UpdatePlacement(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, const Terrain::Grid& a_grid)
		{
			if (!Settings::placement) {
				return;
			}
			const auto now = std::chrono::steady_clock::now();
			if (!g_placeTex || g_placeSize != a_grid.size) {
				DropPlaceJob();
				SafeRelease(g_placeSrv);
				SafeRelease(g_placeTex);
				D3D11_TEXTURE2D_DESC d{};
				d.Width = d.Height = static_cast<UINT>(a_grid.size);
				d.MipLevels = d.ArraySize = 1;
				d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
				d.SampleDesc.Count = 1;
				d.Usage = D3D11_USAGE_DEFAULT;
				d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
				if (FAILED(a_device->CreateTexture2D(&d, nullptr, &g_placeTex)) || FAILED(a_device->CreateShaderResourceView(g_placeTex, nullptr, &g_placeSrv))) {
					logger::error("placement texture {}x{} creation failed; placement off", a_grid.size, a_grid.size);
					SafeRelease(g_placeTex);
					return;
				}
				g_placeSize = a_grid.size;
				g_placeGrid = { 0.0f, 0.0f, 0.0f, 0.0f };   // nothing uploaded yet: CSColumn reads no placement
				g_placeShore = {};                          // the summary of the old grid does not describe this one
				std::vector<std::array<float, 4>> blank(static_cast<std::size_t>(a_grid.size) * a_grid.size, { 1.0f, 0.0f, 0.0f, 0.0f });
				a_ctx->UpdateSubresource(g_placeTex, 0, nullptr, blank.data(), static_cast<UINT>(a_grid.size * sizeof(float) * 4), 0);
				g_placeForce = true;
			}
			// 1. A finished build is applied (only when it still belongs to this grid size and terrain generation).
			if (g_placeJob.valid() && g_placeJob.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
				PlaceJob job;
				try {
					job = g_placeJob.get();
				} catch (const std::exception& e) {
					logger::error("placement build failed ({}); keeping the last placement", e.what());
					job.size = -1;
				}
				if (job.coarseSize > 0 && job.coarseGeneration != Terrain::CoarseGeneration()) job.coarseSize = 0;
				if (job.size == g_placeSize && job.generation == Terrain::Generation() && job.settingsGen == Settings::Generation()) {
					ApplyPlaceJob(a_ctx, job, now);
				}
			}
			if (g_placeJob.valid()) {
				return;   // one build at a time; whatever changed meanwhile is looked at when it is done
			}
			// 2. A new build when the grid moved (at once), or kinds or the pool fill changed (twice a second); pools still
			//    easing toward the last build only re-ease its cached target (no Build; GPT review 2026-11-08).
			const std::uint32_t curSettingsGen = Settings::Generation();
			const bool          wantWaterOnly = WaterOnlyActive();
			const float         fill = PoolFill();
			const bool          fillChanged = !wantWaterOnly && std::fabs(fill - g_placeFill) > 0.02f;
			const bool          moved = a_grid.originX != g_placeReqOriginX || a_grid.originY != g_placeReqOriginY ||
			                   Terrain::Generation() != g_placeReqGeneration || curSettingsGen != g_placeReqSettingsGen ||
			                   wantWaterOnly != g_placeBuiltWaterOnly || g_placeForce;
			const bool          coarse = !wantWaterOnly && Settings::coarsePools && EnsureCoarseTexture(a_device);
			const bool          coarseChanged = coarse && Terrain::CoarseDirty();
			const bool          throttled = now - g_placeBuilt < std::chrono::milliseconds(500);
			if (!moved && !Terrain::KindsDirty() && !fillChanged && !coarseChanged) {
				if (g_poolSettling && !throttled && g_placeTarget.size() == static_cast<std::size_t>(g_placeSize) * g_placeSize) {
					PlaceJob ease;
					ease.grid = g_placeTarget;
					ease.originX = g_placeOriginX;
					ease.originY = g_placeOriginY;
					ease.cell = g_placeGrid[2];
					ease.size = g_placeSize;
					ease.generation = g_placeGeneration;
					ease.fill = g_placeFill;
					ease.waterOnly = g_placeBuiltWaterOnly;
					if (!g_coarseTarget.empty() && g_coarseGenT == Terrain::CoarseGeneration()) {
						ease.coarse = g_coarseTarget;
						ease.coarseOriginX = g_coarseOriginTX;
						ease.coarseOriginY = g_coarseOriginTY;
						ease.coarseSize = Terrain::kCoarseSize;
						ease.coarseGeneration = g_coarseGenT;
					}
					ApplyPlaceJob(a_ctx, ease, now);
				}
				return;
			}
			if (!moved && throttled) {
				return;
			}
			const auto heights = Terrain::Heights();
			const auto kinds = Terrain::Kinds();
			std::vector<float> ground(heights.begin(), heights.end());
			std::vector<PlacementRules::Kind> k(kinds.size());
			g_placeCounts = {};
			for (std::size_t i = 0; i < kinds.size(); ++i) {
				k[i] = static_cast<PlacementRules::Kind>(kinds[i]);
				if (Terrain::IsKnown(heights[i])) {
					++g_placeCounts[std::min<std::size_t>(kinds[i], 7)];
				}
			}
			PlacementRules::Params pp;
			pp.lake = Settings::placeLake;
			pp.river = Settings::placeRiver;
			pp.marshWater = Settings::placeMarshWater;
			pp.marshLand = Settings::placeMarshLand;
			pp.hotSpring = Settings::placeHotSpring;
			pp.seaRadiation = Settings::placeSeaRadiation;
			pp.seaSteam = Settings::placeSeaSteam;
			pp.freshSteam = Settings::placeFreshSteam;
			pp.shoreFactor = Settings::placeShoreFactor;
			pp.shoreDistance = Settings::placeShoreDistance;
			pp.bankCap = Settings::placeBankCap;
			pp.valleyStrength = Settings::placeValleyStrength;
			pp.valleyScale = Settings::placeValleyScale;
			pp.valleyRadius = Settings::placeValleyRadius;
			pp.land = Settings::placeLand;
			pp.poolRadius = Settings::placePoolRadius;
			pp.poolMaxDepth = Settings::placePoolMaxDepth;
			pp.poolFill = fill;
			pp.waterAndMarshOnly = wantWaterOnly;
			PlaceJob job;
			job.originX = a_grid.originX;
			job.originY = a_grid.originY;
			job.cell = a_grid.cell;
			job.size = a_grid.size;
			job.generation = Terrain::Generation();
			job.settingsGen = curSettingsGen;
			job.fill = fill;
			job.waterOnly = wantWaterOnly;
			std::vector<LandTextureRules::SurfaceCell> surfaces;
			std::vector<float>                         texMult;
			std::vector<std::uint8_t>                  texMarsh;
			if (Settings::placeTextureBlend) {
				if (g_ltexOverrideGen != curSettingsGen) {
					g_ltexOverrides = LandTextureRules::ParseOverrides(Settings::Section("LandTextureOverrides"));
					g_ltexOverrideGen = curSettingsGen;
				}
				const auto sc = Terrain::SurfaceCells();
				const auto table = Terrain::TexTable();
				if (sc.size() == ground.size() && !table.empty()) {
					surfaces.assign(sc.begin(), sc.end());
					texMult.resize(table.size());
					texMarsh.resize(table.size());
					for (std::size_t ti = 0; ti < table.size(); ++ti) {
						float      ov = 0.0f;
						const bool hasOv = LandTextureRules::LookupOverride(g_ltexOverrides, table[ti].editorId, table[ti].diffusePath, ov);
						texMult[ti] = LandTextureRules::EffectiveMultiplier(table[ti].family, pp.land, pp.marshLand, Settings::placeTextureBlendStrength,
							hasOv, ov);
						texMarsh[ti] = table[ti].family == LandTextureRules::SurfaceFamily::kMarsh ? 1u : 0u;
					}
				}
			}
			PlacementRules::Params coarseParams = pp;
			if (coarse) {
				const auto& cg = Terrain::CoarseGrid();
				const auto  ch = Terrain::CoarseHeights();
				// Built only once at most 10% of the cells within `reach` of the centre are still waiting to be asked: a
				// half-filled grid made open pools on slopes at the fill's edge (reviewer 2026-11-08). `reach` covers the
				// field's fog (GridMath::CoarseGateCells: 14 cells = 7168 units at WorldSize 12288; it was a fixed 12, sized
				// for 8192). Pending, not failed, counts: cells the game cannot answer (land not loaded: from 8192 units out,
				// which a larger field's reach passes) must not hold the gate shut. The 5 s failed-cell retry reopens them
				// briefly; deferred jobs keep easing the last coarse target meanwhile, so that does not show.
				bool filled = false;
				if (cg.size == Terrain::kCoarseSize && ch.size() == static_cast<std::size_t>(cg.size) * cg.size) {
					const int c = (cg.size - 1) / 2;
					const int reach = GridMath::CoarseGateCells(Settings::worldSize, cg.cell, c);
					int       inside = 0, pending = 0;
					for (int y = c - reach; y <= c + reach; ++y)
						for (int x = c - reach; x <= c + reach; ++x) {
							if ((x - c) * (x - c) + (y - c) * (y - c) > reach * reach) continue;
							++inside;
							pending += ch[static_cast<std::size_t>(y) * cg.size + x] == Terrain::kUnknown ? 1 : 0;
						}
					filled = pending * 10 <= inside;
				}
				if (filled) {
					job.coarse.assign(ch.size(), { 0.0f, 0.0f, 0.0f, 0.0f });
					for (std::size_t i = 0; i < ch.size(); ++i) job.coarse[i][0] = ch[i];
					job.coarseOriginX = cg.originX;
					job.coarseOriginY = cg.originY;
					job.coarseSize = cg.size;
					job.coarseGeneration = Terrain::CoarseGeneration();
					coarseParams.poolRadius = Settings::coarsePoolRadius;
					coarseParams.shoreDistance = 0.0f;
				}
				Terrain::ClearCoarseDirty();
			}
			Terrain::ClearKindsDirty();
			g_placeForce = false;
			g_placeReqOriginX = a_grid.originX;
			g_placeReqOriginY = a_grid.originY;
			g_placeReqGeneration = job.generation;
			g_placeReqSettingsGen = job.settingsGen;
			g_placeFill = fill;   // requested; a fill change during the build is caught after it
			g_placeJob = std::async(std::launch::async,
				[job, ground = std::move(ground), k = std::move(k), surfaces = std::move(surfaces), texMult = std::move(texMult),
					texMarsh = std::move(texMarsh), pp, coarseParams, diag = kDiagLogs()]() mutable {
					std::vector<float> surfaceFloat;
					std::vector<float> marshShare;
					if (!surfaces.empty()) {
						LandTextureRules::EvaluateSurfaceGrid(surfaces, texMult, texMarsh, surfaceFloat, &marshShare);
						// Keep diagnostic Kind::kMarshLand aligned with vertex-blend marsh majority (for SummarizeShore
						// bankMarsh reporting and fallback sumM); Build's own m for valid surface cells comes directly
						// from surfaceFloat[i]. Terrain::g_kinds is never overwritten so TextureBlend 1->0 stays exact.
						for (std::size_t i = 0; i < k.size(); ++i) {
							if (surfaces[i].valid && (k[i] == PlacementRules::Kind::kLand || k[i] == PlacementRules::Kind::kMarshLand)) {
								k[i] = marshShare[i] >= 0.5f ? PlacementRules::Kind::kMarshLand : PlacementRules::Kind::kLand;
							}
						}
					}
					job.grid = PlacementRules::Build(ground, k, surfaceFloat, job.size, job.cell, pp, marshShare);
					if (diag) job.shore = PlacementRules::SummarizeShore(job.grid, ground, k, job.size, job.cell, pp);
					if (job.coarseSize > 0) {
						std::vector<float> cgz(job.coarse.size());
						for (std::size_t i = 0; i < cgz.size(); ++i) cgz[i] = job.coarse[i][0];
						const auto pools = PlacementRules::Build(cgz, std::vector<PlacementRules::Kind>(cgz.size(), PlacementRules::Kind::kLand), job.coarseSize,
							Terrain::kCoarseCell, coarseParams);
						for (std::size_t i = 0; i < cgz.size(); ++i) job.coarse[i][3] = pools[i][3];
					}
					return job;
				});
		}

		// Tallest steam column CSColumn can build this frame (units): SteamHeight x min(steam, 3), steam bounded by the
		// channel maxima of the last placement build.
		float SteamTopMax()
		{
			if (!PlaceUsable() || Settings::placeSteamHeight <= 0.0f) {
				return 0.0f;
			}
			const float steam = (g_placeMax[1] + g_placeMax[2] * g_cond.cold) * g_cond.wind;
			return Settings::placeSteamHeight * std::clamp(steam, 0.0f, 3.0f);
		}

		std::string DescribeConditions()
		{
			return std::format("conditions: hour {:.1f} month {} wind {:.2f}{} -> time {:.2f} wind {:.2f} dayGate {:.2f} global {:.2f}, air cold {:.2f} steam {:.2f}{} | placement cells: land {} marsh land {} lake {} river {} marsh water {} hot spring {} sea {}, mean multiplier {:.3f}",
				g_condSky.hour, g_condSky.month, g_condSky.windSpeed, g_condSky.pleasant ? " clear" : g_condSky.snow ? " snow" : g_condSky.rainy ? " rain" : g_condSky.cloudy ? " cloudy" : "",
				g_cond.time, g_cond.wind, g_cond.dayGate, g_cond.global, g_cond.air, g_cond.cold, g_condSky.survivalCold >= 0.0f ? std::format(" (survival {:.2f})", g_condSky.survivalCold) : std::string(),
				g_placeCounts[0], g_placeCounts[1], g_placeCounts[2], g_placeCounts[3], g_placeCounts[4], g_placeCounts[5], g_placeCounts[6], g_placeMean) +
			       std::format(" | toward sun ({:.2f}, {:.2f}, {:.2f}) glow {:.2f} | sun {:.1f} deg, weatherSun {:.2f}, weight {:.2f}, gain {:.1f}, raw amb ({:.2f},{:.2f},{:.2f}) sun ({:.2f},{:.2f},{:.2f}) -> fog ({:.2f},{:.2f},{:.2f})",
					   g_glowLog[0], g_glowLog[1], g_glowLog[2], g_glowLog[3], g_lightLog[0], g_sunWeatherShare, g_lightLog[1], g_lightGainLog,
					   g_lightAmbLog[0], g_lightAmbLog[1], g_lightAmbLog[2], g_lightSunLog[0], g_lightSunLog[1], g_lightSunLog[2],
					   g_lightOutLog[0], g_lightOutLog[1], g_lightOutLog[2]) +
			       std::format(" | SunShadow in effect {:.2f} blend {:.2f} sun depths {}", g_sunShadowLog[0], g_sunShadowLog[1], g_sunShadowLog[2] > 0.5f ? "built" : "none");
		}

		// The game's sun shadow map for SceneSunVisibility (DebugView 4 now; scene shadows in the fog next): the sun's shadow
		// light from the shadow scene node, its first two cascades (lightTransform, end split distances, slices) and the
		// shadow map array the game rendered this frame, as Community Shaders reads them (CS Deferred.cpp CopyShadowLightData,
		// ExponentialHeightFog.cpp; GPL-3.0). Leaves ShadowUse.x 0 (lit everywhere) when anything is missing, when the sun
		// shadow casters are switched off (BSShaderManager::IsSunShadowCasterCalculationDisabled, the flag CS Light
		// Limit Fix reads), when a cascade is not enabled or not in kSHADOWMAPS, when the view does not start at slice 0,
		// and in VR (another descriptor layout). The slice is the cascade's number, as CS assumes; the descriptors'
		// shadowmapIndex is only logged (its meaning is a guess in CommonLib; reviewer 2026-11-17). The descriptors'
		// renderTarget is not tested: -1 for the sun's cascades in game (1.6.1170, 2026-11-17). Logged once: what was found.
		void FillShadowMap(RaymarchShaders::RayCB& a_rc, ID3D11Device* a_device)
		{
			a_rc.shadowUse[0] = 0.0f;
			g_shadowSrv = nullptr;
			if (REL::Module::IsVR()) {
				return;
			}
			auto* ssn = RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0];
			auto* sun = ssn ? ssn->GetRuntimeData().sunShadowDirLight : nullptr;
			auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
			if (!sun || !renderer) {
				return;
			}
			if (RE::BSShaderManager::IsSunShadowCasterCalculationDisabled()) {
				return;
			}
			const auto& rd = sun->GetRuntimeData();
			if (rd.shadowmapDescriptors.size() < 2) {
				return;
			}
			auto& ds = renderer->GetDepthStencilData().depthStencils[static_cast<std::uint32_t>(RE::RENDER_TARGET_DEPTHSTENCIL::kSHADOWMAPS)];
			auto* srv = reinterpret_cast<ID3D11ShaderResourceView*>(ds.depthSRV);
			if (!srv) {
				return;
			}
			D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
			srv->GetDesc(&vd);
			if (vd.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2DARRAY) {
				if (!g_shadowLogged) {
					g_shadowLogged = true;
					logger::warn("[Render] sun shadow map: not a texture array (dimension {}); scene shadows stay off", static_cast<int>(vd.ViewDimension));
				}
				return;
			}
			if (!g_shadowCmp) {
				D3D11_SAMPLER_DESC sd{};
				sd.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR;
				sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
				sd.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
				sd.MaxLOD = D3D11_FLOAT32_MAX;
				if (FAILED(a_device->CreateSamplerState(&sd, &g_shadowCmp))) {
					return;
				}
			}
			const auto& dd = sun->GetShadowDirectionalLightRuntimeData();
			const std::uint32_t slices = vd.Texture2DArray.ArraySize;
			const std::uint32_t slice[2]{ 0, 1 };
			// (the descriptors' renderTarget is -1 for the sun's cascades in game, 1.6.1170: not a test; shadowmapIndex was 0, 1)
			bool usable = slices >= 2 && vd.Texture2DArray.FirstArraySlice == 0;
			for (std::uint32_t i = 0; i < 2; ++i) {
				usable = usable && rd.shadowmapDescriptors[i].isEnabled;
			}
			if (!g_shadowLogged) {
				g_shadowLogged = true;
				const auto& d0 = rd.shadowmapDescriptors[0];
				const auto& d1 = rd.shadowmapDescriptors[1];
				logger::info("[Render] sun shadow map: {} descriptors, shadowmapIndex {} {}, render target {} {}, enabled {} {}, split end {} {}, start {} {}, "
							 "array {} slices from {}, format {}",
					rd.shadowmapDescriptors.size(), d0.shadowmapIndex, d1.shadowmapIndex, static_cast<int>(d0.renderTarget), static_cast<int>(d1.renderTarget), d0.isEnabled, d1.isEnabled,
					dd.endSplitDistances[0], dd.endSplitDistances[1], dd.startSplitDistances[0], dd.startSplitDistances[1], slices,
					vd.Texture2DArray.FirstArraySlice, static_cast<int>(vd.Format));
				if (!usable) {
					logger::warn("[Render] sun shadow map: cascades not both enabled, or the array does not start at slice 0; scene shadows stay off (DebugView 4 shows magenta)");
				}
			}
			if (!usable) {
				return;
			}
			if (!g_shadowMatLogged) {
				// Diagnosis (2026-11-17, shadows shifted in game): the player and the eye through cascade 0 both ways round,
				// absolute and relative to PosAdjust; the right convention puts them inside the map (0..1)
				g_shadowMatLogged = true;
				const auto& m = rd.shadowmapDescriptors[0].lightTransform;
				const float* f = reinterpret_cast<const float*>(&m);
				auto rowV = [&](float x, float y, float z) {   // v x M
					return std::format("({:.3f}, {:.3f}, {:.4f})", x * f[0] + y * f[4] + z * f[8] + f[12], x * f[1] + y * f[5] + z * f[9] + f[13],
						x * f[2] + y * f[6] + z * f[10] + f[14]);
				};
				auto colV = [&](float x, float y, float z) {   // M x v
					return std::format("({:.3f}, {:.3f}, {:.4f})", f[0] * x + f[1] * y + f[2] * z + f[3], f[4] * x + f[5] * y + f[6] * z + f[7],
						f[8] * x + f[9] * y + f[10] * z + f[11]);
				};
				const float ax = a_rc.posAdjust[0], ay = a_rc.posAdjust[1], az = a_rc.posAdjust[2];
				RE::NiPoint3 pl{ ax, ay, az };
				if (auto* player = RE::PlayerCharacter::GetSingleton()) pl = player->GetPosition();
				logger::info("[Render] sun shadow matrix 0 rows ({:.4f} {:.4f} {:.4f} {:.4f}) ({:.4f} {:.4f} {:.4f} {:.4f}) ({:.4f} {:.4f} {:.4f} {:.4f}) ({:.1f} {:.1f} {:.1f} {:.4f})",
					f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]);
				logger::info("[Render] sun shadow probe: posAdjust ({:.1f}, {:.1f}, {:.1f}) player ({:.1f}, {:.1f}, {:.1f}); mode 0 player {} eye {}; mode 1 player {} eye {}; "
							 "mode 2 player {} eye {}; mode 3 player {} eye {}",
					ax, ay, az, pl.x, pl.y, pl.z, rowV(pl.x, pl.y, pl.z), rowV(ax, ay, az), colV(pl.x, pl.y, pl.z), colV(ax, ay, az), rowV(pl.x - ax, pl.y - ay, pl.z - az),
					rowV(0.0f, 0.0f, 0.0f), colV(pl.x - ax, pl.y - ay, pl.z - az), colV(0.0f, 0.0f, 0.0f));
			}
			std::memcpy(a_rc.shadowProj0, &rd.shadowmapDescriptors[0].lightTransform, sizeof(a_rc.shadowProj0));
			std::memcpy(a_rc.shadowProj1, &rd.shadowmapDescriptors[1].lightTransform, sizeof(a_rc.shadowProj1));
			a_rc.shadowSplit[0] = dd.endSplitDistances[0];
			a_rc.shadowSplit[1] = dd.endSplitDistances[1];
			a_rc.shadowSplit[2] = static_cast<float>(slice[0]);
			a_rc.shadowSplit[3] = static_cast<float>(slice[1]);
			a_rc.shadowUse[0] = 1.0f;
			a_rc.shadowUse[1] = kShadowBias;
			a_rc.shadowUse[2] = static_cast<float>(Settings::shadowMatrixMode);
			a_rc.shadowUse[3] = Settings::sceneShadow;
			g_shadowSrv = srv;
		}

		// LocalLights: the game's nearest point lights this frame, copied into RayCB (positions relative to PosAdjust). From
		// the shadow scene node's active lists, as Community Shaders Light Limit Fix gathers them (LightLimitFix.cpp
		// UpdateLights, GPL-3.0): point lights only, not hidden, colour x fade x LOD dimmer (colour turned to the working
		// space first), radius from the light; the 'ambient' bytes are not read (CS stores its own data there). Values are
		// copied at once and no pointer is kept. Limit: CS's particle lights are not in these lists. Within kLocalLightReach.
		constexpr float kLocalLightReach = 8192.0f;
		constexpr float kLocalLightDayDim = 0.85f;   // share of the glow the full day takes away (torches hardly show in sunlit fog)
		int             g_localLightsSkipped{ -1 };   // H-ll1 log: first-person lights left out, logged when the count changes
		int             g_localLightsSeen{ -1 };   // count logged when it changes between 0 and not 0
		int             g_spellLightsSkipped{ -1 };   // spell lights seen (kept + left out), logged when the count changes

		// VR stereo cache: select lights and build the indoor wall mask once per frame using the midpoint between both eyes,
		// then shift each light's position by (refPos - eyePosAdjust) for left/right eyes so both eyes see identical lights.
		struct LocalLightsCache
		{
			std::uint64_t frame{ 0 };
			bool          valid{ false };
			bool          indoor{ false };
			float         refPos[3]{};
			std::size_t   count{ 0 };
			float         lightPos[RaymarchShaders::kMaxLocalLights][4]{};
			float         lightCol[RaymarchShaders::kMaxLocalLights][4]{};
			float         lightInfo[4]{};
			float         indoorMaskReady{ 0.0f };
		};
		LocalLightsCache g_lightsCache{};

		// a_daylight: how far the sun reaches the layer x day (0 - 1, FrameParams fogShade.w)
		void FillLocalLights(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, RaymarchShaders::RayCB& a_rc, float a_daylight, const IndoorDrawParams& a_indoor,
			const float* a_refPos = nullptr)
		{
			CpuScope cpuLights{ g_cpuLights, Settings::profiler, true };
			a_rc.lightInfo[0] = 0.0f;
			if (REL::Module::IsVR() && g_lightsCache.valid && g_lightsCache.frame == g_frame && g_lightsCache.indoor == a_indoor.active) {
				const float shiftX = g_lightsCache.refPos[0] - a_rc.posAdjust[0];
				const float shiftY = g_lightsCache.refPos[1] - a_rc.posAdjust[1];
				const float shiftZ = g_lightsCache.refPos[2] - a_rc.posAdjust[2];
				for (std::size_t i = 0; i < g_lightsCache.count; ++i) {
					a_rc.lightPos[i][0] = g_lightsCache.lightPos[i][0] + shiftX;
					a_rc.lightPos[i][1] = g_lightsCache.lightPos[i][1] + shiftY;
					a_rc.lightPos[i][2] = g_lightsCache.lightPos[i][2] + shiftZ;
					a_rc.lightPos[i][3] = g_lightsCache.lightPos[i][3];
					std::memcpy(a_rc.lightCol[i], g_lightsCache.lightCol[i], sizeof(a_rc.lightCol[i]));
				}
				std::memcpy(a_rc.lightInfo, g_lightsCache.lightInfo, sizeof(a_rc.lightInfo));
				if (a_indoor.active) a_rc.indoor[2] = g_lightsCache.indoorMaskReady;
				return;
			}
			if (a_indoor.active) {
				g_lastIndoorUsedLights = 0;
				g_lastIndoorPassedLights = 0;
				g_lastIndoorActiveLights = 0;
			}
			if (!(Settings::localLightStrength > 0.0f)) {
				return;
			}
			const int want = std::clamp(Settings::localLights, 0, RaymarchShaders::kMaxLocalLights);
			auto*     ssn = want > 0 ? RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0] : nullptr;
			if (!ssn) {
				return;
			}
			struct Found
			{
				float              rank;   // distance to the edge of the light's glow (smaller first)
				float              pos[4];
				float              col[4];
				std::uintptr_t     lightId{ 0 };
				float              worldX{ 0.0f };
				float              worldY{ 0.0f };
				float              worldZ{ 0.0f };
				int                anchorX{ -1 };
				int                anchorY{ -1 };
				const RE::BSLight* bs{ nullptr };
			};
			static std::vector<Found> found;   // reused: no allocation per frame once grown
			found.clear();
			if (!a_indoor.active || a_indoor.cell != g_prevIndoorCell) {
				g_prevIndoorLightIds.clear();
				g_prevIndoorCell = a_indoor.active ? a_indoor.cell : nullptr;
			}
			const float indoorMaxH = a_indoor.active ? std::max(a_indoor.thickness * 1.25f, a_indoor.upperHeight) : 0.0f;
			const float px = a_refPos ? a_refPos[0] : a_rc.posAdjust[0];
			const float py = a_refPos ? a_refPos[1] : a_rc.posAdjust[1];
			const float pz = a_refPos ? a_refPos[2] : a_rc.posAdjust[2];
			// H-ll1 (in game 2026-11-17: the halo of the torch in the player's hand followed the camera): the player's
			// first-person model stays at the camera in third person too; a light under it is not the torch on screen.
			// Skipped in third person only (in first person the light the player sees may sit under either model).
			auto*                   player = RE::PlayerCharacter::GetSingleton();
			auto*                   camera = RE::PlayerCamera::GetSingleton();
			const RE::NiAVObject*   firstRoot = player ? player->Get3D(true) : nullptr;
			const RE::NiAVObject*   thirdRoot = player ? player->Get3D(false) : nullptr;
			const bool              thirdView = camera && !camera->IsInFirstPerson() && firstRoot && firstRoot != thirdRoot;
			auto                    under = [](const RE::NiAVObject* a_obj, const RE::NiAVObject* a_root) {
				for (int i = 0; a_obj && a_root && i < 64; ++i, a_obj = a_obj->parent) {
					if (a_obj == a_root) return true;
				}
				return false;
			};
			int   skipped = 0;
			float skippedAt = 0.0f;   // the first skipped light's distance to the camera (log)
			// Spell lights (in game 2026-11-20: a spell or staff held ready lit the whole fog in front of the player in its
			// colour; since LocalGlowFog they light only the fog round them and are kept by default, [Render] LocalLightSpells
			// 0 leaves them out): the light each actor's magic caster carries (ActorMagicCaster::light, CommonLib
			// ActorMagicCaster.h C8) and any light under its casting-art node (magicNode, C0). The player's casters always (for
			// the log; the player and its casters stay for the session); the high-process actors' only when spell lights are
			// left out, as reading another actor's caster on the render thread has no proven lifetime (reviewer 2026-11-20).
			static std::vector<const void*> spellLights;
			static std::vector<const RE::NiAVObject*> spellNodes;
			spellLights.clear();
			spellNodes.clear();
			auto casters = [&](RE::Actor* a_actor) {
				if (!a_actor) return;
				for (auto* caster : a_actor->GetActorRuntimeData().magicCasters) {
					if (!caster) continue;
					if (const auto* l = caster->light.get()) spellLights.push_back(l);
					if (const auto* node = caster->magicNode) spellNodes.push_back(node);
				}
			};
			casters(player);
			if (!Settings::localLightSpells) {
				if (auto* lists = RE::ProcessLists::GetSingleton()) {
					for (auto& handle : lists->highActorHandles) casters(handle.get().get());
				}
			}
			auto isSpell = [&](const RE::BSLight* a_bs, const RE::NiAVObject* a_ni) {
				if (spellLights.empty() && spellNodes.empty()) return false;
				if (!spellLights.empty() && std::find(spellLights.begin(), spellLights.end(), static_cast<const void*>(a_bs)) != spellLights.end()) return true;
				if (spellNodes.empty()) return false;
				for (int i = 0; a_ni && i < 64; ++i, a_ni = a_ni->parent) {
					if (std::find(spellNodes.begin(), spellNodes.end(), a_ni) != spellNodes.end()) return true;
				}
				return false;
			};
			int   spellSkipped = 0;
			int   spellKept = 0;
			float spellRadius = 0.0f;   // the largest kept spell light's radius (log)
			auto add = [&](RE::BSLight* a_bs) {
				if (!a_bs || a_bs->ambientLight) return;
				RE::NiLight* ni = a_bs->light.get();
				if (!ni || ni->GetFlags().any(RE::NiAVObject::Flag::kHidden)) return;
				if (thirdView && under(ni, firstRoot)) {
					if (skipped++ == 0) {
						const auto& s = ni->world.translate;
						skippedAt = std::sqrt((s.x - px) * (s.x - px) + (s.y - py) * (s.y - py) + (s.z - pz) * (s.z - pz));
					}
					return;
				}
				const auto& d = ni->GetLightRuntimeData();
				const float fade = d.fade * a_bs->lodDimmer;
				const float radius = d.radius.x;
				if (!std::isfinite(fade) || !(fade > 1e-4f) || !(radius > 1.0f) || !std::isfinite(radius)) return;
				const auto  w = ToWorking(SanitizeColour(d.diffuse));
				const float rOut = w.red * fade, gOut = w.green * fade, bOut = w.blue * fade;
				if (!std::isfinite(rOut) || !std::isfinite(gOut) || !std::isfinite(bOut) || !(rOut + gOut + bOut > 1e-4f)) return;
				const auto& t = ni->world.translate;
				if (!std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(t.z)) return;
				// The shader weighs each light by the fog where its light meets the ray (RaymarchShaders LocalGlowFog,
				// 2026-11-20); here only lights whose glow cannot reach the field fog are left out, by the same bounds the shader
				// has: its lowest reach (3 R x reach under it) over the march box's top, or its glow wholly outside the field's
				// square (the CPU weight at the light's own height went with the old model, H-ll4).
				const float glowR = 3.0f * Settings::localLightReach * radius;   // as LocalGlowFog's fade-out (rays passing within 3 R)
				if (t.z - glowR > a_rc.box[1]) return;
				if (t.x + glowR < a_rc.field[0] || t.x - glowR > a_rc.field[0] + a_rc.field[2] || t.y + glowR < a_rc.field[1] ||
					t.y - glowR > a_rc.field[1] + a_rc.field[2])
					return;
				const bool spell = isSpell(a_bs, ni);   // after the cheap filters: a walk up the light's parents
				if (spell && !Settings::localLightSpells) {
					++spellSkipped;
					return;
				}
				const float dx = t.x - px, dy = t.y - py, dz = t.z - pz;
				const float d2 = dx * dx + dy * dy + dz * dz;
				if (!(d2 < (kLocalLightReach + glowR) * (kLocalLightReach + glowR))) return;
				// ranked by how near the edge of its glow (3 radii x reach) comes: by the light's own distance the 8 nearest at
				// the Riverwood bridge were small lights near the camera, not the bridge's torches (in game 2026-11-17)
				const float edge = std::sqrt(d2) - glowR;
				float              lightGround = -1e9f;
				int                anchorX = -1, anchorY = -1;
				if (a_indoor.active) {
					float gz = 0.0f;
					if (!IndoorField::GroundAtNear(t.x, t.y, 2, gz, anchorX, anchorY)) return;
					if (t.z < gz - radius || t.z > gz + indoorMaxH + radius) return;
					lightGround = gz;
				} else {
					float groundAt = 0.0f;   // the ground under the light (w): LocalGlowFog's band starts there, -1e9 = unknown
					lightGround = Terrain::GroundAt(t.x, t.y, groundAt) ? groundAt : -1e9f;
				}
				const auto lightId = reinterpret_cast<std::uintptr_t>(ni);
				// Indoor 16/17 boundary hysteresis: keep already-active lights ahead of flickering 64-unit radius jitter
				// (3 * reach * 64 = 192u at reach 1; Claude 2026-12-01).
				float rank = edge;
				if (a_indoor.active &&
					std::find(g_prevIndoorLightIds.begin(), g_prevIndoorLightIds.end(), lightId) != g_prevIndoorLightIds.end()) {
					rank -= 192.0f * std::max(Settings::localLightReach, 0.25f);
				}
				Found item;
				item.rank = rank;
				item.pos[0] = dx; item.pos[1] = dy; item.pos[2] = dz; item.pos[3] = radius;
				item.col[0] = w.red * fade; item.col[1] = w.green * fade; item.col[2] = w.blue * fade; item.col[3] = lightGround;
				item.lightId = lightId;
				item.worldX = t.x; item.worldY = t.y; item.worldZ = t.z;
				item.anchorX = anchorX; item.anchorY = anchorY;
				item.bs = a_bs;
				found.push_back(item);
				if (spell) {
					++spellKept;
					spellRadius = std::max(spellRadius, radius);
				}
			};
			const auto& rt = ssn->GetRuntimeData();
			for (const auto& e : rt.activeLights) add(e.get());
			for (const auto& e : rt.activeShadowLights) {
				// a shadow light without a shadow mask channel (255) is not lit this frame (CS LightLimitFix.cpp; reviewer 2026-11-17)
				if (e && e->GetRuntimeData().maskIndex != 255) add(e.get());
			}
			const std::size_t n = std::min<std::size_t>(found.size(), static_cast<std::size_t>(want));
			std::partial_sort(found.begin(), found.begin() + n, found.end(), [](const Found& a, const Found& b) { return a.rank < b.rank; });
			if (a_indoor.active) {
				// Stabilize indoor slot indices by lightId so flickering radius rank swaps never force a full
				// PackLightMask16 (16x384x384) + 288 KiB GPU upload (Codex + Claude 2026-12-01).
				std::sort(found.begin(), found.begin() + n, [](const Found& a, const Found& b) { return a.lightId < b.lightId; });
				g_prevIndoorLightIds.clear();
				g_lastIndoorUsedLights = n;
				g_lastIndoorPassedLights = found.size();
				g_lastIndoorActiveLights = rt.activeLights.size();
			}
			static std::vector<IndoorFieldMath::LightQuery> indoorQueries;
			indoorQueries.clear();
			const float eyeShiftX = px - a_rc.posAdjust[0];
			const float eyeShiftY = py - a_rc.posAdjust[1];
			const float eyeShiftZ = pz - a_rc.posAdjust[2];
			for (std::size_t i = 0; i < n; ++i) {
				a_rc.lightPos[i][0] = found[i].pos[0] + eyeShiftX;
				a_rc.lightPos[i][1] = found[i].pos[1] + eyeShiftY;
				a_rc.lightPos[i][2] = found[i].pos[2] + eyeShiftZ;
				a_rc.lightPos[i][3] = found[i].pos[3];
				std::memcpy(a_rc.lightCol[i], found[i].col, sizeof(found[i].col));
				if (a_indoor.active) {
					g_prevIndoorLightIds.push_back(found[i].lightId);
					IndoorFieldMath::LightQuery q;
					q.lightId = found[i].lightId;
					q.x = found[i].worldX; q.y = found[i].worldY; q.z = found[i].worldZ;
					q.radius = found[i].pos[3];
					q.anchorX = found[i].anchorX; q.anchorY = found[i].anchorY;
					q.roomCount = IndoorField::LookupLightRooms(a_indoor.cell, found[i].bs, q.rooms);
					indoorQueries.push_back(q);
				}
			}
			const auto  csFog = WeatherFog::GetCsFogState();
			const float csLightScale = (Settings::weatherCsAutoCompat && csFog.csLoaded && csFog.volumetricLocalLight) ? 0.35f : 1.0f;
			a_rc.lightInfo[0] = static_cast<float>(n);
			if (a_indoor.active) {
				a_rc.lightInfo[1] = Settings::localLightStrength * csLightScale * IndoorPresets::ForStyle(Settings::interiorStyle).localLightScale;
				if (n > 0) {
					const bool maskOk = IndoorField::UpdateLightMask(a_device, a_ctx, indoorQueries, Settings::localLightReach);
					a_rc.indoor[2] = maskOk ? 1.0f : 0.0f;
					if (!maskOk) a_rc.lightInfo[0] = 0.0f;   // never let unmasked indoor lights leak through walls (GPT review #3)
				} else {
					a_rc.indoor[2] = 0.0f;
				}
			} else {
				a_rc.lightInfo[1] = Settings::localLightStrength * csLightScale * (1.0f - kLocalLightDayDim * std::clamp(a_daylight, 0.0f, 1.0f));
			}
			a_rc.lightInfo[2] = Settings::localLightReach;
			if (REL::Module::IsVR()) {
				g_lightsCache.frame = g_frame;
				g_lightsCache.valid = true;
				g_lightsCache.indoor = a_indoor.active;
				g_lightsCache.refPos[0] = px;
				g_lightsCache.refPos[1] = py;
				g_lightsCache.refPos[2] = pz;
				g_lightsCache.count = a_rc.lightInfo[0] > 0.5f ? n : 0;
				for (std::size_t i = 0; i < g_lightsCache.count; ++i) {
					std::memcpy(g_lightsCache.lightPos[i], found[i].pos, sizeof(found[i].pos));
					std::memcpy(g_lightsCache.lightCol[i], found[i].col, sizeof(found[i].col));
				}
				std::memcpy(g_lightsCache.lightInfo, a_rc.lightInfo, sizeof(a_rc.lightInfo));
				g_lightsCache.indoorMaskReady = a_indoor.active ? a_rc.indoor[2] : 0.0f;
			}
			const int seen = n > 0 ? 1 : 0;
			if (seen != g_localLightsSeen) {
				g_localLightsSeen = seen;
				logger::info("[Render] LocalLights: {} lights in use ({} passed the filter of {} active, {} shadow lights)", n, found.size(), rt.activeLights.size(),
					rt.activeShadowLights.size());
			}
			if (spellSkipped + spellKept != g_spellLightsSkipped) {
				g_spellLightsSkipped = spellSkipped + spellKept;
				logger::info("[Render] LocalLights: spell lights (held spells, staffs) {} kept, largest radius {:.0f}, {} left out ([Render] LocalLightSpells = {}); "
							 "{} caster lights, {} casting-art nodes seen",
					spellKept, spellRadius, spellSkipped, Settings::localLightSpells ? 1 : 0, spellLights.size(), spellNodes.size());
			}
			if (skipped != g_localLightsSkipped) {
				// H-ll1's evidence: a skipped light at the camera (distance near 0) while the player holds a torch in third person
				g_localLightsSkipped = skipped;
				const RE::NiPoint3 pl = player ? player->GetPosition() : RE::NiPoint3{ px, py, pz };
				float nearestDist = -1.0f;
				for (std::size_t i = 0; i < n; ++i) {
					const float d = std::sqrt(found[i].pos[0] * found[i].pos[0] + found[i].pos[1] * found[i].pos[1] + found[i].pos[2] * found[i].pos[2]);
					nearestDist = nearestDist < 0.0f ? d : std::min(nearestDist, d);
				}
				logger::info("[Render] LocalLights: {} first-person light(s) left out in third person{}; player {:.0f} units from the camera; nearest kept light {:.0f} "
							 "from the camera",
					skipped, skipped ? std::format(", the first {:.0f} units from the camera", skippedAt) : std::string(),
					std::sqrt((pl.x - px) * (pl.x - px) + (pl.y - py) * (pl.y - py) + (pl.z - pz) * (pl.z - pz)), nearestDist);
			}
		}

		// SunShadow: builds SunCols (RaymarchShaders::kSunColsCS) from this frame's columns. False (SunShadow left without
		// the field part) when the kernel, its buffer or its texture cannot be made, or the columns are missing.
		bool BuildSunCols(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, const RaymarchShaders::RayCB& a_rc)
		{
			ID3D11ShaderResourceView* const colSrv = WindField::ColumnSrv();
			const int                       colResInt = WindField::ColumnResolution();
			if (g_sunFailed || !colSrv || colResInt <= 0) {
				return false;
			}
			const UINT colRes = static_cast<UINT>(colResInt);
			if (!g_sunCs) {
				ID3DBlob* b = Compile(RaymarchShaders::kSunColsCS, "cs_5_0");
				D3D11_BUFFER_DESC bd{ sizeof(RaymarchShaders::SunColsCB), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
				const bool ok = b && SUCCEEDED(a_device->CreateComputeShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &g_sunCs)) &&
				                SUCCEEDED(a_device->CreateBuffer(&bd, nullptr, &g_sunCb));
				SafeRelease(b);
				if (!ok) {
					logger::error("[Render] SunShadow: the sun depth kernel could not be made; SunShadow stays off");
					SafeRelease(g_sunCs);
					SafeRelease(g_sunCb);
					g_sunFailed = true;
					return false;
				}
			}
			constexpr UINT kSunScale = 2;   // column texels per SunCols texel (see kSunColsCS)
			const UINT     outRes = (colRes + kSunScale - 1) / kSunScale;
			if (!g_sunTex || g_sunRes != colRes) {
				SafeRelease(g_sunUav);
				SafeRelease(g_sunSrv);
				SafeRelease(g_sunTex);
				g_sunRes = 0;
				g_sunValid = false;
				D3D11_TEXTURE2D_DESC td{};
				td.Width = td.Height = outRes;
				td.MipLevels = td.ArraySize = 1;
				td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
				td.SampleDesc.Count = 1;
				td.Usage = D3D11_USAGE_DEFAULT;
				td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
				if (FAILED(a_device->CreateTexture2D(&td, nullptr, &g_sunTex)) || FAILED(a_device->CreateShaderResourceView(g_sunTex, nullptr, &g_sunSrv)) ||
					FAILED(a_device->CreateUnorderedAccessView(g_sunTex, nullptr, &g_sunUav))) {
					if (!g_sunTexLogged) {
						g_sunTexLogged = true;   // tried again every frame, logged once
						logger::error("[Render] SunShadow: the {0}x{0} sun depth texture could not be made; SunShadow is off until it can", colRes);
					}
					SafeRelease(g_sunUav);
					SafeRelease(g_sunSrv);
					SafeRelease(g_sunTex);
					return false;
				}
				g_sunRes = colRes;
			}
			RaymarchShaders::SunColsCB cb{};
			cb.grid[0] = static_cast<float>(g_sunRes);
			cb.grid[1] = a_rc.field[2] / static_cast<float>(g_sunRes);
			cb.grid[2] = a_rc.fog[1];
			cb.grid[3] = a_rc.fog[0];
			cb.sun[0] = a_rc.sunDir[0];
			cb.sun[1] = a_rc.sunDir[1];
			cb.sun[2] = a_rc.sunDir[2];
			cb.sun[3] = kSunLowestSlant;
			cb.top[0] = a_rc.box[1];
			cb.top[1] = 4096.0f;   // about 2.5 x the layer's slant length at the lowest slant; beyond that the ray has left the fog
			cb.top[2] = a_rc.farFog[0] > 0.0f ? 1.0f : 0.0f;   // the columns hold W x the round fade: undo it where the far layer carries the rest (Codex review 2026-11-17)
			cb.top[3] = a_rc.detail[3];   // StylizedMix: also part of the memcmp cache key below
			cb.origin[0] = a_rc.fluff[0];   // FluffAmount blends the styled low layer with the plain profile
			cb.origin[2] = static_cast<float>(kSunScale);
			cb.origin[3] = a_rc.body[0];

			ID3D11ShaderResourceView* const upperSrv = WindField::UpperSrv();
			const std::uint64_t             colRev = WindField::ColumnRevision();
			if (g_sunValid && g_sunSrv && colRev != 0 && colRev == g_sunColRev && colSrv == g_sunColSrv && upperSrv == g_sunUpperSrv &&
				std::memcmp(&cb, &g_sunLastCb, sizeof(cb)) == 0) {
				return true;
			}

			D3D11_MAPPED_SUBRESOURCE m{};
			if (FAILED(a_ctx->Map(g_sunCb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
				g_sunValid = false;
				return false;
			}
			std::memcpy(m.pData, &cb, sizeof(cb));
			a_ctx->Unmap(g_sunCb, 0);
			const ComputeGuard guard(a_ctx);
			ID3D11ShaderResourceView* in[2]{ colSrv, upperSrv };
			a_ctx->CSSetShader(g_sunCs, nullptr, 0);
			a_ctx->CSSetConstantBuffers(1, 1, &g_sunCb);   // b1 (kSunColsCS)
			a_ctx->CSSetShaderResources(0, 2, in);
			a_ctx->CSSetUnorderedAccessViews(0, 1, &g_sunUav, nullptr);
			a_ctx->Dispatch((outRes + 7) / 8, (outRes + 7) / 8, 1);
			g_sunValid = true;
			g_sunColRev = colRev;
			g_sunColSrv = colSrv;
			g_sunUpperSrv = upperSrv;
			g_sunLastCb = cb;
			return true;
		}

		// Backlit glow: direction toward the sun from the sun's light (its world direction points from the sun into the
		// scene), the sunlight colour of the weather. Community Shaders' Sky Sync turns that light to the moon at night,
		// so the glow also needs the clock to say it is day (GPT design review 2026-11-08), and the sun above the horizon.
		void FillGlow(RaymarchShaders::RayCB& a_rc)
		{
			a_rc.sunDir[3] = 0.0f;
			g_sunDirOk = false;
			// the direction is filled even with the glow off: SunShadow reads it (Codex design review 2026-11-17)
			auto* sky = RE::Sky::GetSingleton();
			if (!sky || !sky->sun || !sky->sun->light) {
				return;
			}
			const auto& d = sky->sun->light->GetWorldDirection();
			const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
			if (!(len > 1e-3f) || !std::isfinite(len)) {
				return;
			}
			const float sx = -d.x / len, sy = -d.y / len, sz = -d.z / len;
			a_rc.sunDir[0] = sx;
			a_rc.sunDir[1] = sy;
			a_rc.sunDir[2] = sz;
			g_sunDirOk = true;
			if (Settings::glowStrength <= 0.0f) {
				return;
			}
			float hour = 12.0f;
			if (auto* cal = RE::Calendar::GetSingleton()) {
				hour = cal->GetHour();
			}
			auto smooth = [](float a_e0, float a_e1, float a_x) {
				const float t = std::clamp((a_x - a_e0) / (a_e1 - a_e0), 0.0f, 1.0f);
				return t * t * (3.0f - 2.0f * t);
			};
			const float day = smooth(5.0f, 7.0f, hour) * (1.0f - smooth(18.5f, 20.5f, hour));
			const float up = smooth(-0.02f, 0.12f, sz);
			using Color = RE::TESWeather::ColorTypes;
			const auto sun = ToWorking(SanitizeColour(sky->skyColor[Color::kSunlight]));
			// No sun glow in an "always" worldspace (no sun) or under overcast/rainy skies (attenuated by g_sunWeatherShare).
			a_rc.sunDir[3] = g_regionRule.kind == WorldspaceRules::Kind::kAlways ? 0.0f : Settings::glowStrength * day * up * g_sunWeatherShare;
			a_rc.sunColor[0] = sun.red;
			a_rc.sunColor[1] = sun.green;
			a_rc.sunColor[2] = sun.blue;
			a_rc.sunColor[3] = std::clamp(Settings::glowAnisotropy, 0.0f, 0.95f);
			g_glowLog = { sx, sy, sz, a_rc.sunDir[3] };
		}

		// Raymarch draw under its own state guard. Returns false if nothing was drawn.
		// Limit: uses the whole target as the scene area, so dynamic resolution / upscaling (scene drawn into part
		// of the texture) misplaces the fog; upgrade path: read the game's dynamic-resolution ratios.
		// Starts or collects the noise kinds' worker builds the settings ask for (NoiseType 1: the Perlin-Worley volume and its
		// statistics; FlowNoise or TopClumps: the bound kind's statistics). Until a build is in, the old volume stays bound and
		// the features that need statistics stay off. Render thread.
		void UpdateNoiseKinds(ID3D11Device* a_device)
		{
			// AutoBench too: its "flow noise on" and "top clumps on" phases need them from their first frame (Neon code review).
			// The 32^2 x 1024 correlation table is only built when FlowNoise (or AutoBench) asks for it, so NoiseType 1 or
			// TopClumps alone skips the ~2.1M-sample correlation pass.
			const bool wantStats = Settings::flowNoise != 0 || Settings::topClumps != 0 || Settings::autoBench != 0;
			const bool wantCorr = Settings::flowNoise != 0 || Settings::autoBench != 0;
			const int  wantKind = WantedNoiseKind();
			for (int kind = 0; kind < 4; ++kind) {
				NoiseKind& k = g_noiseKinds[kind];
				if (k.failed) continue;
				const bool oneFetch = kind >= 2;
				const bool pw = (kind & 1) != 0;
				// Build only the currently requested variant (plus kind 0 stats if g_noiseSrv is the fallback while building)
				const bool active = (kind == wantKind) || (kind == 0 && !oneFetch && g_noiseSrv != nullptr && !g_noiseKinds[wantKind].srv);
				const bool needVol = (kind != 0) && active && !k.srv;
				const bool needStats = active && wantStats && !k.haveStats;
				const bool needCorr = active && wantCorr && !k.corrSrv && !k.corrFailed;
				if (!needVol && !needStats && !needCorr && !k.job.valid()) continue;
				if (!k.job.valid()) {
					const bool buildVol = needVol;
					const bool buildStats = needStats || needCorr;
					const bool buildCorr = needCorr;
					k.jobNeedVol = buildVol;
					k.jobNeedStats = buildStats;
					k.jobNeedCorr = buildCorr;
					k.started = std::chrono::steady_clock::now();
					try {   // no thread or no memory for it: never into the render hook (Neon code review, round 2)
						k.job = std::async(std::launch::async, [pw, oneFetch, buildVol, buildStats, buildCorr] {
							NoiseVolume::Volume v = pw ? NoiseVolume::BuildPerlinWorley(oneFetch)
							                           : (oneFetch ? NoiseVolume::BuildValueOneFetch() : NoiseVolume::BuildValue());
							NoiseVolume::Stats  s;
							if (buildStats) s = NoiseVolume::Measure(v, buildCorr, oneFetch);
							if (!buildVol) v.rg.clear();
							return std::pair{ std::move(v), std::move(s) };
						});
					} catch (const std::exception& e) {
						if (buildVol || (buildStats && !k.haveStats)) k.failed = true;
						else k.corrFailed = true;
						logger::warn("noise kind {}: the worker could not start ({}); {} stays off", kind, e.what(),
							buildVol ? "NoiseType/OneFetch" : buildCorr && !needStats ? "FlowNoise" : "FlowNoise and TopClumps");
					}
					continue;
				}
				if (k.job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) continue;
				std::pair<NoiseVolume::Volume, NoiseVolume::Stats> built;
				try {
					built = k.job.get();
				} catch (const std::exception& e) {   // out of memory on the worker: never into the render hook (Neon code review)
					if (k.jobNeedVol || (k.jobNeedStats && !k.haveStats)) k.failed = true;
					else k.corrFailed = true;
					logger::warn("noise kind {}: the worker build failed ({}); {} stays off", kind, e.what(),
						k.jobNeedVol ? "NoiseType/OneFetch" : k.jobNeedCorr && k.haveStats ? "FlowNoise" : "FlowNoise and TopClumps");
					continue;
				}
				auto& [vol, stats] = built;
				const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - k.started).count();
				if (k.jobNeedVol) {
					if (!NoiseVolume::CreateTexture(a_device, vol, k.tex, k.srv)) {
						k.failed = true;
						SafeRelease(k.srv);
						SafeRelease(k.tex);
						logger::warn("noise kind {}: texture creation failed (volume); staying on fallback", kind);
						continue;
					}
					k.hasRGBA = (vol.channels == 4u);
				}
				if (k.jobNeedStats) {
					k.stats = std::move(stats);
					k.haveStats = true;
				}
				if (k.jobNeedCorr && !NoiseVolume::CreateCorrTexture(a_device, k.stats, k.corrTex, k.corrSrv)) {
					k.corrFailed = true;
					SafeRelease(k.corrSrv);
					SafeRelease(k.corrTex);
					logger::warn("noise kind {}: texture creation failed (correlation table); FlowNoise stays off", kind);
					continue;
				}
				const char* desc = pw ? (oneFetch ? "Perlin-Worley 64^3 one-fetch" : "Perlin-Worley 64^3")
				                      : (oneFetch ? "value 64^3 one-fetch" : "value 32^3");
				if (k.jobNeedStats) {
					logger::info("noise kind {} ({}): built in {} ms on a worker thread (corr {}); mix mean {:.3f}, spread {:.3f}, 10th / 90th percentile {:.3f} / {:.3f}, "
								 "{:.1f} % over the wisp onset; channel variance {:.4f} / {:.4f}",
						kind, desc, ms, k.jobNeedCorr ? "on" : "deferred", k.stats.mean, k.stats.spread, k.stats.q10, k.stats.q90,
						100.0f * k.stats.overWisp, k.stats.var[0], k.stats.var[1]);
				} else {
					logger::info("noise kind {} ({}): volume built in {} ms on a worker thread (stats deferred)", kind, desc, ms);
				}
			}
		}

		// GroundFogTextures (t26 mask, t27 tone ramp): read once a strength is above 0, then only when the ini was re-read
		// (Settings::Generation), so editing a PNG and saving the ini (or the settings page) reloads it; no per-frame I/O.
		// The textures stay loaded when both strengths go back to 0 (512x512 + 256x96 RGBA8, about 1.1 MB).
		void UpdateStylizedTextures(ID3D11Device* a_device)
		{
			// all four strengths (outdoor [Render] and indoor [Interior]): outdoor 0 / indoor Cartoon still needs the PNGs
			if (!(Settings::stylizedMaskStrength > 0.0f || Settings::stylizedLutStrength > 0.0f ||
					Settings::interiorStylizedMaskStrength > 0.0f || Settings::interiorStylizedLutStrength > 0.0f)) return;
			const unsigned gen = Settings::Generation();
			if (g_stylizedChecked && gen == g_stylizedGen) return;
			const bool first = !g_stylizedChecked;   // logged even when nothing was found (a missing folder says so once)
			g_stylizedChecked = true;
			g_stylizedGen = gen;
			static const std::filesystem::path pluginDir = [] {
				wchar_t     exe[MAX_PATH]{};
				const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
				return (n > 0 && n < MAX_PATH) ? std::filesystem::path(exe).parent_path() / L"Data" / L"SKSE" / L"Plugins" : std::filesystem::path{};
			}();
			if (pluginDir.empty()) return;
			if (g_stylized.ReloadIfChanged(a_device, pluginDir) || first) {
				const auto& m = g_stylized.mask;
				const auto& l = g_stylized.lut;
				logger::info("GroundFogTextures: stylized_mask.png {} ({}x{}), stylized_lut.png {} ({}x{}) in {}",
					m.srv ? "loaded" : (m.seen ? "could not be decoded" : "not found"), m.w, m.h,
					l.srv ? "loaded" : (l.seen ? "could not be decoded" : "not found"), l.w, l.h, PathText(pluginDir / StylizedTextures::kFolder));
			}
		}

		bool DrawRaymarchGuarded(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, RE::BSGraphics::RenderTargetData& a_main,
			RE::BSGraphics::DepthStencilData& a_depth, const FrameParams& a_cb, const D3D11_VIEWPORT& a_vp, const IndoorDrawParams& a_indoor = {}, int a_eye = 0, bool* a_sharedTimer = nullptr,
			const float* a_lightRefPos = nullptr)
		{
			UpdateNoiseKinds(a_device);
			UpdateStylizedTextures(a_device);
			// Select from the same mode that sets rc.body[2], independently of eye/lighting style.
			const int indoor = a_indoor.active ? 1 : 0;
			if (!g_rayVs || !g_rayMarch[indoor] || !g_rayComposite[indoor] || !g_rayCb) {
				LogNoDraw(NoDraw::kResources, "the raymarch shaders or their constant buffer are missing");
				return false;
			}
			if (!a_depth.depthSRV) {
				LogNoDraw(NoDraw::kDepth, "the main depth buffer has no shader resource view to read");
				return false;
			}
			// The wind field may be missing (first frames, Wind Enable=0): the far and height tiers still draw (outdoors only).
			const auto csFogDraw = WeatherFog::GetCsFogState();
			const bool csYieldFarHeight = Settings::weatherCsAutoCompat && csFogDraw.csLoaded && csFogDraw.heightFogOn;
			const bool farFogActive = Settings::farFog && !csYieldFarHeight;
			const bool heightFogActive = Settings::heightFog && Settings::heightFogDensity > 0.0f && !csYieldFarHeight;
			const bool farTiers = !a_indoor.active && (farFogActive || heightFogActive);
			bool       fieldOk = WindField::ColumnSrv() != nullptr && a_cb.fluid[3] > 0.5f;
			const UINT fullW = static_cast<UINT>(a_vp.Width);
			const UINT fullH = static_cast<UINT>(a_vp.Height);
			const UINT lowW = std::max(1u, static_cast<UINT>(fullW * Settings::raymarchScale));
			const UINT lowH = std::max(1u, static_cast<UINT>(fullH * Settings::raymarchScale));
			if (!EnsureLowTarget(a_device, lowW, lowH)) {
				LogNoDraw(NoDraw::kTarget, std::format("the {}x{} raymarch target could not be created", lowW, lowH).c_str());
				return false;
			}
			// GrassCover: outdoors only, with its shaders and targets (else this frame draws as with the setting 0)
			const bool cover = !a_indoor.active && Settings::grassCover > 0.0f && g_coverPs && g_coverFlagPs && EnsureCoverTargets(a_device, lowW, lowH, fullW, fullH);

			RaymarchShaders::RayCB rc{};
			if (!Invert4x4(a_cb.viewProj, rc.invViewProj)) {
				LogNoDraw(NoDraw::kMatrix, "the camera matrix cannot be inverted");
				return false;
			}
			// Vertical range of the fog box from the known ground heights (outdoor Terrain or indoor floor minZ/maxZ).
			float lo = 0.0f;
			float hi = 0.0f;
			if (a_indoor.active) {
				lo = a_indoor.minZ;
				hi = a_indoor.maxZ;
			} else if (!Terrain::HeightRange(lo, hi)) {
				fieldOk = false;
			}
			if (!fieldOk && !farTiers) {
				LogNoDraw(NoDraw::kNothing, "no wind field or no known ground (normal for the first frames after a load, or with "
				                            "[Wind] Enable=0) while [FarFog] and [HeightFog] are off");
				return false;
			}
			rc.field[0] = a_cb.fluid[0];
			rc.field[1] = a_cb.fluid[1];
			rc.field[2] = a_cb.fluid[2];
			rc.field[3] = fieldOk ? 1.0f : 0.0f;
			if (a_indoor.active) {
				const float indoorWisp = std::clamp(Settings::interiorWispStrength, 0.0f, 20.0f);
				const bool  indoorNoiseReady = indoorWisp > 0.0f && BoundNoiseSrv() && g_wrapSampler;
				const float indoorReach = indoorNoiseReady ? 2.05f : 1.0f;   // matches RaymarchShaders kIndoorFluffReachMax
				const float indoorSurfMax = Settings::interiorSurfaceResponse > 0.0f ? 1.25f : 1.0f;
				const float maxBoxH = std::max(a_indoor.thickness * 1.15f * indoorSurfMax * indoorReach, a_indoor.upperHeight);
				const float maxGlowH = std::max(a_indoor.thickness * 1.25f * indoorSurfMax, a_indoor.upperHeight);
				rc.box[0] = lo - 16.0f;
				rc.box[1] = hi + maxBoxH + 16.0f;
				rc.fluff2[3] = maxGlowH + 32.0f;   // keep LocalGlowFog band independent of wisp reach (Claude review #1)
				rc.misc[0] = 0.0f;
				rc.misc[1] = 0.0f;
				rc.misc[2] = 0.0f;
				rc.misc[3] = WindField::SimTime();
				rc.fluff[0] = indoorNoiseReady ? std::min(indoorWisp, 1.0f) : 0.0f;
				rc.fluff[1] = 0.0f;
				rc.fluff[2] = a_indoor.thickness;
				rc.fluff[3] = Settings::edgeTolerance;
				rc.fluff2[0] = indoorNoiseReady ? (BoundNoiseIsOneFetch() ? 2.0f : 1.0f) : 0.0f;
				rc.flow[0] = std::clamp(Settings::interiorParticleScale, 0.2f, 20.0f);
				rc.flow[1] = Settings::flowNoise > 0 ? std::clamp(Settings::interiorFlowSpeed, 0.0f, 20.0f) : 0.0f;
				rc.flow[2] = std::clamp(Settings::interiorCoarseShare, 0.0f, 1.0f);
				rc.flow[3] = (indoorNoiseReady && Settings::flowNoise > 0 && WindField::CarrySrv() != nullptr) ? 1.0f : 0.0f;
				rc.fluff2[1] = (indoorNoiseReady && WindField::VelSrv()) ? 1.0f : 0.0f;
				rc.fluff2[2] = 0.0f;
				WindField::ChurnBase(rc.fluff3[0], rc.fluff3[1], rc.fluff3[2]);
				const bool indoorCascade = Settings::cliffCascade > 0.0f && WindField::CascadeSrv() != nullptr;
				rc.cascade[0] = indoorCascade ? Settings::cliffCascade : 0.0f;
				rc.cascade[1] = 80.0f;    // gentler indoor step/balcony vertical fall noise speed (units/s)
				rc.cascade[2] = 110.0f;   // indoor corridor-scaled XY curtain noise span (units)
				rc.cascade[3] = 72.0f;    // indoor Z curtain noise span (units)
				rc.detail[0] = indoorNoiseReady ? Settings::fineDetail : 0.0f;
				rc.detail[1] = indoorNoiseReady ? Settings::domainWarp : 0.0f;
				rc.detail[2] = (indoorNoiseReady && BoundNoiseHasRGBA()) ? 1.0f : 0.0f;
				rc.detail[3] = indoorNoiseReady ? Settings::interiorStylizedMix : 0.0f;   // [Interior] StylizedMix (DarkAlphaCap below reads it)
				rc.handP[0] = Settings::handParting;
				rc.handP[1] = (Settings::handParting > 0.0f) ? static_cast<float>(WindField::HandRows(rc.hands, RaymarchShaders::kMaxHandSweeps)) : 0.0f;
				// GroundFogTextures: the mask is read with LinearWrap (s2), bound with the noise (fluffBound), so it is gated like StylizedMix
				rc.handP[2] = (indoorNoiseReady && g_stylized.MaskSrv()) ? Settings::interiorStylizedMaskStrength : 0.0f;
				rc.handP[3] = g_stylized.LutSrv() ? Settings::interiorStylizedLutStrength : 0.0f;
			} else {
				rc.box[0] = lo - 1.0f;
				// CSColumn: the low layer's H <= Thickness, scaled by SurfaceResponse, Banks, Hollow, and Fluff reach (LowLayerTop)
				const float hollowGain = Settings::placement ? Settings::placeHollowGain : 0.0f;
				rc.box[1] = hi + std::max(WindShaders::LowLayerTop(Settings::thickness, Settings::surfaceResponse, Settings::bankAmount, Settings::fluffAmount, hollowGain) + 2.0f, SteamTopMax() + 2.0f);
				rc.fluff2[3] = rc.box[1] - hi;   // LocalGlowFog: the band over a light's ground (set here only: Codex 2026-11-21 caught a later reset to 0)
				rc.misc[0] = Settings::bankAmount;   // the far tier's banks (FarBank), as CSColumn's (LookP.w)
				rc.misc[1] = static_cast<float>(WindField::TubeRows(rc.tubes, RaymarchShaders::kMaxTubes));   // tunnel mode: the tubes the march cuts
				rc.misc[2] = Settings::projectileTunnelNoise;   // their ragged walls and wisps (TubeCut; 0 = clean cut)
				rc.misc[3] = WindField::SimTime();
				rc.fluff[0] = Settings::fluffAmount;
				rc.fluff[1] = Settings::skySelfShade;
				rc.fluff[2] = Settings::thickness;
				rc.fluff[3] = Settings::edgeTolerance;
				rc.fluff2[0] = (BoundNoiseSrv() && g_wrapSampler) ? (BoundNoiseIsOneFetch() ? 2.0f : 1.0f) : 0.0f;
				{
					// roxorvic fog-v3 port: FlowNoise, TopClumps, BillowShade (each 0 = as before); the statistics of the bound volume
					const NoiseKind& nk = g_noiseKinds[BoundNoiseKind()];
					const bool       stats = nk.haveStats && rc.fluff2[0] > 0.5f;
					const bool       outdoorCarry = Settings::flowNoise > 0 && rc.fluff2[0] > 0.5f && WindField::CarrySrv() != nullptr;
					rc.flow[0] = outdoorCarry ? 2.0f : (Settings::flowNoise && stats && nk.corrSrv ? 1.0f : 0.0f);
					rc.flow[1] = Settings::flowNoiseSpeed;
					rc.flow[2] = stats ? nk.stats.var[0] : 0.0f;
					rc.flow[3] = stats ? nk.stats.var[1] : 0.0f;
					rc.flow2[0] = Settings::topClumps && stats ? static_cast<float>(Settings::topClumps) : 0.0f;
					rc.flow2[1] = stats ? nk.stats.q10 : 0.25f;
					rc.flow2[2] = stats ? nk.stats.q90 : 0.75f;
					rc.flow2[3] = Settings::billowShade;
				}
				rc.fluff2[1] = WindField::VelSrv() ? 1.0f : 0.0f;
				rc.fluff2[2] = WindField::FogSrv() ? 1.0f : 0.0f;
				WindField::ChurnBase(rc.fluff3[0], rc.fluff3[1], rc.fluff3[2]);
				rc.fluff3[3] = Settings::bankDensity;
				rc.stereo[2] = std::clamp(Settings::particleScale, 0.2f, 20.0f);
				const float cs = std::clamp(Settings::coarseShare, 0.0f, 1.0f);
				rc.stereo[3] = (std::fabs(cs - 0.6f) < 1e-6f) ? 0.0f : (cs + 2.0f);
				const bool outdoorCascade = Settings::cliffCascade > 0.0f && WindField::CascadeSrv() != nullptr;
				rc.cascade[0] = outdoorCascade ? Settings::cliffCascade : 0.0f;
				rc.cascade[1] = 110.0f;   // vertical cascade noise scroll speed (units/s)
				rc.cascade[2] = 180.0f;   // XY cascade curtain noise span (units)
				rc.cascade[3] = 110.0f;   // Z cascade curtain noise span (units)
				rc.detail[0] = (rc.fluff2[0] > 0.5f) ? Settings::fineDetail : 0.0f;
				rc.detail[1] = (rc.fluff2[0] > 0.5f) ? Settings::domainWarp : 0.0f;
				rc.detail[2] = (rc.fluff2[0] > 0.5f && BoundNoiseHasRGBA()) ? 1.0f : 0.0f;
				rc.detail[3] = (rc.fluff2[0] > 0.5f) ? Settings::stylizedMix : 0.0f;
				rc.handP[0] = Settings::handParting;
				rc.handP[1] = (Settings::handParting > 0.0f) ? static_cast<float>(WindField::HandRows(rc.hands, RaymarchShaders::kMaxHandSweeps)) : 0.0f;
				rc.handP[2] = (rc.fluff2[0] > 0.5f && g_stylized.MaskSrv()) ? Settings::stylizedMaskStrength : 0.0f;
				rc.handP[3] = g_stylized.LutSrv() ? Settings::stylizedLutStrength : 0.0f;
				if (CoarseUsable() && g_coarseTop > -1.0e29f) rc.box[1] = std::max(rc.box[1], g_coarseTop + 2.0f);   // wide-valley pool lids
			}
			rc.box[2] = a_cb.fluid[2];   // never march further than the field size
			rc.box[3] = static_cast<float>(Settings::raymarchSteps);
			rc.fog[0] = a_indoor.active ? Settings::opacity : (Settings::opacity * g_weatherFactor);
			rc.fog[1] = a_indoor.active ? Settings::interiorSteepness : Settings::profileSteepness;
			rc.body[0] = static_cast<float>(Settings::bodyProfile);
			if (a_indoor.active) {
				const auto& styleP = IndoorPresets::ForStyle(Settings::interiorStyle);
				const float rawStyle = std::clamp(rc.detail[3], 0.0f, 2.0f);
				const float sBase = std::clamp(rawStyle, 0.0f, 1.0f);
				const float sOver = std::max(rawStyle - 1.0f, 0.0f);
				// Match outdoor StylizedMix effective per-metre density boost (outdoor 5.60x@1.0, 10.71x@2.0 vs indoor shader 2.57x@1.0, 4.47x@2.0).
				if (rawStyle > 0.0f) {
					rc.fog[0] *= (1.0f + 1.18f * sBase + 0.22f * sOver);
				}
				const float darkAlphaCap = IndoorPresets::DarkAlphaCap(styleP, Settings::interiorOpacityCap,
					Settings::interiorDarkAlphaFloor, rawStyle, a_indoor.ambLum);
				const float floorWork = ToWorking(styleP.floorFloorSrgb);
				rc.body[2] = 1.0f;
				rc.body[3] = darkAlphaCap;
				// Positive IndoorP.x = Style 3 lower-35% floor lift; negative = Style 2 room-wide soft lift; 0 = Style 1 (zero dark glow)
				rc.indoor[0] = styleP.style == 2 ? -floorWork : floorWork;
				rc.indoor[1] = static_cast<float>(a_indoor.resolution);
				rc.indoor[2] = 0.0f;   // set by FillLocalLights when IndoorLightMask is ready
				rc.indoor[3] = std::clamp(a_indoor.fade, 0.0f, 1.0f);
				rc.stereo[1] = IndoorField::SideBitsSrv() ? 1.0f : 0.0f;   // t23 IndoorSideBits independent of LightMask (0-light rooms included)
				rc.stereo[2] = styleP.hasUpperHaze ? 1.0f : 0.0f;          // Style 2 upper haze active (skips 4x UpperCols.Load in Style 1/3)
				rc.stereo[3] = rc.fluff2[0] > 0.5f ? std::clamp(Settings::interiorWispStrength, 0.0f, 20.0f) : 0.0f;
			}
			rc.fog[2] = static_cast<float>(Settings::fixedNoisePhase >= 0 ? static_cast<std::uint64_t>(Settings::fixedNoisePhase) : g_frame % 64);
			rc.fog[3] = static_cast<float>(Settings::debugView);   // 1 magenta where the near fog is, 2 / 3 every pixel marches its own ray at 64 / RaymarchSteps (CompositeM)
			rc.depth[0] = a_cb.depthParams[0];
			rc.depth[1] = a_cb.depthParams[1];
			rc.depth[2] = static_cast<float>(fullW);
			rc.depth[3] = static_cast<float>(fullH);
			rc.lowRes[0] = static_cast<float>(lowW);
			rc.lowRes[1] = static_cast<float>(lowH);
			rc.lowRes[2] = static_cast<float>(fullW) / static_cast<float>(lowW);
			// CompositeM: thin low things beyond this take the fog behind them (0 = off, always 0 indoors).
			rc.lowRes[3] = (a_indoor.active || Settings::depthPick) ? 0.0f : Settings::thinFogStart;
			if (!a_indoor.active && Settings::depthPick && Settings::thinFogStart > 0.0f && !g_thinOffLogged) {
				g_thinOffLogged = true;
				logger::info("[Render] ThinFogStart {} is not used while DepthPick = 1", Settings::thinFogStart);
			}
			// NoisePattern 1: a golden-ratio phase stepped once a frame, from the full frame count in double (the frame mod 64 of
			// FogP.z would jump at the wrap); FixedNoisePhase holds it at that frame's phase.
			{
				constexpr double kGolden = 0.6180339887498949;
				const double     n = Settings::fixedNoisePhase >= 0 ? static_cast<double>(Settings::fixedNoisePhase) : static_cast<double>(g_frame);
				const double     ph = n * kGolden;
				rc.tune2[0] = static_cast<float>(Settings::noisePattern);
				rc.tune2[1] = static_cast<float>(ph - std::floor(ph));
				rc.tune2[2] = static_cast<float>(Settings::depthPick);
				rc.tune2[3] = g_benchNoDetail + 2.0f * g_benchNoStop + 4.0f * g_benchNoChurn;   // AutoBench only (0 in play)
			}
			const bool skyShade = !a_indoor.active && Settings::skySelfShade > 0.0f;
			constexpr float kLowTint[3]{ 0.62f, 0.64f, 0.68f };   // cooler, darker sky-shaded belly (after roxorvic BOTTOM_LIGHT)
			for (int c = 0; c < 3; ++c) {
				// The march's brightness is the height fraction (or sky self-shade when SkySelfShade > 0): ColorLow and ColorHigh set the range.
				rc.colorLow[c] = a_cb.fogColor[c] * (skyShade ? kLowTint[c] : 0.9f);
				rc.colorHigh[c] = a_cb.fogColor[c] * (skyShade ? 1.08f : 1.05f);
				rc.distColorNear[c] = a_cb.distFogColorNear[c];
				rc.distColorFar[c] = a_cb.distFogColorFar[c];
			}
			rc.colorLow[3] = cover ? Settings::grassCover : 0.0f;   // GrassCover (0 = off; kCoverPS, CompositeM)
			rc.colorHigh[3] = a_indoor.active ? 0.0f : Settings::reliefGain;   // CompositeOut: relief shading from CSColumn's height response (0 = off)
			for (int c = 0; c < 4; ++c) {
				rc.distFog[c] = a_cb.distFog[c];
			}
			if (!a_indoor.active) {
				FillGlow(rc);
				// SunShadow: on only by day with the sun's direction known and reaching the layer, outside "always" worldspaces
				// (no sun there); otherwise strength 0 = the old path in every shader and the old colours (bit for bit).
				const float blend = Settings::sunShadow > 0.0f && g_sunDirOk && g_regionRule.kind != WorldspaceRules::Kind::kAlways ?
				                        std::clamp(a_cb.fogShade[3], 0.0f, 1.0f) :
				                        0.0f;
				rc.sunShadow[0] = blend > 0.0f ? Settings::sunShadow : 0.0f;
				rc.sunShadow[1] = blend;
				rc.sunShadow[2] = kSunLowestSlant;
				rc.sunShadow[3] = 0.0f;   // set once SunCols is built this frame
				if (blend > 0.0f) {
					for (int c = 0; c < 3; ++c) {
						// shaded end: from the ground colour toward the sky-lit colour; lit end: the top colour
						const float baseLow = a_cb.fogColor[c] * (skyShade ? kLowTint[c] : 0.9f);
						const float shadeEnd = a_cb.fogShade[c];   // not darkened again with SkySelfShade (its x 0.72 was a second shade; reviewer 2026-11-21)
						rc.colorLow[c] = baseLow + (shadeEnd - baseLow) * blend;
					}
				}
			}
			rc.posAdjust[0] = a_cb.posAdjust[0];
			rc.posAdjust[1] = a_cb.posAdjust[1];
			rc.posAdjust[2] = a_cb.posAdjust[2];
			const bool waterOnly = WaterOnlyActive();
			if (!a_indoor.active && !waterOnly && heightFogActive) {
				// Base = the player's feet height, low-pass filtered (time constant kHeightFogBaseSeconds).
				// Limit: one base for the whole view, so a far valley and a far plateau share it.
				const auto now = std::chrono::steady_clock::now();
				if (auto* player = RE::PlayerCharacter::GetSingleton()) {
					const float target = player->GetPositionZ();
					if (!g_heightFogBaseSet || !std::isfinite(g_heightFogBase)) {
						g_heightFogBase = target;
						g_heightFogBaseSet = true;
					} else {
						const float dt = std::min(std::chrono::duration<float>(now - g_heightFogBaseTime).count(), 1.0f);
						g_heightFogBase += (target - g_heightFogBase) * (1.0f - std::exp(-dt / kHeightFogBaseSeconds));
					}
				}
				g_heightFogBaseTime = now;
				// per metre -> per unit, times the worldspace's amount (a number or "always <number>"; height fog has no
				// weather or time rules of its own, so both scale it the same way)
				const float regionAmount = g_regionRule.kind == WorldspaceRules::Kind::kScale || g_regionRule.kind == WorldspaceRules::Kind::kAlways ? g_regionRule.value : 1.0f;
				rc.heightFog[0] = Settings::heightFogDensity * regionAmount / 70.0f;
				rc.heightFog[1] = 1.0f / Settings::heightFogFalloff;
				rc.heightFog[2] = g_heightFogBase + Settings::heightFogBaseOffset;
				rc.heightFog[3] = Settings::heightFogMaxDistance;
			}
			// The base wind travel and the field clock: the far tier reads them, and so does FluffNoise (the near 3D clumps
			// slide by FarN.xy). Filled whether or not the far fog is on: inside the branch below, [FarFog] Enable 0
			// (LowSpec 2) left them 0 and the clumps stopped drifting with the wind (found 2026-11-27, roxorvic port).
			// The far shaders stay off then: farFog[0] stays 0.
			rc.farNoise[0] = WindField::GustX();
			rc.farNoise[1] = WindField::GustY();
			rc.farNoise[2] = WindField::SimTime();
			if (!a_indoor.active && !waterOnly && farFogActive) {
				// Radiation-fog conditions as CSColumn has them on plain dry ground (no placement grid out there), so the
				// two meet at the field edge: G x (Land + region) (with placement) minus evaporation (GPT review 2026-11-08).
				// The region's far value: the placed field's value has the water-and-terrain overlap taken out, and there is
				// no such grid out here. Limit: on dry ground the two differ at the field edge in every built-in region
				// (coast 0.7 vs 1.0, marsh 0.7 vs 1.2, Reach 1.0 vs 1.1, forests by 0.05); the far tier fades in over the
				// field edge, so it shows as a gradient (not looked at in game).
				const float farLand = PlaceUsable() ? Settings::placeLand : 1.0f;
				rc.farFog[0] = std::max(g_cond.global * RegionRules::Combined(farLand, GeoFarNow()) - g_cond.evaporation, 0.0f);
				// Without a land table (not filled yet) the far layer lies on the level of the ground under the player.
				if (const auto* pl = RE::PlayerCharacter::GetSingleton()) {
					const RE::NiPoint3 pp = pl->GetPosition();
					float              ground = 0.0f;
					rc.farFog[1] = Terrain::HeightAt(pp.x, pp.y, ground) ? ground : pp.z;
				} else {
					rc.farFog[1] = a_cb.posAdjust[2];
				}
				rc.farFog[2] = Settings::thickness;
				rc.farFog[3] = Settings::farFogNoiseAmount;
				// A full-resolution pixel row's angle: 2 tan(fovY / 2) / height = 2 / (proj _22 x height) (0: the shader's kFarPixel).
				const float p22 = std::fabs(a_cb.depthParams[2]);
				rc.farNoise[3] = p22 > 1e-6f && fullH > 0 ? 2.0f / (p22 * static_cast<float>(fullH)) : 0.0f;
				if (!std::isfinite(rc.farNoise[3])) rc.farNoise[3] = 0.0f;
			}
			// AutoBench "far layer off": its density only (FarNoise also moves the near field's fluff; Codex 2026-11-22)
			if (g_benchNoFar > 0.5f) rc.farFog[0] = 0.0f;
			// Far pools: the coarse grid's pools beyond the field, at the field's pool density (CSColumn SteamP.w).
			if (!a_indoor.active && !waterOnly && farFogActive && Settings::farPools && g_benchNoPools < 0.5f && Settings::placement && CoarseUsable() && g_coarseLidMax > -1.0e29f && Settings::placePoolMaxDepth >= 1.0f) {
				for (int c = 0; c < 4; ++c) rc.poolGrid[c] = g_coarseGrid[c];
				rc.poolFar[0] = PoolDensityNow();
				rc.poolFar[1] = 2.0f * Settings::placePoolMaxDepth;
				rc.poolFar[2] = g_coarseLidMax;
			}
			rc.tune[0] = Settings::ownRayTaps;                        // CompositeM: few-tap pixels march their own ray (0 = off)
			rc.tune[1] = static_cast<float>(Settings::upsampleKernel);   // CompositeM: 0 = old 3x3 window, 1 = tent
			rc.tune[2] = static_cast<float>(BlurRadiusInUse());          // kBlurPS: texels each way (0 = no blur pass)
			rc.tune[3] = Settings::fogBlurTolerance;                     // kBlurPS: relative distance tolerance (0 = any distance)
			// kTemporalPS: last drawn frame's camera; its history is used only if it was written the frame before (or the
			// one before that), at this size, and the camera did not jump (a teleport or a cell change: over 2000 units)
			const int  eyeIdx = (a_eye == 1 && REL::Module::IsVR()) ? 1 : 0;
			const bool temporalOn = Settings::temporalBlend > 0.0f && EnsureTemporal(a_device, lowW, lowH);
			{
				const float dx = a_cb.posAdjust[0] - g_prevAdjust[eyeIdx][0];
				const float dy = a_cb.posAdjust[1] - g_prevAdjust[eyeIdx][1];
				const float dz = a_cb.posAdjust[2] - g_prevAdjust[eyeIdx][2];
				// the history and the stored camera belong together only if the history was written the frame right before
				// (the camera below is stored on every drawn frame, also one whose draw then fails) (API review 2026-11-16)
				bool histOk = !g_benchActive && temporalOn && g_histValid[eyeIdx] && g_frame - g_histFrame[eyeIdx] == 1 && dx * dx + dy * dy + dz * dz < 2000.0f * 2000.0f;
				std::memcpy(rc.prevViewProj, g_prevViewProj[eyeIdx], sizeof(rc.prevViewProj));
				// last frame's eye, relative to last frame's PosAdjust: the point the inverse sends clip (0, 0, 1, 0) to (EyeRel);
				// without it the distance test has nothing to compare with, so the history is not used
				float prevInv[16]{};
				if (histOk && Invert4x4(g_prevViewProj[eyeIdx], prevInv) && std::fabs(prevInv[11]) > 1e-12f) {
					rc.prevEye[0] = prevInv[8] / prevInv[11];
					rc.prevEye[1] = prevInv[9] / prevInv[11];
					rc.prevEye[2] = prevInv[10] / prevInv[11];
				} else {
					histOk = false;
				}
				rc.prevPos[0] = dx;
				rc.prevPos[1] = dy;
				rc.prevPos[2] = dz;
				rc.prevPos[3] = histOk ? 1.0f : 0.0f;
				rc.temporal[0] = temporalOn ? Settings::temporalBlend : 0.0f;
				rc.temporal[1] = Settings::temporalTolerance;
				rc.temporal[2] = Settings::temporalClamp ? 1.0f : 0.0f;
				std::memcpy(g_prevViewProj[eyeIdx], a_cb.viewProj, sizeof(g_prevViewProj[eyeIdx]));   // for the next frame
				g_prevAdjust[eyeIdx][0] = a_cb.posAdjust[0];
				g_prevAdjust[eyeIdx][1] = a_cb.posAdjust[1];
				g_prevAdjust[eyeIdx][2] = a_cb.posAdjust[2];
			}
			// The far layer's land table: bound at t6 and described in landGrid together, or neither (an unbound SRV reads as
			// ground 0 and share 0 everywhere; landGrid all zero makes the shader use the level farFog[1]).
			ID3D11ShaderResourceView* const landSrv = (!a_indoor.active && farFogActive && LandUsable()) ? g_landSrv : nullptr;
			if (landSrv) {
				for (int c = 0; c < 4; ++c) rc.landGrid[c] = g_landGrid[c];
			}

			// Probe due? The header reads the viewport the game had bound, so it is taken before the guard changes state.
			int        probeSlot = -1;
			const auto probeNow = std::chrono::steady_clock::now();
			const bool sweepDue = Settings::probe == 2 && g_sweep.step >= 0 && !g_sweep.done && !g_sweep.probed &&
			                      probeNow - g_sweep.stepStart >= kSweepProbeAt;
			const bool timedDue = Settings::probe == 1 && probeNow - g_lastProbe >= kProbeInterval;
			const bool requestDue = g_probeThisDraw && Settings::probe != 2;   // the grass probe's request for this draw only
			g_probeThisDraw = false;   // one try per request: a busy ring slot drops it
			if ((sweepDue || timedDue || requestDue) && g_probeCs && !g_probeMeta[g_probeNext].pending) {
				probeSlot = g_probeNext;
				if (sweepDue || timedDue) {
					g_lastProbe = probeNow;   // a request does not move the Probe=1 timer
				}
				auto& pm = g_probeMeta[probeSlot];
				pm.sweepStep = sweepDue ? g_sweep.step : -1;
				pm.sweepPitch = sweepDue ? kSweepPitch[g_sweep.step] : 0.0f;
				if (auto* pl = RE::PlayerCharacter::GetSingleton()) {
					pm.playerPitch = pl->GetAngleX();
				}
				g_probeMeta[probeSlot].header = ProbeHeader(a_ctx, a_main, a_depth, a_cb, g_probeMeta[probeSlot]);
				// CSColumn: W <= Thickness / 70 x place, place = G x p.x + (p.y + p.z x cold) x wind (the sum of the
				// channel maxima bounds it from above); without the placement grid place = G.
				// Steam columns (SteamHeight > 0) add steamH / 70 x SteamDensity on top, up to SteamTopMax().
				const bool  placed = PlaceUsable();
				const float steam = (g_placeMax[1] + g_placeMax[2] * g_cond.cold) * g_cond.wind;
				const bool  columns = placed && Settings::placeSteamHeight > 0.0f;
				const float place = placed ? g_cond.global * RegionRules::Combined(g_placeMax[0], GeoNow()) + (columns ? 0.0f : steam)
				                           : g_cond.global * RegionRules::Combined(1.0f, GeoFarNow());
				// Two layers marched together: the low one (W <= Thickness / 70 x place) plus the tall one (steam
				// columns up to SteamTopMax, pooled fog up to PoolMaxDepth x PoolDensity x strength).
				// PlacementRules holds a pool cell to 2 x PoolMaxDepth (a pit below its pool's floor).
				const float pools = placed ? 2.0f * Settings::placePoolMaxDepth / 70.0f * Settings::placePoolDensity * std::min(RadiationStrength(), 2.0f) : 0.0f;
				// Every part scales with the fog amount rho <= kMaxFogCpp (the pools with 1 + 0.6 (rho - 1)).
				constexpr float kRhoMax = WindShaders::kMaxFogCpp;
				g_probeMeta[probeSlot].wMax = Settings::thickness / 70.0f * std::max(place, 0.0f) * kRhoMax +
				                              (columns ? SteamTopMax() / 70.0f * Settings::placeSteamDensity * kRhoMax : 0.0f) +
				                              pools * (1.0f + 0.6f * (kRhoMax - 1.0f));
			}

			const StateGuard guard(a_ctx);
			// a_sharedTimer (Skyrim VR): both eyes are one sample. The first eye that gets this far starts it and the
			// caller ends it, so a frame in which neither eye drew leaves no sample (as on SE/AE).
			const bool timed = Settings::profiler || Settings::selfTest || g_benchActive;   // AutoBench alone measures too (Neon 2026-11-21)
			if (timed && a_sharedTimer) {
				if (!*a_sharedTimer) {
					g_timer.Begin(a_ctx);
					g_benchTimer.Begin(a_ctx, g_benchTag);
					*a_sharedTimer = true;
				}
			} else if (timed) {
				g_timer.Begin(a_ctx);
				g_benchTimer.Begin(a_ctx, g_benchTag);   // before SunShadow's kernel, so "fog draw" includes it
			}
			if (rc.sunShadow[0] > 0.0f) {
				if (rc.field[3] > 0.5f && BuildSunCols(a_device, a_ctx, rc)) {
					rc.sunShadow[3] = 1.0f;
				} else {
					// no SunCols this frame: SunShadow off for it (the field's brightness would read all sunlit; reviewer 2026-11-17)
					rc.sunShadow[0] = rc.sunShadow[1] = 0.0f;
					for (int c = 0; c < 3; ++c) rc.colorLow[c] = a_cb.fogColor[c] * (skyShade ? kLowTint[c] : 0.9f);
				}
			}
			g_sunShadowLog = { rc.sunShadow[0], rc.sunShadow[1], rc.sunShadow[3] };
			if (!a_indoor.active && (Settings::debugView == 4 || (Settings::sceneShadow > 0.0f && rc.sunShadow[1] > 0.0f))) {
				FillShadowMap(rc, a_device);   // DebugView 4, or SceneShadow by day (A1: the march shades the fog by it)
			} else {
				g_shadowSrv = nullptr;   // not ours: never keep it past the frame that read it (reviewer 2026-11-17)
			}
			FillLocalLights(a_device, a_ctx, rc, a_indoor.active ? 0.0f : g_rawDaylight, a_indoor, a_lightRefPos);
			// LocalLightHalfRes: the glow in its own pass at the march resolution (only with lights in use and its target made)
			// not with ThinFogStart (lowRes.w) or GrassCover (colorLow.w): they change the fog after the upsample; not where the
			// result is 0 or unused (no strength, no field, DebugView 2 / 3: reviewer 2026-11-22)
			const bool glowBlocked = rc.lowRes[3] > 0.0f || rc.colorLow[3] > 0.0f;
			g_glowThisFrame = Settings::localLightHalfRes != 0 && rc.lightInfo[0] > 0.5f && rc.lightInfo[1] > 0.0f && rc.field[3] > 0.5f && !glowBlocked &&
			                  !(Settings::debugView == 2 || Settings::debugView == 3) && EnsureGlow(a_device, lowW, lowH);
			if (Settings::localLightHalfRes != 0 && rc.lightInfo[0] > 0.5f && (glowBlocked || g_rayGlowFailed) && !g_glowOffLogged) {
				g_glowOffLogged = true;
				logger::info("LocalLightHalfRes is 1 but the lights' glow is computed per screen pixel: {}",
					g_rayGlowFailed ? "its shader did not compile" : "ThinFogStart or GrassCover is on");
			}
			rc.lightInfo[3] = g_glowThisFrame ? 1.0f : 0.0f;
			// FarFogHalfRes: far layer + far pools at march resolution (edges/sky mismatches stay full resolution in Split B or single pass)
			const bool farWanted = !a_indoor.active && Settings::farFogHalfRes != 0 && (rc.farFog[0] > 0.0f || rc.poolFar[0] > 0.0f);
			g_farThisFrame = farWanted && !glowBlocked && !(Settings::debugView == 2 || Settings::debugView == 3) && EnsureFarFog(a_device, lowW, lowH);
			if (farWanted && (glowBlocked || g_rayFarFailed) && !g_farOffLogged) {
				g_farOffLogged = true;
				logger::info("FarFogHalfRes is 1 but far fog is computed per screen pixel: {}",
					g_rayFarFailed ? "its shader did not compile" : "ThinFogStart or GrassCover is on");
			}
			rc.body[1] = g_farThisFrame ? 1.0f : 0.0f;
			rc.stereo[0] = std::floor(a_vp.TopLeftX);   // where this scene area starts in the target (Skyrim VR's right eye)
			D3D11_MAPPED_SUBRESOURCE mapped{};
			if (FAILED(a_ctx->Map(g_rayCb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
				LogNoDraw(NoDraw::kMap, "the raymarch constant buffer could not be written");
				if (timed && !a_sharedTimer) {
					g_timer.End(a_ctx);
					g_benchTimer.End(a_ctx);   // close the timing begun above (it then times only the sun kernel this frame)
				}
				return false;
			}
			std::memcpy(mapped.pData, &rc, sizeof(rc));
			a_ctx->Unmap(g_rayCb, 0);

			const FLOAT blendFactor[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
			ID3D11ShaderResourceView* none[4]{};
			// SunShadow's t12 for the march, cover and composite passes (StateGuard keeps t0..t7 only: the game's view is put back below)
			ID3D11ShaderResourceView* savedSun = nullptr;
			const bool                sunBound = rc.sunShadow[3] > 0.5f;
			if (sunBound) {
				a_ctx->PSGetShaderResources(12, 1, &savedSun);
				a_ctx->PSSetShaderResources(12, 1, &g_sunSrv);
			}
			// the game's sun shadow map (t13) and the comparison sampler (s1), put back after the composite
			ID3D11ShaderResourceView* savedShadow = nullptr;
			ID3D11SamplerState*       savedCmp = nullptr;
			const bool                shadowBound = rc.shadowUse[0] > 0.5f && g_shadowSrv && g_shadowCmp;
			if (shadowBound) {
				a_ctx->PSGetShaderResources(13, 1, &savedShadow);
				a_ctx->PSGetSamplers(1, 1, &savedCmp);
				a_ctx->PSSetShaderResources(13, 1, &g_shadowSrv);
				a_ctx->PSSetSamplers(1, 1, &g_shadowCmp);
			}

			// t14..t16 (NoiseVol, VelCols, FogField) and s2 (LinearWrap) for Fluff & SkySelfShade; saved/restored outside StateGuard.
			ID3D11ShaderResourceView* savedFluff[3]{};
			ID3D11SamplerState*       savedWrap = nullptr;
			const bool                fluffBound = rc.fluff2[0] > 0.5f || rc.fluff2[1] > 0.5f || rc.fluff2[2] > 0.5f;
			if (fluffBound) {
				a_ctx->PSGetShaderResources(14, 3, savedFluff);
				a_ctx->PSGetSamplers(2, 1, &savedWrap);
				ID3D11ShaderResourceView* fluffIn[3]{ BoundNoiseSrv(), WindField::VelSrv(), WindField::FogSrv() };
				a_ctx->PSSetShaderResources(14, 3, fluffIn);
				a_ctx->PSSetSamplers(2, 1, &g_wrapSampler);
			}
			// t18 (NoiseCorr) for outdoor FlowNoise, put back after the composite (indoors reuses rc.flow for particle scale/speed)
			ID3D11ShaderResourceView* savedCorr = nullptr;
			const bool                corrBound = !a_indoor.active && rc.flow[0] > 0.5f;
			if (corrBound) {
				a_ctx->PSGetShaderResources(18, 1, &savedCorr);
				ID3D11ShaderResourceView* corrIn = BoundNoiseCorr();
				a_ctx->PSSetShaderResources(18, 1, &corrIn);
			}
			// t21 (IndoorLightMask) for indoor 16-light wall-leak blocking, saved/restored outside StateGuard (t0..t7)
			ID3D11ShaderResourceView* savedLightMask = nullptr;
			const bool                lightMaskBound = a_indoor.active && rc.indoor[2] > 0.5f && IndoorField::LightMaskSrv() != nullptr;
			if (lightMaskBound) {
				a_ctx->PSGetShaderResources(21, 1, &savedLightMask);
				ID3D11ShaderResourceView* lmIn = IndoorField::LightMaskSrv();
				a_ctx->PSSetShaderResources(21, 1, &lmIn);
			}
			// t22 (FlowGrad) precomputed 2D velocity gradient (CSFlowGrad), saved/restored outside StateGuard (t0..t7)
			ID3D11ShaderResourceView* savedFlowGrad = nullptr;
			const bool                flowGradBound = rc.fluff2[1] > 1.5f && WindField::FlowGradSrv() != nullptr;
			if (flowGradBound) {
				a_ctx->PSGetShaderResources(22, 1, &savedFlowGrad);
				ID3D11ShaderResourceView* fgIn = WindField::FlowGradSrv();
				a_ctx->PSSetShaderResources(22, 1, &fgIn);
			}
			// t23 (IndoorSideBits) for wall- and height-aware 2x2 indoor column/light/openness interpolation (independent of LightMask)
			ID3D11ShaderResourceView* savedSideBits = nullptr;
			const bool                sideBitsBound = a_indoor.active && rc.stereo[1] > 0.5f && IndoorField::SideBitsSrv() != nullptr;
			if (sideBitsBound) {
				a_ctx->PSGetShaderResources(23, 1, &savedSideBits);
				ID3D11ShaderResourceView* sbIn = IndoorField::SideBitsSrv();
				a_ctx->PSSetShaderResources(23, 1, &sbIn);
			}

			// t24 (CarryCols), saved/restored outside StateGuard like t22/t23 (indoors when Flow.w > 0.5, outdoors when Flow.x > 1.5).
			ID3D11ShaderResourceView* savedCarry = nullptr;
			const bool carryBound = ((a_indoor.active && rc.flow[3] > 0.5f) || (!a_indoor.active && rc.flow[0] > 1.5f)) && WindField::CarrySrv() != nullptr;
			if (carryBound) {
				a_ctx->PSGetShaderResources(24, 1, &savedCarry);
				ID3D11ShaderResourceView* carryIn = WindField::CarrySrv();
				a_ctx->PSSetShaderResources(24, 1, &carryIn);
			}
			// t25 (CascadeCols), conservative cliff/ledge spillover curtain, saved/restored outside StateGuard.
			ID3D11ShaderResourceView* savedCascade = nullptr;
			const bool cascadeBound = rc.cascade[0] > 0.0f && WindField::CascadeSrv() != nullptr;
			if (cascadeBound) {
				a_ctx->PSGetShaderResources(25, 1, &savedCascade);
				ID3D11ShaderResourceView* casIn = WindField::CascadeSrv();
				a_ctx->PSSetShaderResources(25, 1, &casIn);
			}
			// t26 (StylizedMaskTex) / t27 (StylizedLutTex), saved/restored outside StateGuard like t25: bound for every pass from
			// the march to the composite (CompositeM's own-ray taps march too), only while a strength is in use.
			ID3D11ShaderResourceView* savedStylized[2]{};
			const bool stylizedBound = rc.handP[2] > 0.0f || rc.handP[3] > 0.0f;
			if (stylizedBound) {
				a_ctx->PSGetShaderResources(26, 2, savedStylized);
				ID3D11ShaderResourceView* styIn[2]{ g_stylized.MaskSrv(), g_stylized.LutSrv() };
				a_ctx->PSSetShaderResources(26, 2, styIn);
			}

			// AutoBench: each pass timed on its own while a cycle runs (in VR, eye 0 only so each frame yields one per-pass sample)
			const bool passTimed = timed && g_benchActive && eyeIdx == 0;
			// 1. march into the reduced-resolution target (no depth buffer bound, depth is read as a texture)
			if (passTimed) g_passTimer[0].Begin(a_ctx, g_benchTag);
			a_ctx->OMSetRenderTargets(1, &g_lowRtv, nullptr);
			a_ctx->OMSetDepthStencilState(g_depthOff, 0);
			a_ctx->OMSetBlendState(nullptr, blendFactor, 0xFFFFFFFF);
			a_ctx->RSSetState(g_raster);
			const D3D11_VIEWPORT lowVp{ 0.0f, 0.0f, static_cast<float>(lowW), static_cast<float>(lowH), 0.0f, 1.0f };
			a_ctx->RSSetViewports(1, &lowVp);
			a_ctx->IASetInputLayout(nullptr);
			a_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			a_ctx->GSSetShader(nullptr, nullptr, 0);
			a_ctx->HSSetShader(nullptr, nullptr, 0);
			a_ctx->DSSetShader(nullptr, nullptr, 0);
			a_ctx->VSSetShader(g_rayVs, nullptr, 0);
			a_ctx->PSSetShader(g_rayMarch[indoor], nullptr, 0);
			a_ctx->PSSetConstantBuffers(0, 1, &g_rayCb);
			// The game's D3D objects are typed as CommonLib's REX::W32 mirrors of the D3D11 interfaces (the same COM objects).
			auto* const depthSrv = reinterpret_cast<ID3D11ShaderResourceView*>(a_depth.depthSRV);
			auto* const mainSrv = reinterpret_cast<ID3D11ShaderResourceView*>(a_main.SRV);
			auto* const mainRtv = reinterpret_cast<ID3D11RenderTargetView*>(a_main.RTV);
			ID3D11ShaderResourceView* marchIn[2]{ depthSrv, WindField::ColumnSrv() };
			ID3D11ShaderResourceView* upperIn = WindField::UpperSrv();
			a_ctx->PSSetShaderResources(0, 2, marchIn);
			a_ctx->PSSetShaderResources(4, 1, &upperIn);
			a_ctx->PSSetSamplers(0, 1, &g_linear);
			a_ctx->Draw(3, 0);
			a_ctx->PSSetShaderResources(0, 3, none);
			a_ctx->PSSetShaderResources(4, 1, none);
			if (passTimed) {
				g_passTimer[0].End(a_ctx);
				g_passTimer[1].Begin(a_ctx, g_benchTag);
			}
			// 1a. [Render] TemporalBlend: blend the march with last frame's into the other history target (kTemporalPS); the
			// history keeps the unblurred result, so the blur below is not fed back into it
			ID3D11ShaderResourceView* marchOut = g_lowSrv;
			if (temporalOn) {
				const int next = 1 - g_histLast[eyeIdx];
				ID3D11ShaderResourceView* histIn[2]{ g_lowSrv, rc.prevPos[3] > 0.5f ? g_histSrv[eyeIdx][g_histLast[eyeIdx]] : nullptr };
				a_ctx->OMSetRenderTargets(1, &g_histRtv[eyeIdx][next], nullptr);
				a_ctx->PSSetShader(g_rayTemporal, nullptr, 0);
				a_ctx->PSSetShaderResources(0, 1, &depthSrv);
				a_ctx->PSSetShaderResources(2, 2, histIn);
				a_ctx->Draw(3, 0);
				a_ctx->PSSetShaderResources(0, 3, none);
				a_ctx->PSSetShaderResources(3, 1, none);
				g_histLast[eyeIdx] = next;
				g_histValid[eyeIdx] = true;
				g_histFrame[eyeIdx] = g_frame;
				marchOut = g_histSrv[eyeIdx][next];
			} else {
				g_histValid[eyeIdx] = false;
			}
			if (passTimed) {
				g_passTimer[1].End(a_ctx);
				g_passTimer[2].Begin(a_ctx, g_benchTag);
			}
			// Each following pass binds its own output before reading the preceding output as an SRV.
			// No intermediate g_lowRtv rebind is needed (RunProbe also unbinds OM first).
			// 1b. [Render] FogBlurRadius: blur the march result into its own target; the composite reads that one
			const bool blurred = BlurRadiusInUse() > 0 && EnsureBlur(a_device, lowW, lowH);
			if (blurred) {
				a_ctx->OMSetRenderTargets(1, &g_blurRtv, nullptr);
				a_ctx->PSSetShader(g_rayBlur, nullptr, 0);
				a_ctx->PSSetShaderResources(2, 1, &marchOut);
				a_ctx->Draw(3, 0);
				a_ctx->PSSetShaderResources(2, 1, none);
				marchOut = g_blurSrv;
			}
			if (passTimed) {
				g_passTimer[2].End(a_ctx);
				g_passTimer[4].Begin(a_ctx, g_benchTag);
			}
			// 1c. [Render] LocalLightHalfRes: the lights' glow per march texel, from the texture the composite reads (kGlowPS)
			if (g_glowThisFrame) {
				++g_glowFrames;
				a_ctx->OMSetRenderTargets(1, &g_glowRtv, nullptr);
				a_ctx->PSSetShader(g_rayGlow[indoor], nullptr, 0);
				ID3D11ShaderResourceView* glowIn[3]{ depthSrv, WindField::ColumnSrv(), marchOut };
				a_ctx->PSSetShaderResources(0, 3, glowIn);
				a_ctx->PSSetShaderResources(4, 1, &upperIn);
				a_ctx->Draw(3, 0);
				a_ctx->PSSetShaderResources(0, 3, none);
				a_ctx->PSSetShaderResources(4, 1, none);
			}
			if (passTimed) {
				g_passTimer[4].End(a_ctx);
				g_passTimer[5].Begin(a_ctx, g_benchTag);
			}
			// 1d. [Render] FarFogHalfRes: far layer + far pools per march texel (MRT: RT0 premul RGB+A, RT1 SunShadow lit)
			if (g_farThisFrame) {
				++g_farFrames;
				ID3D11RenderTargetView* farRtvs[2]{ g_farRtv, g_farLitRtv };
				a_ctx->OMSetRenderTargets(2, farRtvs, nullptr);
				a_ctx->PSSetShader(g_rayFar, nullptr, 0);
				a_ctx->PSSetShaderResources(0, 1, &depthSrv);
				ID3D11ShaderResourceView* farIn[2]{ rc.poolFar[0] > 0.0f ? g_coarseSrv : nullptr, landSrv };
				a_ctx->PSSetShaderResources(5, 2, farIn);
				a_ctx->Draw(3, 0);
				a_ctx->PSSetShaderResources(0, 1, none);
				a_ctx->PSSetShaderResources(5, 2, none);
			}
			if (passTimed) g_passTimer[5].End(a_ctx);
			if (cover) {
				// GrassCover: the continuation at the march's resolution, then the ground-like flags at full resolution
				a_ctx->OMSetRenderTargets(1, &g_coverRtv, nullptr);
				a_ctx->PSSetShader(g_coverPs, nullptr, 0);
				a_ctx->PSSetShaderResources(0, 2, marchIn);
				a_ctx->PSSetShaderResources(4, 1, &upperIn);
				a_ctx->Draw(3, 0);
				const D3D11_VIEWPORT flagVp{ 0.0f, 0.0f, static_cast<float>(fullW), static_cast<float>(fullH), 0.0f, 1.0f };
				a_ctx->OMSetRenderTargets(1, &g_flagRtv, nullptr);
				a_ctx->RSSetViewports(1, &flagVp);
				a_ctx->PSSetShader(g_coverFlagPs, nullptr, 0);
				a_ctx->Draw(3, 0);
				a_ctx->PSSetShaderResources(0, 3, none);
				a_ctx->PSSetShaderResources(4, 1, none);
			}
			bool probeOk = false;
			if (probeSlot >= 0) {
				probeOk = RunProbe(a_ctx, 0.0f, depthSrv, mainSrv, landSrv, marchOut, lightMaskBound, sideBitsBound, carryBound, cascadeBound, stylizedBound);   // the march the composite reads
			}

			// 2. composite onto the scene at full resolution
			if (passTimed) g_passTimer[3].Begin(a_ctx, g_benchTag);
			// CompositeSplit: two passes only where they give the one pass's picture (design_split.md 2026-11-22): the light
			// pass compiles out OwnRayTaps, ThinFogStart's and GrassCover's paths, DebugView and the per-pixel glow, so each of
			// them, as uploaded this frame, must be off, and the lights' glow must come from the half-res pass (or be off)
			const bool split = Settings::compositeSplit != 0 && !(rc.tune[0] > 0.0f) && rc.fog[3] < 0.5f && !(rc.lowRes[3] > 0.0f) &&
			                   !(rc.colorLow[3] > 0.0f) && (rc.lightInfo[0] <= 0.5f || rc.lightInfo[3] > 0.5f) && EnsureSplit(a_device, mainRtv);
			if (split && !g_splitLogged) {
				g_splitLogged = true;
				logger::info("CompositeSplit: the composite runs in two passes (pixels with matching taps, then the rest)");
			}
			a_ctx->OMSetRenderTargets(1, &mainRtv, split ? g_splitDsv : nullptr);
			if (split) {
				a_ctx->ClearDepthStencilView(g_splitDsv, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);
				a_ctx->OMSetDepthStencilState(g_splitMark, 1);
			}
			a_ctx->OMSetBlendState(g_blend, blendFactor, 0xFFFFFFFF);
			a_ctx->RSSetViewports(1, &a_vp);
			a_ctx->PSSetShader(split ? (g_farThisFrame ? g_splitPsAFar[indoor] : g_splitPsA[indoor]) : g_rayComposite[indoor], nullptr, 0);
			ID3D11ShaderResourceView* compIn[3]{ depthSrv, WindField::ColumnSrv(), marchOut };
			// t4 tall layer, t5 far pools, t6 land table, t7 relief (CompositeOut; read only with ReliefGain > 0)
			ID3D11ShaderResourceView* compUpper[4]{ upperIn, rc.poolFar[0] > 0.0f ? g_coarseSrv : nullptr, landSrv, WindField::ReliefSrv() };
			a_ctx->PSSetShaderResources(0, 3, compIn);
			a_ctx->PSSetShaderResources(4, 4, compUpper);
			// GrassCover's t8, t9 (StateGuard keeps t0..t7 only, so the game's views there are put back here)
			ID3D11ShaderResourceView* savedGlow = nullptr;
			if (g_glowThisFrame) {
				a_ctx->PSGetShaderResources(17, 1, &savedGlow);
				a_ctx->PSSetShaderResources(17, 1, &g_glowSrv);
			}
			ID3D11ShaderResourceView* savedFar[2]{};
			if (g_farThisFrame) {
				a_ctx->PSGetShaderResources(19, 2, savedFar);
				ID3D11ShaderResourceView* farSrvs[2]{ g_farSrv, g_farLitSrv };
				a_ctx->PSSetShaderResources(19, 2, farSrvs);
			}
			ID3D11ShaderResourceView* savedCover[2]{};
			if (cover) {
				a_ctx->PSGetShaderResources(8, 2, savedCover);
				ID3D11ShaderResourceView* coverIn[2]{ g_coverSrv, g_flagSrv };
				a_ctx->PSSetShaderResources(8, 2, coverIn);
			}
			a_ctx->Draw(3, 0);
			if (split) {
				++g_splitFrames;
				// the full pass, only where the light pass left the stencil at 0 (no tap matched)
				a_ctx->OMSetDepthStencilState(g_splitTest, 0);
				a_ctx->PSSetShader(g_splitPsB[indoor], nullptr, 0);
				a_ctx->Draw(3, 0);
				a_ctx->OMSetRenderTargets(1, &mainRtv, nullptr);   // the count below, and anything after, without our target
				a_ctx->OMSetDepthStencilState(g_depthOff, 0);
			}
			if (passTimed) g_passTimer[3].End(a_ctx);
			// AutoBench: count the no-match pixels of this frame (one frame a slot per cycle; writes nothing)
			if (g_noMatchNow > 0 && EnsureNoMatch(a_device)) {
				const int slot = g_noMatchNow - 1;
				a_ctx->OMSetBlendState(g_noWriteBlend, blendFactor, 0xFFFFFFFF);
				a_ctx->PSSetShader(g_noMatchPs, nullptr, 0);
				a_ctx->Begin(g_noMatchQuery[slot]);
				a_ctx->Draw(3, 0);
				a_ctx->End(g_noMatchQuery[slot]);
				a_ctx->OMSetBlendState(g_blend, blendFactor, 0xFFFFFFFF);
				g_noMatchPending[slot] = true;
				g_noMatchTotal[slot] = static_cast<std::uint64_t>(a_vp.Width) * static_cast<std::uint64_t>(a_vp.Height);
			}
			g_noMatchNow = 0;
			for (int s = 0; s < 2; ++s) {   // a result a few frames later, never waited for
				UINT64 n = 0;
				if (g_noMatchPending[s] && a_ctx->GetData(g_noMatchQuery[s], &n, sizeof(n), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
					g_noMatchPending[s] = false;
					g_noMatchCount[s] = static_cast<std::int64_t>(n);
				}
			}
			a_ctx->PSSetShaderResources(0, 3, none);
			a_ctx->PSSetShaderResources(4, 4, none);
			if (g_glowThisFrame) {
				a_ctx->PSSetShaderResources(17, 1, &savedGlow);
				SafeRelease(savedGlow);
			}
			if (g_farThisFrame) {
				a_ctx->PSSetShaderResources(19, 2, savedFar);
				SafeRelease(savedFar[0]);
				SafeRelease(savedFar[1]);
			}
			if (cover) {
				a_ctx->PSSetShaderResources(8, 2, savedCover);
				SafeRelease(savedCover[0]);
				SafeRelease(savedCover[1]);
			}
			if (sunBound) {
				a_ctx->PSSetShaderResources(12, 1, &savedSun);
				SafeRelease(savedSun);
			}
			if (shadowBound) {
				a_ctx->PSSetShaderResources(13, 1, &savedShadow);
				a_ctx->PSSetSamplers(1, 1, &savedCmp);
				SafeRelease(savedShadow);
				SafeRelease(savedCmp);
			}
			if (fluffBound) {
				a_ctx->PSSetShaderResources(14, 3, savedFluff);
				a_ctx->PSSetSamplers(2, 1, &savedWrap);
				for (auto*& p : savedFluff) SafeRelease(p);
				SafeRelease(savedWrap);
			}
			if (corrBound) {
				a_ctx->PSSetShaderResources(18, 1, &savedCorr);
				SafeRelease(savedCorr);
			}
			if (lightMaskBound) {
				a_ctx->PSSetShaderResources(21, 1, &savedLightMask);
				SafeRelease(savedLightMask);
			}
			if (flowGradBound) {
				a_ctx->PSSetShaderResources(22, 1, &savedFlowGrad);
				SafeRelease(savedFlowGrad);
			}
			if (sideBitsBound) {
				a_ctx->PSSetShaderResources(23, 1, &savedSideBits);
				SafeRelease(savedSideBits);
			}
			if (carryBound) {
				a_ctx->PSSetShaderResources(24, 1, &savedCarry);
				SafeRelease(savedCarry);
			}
			if (cascadeBound) {
				a_ctx->PSSetShaderResources(25, 1, &savedCascade);
				SafeRelease(savedCascade);
			}
			if (stylizedBound) {
				a_ctx->PSSetShaderResources(26, 2, savedStylized);
				SafeRelease(savedStylized[0]);
				SafeRelease(savedStylized[1]);
			}
			if (probeSlot >= 0 && probeOk && RunProbe(a_ctx, 1.0f, depthSrv, mainSrv, landSrv, marchOut, lightMaskBound, sideBitsBound, carryBound, cascadeBound, stylizedBound)) {
				a_ctx->CopyResource(g_probeStaging[probeSlot], g_probeBuf);
				if (g_probeMeta[probeSlot].sweepStep >= 0) {
					g_sweep.probed = true;   // this step's probe is submitted
				}
				auto&      meta = g_probeMeta[probeSlot];
				const UINT presents = PresentCount();
				meta.pending = true;
				meta.id = ++g_probeId;
				g_stats.probeId = static_cast<std::uint64_t>(meta.id);
				meta.frame = g_frame;
				meta.framesSince = g_frame - g_probeLastFrame;
				meta.presentsSince = presents - g_probeLastPresents;
				meta.drawsSince = g_stats.draws - g_probeLastDraws;
				g_probeLastFrame = g_frame;
				g_probeLastPresents = presents;
				g_probeLastDraws = g_stats.draws;
				g_probeNext = (g_probeNext + 1) % kProbeRing;
			}

			if (timed && !a_sharedTimer) {
				g_timer.End(a_ctx);
				g_benchTimer.End(a_ctx);
			}
			return true;
		}
		// AutoBench ([Debug] AutoBench 1; 2026-11-21): what each costly feature costs in the user's own game, without the
		// user toggling anything. Every 5 minutes (the first 2 minutes after the fog is first drawn) one cycle: a baseline,
		// then each feature off in turn, then the baseline again, kBenchFrames drawn frames each; the first kBenchSettle
		// frames of a phase are dropped (the timestamp results arrive a few frames late), the rest averaged from separate
		// timers (g_benchTimer, g_benchWindTimer). The setting is restored at the end of its phase (unless the menu changed
		// it meanwhile). A feature already off is skipped. One "[Bench]" line per cycle. Render thread only.
		using BenchClock = std::chrono::steady_clock;
		// 2026-11-21: A (as set) and B (the phase's change) on alternating frames, the median of each (blocks of 40 frames one
		// after another drifted 0.5-0.8 ms: the laptop's clock and heat hit the later block), every pass timed on its own, and
		// a phase that changes two settings at once (the glow reads the fluff, so their costs overlap).
		struct BenchPhase
		{
			const char* name;
			float*      f;      // the setting changed in the B frames (and / or int i)
			int*        i;
			float       off;    // its value in the B frames
			bool        wind;   // its cost is in the wind step, not the fog draw
		};
		constexpr int    kBenchFrames = 72;   // a phase: kBenchSettle frames dropped, then 32 A and 32 B
		constexpr int    kBenchSettle = 8;
		constexpr int    kBenchDrain = 8;     // drawn frames after the last phase, for the last timer results
		constexpr double kBenchFirstS = 120.0;
		constexpr double kBenchPeriodS = 300.0;
		struct BenchState
		{
			int                    phase{ -1 };   // -1 idle
			int                    frame{ 0 };
			int                    drain{ 0 };    // > 0: waiting for the last results before the report
			float                  savedF{ 0.0f };
			int                    savedI{ 0 };
			bool                   skipped{ false };
			std::uint64_t          lastDraws{ 0 };
			int                    idleFrames{ 0 };
			bool                   haveFirst{ false };
			std::uint32_t          cycle{ 0 };      // in the tag's upper half: results of a dropped cycle cannot enter the next
			std::uint64_t          glowFramesAtStart{ 0 };   // g_glowFrames when the cycle began
			std::uint64_t          farFramesAtStart{ 0 };    // g_farFrames when the cycle began
			std::uint64_t          splitFramesAtStart{ 0 };  // g_splitFrames when the cycle began
			float                  lastF{ 0.0f };   // what the bench last wrote: another value there means the user changed it
			int                    lastI{ 0 };
			BenchClock::time_point next{};
		};
		BenchState g_bench;

		std::vector<BenchPhase>& BenchPhases()
		{
			static std::vector<BenchPhase> phases{
				{ "noise floor (nothing changed)", nullptr, nullptr, 0.0f, false },
				{ "fluff off", &Settings::fluffAmount, nullptr, 0.0f, false },
				{ "local lights off", nullptr, &Settings::localLights, 0.0f, false },
				{ "fluff and local lights off", &Settings::fluffAmount, &Settings::localLights, 0.0f, false },
				{ "glow at full resolution", nullptr, &Settings::localLightHalfRes, 0.0f, false },
				{ "far fog at full resolution", nullptr, &Settings::farFogHalfRes, 0.0f, false },
				{ "18 steps", nullptr, &Settings::raymarchSteps, 18.0f, false },
				{ "edge tolerance 0.15", &Settings::edgeTolerance, nullptr, 0.15f, false },
				{ "composite split off", nullptr, &Settings::compositeSplit, 0.0f, false },
				// both at once: the one value 0.15 is written to the tolerance and, cast to int, 0 to CompositeSplit
				{ "edge tolerance 0.15 and split off", &Settings::edgeTolerance, &Settings::compositeSplit, 0.15f, false },
				{ "sky self-shade off", &Settings::skySelfShade, nullptr, 0.0f, false },
				{ "scene shadow off", &Settings::sceneShadow, nullptr, 0.0f, false },
				{ "tunnel noise off", &Settings::projectileTunnelNoise, nullptr, 0.0f, false },
				{ "air push off", &Settings::projectilePush, nullptr, 0.0f, true },
				{ "wind 10 pressure iterations", nullptr, &Settings::pressureIterations, 10.0f, true },
				// B frames skip the step, A frames step over both frames: the saving per frame is half the wind difference
				{ "wind every other frame (per frame: half the wind difference)", nullptr, &Settings::windStepEvery, 2.0f, true },
				{ "far layer off", &g_benchNoFar, nullptr, 1.0f, false },
				{ "far pools off", &g_benchNoPools, nullptr, 1.0f, false },
				{ "detail noise off", &g_benchNoDetail, nullptr, 1.0f, false },
				{ "early stop off", &g_benchNoStop, nullptr, 1.0f, false },
				{ "churn read off", &g_benchNoChurn, nullptr, 1.0f, false },
				// roxorvic fog-v3 port (2026-11-27): what each switch costs when turned on (B frames on, A frames as set)
				{ "flow noise on", nullptr, &Settings::flowNoise, 1.0f, false },
				{ "top clumps on", nullptr, &Settings::topClumps, 1.0f, false },
				{ "billow shade 0.15", &Settings::billowShade, nullptr, 0.15f, false },
			};
			return phases;
		}

		// The phase's settings for the coming frame: a_b = the B frame (changed), else as they were when the phase began.
		void BenchApply(const BenchPhase& a_p, bool a_b)
		{
			if (g_bench.skipped) return;   // a skipped phase writes nothing
			if (a_p.f) g_bench.lastF = *a_p.f = a_b ? a_p.off : g_bench.savedF;
			if (a_p.i) g_bench.lastI = *a_p.i = a_b ? static_cast<int>(a_p.off) : g_bench.savedI;
		}

		// True when a setting of the phase no longer holds what the bench wrote (the menu, the ini reload): the user's value
		// stays, the cycle ends (Codex 2026-11-21: the next frame wrote the bench's value over it).
		bool BenchChangedByUser(const BenchPhase& a_p)
		{
			if (g_bench.skipped) return false;
			return (a_p.f && *a_p.f != g_bench.lastF) || (a_p.i && *a_p.i != g_bench.lastI);
		}

		std::uint32_t BenchTagOf(std::size_t a_phase, bool a_b) { return (g_bench.cycle << 16) | static_cast<std::uint32_t>(a_phase * 2 + (a_b ? 1 : 0)); }

		void BenchEnd(BenchClock::time_point a_now)
		{
			for (auto& v : g_benchSamples) v.clear();
			g_bench.phase = -1;
			g_bench.drain = 0;
			g_benchActive = false;
			g_benchTag = kBenchNoTag;
			g_bench.next = a_now + std::chrono::duration_cast<BenchClock::duration>(std::chrono::duration<double>(kBenchPeriodS));
		}

		void BenchStartPhase(int a_phase)
		{
			auto& p = BenchPhases()[a_phase];
			g_bench.phase = a_phase;
			g_bench.frame = 0;
			g_bench.savedF = g_bench.lastF = p.f ? *p.f : 0.0f;
			g_bench.savedI = g_bench.lastI = p.i ? *p.i : 0;
			// nothing to compare when every setting of the phase already has its B value
			g_bench.skipped = (p.f || p.i) && (!p.f || *p.f == p.off) && (!p.i || *p.i == static_cast<int>(p.off));
			if (p.i == &Settings::localLightHalfRes && g_glowFrames == g_bench.glowFramesAtStart) {
				g_bench.skipped = true;   // the half-resolution pass has not run since the cycle began: nothing to compare
			}
			if (p.i == &Settings::farFogHalfRes && g_farFrames == g_bench.farFramesAtStart) {
				g_bench.skipped = true;
			}
			if (p.i == &Settings::compositeSplit && !p.f && g_splitFrames == g_bench.splitFramesAtStart) {
				g_bench.skipped = true;   // the gate kept the one pass since the cycle began (reviewer 2026-11-22)
			}
			g_benchTag = kBenchNoTag;
		}

		double BenchMedian(const std::vector<GpuTimer::Sample>& a_samples, std::uint32_t a_tag, std::size_t& a_n)
		{
			std::vector<double> v;
			for (const auto& s : a_samples) {
				if (s.tag == a_tag) v.push_back(s.ms);
			}
			a_n = v.size();
			if (v.empty()) return 0.0;
			std::sort(v.begin(), v.end());
			return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
		}

		void BenchReport()
		{
			static constexpr const char* kNames[8]{ "fog draw", "wind", "march", "temporal", "blur", "composite", "glow pass", "far pass" };
			const auto& phases = BenchPhases();
			const auto  tag0 = BenchTagOf(0, false);
			std::size_t n[8]{};
			double      m[8]{};
			for (int k = 0; k < 8; ++k) m[k] = BenchMedian(g_benchSamples[k], tag0, n[k]);
			if (n[0] == 0) {
				logger::info("[Bench] fog draw ms: no samples (the GPU timers gave nothing); nothing measured");
			} else {
				logger::info("[Bench] fog draw ms, everything on, no temporal history during the measurement (medians; {} frames): fog draw {:.3f}, of it march {:.3f}, "
							 "temporal {:.3f}, blur {:.3f}, glow pass {:.3f}, far pass {:.3f}, composite {:.3f} ({} / {} / {} / {} / {} / {} frames); wind step {:.3f} ({} frames)",
					n[0], m[0], m[2], m[3], m[4], m[6], m[7], m[5], n[2], n[3], n[4], n[6], n[7], n[5], m[1], n[1]);
			}
			for (int s = 0; s < 2; ++s) {
				static constexpr const char* kSlot[2]{ "as set", "edge tolerance 0.15" };
				if (g_noMatchCount[s] < 0 || g_noMatchTotal[s] == 0) {
					logger::info("[Bench] no-match pixels ({}): not counted", kSlot[s]);
				} else {
					logger::info("[Bench] no-match pixels ({}): {} of {} ({:.2f} %): they march their own ray and compute their own glow in the composite",
						kSlot[s], g_noMatchCount[s], g_noMatchTotal[s], 100.0 * static_cast<double>(g_noMatchCount[s]) / static_cast<double>(g_noMatchTotal[s]));
				}
			}
			for (std::size_t p = 0; p < phases.size(); ++p) {
				const auto  tagA = BenchTagOf(p, false), tagB = BenchTagOf(p, true);
				std::size_t nA = 0, nB = 0;
				const double a0 = BenchMedian(g_benchSamples[0], tagA, nA), b0 = BenchMedian(g_benchSamples[0], tagB, nB);
				if (nA == 0 || nB == 0) {
					logger::info("[Bench] {}: not measured (already at that value, or no samples: {} and {} frames)", phases[p].name, nA, nB);
					continue;
				}
				std::string parts;
				for (int k = 1; k < 8; ++k) {
					std::size_t na = 0, nb = 0;
					const double a = BenchMedian(g_benchSamples[k], tagA, na), b = BenchMedian(g_benchSamples[k], tagB, nb);
					if (na && nb) parts += std::format(" | {} {:+.3f}", kNames[k], b - a);
				}
				logger::info("[Bench] {}: fog draw {:.3f} -> {:.3f} ms ({:+.3f}; {} and {} frames){}", phases[p].name, a0, b0, b0 - a0, nA, nB, parts);
			}
		}

		void BenchTick()
		{
			g_noMatchNow = 0;   // a count is booked for the coming frame only: one not drawn is dropped (Codex 2026-11-22)
			const auto now = BenchClock::now();
			const auto draws = g_stats.draws;
			const bool drew = draws != g_bench.lastDraws;
			g_bench.lastDraws = draws;
			auto& phases = BenchPhases();
			if (g_bench.drain > 0) {   // the phases are done: a few more frames bring the last results in
				if (drew && --g_bench.drain == 0) {
					BenchReport();
					BenchEnd(now);
				}
				return;
			}
			if (g_bench.phase < 0) {
				g_benchTag = kBenchNoTag;
				if (!Settings::autoBench || !drew) return;
				if (!g_bench.haveFirst) {
					g_bench.haveFirst = true;
					g_bench.next = now + std::chrono::duration_cast<BenchClock::duration>(std::chrono::duration<double>(kBenchFirstS));
					return;
				}
				if (now < g_bench.next) return;
				for (auto& v : g_benchSamples) v.clear();
				g_noMatchCount[0] = g_noMatchCount[1] = -1;
				g_noMatchPending[0] = g_noMatchPending[1] = false;   // a late result of the last cycle must not land in this one (Neon 2026-11-22)
				g_noMatchTotal[0] = g_noMatchTotal[1] = 0;
				g_bench.idleFrames = 0;
				g_bench.cycle = (g_bench.cycle + 1) & 0x7FFFu;
				logger::info("[Bench] cycle {} starts: {} phases, the settings change every frame until the report", g_bench.cycle, BenchPhases().size());
				g_bench.glowFramesAtStart = g_glowFrames;
				g_bench.farFramesAtStart = g_farFrames;
				g_bench.splitFramesAtStart = g_splitFrames;
				g_benchActive = true;
				BenchStartPhase(0);
				return;
			}
			auto& p = phases[g_bench.phase];
			if (!Settings::autoBench) {   // switched off while a cycle runs: the settings back, the cycle ends
				BenchApply(p, false);
				BenchEnd(now);
				return;
			}
			if (g_bench.skipped) {   // nothing to compare in this phase: straight to the next
				g_bench.frame = kBenchFrames;
			}
			if (BenchChangedByUser(p)) {
				// the user's value stays; a second setting of the phase the user did not touch gets its own back (Codex and
				// reviewer 2026-11-22: "edge tolerance 0.06 and split off" left the tolerance at 0.06 when only the split was changed)
				if (!g_bench.skipped) {
					if (p.f && *p.f == g_bench.lastF) *p.f = g_bench.savedF;
					if (p.i && *p.i == g_bench.lastI) *p.i = g_bench.savedI;
				}
				logger::info("[Bench] cycle dropped at '{}': the setting was changed meanwhile (kept as it is now)", p.name);
				BenchEnd(now);
				return;
			}
			if (!drew) {
				// no fog drawn (a menu, a load, indoors): give the settings back and drop the cycle after a while
				BenchApply(p, false);
				g_benchTag = kBenchNoTag;
				if (++g_bench.idleFrames > 30) {
					logger::info("[Bench] cycle dropped at '{}': the fog was not drawn for 30 frames", p.name);
					BenchEnd(now);
				}
				return;
			}
			g_bench.idleFrames = 0;
			++g_bench.frame;
			if (g_bench.frame < kBenchFrames) {
				// the coming frame: A or B in turn once the settle frames are over
				const bool counted = g_bench.frame >= kBenchSettle && !g_bench.skipped;
				const bool isB = counted && ((g_bench.frame - kBenchSettle) & 1) == 1;
				BenchApply(p, isB);
				if (g_bench.phase == 0 && g_bench.frame == kBenchSettle) {
					g_noMatchNow = 1;   // the baseline's first A frame
				} else if (p.f == &Settings::edgeTolerance && !p.i && g_bench.frame == kBenchSettle + 1) {
					g_noMatchNow = 2;   // the first B frame of "edge tolerance 0.15"
				}
				g_benchTag = counted ? BenchTagOf(static_cast<std::size_t>(g_bench.phase), isB) : kBenchNoTag;
				return;
			}
			BenchApply(p, false);   // the phase is over: its settings as they were
			g_benchTag = kBenchNoTag;
			if (g_bench.phase + 1 < static_cast<int>(phases.size())) {
				BenchStartPhase(g_bench.phase + 1);
				return;
			}
			g_bench.phase = -1;
			g_bench.drain = kBenchDrain;
		}

	}

	void RequestProbe() { g_probeRequested = true; }

	// The camera part of the frame constants for one eye of Skyrim VR (the left eye and SE/AE fill theirs in Draw):
	// viewProj as MatrixMode picks it, the eye's position, the projection's depth and vertical FOV terms.
	static void EyeCamera(FrameParams& a_cb, const RE::BSGraphics::ViewData& a_view, const RE::NiPoint3& a_adjust)
	{
		const float* v = reinterpret_cast<const float*>(&a_view.viewMat);
		const float* pr = reinterpret_cast<const float*>(&a_view.projMat);
		float        product[16]{};
		for (int r = 0; r < 4; ++r) {
			for (int c = 0; c < 4; ++c) {
				for (int k = 0; k < 4; ++k) {
					product[r * 4 + c] += v[r * 4 + k] * pr[k * 4 + c];
				}
			}
		}
		const float* chosen = Settings::matrixMode == 0 ? reinterpret_cast<const float*>(&a_view.viewProjMat)
		                    : Settings::matrixMode == 2 ? reinterpret_cast<const float*>(&a_view.viewProjMatrixUnjittered)
		                                                : product;
		std::memcpy(a_cb.viewProj, chosen, sizeof(a_cb.viewProj));
		a_cb.posAdjust[0] = a_adjust.x;
		a_cb.posAdjust[1] = a_adjust.y;
		a_cb.posAdjust[2] = a_adjust.z;
		a_cb.depthParams[0] = pr[10];
		a_cb.depthParams[1] = pr[14];
		a_cb.depthParams[2] = pr[5];   // _22 = 1 / tan(fovY / 2): the far layer's pixel angle
	}

	void NextFrame()
	{
		++g_frame;
		g_glowThisFrame = false;   // set again by this frame's draw, if it makes the glow
		BenchTick();   // [Debug] AutoBench
		g_probeRequested = false;   // a request not served by this frame's draw is dropped
		// The player-view function only renders the main camera, so remember its projection here; draw calls
		// from other accumulators (menus, UI 3D) carry other cameras and are rejected against it.
		if (auto* shadowState = RE::BSGraphics::RendererShadowState::GetSingleton()) {
			const auto& view = ShadowData(shadowState).cameraData.getEye();
			const float* p = reinterpret_cast<const float*>(&view.projMat);
			g_mainNear43 = p[14];
			g_haveMainCamera = true;
		}
	}

	SceneRatios ReadSceneRatios()
	{
		SceneRatios out;
		auto*       state = RE::BSGraphics::State::GetSingleton();
		if (!state) {
			return out;
		}
		const auto* base = reinterpret_cast<const std::byte*>(state);
		auto&       data = state->GetRuntimeData();
		out.expectedOffset = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(&data.dynamicResolutionWidthRatio) - base);
		// The layout does not change while the game runs: keep the first place the table was found. Until then look
		// again on every call (the table may not be filled yet). The reads stay inside RUNTIME_DATA on the layouts
		// CommonLib describes (static_assert below); only the render thread calls this, so the statics need no lock.
		constexpr auto kBefore = static_cast<std::size_t>(SceneRatio::kSearch + SceneRatio::kRowBytes);
		constexpr auto kAfter = static_cast<std::size_t>(SceneRatio::kSearch + 8);
		static_assert(offsetof(RE::BSGraphics::State::RUNTIME_DATA, dynamicResolutionWidthRatio) >= kBefore &&
		              offsetof(RE::BSGraphics::State::RUNTIME_DATA, dynamicResolutionWidthRatio) + kAfter <= sizeof(RE::BSGraphics::State::RUNTIME_DATA));
		static std::optional<std::size_t> s_found;
		static bool                       s_loggedMissing = false;
		const auto                        r = SceneRatio::Resolve(base, out.expectedOffset, s_found);
		if (r.found && !s_found) {
			s_found = r.offset;
			logger::info("dynamic resolution ratios found after the TAA table at State+0x{:X} (CommonLib's offset 0x{:X}, {:+d} bytes)",
				r.offset, out.expectedOffset, static_cast<std::ptrdiff_t>(r.offset) - static_cast<std::ptrdiff_t>(out.expectedOffset));
		} else if (!r.found && !s_loggedMissing) {
			s_loggedMissing = true;
			// The floats searched, for the next report: the table's base-3 row should be among them.
			constexpr std::size_t kFloats = (kBefore + kAfter) / 4;
			float                 around[kFloats];
			std::memcpy(around, base + out.expectedOffset - kBefore, sizeof(around));
			std::string floats;
			for (const float f : around) {
				floats += std::format(" {:.4f}", f);
			}
			logger::warn("dynamic resolution ratios: the TAA table was not found within {} bytes of State+0x{:X} (yet; still looking each "
						 "frame), reading there meanwhile. Floats from State+0x{:X}:{}",
				SceneRatio::kSearch, out.expectedOffset, out.expectedOffset - kBefore, floats);
		}
		out.tableFound = r.found;
		out.usedOffset = r.offset;
		out.width = r.width;
		out.height = r.height;
		return out;
	}

	void Draw(const char* a_stage, bool a_ownTarget, int a_site)
	{
		const ProbeRequestScope probeRequest;
		CpuScope cpuDraw{ g_cpuDraw, Settings::profiler };
		++g_stats.calls;
		if (Settings::ReloadIfChanged()) {
			g_histValid[0] = g_histValid[1] = false;   // the history's brightness may mean something else now (SunShadow on / off; Codex design review 2026-11-17)
			g_logCamera = true;
			g_placeForce = true;
			GameFog::RequestApply(Settings::gameFogScale);
			WeatherFog::RequestBuild();
			g_regionIni.clear();   // [Worldspaces] may have changed: read it and look the rule up again
			g_regionIniRead = false;
			g_regionKnown = false;
			g_geoIni.clear();      // [Regions] likewise
			g_geoIniRead = false;
			g_geoKnown = false;
		}
		if (!Settings::enable || Settings::probe != 2) {
			AbortSweep(Settings::enable ? "Probe is no longer 2" : "fog switched off");
		}
		if (!Settings::enable) {
			IndoorField::NotifyNotRendered();
			return;
		}
		auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
		auto* shadowState = RE::BSGraphics::RendererShadowState::GetSingleton();
		auto* player = RE::PlayerCharacter::GetSingleton();
		if (!renderer || !shadowState || !player) {
			++g_stats.skipNotReady;
			return;
		}
		auto* device = reinterpret_cast<ID3D11Device*>(renderer->GetRuntimeData().forwarder);
		auto* ctx = reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context);
		if (!device || !ctx || !Ready(device)) {
			++g_stats.skipNotReady;
			return;
		}
		if (g_probeCs) {
			CollectProbes(ctx);
		}

		// The scene is not always in kMAIN: the game's state cache names the target it is drawing into, and
		// Community Shaders picks its scene target the same way (CS Deferred.cpp:262, 317). Fixed kMAIN drew
		// into a buffer that never reached the screen (2026-11-06, DebugView=2 test).
		const auto& shadowRt = ShadowData(shadowState);
		const auto  rawRtIndex = static_cast<std::uint32_t>(shadowRt.renderTargets[0]);
		auto        rtIndex = rawRtIndex;
		if (rtIndex >= RE::RENDER_TARGET::kTOTAL) {
			rtIndex = RE::RENDER_TARGET::kMAIN;
		}
		// Depth is always the main depth: at some effects calls the game has the pre-water copy (index 7,
		// kPOST_ZPREPASS_COPY) selected, which does not contain the water surface (seen 2026-11-07).
		const auto dsIndex = static_cast<std::uint32_t>(RE::RENDER_TARGET_DEPTHSTENCIL::kMAIN);
		auto& main = renderer->GetRuntimeData().renderTargets[rtIndex];
		auto& depth = renderer->GetDepthStencilData().depthStencils[dsIndex];
		if (!main.RTV || !depth.views[0]) {
			++g_stats.skipNotReady;
			return;
		}

		// Draw only into the main view, never into reflections or cubemaps that pass through the same code.
		// The game binds targets lazily, so the D3D binding at a hook can still be the previous pass's; the state
		// cache's slot-0 target is what the game is drawing into now.
		if (rawRtIndex != static_cast<std::uint32_t>(RE::RENDER_TARGET::kMAIN)) {
			if (REL::Module::IsVR()) {
				// Skyrim VR has its own frame-buffer target (kVR_FRAMEBUFFER); say once which one was seen, so a
				// headset test shows whether this filter is what keeps the fog away.
				static bool s_logged = false;
				if (!s_logged) {
					s_logged = true;
					logger::info("VR: a draw call came with scene target index {} (kMAIN is {}); the fog is drawn only into kMAIN",
						rawRtIndex, static_cast<std::uint32_t>(RE::RENDER_TARGET::kMAIN));
				}
			}
			++g_stats.skipNotMainTarget;
			return;
		}
		if (rtIndex != g_stats.rtIndex) {
			REX::W32::D3D11_TEXTURE2D_DESC td{};
			if (main.texture) main.texture->GetDesc(&td);
			// the format decides whether LocalGlowFog's G / a survives the blend over 1 (a float target) or is clipped (UNORM)
			logger::info("scene target index {} (kMAIN is {}), depth index {}, format {} (DXGI_FORMAT)", rtIndex,
				static_cast<std::uint32_t>(RE::RENDER_TARGET::kMAIN), dsIndex, static_cast<int>(td.format));
			g_stats.rtIndex = rtIndex;
			g_stats.dsIndex = dsIndex;
		}
		(void)a_ownTarget;

		// Once per frame; the frame number comes from the player-view hook (FogRenderer::NextFrame).
		if (g_drawnFrame == g_frame) {
			++g_stats.duplicates;
			return;
		}

		// Main camera only: near the player and with the projection the player view used this frame.
		{
			const auto& view = ShadowData(shadowState).cameraData.getEye();
			const auto& adjust = ShadowData(shadowState).posAdjust.getEye();
			const auto  pp = player->GetPosition();
			const float dx = adjust.x - pp.x;
			const float dy = adjust.y - pp.y;
			const float dz = adjust.z - pp.z;
			const float near43 = reinterpret_cast<const float*>(&view.projMat)[14];
			const bool  nearPlayer = dx * dx + dy * dy + dz * dz < kMainCameraMaxDistance * kMainCameraMaxDistance;
			const bool  sameProj = g_haveMainCamera && std::fabs(near43 - g_mainNear43) <= 0.01f * std::fabs(g_mainNear43) + 1e-4f;
			// Projection is not compared: the water pass in the player view uses a different near plane (35.4)
			// than the world effects (15.0), seen 2026-11-07. Menu / UI 3D cameras sit far from the player.
			(void)sameProj;
			if (Settings::cameraFilter && !nearPlayer) {
				++g_stats.skipOtherCamera;
				// Say why, at most every 3 s, so a wrong filter shows up in the log.
				const auto now = std::chrono::steady_clock::now();
				if (kDiagLogs() && now - g_lastRejectLog > std::chrono::seconds(3)) {
					g_lastRejectLog = now;
					logger::info("skip non-main camera at site {}: distance {:.0f} (limit {:.0f}), near43 {:.4f} vs main {:.4f} (have main {}), frame {}",
						a_site, std::sqrt(dx * dx + dy * dy + dz * dz), kMainCameraMaxDistance, near43, g_mainNear43, g_haveMainCamera, g_frame);
				}
				return;
			}
		}

		WeatherFog::WatchCsSettings();   // throttled internally; refresh CS compatibility indoors and with OutdoorEnable=0 too
		auto* cell = player->GetParentCell();
		auto* space = player->GetWorldspace();
		const bool isInterior = cell && cell->IsInteriorCell();
		if (isInterior != g_lastDrawInterior) {
			g_histValid[0] = g_histValid[1] = false;   // clear temporal history across indoor<->outdoor transitions (Claude review #6)
			if (!isInterior) {
				g_indoorFadeStart = {};
				g_indoorFadeCell = 0;
			}
			g_lastDrawInterior = isInterior;
		}
		IndoorDrawParams indoorDraw{};
		IndoorField::GridState indoorGrid{};
		if (isInterior) {
			if (IndoorProbe::Active()) IndoorProbe::AtDrawIndoors(a_stage, rawRtIndex, cell->GetFormID());   // [Debug] IndoorProbe
			FogSight::Clear();   // no outdoor detection lines indoors in 1a
			if (!InteriorGate::Active()) {
				IndoorField::NotifyNotRendered();
				++g_stats.skipNoWorld;
				return;
			}
			const auto gate = InteriorGate::Current();
			if (!gate.on || gate.cellFormId != cell->GetFormID() || !IndoorField::UploadIfReady(device, ctx, gate.entryGen)) {
				IndoorField::NotifyNotRendered();
				++g_stats.skipNoWorld;
				return;
			}
			indoorGrid = IndoorField::PeekState();   // acknowledged only after WindField::UpdateWithGrid succeeds (GPT review #1)
			if (!indoorGrid.ready || indoorGrid.resolution <= 0) {
				IndoorField::NotifyNotRendered();
				++g_stats.skipNotReady;
				return;
			}
			indoorDraw.active = true;
			indoorDraw.cell = cell;
			indoorDraw.kind = gate.kind;
			indoorDraw.resolution = indoorGrid.resolution;
			indoorDraw.minZ = indoorGrid.minZ;
			indoorDraw.maxZ = indoorGrid.maxZ;
			const auto& kindP = IndoorPresets::ForKind(gate.kind);
			const auto& styleP = IndoorPresets::ForStyle(Settings::interiorStyle);
			const auto  var = ComputeIndoorVariation(cell, gate.kind);
			indoorDraw.thickness = kindP.thickness * Settings::interiorHeightScale * var.heightScale;
			indoorDraw.densityVar = var.densityScale;
			indoorDraw.upperHeight = styleP.hasUpperHaze ? styleP.upperHazeHeight : 0.0f;
			const auto nowFade = std::chrono::steady_clock::now();
			const bool sameCellCulled = g_indoorFadeStart != std::chrono::steady_clock::time_point{} &&
			                            g_indoorFadeCell == cell->GetFormID() && IndoorField::HasCulledMist();
			if (indoorGrid.rebuilt || g_indoorFadeStart == std::chrono::steady_clock::time_point{} || g_indoorFadeCell != cell->GetFormID()) {
				if (!sameCellCulled) {
					g_indoorFadeStart = nowFade;
				}
				g_indoorFadeCell = cell->GetFormID();
				g_histValid[0] = g_histValid[1] = false;   // reset temporal history atomically with new indoor floor
			}
			const float elapsed = std::chrono::duration<float>(nowFade - g_indoorFadeStart).count();
			indoorDraw.fade = std::clamp(elapsed / 0.30f, 0.0f, 1.0f);
			cpuDraw.count = true;
		} else {
			if (!Settings::outdoorEnable || !cell || !space) {
				FogSight::Clear();
				++g_stats.skipNoWorld;
				return;
			}
			// Before the terrain work, so a worldspace set to off costs no height queries (reviewer 2026-11-11). Terrain::Update
			// resets itself when the worldspace it is given changes, so skipping it here leaves nothing stale.
			UpdateRegion(space);
			if (g_regionRule.kind == WorldspaceRules::Kind::kOff) {
				++g_stats.skipNoWorld;   // [Worldspaces] off: as a place with no world to draw into
				++g_stats.skipWorldspaceOff;
				return;
			}
			cpuDraw.count = true;
			const auto terrainStart = std::chrono::steady_clock::now();
			if (!Terrain::Update(player->GetPosition(), space)) {
				++g_stats.skipNoWorld;
				return;
			}

			if (Settings::placement && Settings::coarsePools) {
				Terrain::UpdateCoarse(player->GetPosition());   // wide-valley pools (a few cells a frame)
			}
			const auto csFogLand = WeatherFog::GetCsFogState();
			const bool farFogWanted = Settings::farFog && !(Settings::weatherCsAutoCompat && csFogLand.csLoaded && csFogLand.heightFogOn);
			if (farFogWanted) {
				Terrain::UpdateLand(player->GetPosition());     // the far layer's land table (up to 512 vertices a frame)
			}
			if (Settings::profiler) {
				g_cpuTerrain.Add(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - terrainStart).count());
			}
			const auto& grid = Terrain::GetGrid();
			{
				// Terrain state every 5 s: with no known ground the near field has no fog columns. Diagnosis only
				// (EnableSelfTest or EnableProfiler): five lines every 5 s is too much for a normal play session.
				const auto now = std::chrono::steady_clock::now();
				if (kDiagLogs() && now - g_lastTerrainLog > std::chrono::seconds(5)) {
					g_lastTerrainLog = now;
					const auto& ts = Terrain::GetStats();
					const auto  pp = player->GetPosition();
					const auto& ws = WindField::GetStats();
					logger::info("{}", WeatherFog::Describe());
					logger::info("{}", WindField::DescribeInput());
					{
						auto& j = g_jitterLog;
						logger::info("proj jitter (_31, _32): unpaused {} frames, {} changed, max |value| {:.6f}; paused {} frames, {} changed, max |value| {:.6f}",
							j.frames[0], j.changed[0], j.maxAbs[0], j.frames[1], j.changed[1], j.maxAbs[1]);
						j.frames[0] = j.frames[1] = j.changed[0] = j.changed[1] = 0;
						j.maxAbs[0] = j.maxAbs[1] = 0.0f;
					}
					logger::info("{}", DescribeConditions());
					// Only while the placement it was read from is the one in use: after a worldspace change or reset the
					// last summary describes another place until the next build is applied ("no summary yet" meanwhile).
					logger::info("{}", PlacementRules::DescribeShore(PlaceUsable() ? g_placeShore : PlacementRules::ShoreSummary{}, g_cond.cold, g_cond.wind));
					{
						const auto ch = Terrain::CoarseHeights();
						const auto cknown = std::count_if(ch.begin(), ch.end(), [](float h) { return Terrain::IsKnown(h); });
						const auto cfailed = std::count(ch.begin(), ch.end(), Terrain::kFailed);
						logger::info("coarse terrain: {} of {} cells known, {} failed; coarse pools {}", cknown, ch.size(), cfailed, CoarseUsable() ? "on" : "off");
						const auto lh = Terrain::LandHeights();
						const auto lknown = std::count_if(lh.begin(), lh.end(), [](float h) { return Terrain::IsKnown(h); });
						const auto lfailed = std::count(lh.begin(), lh.end(), Terrain::kFailed);
						logger::info("land table: {} of {} vertices known, {} failed; far layer table {}", lknown, lh.size(), lfailed,
							Settings::farFog && LandUsable() ? "on" : "off");
						logger::info("fog drift {:.2f} m/s; pool density {:.3f} (asked {:.3f}, weather x{:.2f})", WindField::DriftSpeed() / 70.0f, PoolDensityNow(),
							Settings::placePoolDensity * std::min(RadiationStrength(), 2.0f), g_weatherFactor);
					}
					logger::info("terrain: {} of {} cells unknown, {} queries, {} failed, origin ({:.0f}, {:.0f}) cell {:.0f}, player ({:.0f}, {:.0f}, {:.0f}), draws {}; wind steps {} shifts {} actors {} blasts {} impacts {} | ltex: sampled {} pending {} retries {} table {} (fail c/l/d/e/o/v {}/{}/{}/{}/{}/{})",
						ts.unknownCells, grid.size * grid.size, ts.queries, ts.failures, grid.originX, grid.originY, grid.cell, pp.x, pp.y, pp.z,
						g_stats.draws, ws.steps, ws.shifts, ws.lastActors, ws.lastBlasts, ws.impacts,
						ts.surfaceSampled, ts.surfacePending, ts.surfaceRetries, Terrain::TexTable().size(),
						ts.surfFailNoCell, ts.surfFailNoLand, ts.surfFailNoLoaded, ts.surfFailEmptyTex, ts.surfFailOob, ts.surfFailInvalid);
				}
			}
			if (!EnsureHeightTexture(device, grid.size)) {
				++g_stats.skipNotReady;
				return;
			}
			if (Terrain::Dirty()) {
				const auto heights = Terrain::Heights();
				ctx->UpdateSubresource(g_heightTex, 0, nullptr, heights.data(), static_cast<UINT>(grid.size * sizeof(float)), 0);
				++g_heightTexRev;
				Terrain::ClearDirty();
			}
			if (farFogWanted && EnsureLandTexture(device)) {
				UploadLand(ctx);
			}
		}

		D3D11_TEXTURE2D_DESC mainDesc{};
		if (main.texture) {
			reinterpret_cast<ID3D11Texture2D*>(main.texture)->GetDesc(&mainDesc);
		}

		D3D11_VIEWPORT vp{};
		if (a_ownTarget) {
			// Under dynamic resolution or an upscaler the scene covers only the top-left part of the target and is
			// enlarged later; drawing over the whole target put the fog of the upper-left view on the whole screen
			// (probe 2026-11-07: hook viewport 1280x800 on 2560x1600, scene depth only there). Scene area = target x
			// the game's dynamic-resolution ratios, which Community Shaders' upscaler also writes (CS Upscaling.cpp
			// 911-934). The viewport bound at the hook may be a previous pass's, so it is only compared and logged.
			// Limit: each area change recreates the low-res target (fine for fixed upscaler ratios; a per-frame
			// dynamic resolution would reallocate often; upgrade path: allocate the full size once).
			// The ratios are found after the TAA table, not at CommonLib's fixed offset (SceneRatio.h: on one user's
			// runtime that offset read 5/9 x 8/9 and drew the fog on 1911x1280 of a 3440x1440 screen).
			const auto  ratios = ReadSceneRatios();
			const float ratioW = ratios.width;
			const float ratioH = ratios.height;
			g_stats.ratioW = ratioW;
			g_stats.ratioH = ratioH;
			g_stats.ratioOffset = static_cast<std::uint32_t>(ratios.usedOffset);
			g_stats.ratioExpected = static_cast<std::uint32_t>(ratios.expectedOffset);
			g_stats.ratioTableFound = ratios.tableFound;
			const auto  texW = static_cast<float>(mainDesc.Width);
			const auto  texH = static_cast<float>(mainDesc.Height);
			const float areaW = std::max(1.0f, std::floor(texW * ratioW + 0.5f));
			const float areaH = std::max(1.0f, std::floor(texH * ratioH + 0.5f));
			vp = { 0.0f, 0.0f, areaW, areaH, 0.0f, 1.0f };

			// Log the area with its inputs when any of them changes, at most every 5 s.
			D3D11_VIEWPORT bound{};
			UINT           boundCount = 1;
			ctx->RSGetViewports(&boundCount, &bound);
			const std::array<float, 6> key{ areaW, areaH, texW, texH, boundCount ? bound.Width : 0.0f, boundCount ? bound.Height : 0.0f };
			static std::array<float, 6>                  s_lastKey{};
			static std::chrono::steady_clock::time_point s_lastLog{};
			static int                                   s_changes = 0;
			const auto                                   nowLog = std::chrono::steady_clock::now();
			if (key != s_lastKey) {
				++s_changes;
				if (kDiagLogs() && nowLog - s_lastLog >= std::chrono::seconds(5)) {
					logger::info("scene area {:.0f}x{:.0f} of a {:.0f}x{:.0f} target (dynamic resolution ratios {:.4f} x {:.4f}; viewport bound at the hook {:.0f}x{:.0f}{}; {} change(s) since the last line)",
						areaW, areaH, texW, texH, ratioW, ratioH, key[4], key[5],
						(key[4] == areaW && key[5] == areaH) ? ", same" : ", DIFFERENT", s_changes);
					s_lastKey = key;
					s_lastLog = nowLog;
					s_changes = 0;
				}
			}
		} else {
			UINT vpCount = 1;
			ctx->RSGetViewports(&vpCount, &vp);
			if (vpCount == 0) {
				vp = {};
			}
		}
		if (vp.Width < 1.0f || vp.Height < 1.0f) {
			++g_stats.skipNotReady;
			return;
		}

		const auto& view = ShadowData(shadowState).cameraData.getEye();
		const auto& adjust = ShadowData(shadowState).posAdjust.getEye();

		FrameParams cb{};
		{
			// Row-vector matrices: clip = rel * view * proj. DTD's sparkle multiplies viewMat and projMat itself.
			const float* v = reinterpret_cast<const float*>(&view.viewMat);
			const float* pr = reinterpret_cast<const float*>(&view.projMat);
			float        vp[16]{};
			for (int r = 0; r < 4; ++r) {
				for (int c = 0; c < 4; ++c) {
					float sum = 0.0f;
					for (int k = 0; k < 4; ++k) {
						sum += v[r * 4 + k] * pr[k * 4 + c];
					}
					vp[r * 4 + c] = sum;
				}
			}
			{
				auto*      ui = RE::UI::GetSingleton();
				const int  p = ui && ui->GameIsPaused() ? 1 : 0;
				auto&      j = g_jitterLog;
				const float a = pr[8];
				const float b = pr[9];
				if (j.have) {
					++j.frames[p];
					if (a != j.a || b != j.b) ++j.changed[p];
					j.maxAbs[p] = std::max({ j.maxAbs[p], std::fabs(a), std::fabs(b) });
				}
				j.a = a;
				j.b = b;
				j.have = true;
			}
			const float* chosen = Settings::matrixMode == 0 ? reinterpret_cast<const float*>(&view.viewProjMat)
			                    : Settings::matrixMode == 2 ? reinterpret_cast<const float*>(&view.viewProjMatrixUnjittered)
			                                                : vp;
			std::memcpy(cb.viewProj, chosen, sizeof(cb.viewProj));
			if (g_logCamera || g_stats.draws == 0) {
				float diff = 0.0f;
				const float* stored = reinterpret_cast<const float*>(&view.viewProjMat);
				for (int i = 0; i < 16; ++i) {
					diff = std::max(diff, std::fabs(stored[i] - vp[i]));
				}
				logger::info("camera: MatrixMode={} max |viewProjMat - viewMat*projMat| = {:.5f}; viewMat row3 {:.1f} {:.1f} {:.1f} {:.1f}",
					Settings::matrixMode, diff, v[12], v[13], v[14], v[15]);
			}
		}
		cb.posAdjust[0] = adjust.x;
		cb.posAdjust[1] = adjust.y;
		cb.posAdjust[2] = adjust.z;
		if (!isInterior) {
			g_weatherFactor = WeatherFog::CurrentFactor();   // also for "always": it keeps the weather blend current for the way out
			if (g_regionRule.kind == WorldspaceRules::Kind::kAlways) {
				// The weather is replaced; the Community Shaders factor is the user's own scale and stays.
				g_weatherFactor = g_regionRule.value * WeatherFog::CsFactor();
			} else if (g_regionRule.kind == WorldspaceRules::Kind::kScale) {
				g_weatherFactor *= g_regionRule.value;
			}
			g_lastExtWeatherFactor = g_weatherFactor;
		}

		// projMat as stored: row-vector convention, so clip.z = z*_33 + _43 and clip.w = z*_34.
		const auto& proj = view.projMat;
		const float* p = reinterpret_cast<const float*>(&proj);
		const float  p33 = p[10];
		const float  p43 = p[14];
		g_stats.proj34 = p[11];
		g_stats.proj44 = p[15];
		g_stats.readOnlyDepth = depth.readOnlyViews[0] != nullptr;
		g_stats.depthSrv = depth.depthSRV != nullptr;
		cb.depthParams[0] = p33;
		cb.depthParams[1] = p43;
		cb.depthParams[2] = p[5];   // _22 = 1 / tan(fovY / 2): the far layer's pixel angle
		g_stats.depthP33 = p33;
		g_stats.depthP43 = p43;
		for (int r = 0; r < 4; ++r) {
			g_stats.viewProjZ[r] = cb.viewProj[r * 4 + 2];
			g_stats.viewProjW[r] = cb.viewProj[r * 4 + 3];
		}
		if (isInterior) {
			FillIndoorLighting(cb, cell, indoorDraw.kind, indoorDraw.ambLum);
		} else {
			FillLighting(cb);
			UpdateGeo();
			UpdateConditions();
			{
				CpuScope cpuPlace{ g_cpuPlace, Settings::profiler, true };
				UpdatePlacement(device, ctx, Terrain::GetGrid());
			}
		}
		const bool windTimed = Settings::profiler || Settings::selfTest || g_benchActive;
		if (windTimed) {
			g_windTimer.Begin(ctx);
			g_benchWindTimer.Begin(ctx, g_benchTag);
		}
		bool fieldOk = false;
		{
			CpuScope cpuWind{ g_cpuWind, Settings::profiler, true };
			if (isInterior) {
				WindField::GridInput gi{};
				gi.originX = indoorGrid.originX;
				gi.originY = indoorGrid.originY;
				gi.cell = indoorGrid.texel;
				gi.size = indoorGrid.resolution + 1;
				gi.extent = indoorGrid.worldSize;
				gi.shiftDx = indoorGrid.shiftDx;
				gi.shiftDy = indoorGrid.shiftDy;
				gi.rebuilt = indoorGrid.rebuilt;
				gi.indoor = true;
				gi.indoorUploaded = indoorGrid.uploaded;
				gi.indoorEntryGen = indoorGrid.entryGen;
				gi.indoorThickness = indoorDraw.thickness;
				gi.heights = IndoorField::FloorZSrv();
				gi.floorMeta = IndoorField::FloorMetaSrv();
				gi.sideBits = IndoorField::SideBitsSrv();
				fieldOk = WindField::UpdateWithGrid(device, ctx, gi);
				if (fieldOk) IndoorField::AcknowledgeState();   // keep pending upload/shift flags if Wind was off or size mismatched
			} else {
				fieldOk = WindField::Update(device, ctx, g_heightSrv, g_heightTexRev);
			}
		}
		cb.fluid[0] = WindField::OriginX();
		cb.fluid[1] = WindField::OriginY();
		cb.fluid[2] = std::max(WindField::Extent(), 1.0f);
		cb.fluid[3] = fieldOk && WindField::Ready() ? 1.0f : 0.0f;
		if (fieldOk && !WindField::SkippedThisFrame()) {   // [Wind] StepEvery 2: last frame's columns stand
			if (isInterior) {
				const auto& kindP = IndoorPresets::ForKind(indoorDraw.kind);
				const auto& styleP = IndoorPresets::ForStyle(Settings::interiorStyle);
				const float indoorDensity = kindP.densityScale * styleP.floorDensityScale * Settings::interiorDensityScale * indoorDraw.densityVar;
				const float indoorPoolBoost = kindP.poolScale * styleP.poolBoost;
				const float upperH = styleP.hasUpperHaze ? styleP.upperHazeHeight : 0.0f;
				const float upperD = styleP.hasUpperHaze ? styleP.upperHazeDensity * Settings::interiorDensityScale * indoorDraw.densityVar : 0.0f;
				CpuScope cpuCols{ g_cpuCols, Settings::profiler, true };
				WindField::BuildColumns(ctx, nullptr, nullptr, { indoorDensity, 0.0f, 1.0f, 0.0f },
					{ 0.0f, upperH, upperD, indoorPoolBoost }, { 0.0f, 0.0f, 0.0f, 0.0f },
					{ Settings::wispAmount, 0.0f, Settings::interiorSurfaceResponse, Settings::interiorBankAmount }, nullptr, { 0.0f, 0.0f, 0.0f, 0.0f },
					{ 0.0f, 0.0f, 0.0f, 0.0f }, 0, true, indoorDraw.thickness);
			} else {
				{
					const bool  waterOnly = WaterOnlyActive();
					const bool  placeReady = PlaceUsable() && g_heightSrv != nullptr && (!waterOnly || g_placeBuiltWaterOnly);
					const float radGlobal = (!waterOnly || placeReady) ? g_cond.global : 0.0f;
					CpuScope cpuCols{ g_cpuCols, Settings::profiler, true };
					WindField::BuildColumns(ctx, g_heightSrv, placeReady ? g_placeSrv : nullptr,
						{ radGlobal, g_cond.cold, g_cond.wind, 0.0f },
						{ g_cond.evaporation, Settings::placement ? Settings::placeSteamHeight : 0.0f, Settings::placeSteamDensity,
							Settings::placement ? PoolDensityNow() : 0.0f },
						g_placeGrid, { Settings::wispAmount, GeoNearNow(), Settings::surfaceResponse, Settings::bankAmount },
						(!waterOnly && CoarseUsable()) ? g_coarseSrv : nullptr, g_coarseGrid,
						{ Settings::coarseTolerance, 2.0f * Settings::placePoolMaxDepth, Settings::placement ? Settings::placeHollowGain : 0.0f,
							Settings::placement ? Settings::placeSlopeAttenuation : 0.0f },
						g_heightTexRev);
				}
				// FogSight (log-only probe): a CPU copy of this frame's columns for the detection threads (outdoors only)
				{
					CpuScope cpuSight{ g_cpuSight, Settings::profiler, true };
					FogSight::UpdateSnapshot(ctx, WindField::ColumnTexture(), WindField::UpperTexture(), WindField::OriginX(), WindField::OriginY(), WindField::Extent(),
						Settings::opacity * g_weatherFactor, Settings::profileSteepness, space->GetFormID());
				}
			}
		}
		if (windTimed) {
			g_windTimer.End(ctx);
			g_benchWindTimer.End(ctx);
		}
		// EnableProfiler=1: GPU cost every 10 s, then the averages start over.
		if (Settings::profiler) {
			const auto nowGpu = std::chrono::steady_clock::now();
			if (g_lastGpuLog == std::chrono::steady_clock::time_point{}) {
				// the profiler was just turned on (or is on from the start): the first lines cover a full 10 s from here
				// (reviewer 2026-11-27: they came at once, with one frame in them)
				g_lastGpuLog = nowGpu;
				g_cpuDraw.Reset();
				g_cpuTerrain.Reset();
				g_cpuPlace.Reset();
				g_cpuWind.Reset();
				g_cpuCols.Reset();
				g_cpuSight.Reset();
				g_cpuLights.Reset();
				g_cpuRay.Reset();
				double f0 = 0.0, h0 = 0.0;
				std::uint32_t fn0 = 0, hn0 = 0;
				WindField::ConsumeScanTimes(f0, h0, fn0, hn0);
				g_timer.ResetStats();
				g_windTimer.ResetStats();
				g_windBase = WindField::GetStats();
				g_landCacheHitsBase = WindField::LandCacheHits();
				g_landCacheMissesBase = WindField::LandCacheMisses();
				g_wallCacheHitsBase = WindField::WallCacheHits();
				g_wallCacheMissesBase = WindField::WallCacheMisses();
			}
			if (nowGpu - g_lastGpuLog >= std::chrono::seconds(10)) {
				g_lastGpuLog = nowGpu;
				logger::info("[GPU] fog draw avg {:.3f} ms max {:.3f} ms ({} samples) | wind step + columns avg {:.3f} ms max {:.3f} ms ({} samples) | wind {}x{}, {} pressure iterations, scene area {:.0f}x{:.0f}, raymarch scale {:.2f}, steps {}",
					g_timer.AverageMs(), g_timer.MaxMs(), g_timer.Samples(), g_windTimer.AverageMs(), g_windTimer.MaxMs(), g_windTimer.Samples(),
					Settings::simResolution, Settings::simResolution, Settings::pressureIterations, vp.Width, vp.Height, Settings::raymarchScale,
					Settings::raymarchSteps);
				logger::info("[CPU] draw call avg {:.3f} ms max {:.3f} ms ({} calls) | of which height queries avg {:.3f} ms max {:.3f} ms",
					g_cpuDraw.Average(), g_cpuDraw.max, g_cpuDraw.n, g_cpuTerrain.Average(), g_cpuTerrain.max);
				{
					double fMax = 0.0, hMax = 0.0;
					std::uint32_t fN = 0, hN = 0;
					WindField::ConsumeScanTimes(fMax, hMax, fN, hN);
					const double other = std::max(0.0, g_cpuDraw.Average() - (g_cpuTerrain.Average() + g_cpuPlace.Average() + g_cpuWind.Average() +
						g_cpuCols.Average() + g_cpuSight.Average() + g_cpuRay.Average()));
					logger::info("[CPU-PARTS] place {:.3f}/{:.3f} | wind {:.3f}/{:.3f} | cols {:.3f}/{:.3f} | sight {:.3f}/{:.3f} | ray {:.3f}/{:.3f} (lights {:.3f}/{:.3f}) | other {:.3f} | scans fire max {:.2f} ({}) hazard max {:.2f} ({}) ms",
						g_cpuPlace.Average(), g_cpuPlace.max, g_cpuWind.Average(), g_cpuWind.max, g_cpuCols.Average(), g_cpuCols.max,
						g_cpuSight.Average(), g_cpuSight.max, g_cpuRay.Average(), g_cpuRay.max, g_cpuLights.Average(), g_cpuLights.max,
						other, fMax, fN, hMax, hN);
				}
				{
					// 0.4.1: how many frames took two wind steps (the wind timer alone cannot tell; GPT plan review 2026-11-27)
					const auto& now = WindField::GetStats();
					const auto  lcH = WindField::LandCacheHits();
					const auto  lcM = WindField::LandCacheMisses();
					const auto  wcH = WindField::WallCacheHits();
					const auto  wcM = WindField::WallCacheMisses();
					logger::info("[WIND] frames stepped {} (of them two steps {}), steps {}, frames skipped by StepEvery {} | landCache hit {} miss {} | wallCache hit {} miss {} | SingleStepFps {:.0f}, LowSpec {}",
						now.steps - g_windBase.steps, now.twoStepFrames - g_windBase.twoStepFrames, now.substeps - g_windBase.substeps,
						now.skippedFrames - g_windBase.skippedFrames, lcH - g_landCacheHitsBase, lcM - g_landCacheMissesBase,
						wcH - g_wallCacheHitsBase, wcM - g_wallCacheMissesBase, Settings::windSingleStepFps, Settings::lowSpec);
					g_windBase = now;
					g_landCacheHitsBase = lcH;
					g_landCacheMissesBase = lcM;
					g_wallCacheHitsBase = wcH;
					g_wallCacheMissesBase = wcM;
				}
				if (isInterior) {
					const auto lm = IndoorField::GetLightMaskStats();
					logger::info("[INDOOR-LIGHTS] used {}/{} (active {}) | mask hits {} misses {} repacks {} entries {}",
						g_lastIndoorUsedLights, g_lastIndoorPassedLights, g_lastIndoorActiveLights,
						lm.hits - g_lightMaskBase.hits, lm.misses - g_lightMaskBase.misses, lm.repacks - g_lightMaskBase.repacks, lm.entries);
					g_lightMaskBase = lm;
				} else {
					g_lightMaskBase = IndoorField::GetLightMaskStats();
				}
				g_cpuDraw.Reset();
				g_cpuTerrain.Reset();
				g_cpuPlace.Reset();
				g_cpuWind.Reset();
				g_cpuCols.Reset();
				g_cpuSight.Reset();
				g_cpuLights.Reset();
				g_cpuRay.Reset();
				g_timer.ResetStats();
				g_windTimer.ResetStats();
			}
		} else {
			g_windBase = WindField::GetStats();   // the first [WIND] line after the profiler is turned on counts from here (Neon review 2026-11-27)
			g_landCacheHitsBase = WindField::LandCacheHits();
			g_landCacheMissesBase = WindField::LandCacheMisses();
			g_wallCacheHitsBase = WindField::WallCacheHits();
			g_wallCacheMissesBase = WindField::WallCacheMisses();
			g_lightMaskBase = IndoorField::GetLightMaskStats();
			g_lastGpuLog = {};                    // and its 10 s start when it is turned on
		}
		g_stats.viewportW = vp.Width;
		g_stats.viewportH = vp.Height;
		g_stats.targetW = mainDesc.Width;
		g_stats.targetH = mainDesc.Height;
		g_stats.minDepth = vp.MinDepth;
		g_stats.maxDepth = vp.MaxDepth;

		StateGuard::Snapshot before{};
		Probe                probeBefore{};
		if (Settings::selfTest) {
			before.Capture(ctx);
			probeBefore.Capture(ctx);
		}

		// The screen raymarch is the only fog draw: when it cannot draw, no fog this frame (the reason is logged once).
		if (!isInterior) UpdateSweep(player);
		bool drawn = false;
		{
			CpuScope cpuRay{ g_cpuRay, Settings::profiler, true };
			// Skyrim VR draws both eyes side by side into one double-wide target in one world pass: the fog is marched once
			// per eye, in that eye's half of the scene area with that eye's camera (as CausticLight's VR pass does). The
			// wind field and the fog columns built above are shared by both eyes.
			if (REL::Module::IsVR()) {
				// Both eyes get the same whole-pixel width, so they share one low-res target. With an odd scene width the
				// last column stays without fog (the far edge of the right eye) rather than making the eyes differ.
				D3D11_VIEWPORT eyeVp = vp;
				eyeVp.Width = std::floor(vp.Width * 0.5f);
				// One GPU timer sample for the frame's fog (both eyes), as the self-test's budget and the profiler expect.
				bool timerOpen = false;
				const auto  a0 = ShadowData(shadowState).posAdjust.getEye(0);
				const auto  a1 = ShadowData(shadowState).posAdjust.getEye(1);
				const float vrLightRef[3]{ 0.5f * (a0.x + a1.x), 0.5f * (a0.y + a1.y), 0.5f * (a0.z + a1.z) };
				{
					static bool s_logged = false;
					if (!s_logged) {
						s_logged = true;
						D3D11_VIEWPORT bound{};
						UINT           boundCount = 1;
						ctx->RSGetViewports(&boundCount, &bound);
						logger::info("VR: scene area {:.0f}x{:.0f} of a {}x{} target, each eye {:.0f} wide; viewport bound at the hook ({:.0f}, {:.0f}) {:.0f}x{:.0f}; "
									 "scene target index {}; eyes {:.2f} units apart",
							vp.Width, vp.Height, mainDesc.Width, mainDesc.Height, eyeVp.Width, boundCount ? bound.TopLeftX : 0.0f, boundCount ? bound.TopLeftY : 0.0f,
							boundCount ? bound.Width : 0.0f, boundCount ? bound.Height : 0.0f, rawRtIndex, a0.GetDistance(a1));
					}
				}
				const bool leftDrawn = DrawRaymarchGuarded(device, ctx, main, depth, cb, eyeVp, indoorDraw, 0, &timerOpen, vrLightRef);
				FrameParams right = cb;
				EyeCamera(right, ShadowData(shadowState).cameraData.getEye(1), a1);
				eyeVp.TopLeftX = vp.TopLeftX + eyeVp.Width;
				const bool rightDrawn = DrawRaymarchGuarded(device, ctx, main, depth, right, eyeVp, indoorDraw, 1, &timerOpen, vrLightRef);
				if (timerOpen) {
					g_timer.End(ctx);
					g_benchTimer.End(ctx);
				}
				// Either eye counts as this frame's draw: if one eye failed and the frame stayed "not drawn", the next hook
				// call of the same frame would lay the other eye's fog on a second time.
				drawn = leftDrawn || rightDrawn;
			} else {
				drawn = DrawRaymarchGuarded(device, ctx, main, depth, cb, vp, indoorDraw);
			}
		}

		if (Settings::selfTest) {
			StateGuard::Snapshot after{};
			after.Capture(ctx);
			++g_stats.stateChecks;
			if (!before.SameAs(after)) {
				++g_stats.stateMismatches;
				if (g_stats.stateMismatches == 1) {
					logger::warn("state check: bindings after the fog pass differ from before it (stage {})", a_stage);
				}
			}
			Probe probeAfter{};
			probeAfter.Capture(ctx);
			if (!probeBefore.SameAs(probeAfter)) {
				++g_stats.probeMismatches;
				if (g_stats.probeMismatches == 1) {
					logger::warn("state probe: a texture or constant buffer slot outside the guard changed (stage {})", a_stage);
				}
			}
			probeAfter.Release();
			probeBefore.Release();
			after.Release();
			before.Release();
		}

		if (isInterior) {
			if (drawn && fieldOk && WindField::ColumnSrv() != nullptr && Settings::interiorDensityScale > 0.0f && Settings::opacity > 0.0f) {
				IndoorField::NotifyRendered(indoorGrid.floorGen, indoorDraw.fade);
			} else {
				IndoorField::NotifyNotRendered();
			}
		} else {
			IndoorField::NotifyNotRendered();
		}

		if (drawn && (g_stats.draws == 0 || g_logCamera)) {
			g_logCamera = false;
			const float* vpm = cb.viewProj;
			const float cx = cb.fluid[0] + 0.5f * cb.fluid[2];
			const float cy = cb.fluid[1] + 0.5f * cb.fluid[2];
			logger::info("camera: posAdjust ({:.1f}, {:.1f}, {:.1f}) player ({:.1f}, {:.1f}, {:.1f}) field centre ({:.1f}, {:.1f}) indoor={}",
				adjust.x, adjust.y, adjust.z, player->GetPosition().x, player->GetPosition().y, player->GetPosition().z, cx, cy, isInterior);
			logger::info("camera: proj _33={} _43={} depth {} with distance, viewProj row0 {:.4f} {:.4f} {:.4f} {:.4f} row3 {:.4f} {:.4f} {:.4f} {:.4f}",
				p33, p43, p43 < 0.0f ? "grows" : "shrinks (reversed)", vpm[0], vpm[1], vpm[2], vpm[3], vpm[12], vpm[13], vpm[14], vpm[15]);
		}
		if (drawn) {
			if (g_stats.draws == 0) {
				logger::info("first fog draw at stage '{}': viewport {}x{} on a {}x{} target (dynamic resolution ratios {:.4f} x {:.4f} at State+0x{:X}, {})",
					a_stage, vp.Width, vp.Height, mainDesc.Width, mainDesc.Height, g_stats.ratioW, g_stats.ratioH, g_stats.ratioOffset,
					!a_ownTarget             ? "viewport bound by the game"
					: g_stats.ratioTableFound ? "found after the TAA table"
											  : "TAA table not found, CommonLib's offset");
			}
			++g_stats.draws;
			g_drawnFrame = g_frame;
			if (g_stats.drawSite != a_site) {
				logger::info("fog drawn from site {} ({})", a_site, a_stage);
				g_stats.drawSite = a_site;
			}
		}
	}

	void PrecompileShaders()
	{
		// The FogSampling variant the ini asks for (the other one is shipped too; without the shipped files switching the
		// key in game compiles it once on the render thread) and every raymarch shader, SunCols included.
		if (!ShaderCache::StartPrecompile(ShaderJobs::ForStart(Settings::fogSampling))) {
			logger::warn("background shader compile could not start; the first outdoor frame compiles them");
		}
	}

	void Reset()
	{
		FogSight::Clear();   // a load or a reset: no old fog on the detection lines
		Terrain::Reset();
		IndoorField::Invalidate();
		g_indoorFadeStart = {};
		g_indoorFadeCell = 0;
		g_indoorLightLoggedCell = 0;
		g_indoorVarLoggedCell = 0;
		g_lastExtResetReq.store(true, std::memory_order_release);
		g_noDrawLogged.fill(false);   // each reason is logged again once per loaded game (written by the render thread too: a lost flag only repeats a line)
		g_heightFogBaseSet = false;   // a load can move the player anywhere
		g_condWind = -1.0f;           // the conditions' wind starts from the loaded game's wind
		g_regionKnown = false;        // look the worldspace rule up again (and log it once per loaded game)
		g_geoKnown = false;           // and the weather region's value, without easing from the old place
		g_geoHeld = nullptr;          // a load can move the player anywhere
		g_histValid[0] = g_histValid[1] = false;          // no temporal history from the old game (a load can keep the frame count and place)
		g_lightsCache.valid = false;
		WeatherFog::OnGameLoad();
		g_sweepGen.fetch_add(1);   // queued pitch tasks of the old game do nothing
		g_sweepLoaded.store(true);
	}

	const Stats&  GetStats() { return g_stats; }
	std::string   WorldspaceRule() { return g_regionText; }
	std::string   RegionValue() { return std::format("{} (in use {:+.2f}, far fog {:+.2f})", g_geoText, GeoNearNow(), GeoFarNow()); }
	double        GpuAverageMs() { return g_timer.AverageMs(); }
	double        GpuMaxMs() { return g_timer.MaxMs(); }
	std::uint32_t GpuSamples() { return g_timer.Samples(); }
	double        WindGpuAverageMs() { return g_windTimer.AverageMs(); }
	double        WindGpuMaxMs() { return g_windTimer.MaxMs(); }
	std::uint32_t WindGpuMaxSample() { return g_windTimer.MaxSample(); }
	std::uint32_t WindGpuSamples() { return g_windTimer.Samples(); }
}
