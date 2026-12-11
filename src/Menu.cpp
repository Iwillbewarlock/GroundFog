#include "PCH.h"

#include <chrono>
#include <filesystem>
#include <format>
#include <map>

// SKSE Menu Framework 3 client header (QTR-Modding/SKSE-Menu-Framework-3 resources/SKSEMenuFramework.h, GPL-3.0):
// header only, resolves the framework's functions at run time, so nothing is linked.
#include "SKSEMenuFramework.h"

#include "Menu.h"
#include "Settings.h"
#include "WeatherFog.h"

// The page edits the Settings values directly while a control is dragged (the fog follows at once; the renderer reads
// them every frame) and writes the ini when the control is released, so the normal hot reload (Settings::ReloadIfChanged)
// takes the same values and they survive a restart. Only settings the renderer reads every frame (or safe restart-flagged
// toggles) are offered; the rest stay in the ini.
namespace Menu
{
	namespace
	{
		namespace UI = ImGuiMCP;

		bool g_running = true;
		bool g_anyActive = false;   // a control was being dragged or typed in this frame
		std::chrono::steady_clock::time_point g_resetArmedUntil{};   // "reset to defaults" waits for its second click until then
		int                                   g_resetResult{ 0 };    // 0 nothing yet, 1 done, -1 failed

		// One piece of text in each menu language ([General] MenuLanguage: 0 English, 1 Korean). Korean shows only when
		// SKSE Menu Framework's font has Korean on (its ini [Fonts] EnableKorean, on by default).
		struct Tr
		{
			const char* en;
			const char* ko;
		};

		const char* T(const Tr& a_text) { return Settings::menuLanguage == 1 ? a_text.ko : a_text.en; }

		// Label in the current language with a stable ImGui ID ("###") so state persists across language switches.
		std::string Label(const Tr& a_text, const char* a_id) { return std::format("{}###{}", T(a_text), a_id); }
		std::string KeyLabel(const Tr& a_text, const char* a_section, const char* a_key)
		{
			return std::format("{}###{}.{}", T(a_text), a_section, a_key);
		}

		void Hint(const Tr& a_text)
		{
			if (UI::IsItemHovered(0)) {
				UI::SetTooltip("%s", T(a_text));
			}
		}

		bool Group(const Tr& a_text, const char* a_id, bool a_defaultOpen = true)
		{
			UI::Spacing();
			const UI::ImGuiTreeNodeFlags flags = a_defaultOpen ? UI::ImGuiTreeNodeFlags_DefaultOpen : UI::ImGuiTreeNodeFlags_None;
			return UI::CollapsingHeader(Label(a_text, a_id).c_str(), flags);
		}

		bool Tab(const Tr& a_text, const char* a_id)
		{
			return UI::BeginTabItem(Label(a_text, a_id).c_str(), nullptr, 0);
		}

		std::string Number(float a_value) { return std::format("{}", a_value); }

		void Float(const Tr& a_label, const char* a_section, const char* a_key, float& a_value, float a_min, float a_max, const char* a_format,
			const Tr& a_hint)
		{
			// AlwaysClamp: a Ctrl+click typed value is not held to the slider's range otherwise (Codex review 2026-11-17:
			// a raymarch scale of 100 asked for a target 100 x the screen); the clamp after it covers any other way in.
			// Clamped only when edited: an ini value outside the slider's range stays intact until the control is touched.
			if (UI::SliderFloat(KeyLabel(a_label, a_section, a_key).c_str(), &a_value, a_min, a_max, a_format, UI::ImGuiSliderFlags_AlwaysClamp)) {
				a_value = std::clamp(a_value, a_min, a_max);
			}
			g_anyActive = g_anyActive || UI::IsItemActive();
			const bool done = UI::IsItemDeactivatedAfterEdit();
			Hint(a_hint);
			if (done) {
				Settings::WriteValue(a_section, a_key, Number(a_value));
			}
		}

		// As Float, but the value reaches the renderer only when the control is released: the raymarch scale resizes the
		// render targets, so a drag would rebuild them every frame (advisor 2026-11-17).
		void FloatOnRelease(const Tr& a_label, const char* a_section, const char* a_key, float& a_value, float a_min, float a_max, const char* a_format,
			const Tr& a_hint)
		{
			static std::map<std::string, float> pending;
			const std::string                   id = std::format("{}.{}", a_section, a_key);
			auto                                it = pending.find(id);
			float                               v = it != pending.end() ? it->second : a_value;
			if (UI::SliderFloat(KeyLabel(a_label, a_section, a_key).c_str(), &v, a_min, a_max, a_format, UI::ImGuiSliderFlags_AlwaysClamp)) {
				pending[id] = std::clamp(v, a_min, a_max);
			}
			const bool active = UI::IsItemActive();
			g_anyActive = g_anyActive || active;
			const bool done = UI::IsItemDeactivatedAfterEdit();
			Hint(a_hint);
			if (done) {
				a_value = std::clamp(v, a_min, a_max);
				pending.erase(id);
				Settings::WriteValue(a_section, a_key, Number(a_value));
			} else if (!active) {
				pending.erase(id);
			}
		}

		void Int(const Tr& a_label, const char* a_section, const char* a_key, int& a_value, int a_min, int a_max, const Tr& a_hint)
		{
			if (UI::SliderInt(KeyLabel(a_label, a_section, a_key).c_str(), &a_value, a_min, a_max, "%d", UI::ImGuiSliderFlags_AlwaysClamp)) {
				a_value = std::clamp(a_value, a_min, a_max);
			}
			g_anyActive = g_anyActive || UI::IsItemActive();
			const bool done = UI::IsItemDeactivatedAfterEdit();
			Hint(a_hint);
			if (done) {
				Settings::WriteValue(a_section, a_key, std::to_string(a_value));
			}
		}

		void Flag(const Tr& a_label, const char* a_section, const char* a_key, bool& a_value, const Tr& a_hint)
		{
			const bool changed = UI::Checkbox(KeyLabel(a_label, a_section, a_key).c_str(), &a_value);
			Hint(a_hint);
			if (changed) {
				Settings::WriteValue(a_section, a_key, a_value ? "1" : "0");
			}
		}

		void FlagInt(const Tr& a_label, const char* a_section, const char* a_key, int& a_value, const Tr& a_hint)
		{
			bool       on = a_value != 0;
			const bool changed = UI::Checkbox(KeyLabel(a_label, a_section, a_key).c_str(), &on);
			Hint(a_hint);
			if (changed) {
				a_value = on ? 1 : 0;
				Settings::WriteValue(a_section, a_key, on ? "1" : "0");
			}
		}

		// A list choice saved as its index (the items '\0'-separated, ending in "\0\0").
		void Choice(const Tr& a_label, const char* a_section, const char* a_key, int& a_value, const Tr& a_items)
		{
			int value = a_value;
			if (UI::Combo(KeyLabel(a_label, a_section, a_key).c_str(), &value, T(a_items), -1) && value != a_value) {
				a_value = value;
				Settings::WriteValue(a_section, a_key, std::to_string(value));
			}
		}

		struct FullPreset
		{
			const char* id;
			// [Render]
			float thickness, opacity, brightness, sunMix, colorSaturation, fogColorMatch, glowStrength, profileSteepness;
			float fluffAmount, skySelfShade, particleScale, coarseShare, fineDetail, domainWarp, handParting, stylizedMix, billowShade;
			// [Wind]
			float vorticity, slopeFlow, cliffCascade, actorEddies, surfaceResponse;
			// [Interior]
			float inDensity, inBrightness, inBaseFloor, inWisp, inSurfaceResp, inParticleScale, inFlowSpeed, inCoarseShare, inHeight;
			// [Render] GroundFogTextures (stylized mask / tone ramp; outdoor fog only)
			float stylizedMaskStrength, stylizedLutStrength;
			// [Interior] stylized look (the indoor copies of the three [Render] Stylized* keys)
			float inStylizedMix, inStylizedMaskStrength, inStylizedLutStrength;
		};

		// Exact match with dist/SKSE/Plugins/GroundFog.ini (default = SkyrimVanilla) and presets/GroundFog_{1_SkyrimVanilla,2_RealisticNature,3_Cartoon}.ini
		constexpr FullPreset kPresetVanilla{
			"SkyrimVanilla",
			350.0f, 0.021f, 0.94f, 0.78f, 0.80f, 0.55f, 0.14f, 1.7f,
			0.78f, 1.30f, 1.15f, 0.68f, 0.45f, 0.45f, 0.90f, 0.25f, 0.11f,
			1.6f, 0.80f, 0.65f, 1.05f, 0.35f,
			1.26f, 0.96f, 0.78f, 1.15f, 0.45f, 1.65f, 1.30f, 0.68f, 1.0f,
			0.0f, 0.0f,
			0.25f, 0.0f, 0.0f
		};
		constexpr FullPreset kPresetNature{
			"RealisticNature",
			380.0f, 0.025f, 0.95f, 1.00f, 0.98f, 0.10f, 0.22f, 1.5f,
			1.00f, 1.65f, 0.80f, 0.50f, 0.85f, 0.70f, 1.00f, 0.25f, 0.16f,
			1.9f, 1.05f, 0.90f, 1.15f, 0.50f,
			2.04f, 1.00f, 0.92f, 1.55f, 0.55f, 1.35f, 1.45f, 0.60f, 1.0f,
			0.0f, 0.0f,
			0.25f, 0.0f, 0.0f
		};
		constexpr FullPreset kPresetCartoon{
			"Cartoon",
			220.0f, 0.021f, 0.99f, 1.05f, 0.95f, 0.25f, 0.26f, 1.35f,
			1.00f, 1.45f, 1.55f, 0.74f, 0.55f, 0.95f, 1.40f, 0.95f, 0.18f,
			2.7f, 1.15f, 1.10f, 1.75f, 0.80f,
			1.40f, 0.98f, 0.70f, 1.35f, 0.75f, 2.00f, 2.10f, 0.75f, 0.68f,
			0.55f, 0.25f,
			0.95f, 0.55f, 0.20f
		};

		// The preset last applied to each half: 0 none, 1 vanilla, 2 nature, 3 cartoon, -1 the ini could not be written.
		int g_lastOutdoorPreset{ 0 };
		int g_lastIndoorPreset{ 0 };

		// The two halves split the 36 FullPreset fields with no overlap (tools/offline/check_presets.py checks it):
		// outdoor = every [Render] and [Wind] key (24), indoor = every [Interior] key (12).
		// Each sets the Settings values and adds the matching ini lines to a_edits; the caller writes them in one batch.
		void AssignOutdoorPreset(const FullPreset& a_p, std::vector<Settings::KeyValueEdit>& a_edits)
		{
			Settings::thickness = a_p.thickness;
			Settings::opacity = a_p.opacity;
			Settings::brightness = a_p.brightness;
			Settings::sunMix = a_p.sunMix;
			Settings::colorSaturation = a_p.colorSaturation;
			Settings::fogColorMatch = a_p.fogColorMatch;
			Settings::glowStrength = a_p.glowStrength;
			Settings::profileSteepness = a_p.profileSteepness;
			Settings::fluffAmount = a_p.fluffAmount;
			Settings::skySelfShade = a_p.skySelfShade;
			Settings::particleScale = a_p.particleScale;
			Settings::coarseShare = a_p.coarseShare;
			Settings::fineDetail = a_p.fineDetail;
			Settings::domainWarp = a_p.domainWarp;
			Settings::handParting = a_p.handParting;
			Settings::stylizedMix = a_p.stylizedMix;
			Settings::billowShade = a_p.billowShade;
			Settings::vorticity = a_p.vorticity;
			Settings::slopeFlow = a_p.slopeFlow;
			Settings::cliffCascade = a_p.cliffCascade;
			Settings::actorEddies = a_p.actorEddies;
			Settings::surfaceResponse = a_p.surfaceResponse;
			Settings::stylizedMaskStrength = a_p.stylizedMaskStrength;
			Settings::stylizedLutStrength = a_p.stylizedLutStrength;

			a_edits.insert(a_edits.end(), {
				{ "Render", "Thickness", Number(a_p.thickness) },
				{ "Render", "Opacity", Number(a_p.opacity) },
				{ "Render", "Brightness", Number(a_p.brightness) },
				{ "Render", "SunMix", Number(a_p.sunMix) },
				{ "Render", "ColorSaturation", Number(a_p.colorSaturation) },
				{ "Render", "FogColorMatch", Number(a_p.fogColorMatch) },
				{ "Render", "GlowStrength", Number(a_p.glowStrength) },
				{ "Render", "ProfileSteepness", Number(a_p.profileSteepness) },
				{ "Render", "FluffAmount", Number(a_p.fluffAmount) },
				{ "Render", "SkySelfShade", Number(a_p.skySelfShade) },
				{ "Render", "ParticleScale", Number(a_p.particleScale) },
				{ "Render", "CoarseShare", Number(a_p.coarseShare) },
				{ "Render", "FineDetail", Number(a_p.fineDetail) },
				{ "Render", "DomainWarp", Number(a_p.domainWarp) },
				{ "Render", "HandParting", Number(a_p.handParting) },
				{ "Render", "StylizedMix", Number(a_p.stylizedMix) },
				{ "Render", "BillowShade", Number(a_p.billowShade) },
				{ "Wind", "Vorticity", Number(a_p.vorticity) },
				{ "Wind", "SlopeFlow", Number(a_p.slopeFlow) },
				{ "Wind", "CliffCascade", Number(a_p.cliffCascade) },
				{ "Wind", "ActorEddies", Number(a_p.actorEddies) },
				{ "Wind", "SurfaceResponse", Number(a_p.surfaceResponse) },
				{ "Render", "StylizedMaskStrength", Number(a_p.stylizedMaskStrength) },
				{ "Render", "StylizedLutStrength", Number(a_p.stylizedLutStrength) },
			});
		}

		void AssignIndoorPreset(const FullPreset& a_p, std::vector<Settings::KeyValueEdit>& a_edits)
		{
			Settings::interiorDensityScale = a_p.inDensity;
			Settings::interiorBrightness = a_p.inBrightness;
			Settings::interiorBaseFloorScale = a_p.inBaseFloor;
			Settings::interiorWispStrength = a_p.inWisp;
			Settings::interiorSurfaceResponse = a_p.inSurfaceResp;
			Settings::interiorParticleScale = a_p.inParticleScale;
			Settings::interiorFlowSpeed = a_p.inFlowSpeed;
			Settings::interiorCoarseShare = a_p.inCoarseShare;
			Settings::interiorHeightScale = a_p.inHeight;
			Settings::interiorStylizedMix = a_p.inStylizedMix;
			Settings::interiorStylizedMaskStrength = a_p.inStylizedMaskStrength;
			Settings::interiorStylizedLutStrength = a_p.inStylizedLutStrength;

			a_edits.insert(a_edits.end(), {
				{ "Interior", "DensityScale", Number(a_p.inDensity) },
				{ "Interior", "Brightness", Number(a_p.inBrightness) },
				{ "Interior", "BaseFloorScale", Number(a_p.inBaseFloor) },
				{ "Interior", "WispStrength", Number(a_p.inWisp) },
				{ "Interior", "SurfaceResponse", Number(a_p.inSurfaceResp) },
				{ "Interior", "ParticleScale", Number(a_p.inParticleScale) },
				{ "Interior", "FlowSpeed", Number(a_p.inFlowSpeed) },
				{ "Interior", "CoarseShare", Number(a_p.inCoarseShare) },
				{ "Interior", "HeightScale", Number(a_p.inHeight) },
				{ "Interior", "StylizedMix", Number(a_p.inStylizedMix) },
				{ "Interior", "StylizedMaskStrength", Number(a_p.inStylizedMaskStrength) },
				{ "Interior", "StylizedLutStrength", Number(a_p.inStylizedLutStrength) },
			});
		}

		// HoldReload only pushes a deadline forward (Settings.cpp), so calling it again is harmless; each apply below
		// writes its keys in one WriteValues batch, so the hot reload never sees half a preset.
		// -1 in g_last*Preset: the ini could not be written (the label then says so instead of "saved").
		void ApplyOutdoorPreset(const FullPreset& a_p, int a_idx)
		{
			Settings::HoldReload();
			std::vector<Settings::KeyValueEdit> edits;
			AssignOutdoorPreset(a_p, edits);
			g_lastOutdoorPreset = Settings::WriteValues(edits, std::format("{} (outdoor)", a_p.id).c_str()) ? a_idx : -1;
		}

		void ApplyIndoorPreset(const FullPreset& a_p, int a_idx)
		{
			Settings::HoldReload();
			std::vector<Settings::KeyValueEdit> edits;
			AssignIndoorPreset(a_p, edits);
			g_lastIndoorPreset = Settings::WriteValues(edits, std::format("{} (indoor)", a_p.id).c_str()) ? a_idx : -1;
		}

		void ApplyFullPreset(const FullPreset& a_p, int a_idx)
		{
			Settings::HoldReload();
			std::vector<Settings::KeyValueEdit> edits;
			AssignOutdoorPreset(a_p, edits);
			AssignIndoorPreset(a_p, edits);
			const int result = Settings::WriteValues(edits, std::format("{} (outdoor + indoor)", a_p.id).c_str()) ? a_idx : -1;
			g_lastOutdoorPreset = result;
			g_lastIndoorPreset = result;
		}

		constexpr const FullPreset* kPresets[] = { &kPresetVanilla, &kPresetNature, &kPresetCartoon };
		constexpr Tr                kPresetNames[] = {
			{ "1. Skyrim Vanilla", "1. 스카이림 바닐라" },
			{ "2. Realistic Nature", "2. 실제 자연" },
			{ "3. Cartoon", "3. 카툰풍" },
		};
		constexpr Tr kPresetHints[] = {
			{ "Default preset: subtle Nordic ground fog matched to vanilla distant haze with gentle Zelda-style dynamic flow.",
				"기본 프리셋: 바닐라 원경 안개 색조에 어색하지 않게 섞인 젤다식 동적 바닥 안개." },
			{ "Built on Vanilla: enhances natural physics, fine 3D wisps, sky/sun lighting, slope flow and cliff cascades.",
				"바닐라 기반 자연 강화: 기상 물리·하늘/태양광 색조·세밀한 3D 실안개·경사 활강·절벽 흘러내림 강화." },
			{ "Built on Vanilla: amplifies Zelda-style dynamic layered silk flow, bold swirls, surface waves, hand parting, brush mask and tone ramp.",
				"바닐라 기반 동적 강화: 젤다식 다층 실크 흐름·강한 소용돌이·표면 출렁임·뚜렷한 손 갈라짐·붓결 마스크·색조 램프 강화." },
		};

		// One row of the three presets as radio buttons (the dot reflects the live Settings match),
		// the first one a_choiceX after the row's start. Returns the clicked preset (1..3) or 0.
		int PresetRow(const Tr& a_title, const char* a_id, int a_active, float a_choiceX)
		{
			const float startX = UI::GetCursorPosX();
			UI::AlignTextToFramePadding();
			UI::TextUnformatted(T(a_title));
			int clicked = 0;
			for (int i = 0; i < 3; ++i) {
				UI::SameLine(i == 0 ? startX + a_choiceX : 0.0f, i == 0 ? -1.0f : 8.0f);
				if (UI::RadioButton(std::format("{}###{}{}", T(kPresetNames[i]), a_id, i + 1).c_str(), a_active == i + 1)) {
					clicked = i + 1;
				}
				Hint(kPresetHints[i]);
			}
			return clicked;
		}

		bool NearVal(float a, float b) { return std::fabs(a - b) < 1e-3f; }

		bool MatchesOutdoorPreset(const FullPreset& a_p)
		{
			return NearVal(Settings::thickness, a_p.thickness) && NearVal(Settings::opacity, a_p.opacity) &&
			       NearVal(Settings::brightness, a_p.brightness) && NearVal(Settings::sunMix, a_p.sunMix) &&
			       NearVal(Settings::colorSaturation, a_p.colorSaturation) && NearVal(Settings::fogColorMatch, a_p.fogColorMatch) &&
			       NearVal(Settings::glowStrength, a_p.glowStrength) && NearVal(Settings::profileSteepness, a_p.profileSteepness) &&
			       NearVal(Settings::fluffAmount, a_p.fluffAmount) && NearVal(Settings::skySelfShade, a_p.skySelfShade) &&
			       NearVal(Settings::particleScale, a_p.particleScale) && NearVal(Settings::coarseShare, a_p.coarseShare) &&
			       NearVal(Settings::fineDetail, a_p.fineDetail) && NearVal(Settings::domainWarp, a_p.domainWarp) &&
			       NearVal(Settings::handParting, a_p.handParting) && NearVal(Settings::stylizedMix, a_p.stylizedMix) &&
			       NearVal(Settings::billowShade, a_p.billowShade) && NearVal(Settings::vorticity, a_p.vorticity) &&
			       NearVal(Settings::slopeFlow, a_p.slopeFlow) && NearVal(Settings::cliffCascade, a_p.cliffCascade) &&
			       NearVal(Settings::actorEddies, a_p.actorEddies) && NearVal(Settings::surfaceResponse, a_p.surfaceResponse) &&
			       NearVal(Settings::stylizedMaskStrength, a_p.stylizedMaskStrength) &&
			       NearVal(Settings::stylizedLutStrength, a_p.stylizedLutStrength);
		}

		bool MatchesIndoorPreset(const FullPreset& a_p)
		{
			return NearVal(Settings::interiorDensityScale, a_p.inDensity) && NearVal(Settings::interiorBrightness, a_p.inBrightness) &&
			       NearVal(Settings::interiorBaseFloorScale, a_p.inBaseFloor) && NearVal(Settings::interiorWispStrength, a_p.inWisp) &&
			       NearVal(Settings::interiorSurfaceResponse, a_p.inSurfaceResp) && NearVal(Settings::interiorParticleScale, a_p.inParticleScale) &&
			       NearVal(Settings::interiorFlowSpeed, a_p.inFlowSpeed) && NearVal(Settings::interiorCoarseShare, a_p.inCoarseShare) &&
			       NearVal(Settings::interiorHeightScale, a_p.inHeight) && NearVal(Settings::interiorStylizedMix, a_p.inStylizedMix) &&
			       NearVal(Settings::interiorStylizedMaskStrength, a_p.inStylizedMaskStrength) &&
			       NearVal(Settings::interiorStylizedLutStrength, a_p.inStylizedLutStrength);
		}

		int DetectOutdoorPreset()
		{
			for (int i = 0; i < 3; ++i) {
				if (MatchesOutdoorPreset(*kPresets[i])) return i + 1;
			}
			return 0;
		}

		int DetectIndoorPreset()
		{
			for (int i = 0; i < 3; ++i) {
				if (MatchesIndoorPreset(*kPresets[i])) return i + 1;
			}
			return 0;
		}

		const char* PresetName(int a_idx)
		{
			if (a_idx >= 1 && a_idx <= 3) return T(kPresetNames[a_idx - 1]);
			return T({ "Custom", "사용자 지정" });
		}

		// Tab 1: Outdoor/indoor look presets & settings shared by BOTH outdoor and indoor.
		void RenderStyleSharedTab()
		{
			if (Group({ "Look Presets", "안개 스타일 프리셋" }, "GrpQuickStyle", true)) {
				UI::TextWrapped("%s", T({ "Pick outdoor and indoor presets independently (e.g. outdoor Realistic Nature + indoor Cartoon).",
					"야외와 실내에 서로 다른 프리셋을 조합할 수 있습니다(예: 야외 실제 자연 + 실내 카툰풍)." }));
				constexpr Tr kOutTitle{ "Outdoor preset:", "야외 프리셋:" };
				constexpr Tr kInTitle{ "Indoor preset:", "실내 프리셋:" };
				constexpr Tr kBothTitle{ "Apply both:", "둘 다 적용:" };
				// the choices start at the same x on all three rows, measured from the titles in the current language
				const float choiceX = std::max({ UI::CalcTextSize(T(kOutTitle)).x, UI::CalcTextSize(T(kInTitle)).x, UI::CalcTextSize(T(kBothTitle)).x }) + 12.0f;
				const int   liveOut = DetectOutdoorPreset();
				const int   liveIn = DetectIndoorPreset();
				if (const int p = PresetRow(kOutTitle, "PresetOut", liveOut, choiceX)) {
					ApplyOutdoorPreset(*kPresets[p - 1], p);
				}
				if (const int p = PresetRow(kInTitle, "PresetIn", liveIn, choiceX)) {
					ApplyIndoorPreset(*kPresets[p - 1], p);
				}
				UI::Separator();
				{
					const float startX = UI::GetCursorPosX();
					UI::AlignTextToFramePadding();
					UI::TextDisabled("%s", T(kBothTitle));
					for (int i = 0; i < 3; ++i) {
						UI::SameLine(i == 0 ? startX + choiceX : 0.0f, i == 0 ? -1.0f : 8.0f);
						if (UI::SmallButton(std::format("{}###PresetBoth{}", T(kPresetNames[i]), i + 1).c_str())) {
							ApplyFullPreset(*kPresets[i], i + 1);
						}
						Hint({ "Applies this preset to outdoor and indoor fog together.", "이 프리셋을 야외·실내 안개에 함께 적용합니다." });
					}
				}
				if (g_lastOutdoorPreset == -1 || g_lastIndoorPreset == -1) {
					UI::TextWrapped("%s", T({ "Preset applied for this session, but GroundFog.ini could not be written: see GroundFog.log.",
						"프리셋은 지금 게임에만 적용됐고 GroundFog.ini 저장에 실패했습니다. GroundFog.log를 확인하세요." }));
				} else {
					const char* outName = PresetName(DetectOutdoorPreset());
					const char* inName = PresetName(DetectIndoorPreset());
					UI::TextDisabled("%s", std::vformat(T({ "Current: Outdoor [{}] · Indoor [{}]", "현재 설정: 야외 [{}] · 실내 [{}]" }),
											   std::make_format_args(outName, inName))
											   .c_str());
				}
				if (Settings::lowSpec > 0) {
					UI::TextWrapped("%s", T({ "Low-spec mode is on. Of the low-spec settings (fine detail, warp, hand parting, outdoor and indoor stylized mix, indoor wisps, cliff spillover), only those the preset sets to a value other than the shipped default keep the preset's value (e.g. cliff spillover 0.90 in 2. Realistic Nature, 1.10 and stylized mix 0.95 in 3. Cartoon). Those the preset leaves at the default (all of 1. Skyrim Vanilla, and e.g. Stylized mix 0.25 in 2. Realistic Nature) go back to the low-spec value when GroundFog.ini is reloaded, which happens automatically a few seconds after the preset is saved. Swirl flow (Carry) is not part of the presets and stays off.",
						"저사양 모드가 켜져 있습니다. 저사양 대상 값(세밀도·말림 왜곡·손 갈라짐·야외/실내 젤다풍 비율·실내 실안개·절벽·단차 흘러내림) 중 프리셋이 기본값과 다른 값으로 바꾼 것만 프리셋 값을 유지합니다(예: 2. 실제 자연의 흘러내림 0.90, 3. 카툰풍의 흘러내림 1.10·젤다풍 비율 0.95). 프리셋 값이 기본값과 같은 것(1. 스카이림 바닐라 전체, 2. 실제 자연의 젤다풍 비율 0.25 등)은 GroundFog.ini를 다시 읽을 때 저사양 값으로 돌아갑니다. 프리셋 저장 후 몇 초 안에 자동으로 다시 읽습니다. 흐름·소용돌이(Carry)는 프리셋에 들어 있지 않아 꺼진 채로 남습니다." }));
				}
			}

			if (Group({ "Shared Detail & 3D Texture (Outdoor & Indoor)", "공용 질감·세밀도 (실내·실외 공용)" }, "GrpSharedDetail", true)) {
				Float({ "Near fine wisp detail", "근거리 실안개 세밀도" }, "Render", "FineDetail", Settings::fineDetail, 0.0f, 2.0f, "%.2f",
					{ "Carves fine pre-warped wisp filaments along upper fog edges near the player (0 = off, needs NoiseType=1).",
						"플레이어 근처 안개 상단·가장자리에 가느다란 실안개 결을 새깁니다 (0 = 끔)." });
				Float({ "Wind-shear curl warp", "바람 시어 말림 왜곡" }, "Render", "DomainWarp", Settings::domainWarp, 0.0f, 2.0f, "%.2f",
					{ "Adds organic near-field wind-shear roll and curl twist to 3D fog clumps with zero extra texture reads (0 = off).",
						"추가 텍스처 비용 없이 근거리 3D 안개 덩어리에 유기적인 바람 말림·왜곡을 더합니다 (0 = 끔)." });
				Float({ "Billow self-shadow", "안개 덩어리 자체 음영" }, "Render", "BillowShade", Settings::billowShade, 0.0f, 1.0f, "%.2f",
					{ "Billows over the layer shade fog beneath them for stronger 3D depth (0 = off, 0.15 = natural).",
						"부풀어 오른 윗덩어리가 아래 안개에 그림자를 드리워 입체감을 높입니다 (0 = 끔, 0.15 권장)." });
				FlagInt({ "Enable swirl flow (Carry)", "흐름·소용돌이 켜기 (Carry)" }, "Render", "FlowNoise", Settings::flowNoise,
					{ "Turns on cumulative 2D MacCormack swirl displacement for both indoor and outdoor fog.",
						"실내·실외 안개가 발걸음과 무기 궤적을 따라 실제로 말려 들어가게 합니다." });
				Choice({ "3D particle noise", "3D 입자 노이즈 종류" }, "Render", "NoiseType", Settings::noiseType,
					{ "0: Value 32^3 (classic)\0001: Perlin-Worley 64^3 (puffy clumps)\0\0",
						"0: 기본 Value 32^3\0001: Perlin-Worley 64^3 (뭉게 덩어리·실결)\0\0" });
				Hint({ "Shared by both indoor and outdoor fog: 0 = classic 32^3 value noise; 1 = 64^3 Perlin-Worley rounder clumps with frayed edges.",
					"실내·실외 공용: 0 = 기본 32^3 노이즈, 1 = 64^3 Perlin-Worley 뭉게 덩어리와 가는 결 (처음 켤 때 백그라운드 생성)." });
			}

			if (Group({ "3D Hand & Weapon Parting (Outdoor & Indoor)", "손·팔·무기 3D 갈라짐 (실내·실외 공용)" }, "GrpHandParting", true)) {
				Float({ "Hand/arm fog parting", "손·팔 안개 갈라짐" }, "Render", "HandParting", Settings::handParting, 0.0f, 2.0f, "%.2f",
					{ "Parts and curls mist directly around the player's hands, forearms and drawn weapons in 3D with a lingering swirl wake (0 = off).",
						"플레이어의 양손·전완·무기 주변 안개를 3D로 갈라내고 가장자리를 소용돌이치게 합니다 (0 = 끔)." });
			}
		}

		// Tab 2: Outdoor-specific shape, particles, placement, CS harmony & conditions.
		void RenderOutdoorTab()
		{
			UI::Spacing();
			Flag({ "Enable outdoor fog", "야외 안개 켜기" }, "Render", "OutdoorEnable", Settings::outdoorEnable,
				{ "Draw ground fog outdoors (turn off to keep indoor fog only).",
					"야외 바닥 안개를 그립니다 (끄면 실내 안개만 유지됩니다)." });

			UI::BeginDisabled(!Settings::outdoorEnable);

			if (Group({ "Base Shape", "기본 모양" }, "GrpOutBase", true)) {
				Float({ "Opacity", "짙기" }, "Render", "Opacity", Settings::opacity, 0.0f, 2.0f, "%.3f",
					{ "How thick the outdoor fog is (per metre).", "야외 안개가 얼마나 짙은지 (1 m당)." });
				Float({ "Thickness", "층 높이" }, "Render", "Thickness", Settings::thickness, 20.0f, 600.0f, "%.0f",
					{ "How tall the outdoor fog layer is (units; 70 = 1 m).", "야외 안개층의 높이 (게임 단위, 70 = 1 m)." });
				Float({ "Outdoor brightness", "야외 밝기" }, "Render", "Brightness", Settings::brightness, 0.0f, 3.0f, "%.2f",
					{ "Overall brightness of outdoor fog.", "야외 안개 전체의 밝기." });
				Float({ "Vertical steepness", "수직 밀도 경사" }, "Render", "ProfileSteepness", Settings::profileSteepness, 0.0f, 10.0f, "%.1f",
					{ "Higher keeps more of the outdoor fog near the ground.",
						"높을수록 야외 안개가 바닥 가까이에 몰립니다." });
				Float({ "Max opacity", "최대 불투명도" }, "Render", "FogMax", Settings::fogMax, 0.0f, 1.0f, "%.2f",
					{ "Maximum opacity ceiling of outdoor ground fog (1 = no cap).",
						"야외 안개의 최대 불투명도 상한입니다 (1 = 제한 없음)." });
			}

			if (Group({ "Outdoor Particles & Banks", "야외 입자·덩어리" }, "GrpOutParticles", true)) {
				Float({ "3D clumps & wisps", "3D 덩어리·실안개" }, "Render", "FluffAmount", Settings::fluffAmount, 0.0f, 1.0f, "%.2f",
					{ "Breaks outdoor fog into 3D clumps, billowing tops, churn lift, and stray wisps (0 = smooth layer).",
						"야외 안개를 3D 덩어리, 울렁이는 상단, 실안개로 나눕니다 (0 = 매끈한 층)." });
				Float({ "Outdoor particle size", "야외 입자 크기" }, "Render", "ParticleScale", Settings::particleScale, 0.2f, 20.0f, "%.2f",
					{ "Scales the size of 3D outdoor fog clumps and wisps (1 = default 320x160u).",
						"야외 3D 안개 덩어리와 실안개 결의 크기 배율입니다 (1 = 기본 크기)." });
				UI::BeginDisabled(Settings::flowNoise == 0);
				Float({ "Outdoor flow speed", "야외 흐름 속도" }, "Render", "FlowNoiseSpeed", Settings::flowNoiseSpeed, 0.0f, 8.0f, "%.2f",
					{ "How strongly outdoor fog particles curl along swirls and wakes (needs Enable swirl flow in Style & Shared).",
						"야외 안개 입자가 소용돌이와 궤적을 따라 휘감기는 배율입니다 (스타일·공용 탭의 흐름·소용돌이 켜기 필요)." });
				UI::EndDisabled();
				Float({ "Outdoor coarse clump share", "야외 큰 덩어리 비중" }, "Render", "CoarseShare", Settings::coarseShare, 0.0f, 1.0f, "%.2f",
					{ "Balance between fine detail (0) and larger rolling clumps (1) outdoors (0.68 = default).",
						"야외 안개에서 가는 결(0)과 큰 덩어리(1) 사이의 비중입니다 (0.68 = 기본값)." });
				Float({ "Outdoor surface dip", "야외 윗면 패임 반응" }, "Wind", "SurfaceResponse", Settings::surfaceResponse, 0.0f, 1.0f, "%.2f",
					{ "Makes the outdoor fog top dip along footsteps, wakes and blasts and rise gently beside them (0 = off, 1 = full).",
						"달리기·소용돌이·폭발 시 야외 안개 밀도뿐 아니라 윗면 높이도 함께 패입니다 (0 = 끔)." });
				{
					// Merged spatial banks slider: updates BankAmount and keeps BankDensity aligned (1 when active)
					// so outdoor banks behave symmetrically with indoor banks.
					if (UI::SliderFloat(KeyLabel({ "Outdoor spatial banks", "야외 공간 덩어리 변이" }, "Render", "BankAmount").c_str(),
							&Settings::bankAmount, 0.0f, 1.0f, "%.2f", UI::ImGuiSliderFlags_AlwaysClamp)) {
						Settings::bankAmount = std::clamp(Settings::bankAmount, 0.0f, 1.0f);
						Settings::bankDensity = Settings::bankAmount > 0.0f ? 1.0f : 0.0f;
					}
					g_anyActive = g_anyActive || UI::IsItemActive();
					const bool done = UI::IsItemDeactivatedAfterEdit();
					Hint({ "Creates denser and clearer fog banks across wide areas (includes density contrast; 0 = uniform).",
						"넓은 야외에서 구역마다 짙고 옅은 안개 덩어리를 만듭니다 (높이와 농도 함께 반영, 0 = 균일)." });
					if (done) {
						Settings::WriteValue("Render", "BankAmount", Number(Settings::bankAmount));
						Settings::WriteValue("Render", "BankDensity", Number(Settings::bankDensity));
					}
				}
			}

			if (Group({ "Outdoor Stylized Look", "야외 카툰 스타일" }, "GrpOutStylized", true)) {
				const bool noOutFluff = Settings::fluffAmount <= 0.0f;
				if (noOutFluff) {
					UI::TextDisabled("%s", T({ "Requires '3D clumps & wisps' above 0 for layered mix and brush mask.",
						"다층 비율과 붓결 마스크는 위 '3D 덩어리·실안개'가 0보다 커야 적용됩니다." }));
				}
				UI::BeginDisabled(noOutFluff);
				Float({ "Outdoor stylized layered fog mix", "야외 젤다풍 다층 안개 비율" }, "Render", "StylizedMix", Settings::stylizedMix, 0.0f, 2.0f, "%.2f",
					{ "Blends outdoor fog from realistic volumetric mist (0) to Zelda-style low-lying silk sheets (0.25 = default, 0.95 = Cartoon, up to 2 = strong).",
						"야외 안개를 사실적 볼류메트릭(0)에서 낮고 뽀얀 젤다풍 다층 실크 안개(0.25 = 기본, 0.95 = 카툰, 최대 2 = 강조)로 조절합니다." });
				Float({ "Outdoor stylized brush mask", "야외 카툰 붓결 마스크" }, "Render", "StylizedMaskStrength", Settings::stylizedMaskStrength, 0.0f, 1.0f, "%.2f",
					{ "Carves ribbons, swirls, wisp tips and crevice shade from GroundFogTextures/stylized_mask.png into the near outdoor fog (0 = off, 0.55 = Cartoon).",
						"GroundFogTextures/stylized_mask.png로 가까운 야외 안개에 리본·소용돌이·실안개 끝·틈새 음영을 새깁니다 (0 = 끔, 0.55 = 카툰)." });
				UI::EndDisabled();
				Float({ "Outdoor stylized tone ramp", "야외 카툰 색조 램프" }, "Render", "StylizedLutStrength", Settings::stylizedLutStrength, 0.0f, 1.0f, "%.2f",
					{ "Shifts the outdoor fog's hue toward GroundFogTextures/stylized_lut.png (day / dusk bands) at the same brightness (0 = off, 0.25 = Cartoon).",
						"GroundFogTextures/stylized_lut.png의 색조(낮·황혼)로 밝기는 그대로 두고 야외 안개 색만 바꿉니다 (0 = 끔, 0.25 = 카툰)." });
			}

			if (Group({ "Outdoor Terrain & Placement", "야외 지형 배치" }, "GrpOutPlace", false)) {
				Float({ "Local hollow hug", "골짜기·강가 고임" }, "Placement", "HollowGain", Settings::placeHollowGain, 0.0f, 2.0f, "%.2f",
					{ "Deepens fog inside narrow hollows and riverbeds (64 and 192 unit rings; 0 = off).",
						"강가와 좁은 골짜기 같은 오목한 지형에 안개가 더 두껍게 고입니다 (0 = 끔)." });
				Float({ "Slope fade", "경사면 감쇠" }, "Placement", "SlopeAttenuation", Settings::placeSlopeAttenuation, 0.0f, 1.0f, "%.2f",
					{ "Thins fog on slopes and softly feathers it out against steep rocks and cliffs (0 = off).",
						"경사진 비탈과 바위·절벽 가장자리에서 안개가 부드럽게 옅어집니다 (0 = 끔)." });
				if (Settings::placement) {
					Flag({ "Water, marshes & shores only", "물가·늪·해안에만 표시" }, "Placement", "WaterAndMarshOnly", Settings::placeWaterAndMarshOnly,
						{ "Restricts outdoor radiation fog to lakes, rivers, sea, marshes and shores; hides dry-land fog, region bonuses, far land fog and basin pools.",
							"호수·강·바다·늪·해안에만 야외 안개를 표시하고 마른 땅 안개·지역 가산·먼 육지 안개·웅덩이를 숨깁니다." });
				} else {
					UI::TextDisabled("%s", T({ "Water, marshes & shores only requires [Placement] Enable = 1 in GroundFog.ini.",
											   "'물가·늪·해안에만 표시' 옵션은 GroundFog.ini의 [Placement] Enable = 1이 켜져 있어야 쓸 수 있습니다." }));
				}
			}

			if (Group({ "Community Shaders & Far Layer", "커뮤니티 셰이더(CS)·원거리 조화" }, "GrpOutCS", false)) {
				const auto cs = WeatherFog::GetCsFogState();
				const bool prev = Settings::weatherCsAutoCompat;
				Flag({ "Auto-harmonise with CS height/volumetric fog", "CS 높이·볼류메트릭 안개 자동 조화" }, "Weather", "CsAutoCompat", Settings::weatherCsAutoCompat,
					{ "When Community Shaders Exponential Height Fog or Volumetric Fog is on, automatically yields GroundFog's overlapping far/height fog tiers, avoids CS density over-amplification, and softens local-light bloom (0.35x) while keeping all near fluid fog and indoor fog active.",
						"커뮤니티 셰이더의 높이 안개(Exponential Height Fog)·볼류메트릭 포그가 켜져 있으면, 겹치는 원거리·높이 안개를 CS에 양보하고 광원 번짐을 35%로 완화해 이중 겹침을 막습니다 (근거리 83m 유체 바닥 안개와 실내 안개는 유지)." });
				if (Settings::weatherCsAutoCompat != prev) {
					WeatherFog::RequestBuild();
				}
				if (cs.csLoaded) {
					const std::string status = Settings::menuLanguage == 1
						? std::format("감지됨: CS 높이 안개 {} · 볼류메트릭 {}{}",
							cs.heightFogOn ? "켬" : "끔",
							cs.volumetricOn ? "켬" : "끔",
							(cs.secondLayerOn || cs.volumetricNoiseOn) ? " (주의: CS 2층 안개/노이즈 겹침 감지 — CS 쪽 끄기 권장)" : "")
						: std::format("Detected: CS Height Fog {} · Volumetric Fog {}{}",
							cs.heightFogOn ? "ON" : "OFF",
							cs.volumetricOn ? "ON" : "OFF",
							(cs.secondLayerOn || cs.volumetricNoiseOn) ? " (note: CS 2nd layer / volumetric noise active — recommend disabling in CS)" : "");
					UI::TextDisabled("%s", status.c_str());
				} else {
					UI::TextDisabled("%s", T({ "Detected: Community Shaders not active (full GroundFog tiers in use).",
											   "감지됨: Community Shaders 미사용 (GroundFog 전체 기능 사용 중)." }));
				}
				const bool csYieldFar = Settings::weatherCsAutoCompat && cs.csLoaded && cs.heightFogOn;
				UI::BeginDisabled(csYieldFar);
				Flag({ "Far ground fog (beyond 83 m)", "원거리 바닥 안개 (83m 밖)" }, "FarFog", "Enable", Settings::farFog,
					{ "Draws the distant ground fog layer beyond the 83 m fluid field (automatically yielded to CS Height Fog while CS auto-harmony is on).",
						"근거리 83m 유체 영역 바깥의 원거리 바닥 안개를 그립니다 (CS 자동 조화가 켜져 있고 CS 높이 안개가 활성이면 자동 양보됨)." });
				UI::EndDisabled();
			}

			if (Group({ "Time & Weather Conditions", "시간·날씨 조건" }, "GrpOutCond", false)) {
				Flag({ "Time & wind conditions", "시간·바람 조건 사용" }, "Conditions", "Enable", Settings::conditions,
					{ "Vary radiation fog by time of day, wind, season and random-day chance.",
						"시간대, 바람, 계절, 날짜 확률에 따라 복사 안개 양을 바꿉니다." });
				UI::BeginDisabled(!Settings::conditions);
				Float({ "Night level", "밤 안개량" }, "Conditions", "NightLevel", Settings::condNight, 0.0f, 4.0f, "%.2f",
					{ "Radiation fog multiplier through the night.", "밤 시간대의 안개 배율." });
				Float({ "Morning peak", "아침 최대치" }, "Conditions", "MorningPeak", Settings::condMorningPeak, 0.0f, 4.0f, "%.2f",
					{ "Radiation fog multiplier just after sunrise (~06:30).", "해 뜬 직후(약 06:30)의 안개 배율." });
				Float({ "Afternoon level", "낮 안개량" }, "Conditions", "AfternoonLevel", Settings::condAfternoon, 0.0f, 4.0f, "%.2f",
					{ "Radiation fog multiplier around midday (11:00-16:00). Set to 0 to clear daytime radiation fog.",
						"한낮(11:00~16:00)의 안개 배율. 0으로 두면 낮 복사 안개가 걷힙니다." });
				Float({ "Daytime evaporation", "낮 증발량" }, "Conditions", "Evaporation", Settings::condEvaporation, 0.0f, 2.0f, "%.2f",
					{ "Subtracted from weaker fog during the day so dry ground clears before water and marshes.",
						"낮에 옅은 안개부터 먼저 걷히게 빼는 값(마른 땅이 물가·늪보다 먼저 맑아짐)." });
				Float({ "Random day chance", "무작위 날짜 확률" }, "Conditions", "RandomDayChance", Settings::condRandomDayChance, 0.0f, 1.0f, "%.2f",
					{ "Share of calendar days with radiation fog (1 = every day, 0.4 = ~40% of days). Blends across 13:00-15:00; hot-spring and cold-water steam stay active.",
						"복사 안개가 끼는 날짜 비율 (1 = 매일, 0.4 = 약 40%). 13~15시에 부드럽게 바뀌며 온천·수면 증기는 유지됩니다." });
				UI::EndDisabled();
			}

			UI::EndDisabled();
		}

		// Tab 3: Interior dungeons, caves, ruins & mines.
		void RenderInteriorTab()
		{
			UI::Spacing();
			Flag({ "Enable indoor fog (restart required)", "실내 안개 켜기 (재시작 필요)" }, "Interior", "Enable", Settings::interiorEnable,
				{ "Draw ground fog in interior dungeons, caves, ruins and mines. Read at game start: restart the game after changing.",
					"던전·동굴·유적·광산 등 실내에 바닥 안개를 그립니다. 게임 시작 시 적용되므로 바꾼 뒤 재시작하세요." });

			UI::BeginDisabled(!Settings::interiorEnable);

			if (Group({ "Base Shape", "기본 모양" }, "GrpInBase", true)) {
				Float({ "Density scale", "실내 밀도 배율" }, "Interior", "DensityScale", Settings::interiorDensityScale, 0.0f, 40.0f, "%.2f",
					{ "Multiplies the indoor fog density across all cell kinds.", "모든 실내 종류의 안개 밀도에 곱해지는 배율." });
				Float({ "Height scale", "실내 높이 배율" }, "Interior", "HeightScale", Settings::interiorHeightScale, 0.2f, 3.0f, "%.2f",
					{ "Multiplies the indoor fog layer thickness across all cell kinds.", "모든 실내 종류의 안개 층 높이에 곱해지는 배율." });
				Float({ "Indoor brightness", "실내 밝기" }, "Interior", "Brightness", Settings::interiorBrightness, 0.0f, 3.0f, "%.2f",
					{ "Overall brightness of indoor fog (independent of outdoor brightness).", "실내 안개 전체의 밝기 (야외 밝기와 독립)." });
				Float({ "Vertical steepness", "실내 수직 밀도 경사" }, "Interior", "Steepness", Settings::interiorSteepness, 0.2f, 4.0f, "%.2f",
					{ "Lower values fill the low layer more evenly with a clearer top edge (0.6-0.9 recommended).",
						"낮을수록 바닥층 내부가 묵직하게 차고 윗면 경계가 또렷해집니다 (0.6~0.9 권장)." });
				Float({ "Max opacity (-1 = Auto)", "실내 최대 불투명도 (-1 = 자동)" }, "Interior", "OpacityCap", Settings::interiorOpacityCap, -1.0f, 0.98f, "%.2f",
					{ "Overrides the indoor opacity ceiling (-1 = auto, scales up with the indoor stylized mix to match outdoors).",
						"실내 안개의 최대 불투명도 상한을 직접 지정합니다 (-1 = 자동, 실내 젤다풍 비율에 맞춰 실외 수준으로 자동 확장)." });
				Float({ "Dark-room opacity floor (-1 = Auto)", "어두운 방 최소 상한 (-1 = 자동)" }, "Interior", "DarkAlphaFloor", Settings::interiorDarkAlphaFloor, -1.0f, 0.95f, "%.2f",
					{ "Opacity ceiling in very dark dungeons (-1 = auto 0.26 in Style 3, scales up with the indoor stylized mix).",
						"아주 어두운 던전에서의 불투명도 상한입니다 (-1 = 자동 0.26, 실내 젤다풍 비율에 맞춰 자동 확장)." });
			}

			if (Group({ "Indoor Particles & Flow", "실내 입자·흐름" }, "GrpInParticles", true)) {
				Float({ "3D wisp strands", "실내 3D 실안개 세기" }, "Interior", "WispStrength", Settings::interiorWispStrength, 0.0f, 20.0f, "%.2f",
					{ "3D curling wispy mist strands inside dungeons (0 = smooth layer, 1-2.5 = crisp filaments).",
						"던전 바닥에 흐르는 가는 실안개 결의 세기 (0 = 평탄한 막, 1~2.5 = 선명한 결)." });
				Float({ "Indoor particle size", "실내 입자 크기" }, "Interior", "ParticleScale", Settings::interiorParticleScale, 0.2f, 20.0f, "%.2f",
					{ "Scales the size of 3D indoor mist clumps and dust filaments (1.8-2.5 recommended for crisp swirls).",
						"실내 3D 안개 덩어리와 먼지 결의 크기 배율입니다 (선명한 소용돌이는 1.8~2.5 권장)." });
				Float({ "Indoor flow speed", "실내 흐름 속도" }, "Interior", "FlowSpeed", Settings::interiorFlowSpeed, 0.0f, 20.0f, "%.2f",
					{ "How strongly indoor mist swirls along footsteps, eddies and weapon swings (0 = static).",
						"실내 안개가 발걸음·소용돌이·무기 휘두르기를 따라 휘감기는 배율입니다 (0 = 정지)." });
				Float({ "Indoor coarse clump share", "실내 큰 덩어리 비중" }, "Interior", "CoarseShare", Settings::interiorCoarseShare, 0.0f, 1.0f, "%.2f",
					{ "Balance between fine dust detail (0) and larger rolling mist clumps (1) indoors.",
						"실내 안개에서 가는 먼지 결(0)과 큰 안개 덩어리(1) 사이의 비중입니다." });
				Float({ "Indoor surface dip", "실내 윗면 패임 반응" }, "Interior", "SurfaceResponse", Settings::interiorSurfaceResponse, 0.0f, 1.0f, "%.2f",
					{ "Makes the indoor fog top dip along footsteps, swirls and blasts instead of only thinning (0 = off, 0.45 = default).",
						"걷기·와류·폭발 시 안개 밀도뿐 아니라 윗면 높이도 함께 패입니다 (0 = 끔, 0.45 = 기본)." });
				Float({ "Indoor spatial banks", "실내 공간 덩어리 변이" }, "Interior", "BankAmount", Settings::interiorBankAmount, 0.0f, 1.0f, "%.2f",
					{ "Creates denser and thinner fog pockets across large rooms and halls (0 = uniform).",
						"넓은 방과 홀 안에서 구역마다 짙고 옅은 안개 덩어리를 만듭니다 (0 = 균일)." });
			}

			if (Group({ "Indoor Stylized Look", "실내 카툰 스타일" }, "GrpInStylized", true)) {
				const bool noInWisp = Settings::interiorWispStrength <= 0.0f;
				if (noInWisp) {
					UI::TextDisabled("%s", T({ "Requires '3D wisp strands' above 0 for layered mix and brush mask.",
						"다층 비율과 붓결 마스크는 위 '실내 3D 실안개 세기'가 0보다 커야 적용됩니다." }));
				}
				UI::BeginDisabled(noInWisp);
				Float({ "Indoor stylized layered fog mix", "실내 젤다풍 다층 안개 비율" }, "Interior", "StylizedMix", Settings::interiorStylizedMix, 0.0f, 2.0f, "%.2f",
					{ "Blends indoor fog from realistic mist (0) to Zelda-style low silk sheets (0.25 = default, 0.95 = Cartoon, up to 2 = strong).",
						"실내 안개를 사실적 안개(0)에서 낮고 뽀얀 젤다풍 실크 안개로 바꿉니다 (0.25 = 기본, 0.95 = 카툰, 최대 2 = 강조)." });
				Float({ "Indoor stylized brush mask", "실내 카툰 붓결 마스크" }, "Interior", "StylizedMaskStrength", Settings::interiorStylizedMaskStrength, 0.0f, 1.0f, "%.2f",
					{ "Carves ribbons, swirls, wisp tips and crevice shade from GroundFogTextures/stylized_mask.png into indoor fog (0 = off, 0.55 = Cartoon).",
						"GroundFogTextures/stylized_mask.png로 실내 안개에 리본·소용돌이·실안개 끝·틈새 음영을 새깁니다 (0 = 끔, 0.55 = 카툰)." });
				UI::EndDisabled();
				Float({ "Indoor stylized tone ramp", "실내 카툰 색조 램프" }, "Interior", "StylizedLutStrength", Settings::interiorStylizedLutStrength, 0.0f, 1.0f, "%.2f",
					{ "Shifts indoor fog's hue toward GroundFogTextures/stylized_lut.png (dungeon band) at the same brightness (0 = off, 0.20 = Cartoon).",
						"GroundFogTextures/stylized_lut.png의 던전 색조로 밝기는 그대로 두고 실내 안개 색만 바꿉니다 (0 = 끔, 0.20 = 카툰)." });
			}

			if (Group({ "Indoor Environment & Vanilla Mist", "실내 환경·바닐라 안개" }, "GrpInEnv", false)) {
				{
					int idx = std::clamp(Settings::interiorStyle - 1, 0, 2);
					if (UI::Combo(KeyLabel({ "Style", "스타일" }, "Interior", "Style").c_str(), &idx,
							T({ "1: Realistic cave\0002: Atmospheric (upper haze)\0003: Hybrid (default)\0\0",
								"1: 실제 동굴식\0002: 분위기식 (상부 연무 포함)\0003: 혼합식 (기본값)\0\0" }), -1) &&
						idx + 1 != Settings::interiorStyle) {
						Settings::interiorStyle = idx + 1;
						Settings::WriteValue("Interior", "Style", std::to_string(Settings::interiorStyle));
					}
					Hint({ "1 = thin floor, 0 dark glow; 2 = adds soft room-wide upper haze; 3 = balanced floor layer (default).",
						"1 = 얇은 바닥·어둠 발광 없음, 2 = 방 전체 상부 연무 포함, 3 = 균형 잡힌 바닥층 (기본값)." });
				}
				Flag({ "Residential cellars & crypts", "주거·공공 건물 지하실 허용" }, "Interior", "ResidentialFog", Settings::interiorResidentialFog,
					{ "Allow fog in cellars and crypts of residential/civic cells while keeping lived-in rooms clear.",
						"집·여관·신전의 생활 공간은 비워 두고 지하실과 납골당에만 안개를 허용합니다." });
				Choice({ "Vanilla floor mist", "바닐라 바닥 안개 처리" }, "Interior", "VanillaMist", Settings::interiorVanillaMist,
					{ "0: Suppress overlap (Way A)\0001: Replace with ground fog (default)\0002: Keep both\0\0",
						"0: 겹침만 줄이기 (Way A)\0001: 바닥 안개로 대체 (기본값)\0002: 둘 다 유지\0\0" });
				Hint({ "1 hides replaceable vanilla floor mist meshes (never Disable, safe for saves) and boosts ground fog there; 0 keeps vanilla mist and thins ground fog inside it.",
					"1은 대체 가능한 바닐라 바닥 안개 메쉬를 임시로 숨기고(세이브 무영향) 그 자리에 바닥 안개를 보강합니다. 0은 바닐라 안개를 두고 겹침만 줄입니다." });
				if (Settings::interiorVanillaMist == 1) {
					Choice({ "Vanilla mist scope", "바닐라 안개 대체 범위" }, "Interior", "VanillaMistScope", Settings::interiorVanillaMistScope,
						{ "0: Floor mist only (fxmistlow*, safe)\0001: Extended floor & rolling mist\0\0",
							"0: 바닥 안개만 (fxmistlow*, 안전 기본값)\0001: 확장 바닥·흐르는 안개 포함\0\0" });
					Hint({ "0 targets only fxmistlow* floor mist; 1 adds volume/street/rolling mist while always excluding light beams, waterfalls, smoke and dust.",
						"0은 fxmistlow* 바닥 안개만 대상으로 하며, 1은 볼륨·흐르는 안개까지 확장합니다 (빛줄기·폭포·연기·먼지는 항상 제외)." });
					Float({ "Base floor scale", "일반 바닥 기본 배율" }, "Interior", "BaseFloorScale", Settings::interiorBaseFloorScale, 0.0f, 2.0f, "%.2f",
						{ "Ground fog density on normal floors in Replace mode (0.75 = thin floor everywhere, 0.0 = only where vanilla mist stood).",
							"대체 모드에서 일반 바닥에 남기는 기본 안개 배율 (0.75 = 얇은 기본 안개 유지, 0.0 = 바닐라 안개 자리만 표시)." });
					Float({ "Replaced mist boost", "대체 자리 밀도 배율" }, "Interior", "VanillaMistBoost", Settings::interiorVanillaMistBoost, 0.5f, 3.0f, "%.2f",
						{ "Ground fog density multiplier at spots where vanilla floor mist was replaced.",
							"바닐라 바닥 안개를 대체한 자리에 적용할 바닥 안개 밀도 배율." });
				} else if (Settings::interiorVanillaMist == 0) {
					Float({ "Vanilla mist suppression", "바닐라 안개 겹침 감쇠" }, "Interior", "VanillaMistSuppression", Settings::interiorVanillaMistSuppression, 0.0f, 1.0f, "%.2f",
						{ "Thins ground fog inside unreplaced vanilla mist boxes so overlapping mist does not over-brighten.",
							"대체되지 않은 바닐라 안개 상자 자리의 바닥 안개를 줄여 겹쳐 뿌얘지지 않게 합니다." });
				}
				Float({ "Random variation", "던전·날짜별 랜덤 변이" }, "Interior", "RandomVariation", Settings::interiorRandomVariation, 0.0f, 1.0f, "%.2f",
					{ "Varies indoor density and height per dungeon and calendar day, plus slow breathing over game hours (0 = fixed).",
						"던전과 게임 날짜마다 실내 안개 짙기·높이가 달라지고 시간에 따라 완만히 변화합니다 (0 = 고정)." });
				Float({ "Weather coupling", "바깥 날씨·한기 연동" }, "Interior", "WeatherCoupling", Settings::interiorWeatherCoupling, 0.0f, 1.0f, "%.2f",
					{ "How much exterior rain, snow and cold thicken indoor fog (caves/mines respond more than sealed ruins; 0 = off).",
						"바깥 비·눈·추위가 실내 안개 짙기에 미치는 비중 (동굴·광산은 크게, 밀폐 유적은 작게 반영; 0 = 끔)." });
			}

			UI::EndDisabled();
		}

		// Tab 4: Fluid swirls, cliff cascade, actor wakes, fire/torch, projectiles & stealth gameplay.
		void RenderReactionsTab()
		{
			if (Group({ "Swirls, Slopes & Cliff Cascade", "소용돌이·경사·절벽 흘러내림" }, "GrpReactSwirl", true)) {
				Float({ "Swirl strength", "소용돌이 세기" }, "Wind", "ActorEddies", Settings::actorEddies, 0.0f, 20.0f, "%.2f",
					{ "Strength of swirling eddies shed behind footsteps and weapon swings (0 = off, 1.05 = default).",
						"발걸음과 무기 휘두르기 뒤에 생기는 소용돌이의 회전 세기입니다 (0 = 끔, 1.05 = 기본값)." });
				Float({ "Swirl size", "소용돌이 크기" }, "Wind", "EddyRadiusScale", Settings::eddyRadiusScale, 0.2f, 10.0f, "%.2f",
					{ "Independent radius multiplier for both walking and weapon-blade eddies (1.2 = default).",
						"걷기 및 무기 칼날 소용돌이 반경의 독립 배율입니다 (1.2 = 기본값)." });
				Float({ "Vorticity retention", "와도(말림) 유지력" }, "Wind", "Vorticity", Settings::vorticity, 0.0f, 20.0f, "%.2f",
					{ "Keeps small swirls curling instead of smoothing out (higher = sharper curls).",
						"생긴 작은 소용돌이가 퍼지지 않고 계속 말려 도는 세기입니다." });
				Float({ "Downhill slope flow", "경사면 내리막 흐름" }, "Wind", "SlopeFlow", Settings::slopeFlow, 0.0f, 3.0f, "%.2f",
					{ "Cold outdoor fog gently slides downhill along slopes into hollows and valleys (0 = off, 0.8 = default).",
						"야외 안개가 언덕과 비탈 경사를 따라 낮은 골짜기로 흘러내리는 세기입니다 (0 = 끔, 0.8 = 기본값)." });
				Float({ "Cliff spillover cascade", "절벽·단차 흘러내림" }, "Wind", "CliffCascade", Settings::cliffCascade, 0.0f, 3.0f, "%.2f",
					{ "Fog spills over elevated cliff and ledge edges as a falling curtain onto lower ground (0 = off, 0.65 = default).",
						"높은 지형·절벽 가장자리에서 아래쪽 지면으로 안개가 폭포처럼 흘러내려 착지하는 세기입니다 (0 = 끔, 0.65 = 기본값)." });
			}

			if (Group({ "Actor Push, Fire & Torch", "캐릭터·불·횃불 반응" }, "GrpReactActor", true)) {
				Float({ "Actor body radius", "몸통 반응 반경" }, "Wind", "ActorRadius", Settings::actorRadius, 10.0f, 300.0f, "%.0f",
					{ "Reach of an actor's body drag and wake width (units; 70 = 1 m).",
						"캐릭터 몸통이 공기를 끌고 갈라놓는 반경입니다 (게임 단위, 70 = 1 m)." });
				Float({ "Actor push strength", "몸통 밀기 세기" }, "Wind", "ActorPush", Settings::actorPush, 0.0f, 30.0f, "%.2f",
					{ "How strongly moving actors part the fog along their path (0 = off).",
						"이동하는 캐릭터가 안개를 좌우로 가르는 세기입니다 (0 = 끔)." });
				Float({ "Wake evaporation", "궤적 증발량" }, "Wind", "WakeEvaporate", Settings::wakeEvaporate, 0.0f, 30.0f, "%.2f",
					{ "How deeply a moving actor's trail thins behind them before refilling (0 = off).",
						"캐릭터가 지나간 자리가 옅어지는 깊이입니다 (0 = 끔)." });
				Float({ "Fires clear fog", "불이 안개를 걷음" }, "Wind", "FireClear", Settings::fireClear, 0.0f, 2.0f, "%.2f",
					{ "Campfires, braziers, forges and fire spells' burning ground clear the fog round them (0 = off; 0.3 = within a few seconds).",
						"모닥불, 화로, 대장간 화덕, 불 마법이 남긴 바닥 불이 둘레의 안개를 걷어 냅니다 (0 = 끔, 0.3 = 몇 초 안에)." });
				Float({ "Torches thin fog", "횃불이 안개를 옅게 함" }, "Wind", "TorchClear", Settings::torchClear, 0.0f, 0.2f, "%.3f",
					{ "A torch in someone's hand thins the fog a little round them (0 = off).", "횃불을 든 사람 둘레의 안개가 조금 옅어집니다 (0 = 끔)." });
				Float({ "Torch reach", "횃불 범위" }, "Wind", "TorchReach", Settings::torchReach, 20.0f, 300.0f, "%.0f",
					{ "Radius of that thinning (units; 70 = 1 m).", "옅어지는 범위의 반지름 (게임 단위, 70 = 1 m)." });
			}

			if (Group({ "Projectiles & Spells", "투사체·마법 홈" }, "GrpReactProj", false)) {
				Float({ "Projectile grooves", "투사체 홈" }, "Wind", "ProjectileTrails", Settings::projectileTrails, 0.0f, 1.0f, "%.2f",
					{ "Arrows and spell projectiles flying through the fog leave a groove that closes again (1 = down to their height, 0 = off).",
						"안개 속을 지나가는 화살과 마법 투사체가 홈을 남기고, 홈은 다시 메워집니다 (1 = 투사체 높이까지, 0 = 끔)." });
				Float({ "Arrow groove size", "화살 홈 크기" }, "Wind", "ProjectileArrowRadius", Settings::projectileArrowRadius, 10.0f, 300.0f, "%.0f",
					{ "Size of an arrow's groove (units; about 1.7 x this wide at half depth).", "화살 홈의 크기 (게임 단위, 절반 깊이에서 폭은 이 값의 약 1.7배)." });
				Float({ "Spell groove size", "마법 홈 크기" }, "Wind", "ProjectileSpellRadius", Settings::projectileSpellRadius, 10.0f, 300.0f, "%.0f",
					{ "Size of a spell projectile's groove (fire spells 1.25 x).", "마법 투사체 홈의 크기 (불 마법은 1.25배)." });
				Float({ "Projectile air push", "투사체 공기 밀기" }, "Wind", "ProjectilePush", Settings::projectilePush, 0.0f, 2.0f, "%.2f",
					{ "Projectiles push the air along their flight; spells part the fog to their sides (0 = off).",
						"투사체가 날아가며 공기를 밀고, 마법은 안개를 양옆으로 가릅니다 (0 = 끔)." });
				Float({ "Groove time", "홈 유지 시간" }, "Wind", "ProjectileDuration", Settings::projectileDuration, 0.3f, 10.0f, "%.1f",
					{ "Seconds until an arrow's groove has closed (spells 1.4 x, fire 2 x).", "화살 홈이 다 메워질 때까지의 초 (마법 1.4배, 불 2배)." });
				FlagInt({ "O tunnel", "O자 터널" }, "Wind", "ProjectileTunnel", Settings::projectileTunnel,
					{ "On (default): a round tunnel along the flight with fog over and under it (O). Off: a groove opens from the fog's top down to the projectile (V).",
						"켬(기본값): 날아간 길을 따라 위아래로 안개가 남는 둥근 터널(O자). 끔: 안개 윗면부터 투사체 높이까지 파인 홈(V자)." });
				UI::BeginDisabled(Settings::projectileTunnel == 0);
				Float({ "Tunnel size", "터널 크기" }, "Wind", "ProjectileTunnelRadius", Settings::projectileTunnelRadius, 10.0f, 120.0f, "%.0f",
					{ "Radius of the tunnel (units; 70 = 1 m).", "터널의 반지름 (게임 단위, 70 = 1 m)." });
				Float({ "Tunnel edge noise", "터널 가장자리 결" }, "Wind", "ProjectileTunnelNoise", Settings::projectileTunnelNoise, 0.0f, 1.0f, "%.2f",
					{ "How torn the tunnel's wall is, with a few wisps left inside (0 = a clean cut).",
						"터널 벽이 얼마나 잘게 찢겨 보이는지와 안쪽에 남는 가는 안개 (0 = 매끈하게 잘림)." });
				UI::EndDisabled();
#if defined(EXCLUSIVE_SKYRIM_VR)
				FlagInt({ "Impact & explosion hooks (VR experimental)", "착탄·폭발 훅 (VR 실험)" }, "Wind", "VRProjectileHooks", Settings::vrProjectileHooks,
					{ "Experimental VR opt-in (off by default): installs the projectile impact and explosion vtable hooks (VR slots 0xBE / 0xA3, unverified live in VR). Needs a game restart; turn back off in GroundFog.ini if it crashes.",
						"VR 실험용 선택 기능 (기본 끔): 투사체 착탄·폭발 vtable 훅(VR 슬롯 0xBE / 0xA3, 실기 미검증)을 설치합니다. 게임 재시작이 필요하며, 튕길 경우 GroundFog.ini에서 VRProjectileHooks = 0으로 끄세요." });
#endif
			}

			if (Group({ "Gameplay (Stealth)", "게임플레이 (잠입)" }, "GrpReactStealth", false)) {
				FlagInt({ "Fog hides actors", "안개 속 잠입" }, "Gameplay", "FogSight", Settings::fogSight,
#if defined(EXCLUSIVE_SKYRIM_VR)
					{ "Actors seen through fog are seen in less light. VR experimental: detection addresses are unverified in VR (guarded by a byte check; logs and stays off if unmatched). Turning it on for the first time needs a restart.",
						"안개 너머의 상대를 더 어두운 곳에 있는 것으로 봅니다. VR 실험 기능: VR 주소가 미검증 상태이며(지문 검사로 불일치 시 자동 꺼짐) 처음 켤 때는 게임 재시작이 필요합니다." });
#else
					{ "Actors seen through fog are seen in less light. Turning it on for the first time needs a restart; after that it follows this box at once.",
						"안개 너머의 상대를 더 어두운 곳에 있는 것으로 봅니다. 처음 켤 때는 게임을 다시 시작해야 하고, 그 뒤로는 이 칸을 따라 바로 바뀝니다." });
#endif
				UI::BeginDisabled(Settings::fogSight == 0);
				Float({ "Fog hiding strength", "안개 잠입 세기" }, "Gameplay", "FogSightStrength", Settings::fogSightStrength, 0.0f, 1.0f, "%.2f",
					{ "How much of the fog's hiding is used (1 = thick fog counts as full darkness).", "안개가 가려 주는 정도 (1 = 짙은 안개는 완전한 어둠과 같음)" });
				UI::EndDisabled();
			}
		}

		// Tab 5: Sun, colour, shadows, scattering & local lights.
		void RenderLightTab()
		{
			if (Group({ "Sun & Colour", "태양·색감" }, "GrpLightSun", true)) {
				Float({ "Sun colour mix", "햇빛 색 비중" }, "Render", "SunMix", Settings::sunMix, 0.0f, 2.0f, "%.2f",
					{ "How much direct sunlight tints the fog by day (0 = sky colour only; attenuated automatically in rain, snow and cloud).",
						"낮에 직사광선 색이 안개에 섞이는 비율 (0 = 하늘색만, 비·눈·흐림에서는 자동으로 줄어듭니다)." });
				Float({ "Colour saturation", "안개 채도" }, "Render", "ColorSaturation", Settings::colorSaturation, 0.0f, 1.0f, "%.2f",
					{ "Desaturates outdoor ground fog colour toward neutral grey while keeping brightness (1 = weather colour as lit, 0 = neutral).",
						"야외 땅안개의 밝기는 유지하면서 색감만 차분하게 줄입니다 (1 = 날씨 색 그대로, 0 = 무채색)." });
				Float({ "Match game haze hue", "게임 원경 안개 색 맞춤" }, "Render", "FogColorMatch", Settings::fogColorMatch, 0.0f, 1.0f, "%.2f",
					{ "Blends outdoor ground fog hue toward the game's near distance-fog colour (0 = sky & sun lighting, 1 = match game fog hue).",
						"야외 땅안개의 색조를 게임의 기본 안개(헤이즈) 색에 맞춥니다 (0 = 하늘·햇빛 조명, 1 = 게임 안개 색조)." });
			}

			if (Group({ "Shadows & Scattering", "그림자·음영·번짐" }, "GrpLightShade", true)) {
				Float({ "Scene shadows", "장면 그림자" }, "Render", "SceneShadow", Settings::sceneShadow, 0.0f, 1.0f, "%.2f",
					{ "Trees and terrain cast the sun's shadows on the fog by day (needs Sun shadow; 0 = off).",
						"낮에 나무와 지형의 햇빛 그림자가 안개에 드리워짐 (햇빛 가림 필요, 0 = 끔)." });
				Float({ "Sun shadow", "햇빛 가림" }, "Render", "SunShadow", Settings::sunShadow, 0.0f, 4.0f, "%.2f",
					{ "The fog shades itself from the sun: lit tops, bluer depths (0 = off; 1 = physical).",
						"안개가 스스로 햇빛을 가립니다. 윗면은 밝고 깊은 곳은 푸르게 (0 = 끔, 1 = 물리 기준)." });
				Float({ "Sky self-shade", "안개 자체 음영" }, "Render", "SkySelfShade", Settings::skySelfShade, 0.0f, 4.0f, "%.2f",
					{ "Deep fog shades itself from sky light above using settled depth so wakes do not glow (0 = off).",
						"위쪽 안개량만큼 깊은 안개에 자체 음영을 넣어 입체감을 살리고 흔적이 밝게 튀지 않게 합니다 (0 = 끔)." });
				Float({ "Shade brightness", "그늘 밝기" }, "Render", "ShadeBrightness", Settings::shadeBrightness, 0.0f, 1.0f, "%.2f",
					{ "Brightness of fully shaded fog.", "햇빛이 완전히 가려진 안개의 밝기." });
				Float({ "Glow strength", "햇빛 번짐 세기" }, "Render", "GlowStrength", Settings::glowStrength, 0.0f, 2.0f, "%.2f",
					{ "Glow of the fog toward the sun.", "해 쪽을 볼 때 안개가 빛나는 정도." });
				Float({ "Glow spread", "햇빛 번짐 집중도" }, "Render", "GlowAnisotropy", Settings::glowAnisotropy, 0.0f, 0.95f, "%.2f",
					{ "How tightly the glow gathers around the sun (higher is tighter).", "햇빛 번짐이 해 둘레에 얼마나 모이는지 (높을수록 좁게)." });
			}

			if (Group({ "Local Lights (Torches & Spells)", "주변 광원 (횃불·마법)" }, "GrpLightLocal", false)) {
				Int({ "Local lights", "주변 광원 수" }, "Render", "LocalLights", Settings::localLights, 0, 16,
					{ "Torches, fires and spells that light the fog round them (0 = off).", "주변 안개를 비추는 횃불·불·마법 빛의 수 (0 = 끔)." });
				UI::BeginDisabled(Settings::localLights == 0);
				Float({ "Local light strength", "광원 세기" }, "Render", "LocalLightStrength", Settings::localLightStrength, 0.0f, 4.0f, "%.2f",
					{ "Brightness of the glow around lights (weaker by day).", "광원 둘레 빛의 밝기 (낮에는 약해짐)." });
				Float({ "Local light reach", "광원 범위" }, "Render", "LocalLightReach", Settings::localLightReach, 0.25f, 3.0f, "%.2f",
					{ "How far the glow spreads, times each light's radius.", "빛이 퍼지는 거리 (각 광원 반경의 배수)." });
				Flag({ "Spell lights", "마법 빛" }, "Render", "LocalLightSpells", Settings::localLightSpells,
					{ "On: spells and staffs held ready light the fog round them. Off: only torches and fires do.",
						"켬: 손에 든 마법과 지팡이의 빛도 주변 안개를 비춤. 끔: 횃불과 불만 비춤." });
				UI::EndDisabled();
			}
		}

		// Tab 6: Quality presets, raymarch sampling, half-res toggles & diagnostics/reset.
		void RenderQualityDebugTab()
		{
			if (Group({ "Low-Spec Preset", "저사양 프리셋" }, "GrpQualPreset", true)) {
				Choice({ "Low-spec mode", "저사양 모드" }, "General", "LowSpec", Settings::lowSpec,
					{ "Off\0Low\0Lower (no far fog)\0\0", "끔\0낮게\0더 낮게 (먼 안개 끔)\0\0" });
				Hint({ "For slow PCs. Low: fewer raymarch steps, lower fog resolution, looser edge matching, fine detail, warp, hand parting, outdoor & indoor stylized mix, "
					   "indoor wisps, cliff spillover & swirl flow (Carry) off, a coarser wind grid with fewer pressure sweeps, fewer lights, no far pools, and one wind step "
					   "a frame down to 20 fps. Lower: the same and no far fog. Settings left at their default take the low values; settings you changed keep yours. "
					   "Switching rebuilds the fog for a few seconds.",
					"느린 PC용. 낮게: 레이마치 단계·안개 해상도·바람 격자·압력 계산·광원 수를 줄이고 근거리 세밀도·말림 왜곡·손 갈라짐·야외/실내 젤다풍 비율·실내 실안개·"
					"절벽·단차 흘러내림·흐름·소용돌이(Carry)와 먼 웅덩이를 끕니다. 더 낮게: 여기에 먼 안개도 끕니다. 기본값 그대로인 설정은 저사양 값으로 바뀌고, "
					"직접 바꾼 설정은 유지됩니다." });
				if (Settings::lowSpec > 0) {
					UI::TextWrapped("%s", T({ "Low-spec mode is on: settings left at their default use the low values, so a slider "
											  "moved back to its default returns to the low value.",
						"저사양 모드가 켜져 있습니다. 기본값 그대로인 설정은 저사양 값을 쓰므로, 슬라이더를 기본값으로 옮기면 "
						"저사양 값으로 돌아갑니다." }));
				}
			}

			if (Group({ "Resolution & Raymarching", "해상도·레이마치" }, "GrpQualRay", true)) {
				FloatOnRelease({ "Raymarch scale", "레이마치 해상도" }, "Render", "RaymarchScale", Settings::raymarchScale, 0.25f, 1.0f, "%.3f",
					{ "Resolution of the fog against the screen. Higher is sharper and costs more GPU time.",
						"화면 대비 안개의 해상도. 높을수록 선명하지만 GPU 시간이 더 듭니다." });
				Int({ "Raymarch steps", "레이마치 단계 수" }, "Render", "RaymarchSteps", Settings::raymarchSteps, 8, 48,
					{ "Samples along each ray.", "시선 하나를 따라 안개를 몇 번 계산하는지." });
				Float({ "Temporal blend", "프레임 섞기" }, "Render", "TemporalBlend", Settings::temporalBlend, 0.0f, 1.0f, "%.2f",
					{ "Weight of the new frame against the last ones (0 = off). Lower is smoother over bushes, slower to follow changes.",
						"새 프레임을 이전 프레임들과 섞는 비율 (0 = 끔). 낮을수록 덤불 위가 부드럽지만 변화를 늦게 따라갑니다." });
				FlagInt({ "Smooth upsampling", "부드러운 확대" }, "Render", "UpsampleKernel", Settings::upsampleKernel,
					{ "Smooth weights when the fog is stretched to the screen.", "안개를 화면 크기로 늘릴 때 픽셀을 부드럽게 섞습니다." });
				FlagInt({ "Checkerboard depth", "체커보드 깊이" }, "Render", "DepthPick", Settings::depthPick,
					{ "Alternate the nearest and farthest pixel per fog texel: cleaner fog at bush and leaf edges.",
						"안개 텍셀마다 가장 가까운 픽셀과 가장 먼 픽셀을 번갈아 씁니다. 덤불과 나뭇잎 가장자리의 안개가 깔끔해집니다." });
				FlagInt({ "Golden-ratio noise", "황금비 노이즈" }, "Render", "NoisePattern", Settings::noisePattern,
					{ "Spread the sample offsets evenly over frames.", "계산하는 위치를 프레임마다 고르게 흩뜨립니다." });
			}

			if (Group({ "Half-Resolution Optimizations", "성능 최적화 토글" }, "GrpQualOpt", false)) {
				FlagInt({ "Two-pass composite", "합성 두 번에 나누기" }, "Render", "CompositeSplit", Settings::compositeSplit,
					{ "On: pixels the low-resolution fog already covers are drawn first, and only the rest compute their own fog. Same picture, lighter.",
						"켬: 낮은 해상도 안개로 채울 수 있는 점을 먼저 그리고, 나머지 점만 따로 계산합니다. 화면은 같고 더 가볍습니다." });
				FlagInt({ "Light glow at half resolution", "광원 빛 절반 해상도" }, "Render", "LocalLightHalfRes", Settings::localLightHalfRes,
					{ "On: the lights' glow is computed at the fog's own (lower) resolution, much cheaper. Off: per screen pixel.",
						"켬: 광원 빛을 안개와 같은 낮은 해상도로 계산해 훨씬 가볍습니다. 끔: 화면 점마다 계산." });
				FlagInt({ "Far fog at half resolution", "원거리 안개 절반 해상도" }, "Render", "FarFogHalfRes", Settings::farFogHalfRes,
					{ "On: the far ground layer and far pools are computed at the fog's lower resolution (edges stay full resolution). Off: per screen pixel.",
						"켬: 먼 지면 안개와 먼 웅덩이를 안개와 같은 낮은 해상도로 계산합니다(경계는 원래 해상도 유지). 끔: 화면 점마다 계산." });
			}

			if (Group({ "Diagnostics & Reset", "진단·설정 초기화" }, "GrpQualDebug", false)) {
				Choice({ "Debug view", "디버그 화면" }, "General", "DebugView", Settings::debugView,
					{ "Off\0Near fog in magenta\0Full resolution, 64 steps\0Full resolution, raymarch steps\0Sun shadow map\0\0",
						"끔\0가까운 안개를 자홍색으로\0전체 해상도, 64단계\0전체 해상도, 레이마치 단계 수\0햇빛 그림자 맵\0\0" });
				Int({ "Shadow matrix mode", "그림자 행렬 방식" }, "General", "ShadowMatrixMode", Settings::shadowMatrixMode, 0, 3,
					{ "Diagnosis for the sun shadow map view (Debug view 4): 0 = Community Shaders' convention.",
						"햇빛 그림자 맵 화면(디버그 화면 4) 진단용. 0 = Community Shaders 방식." });
				Flag({ "Profiler", "성능 기록" }, "General", "EnableProfiler", Settings::profiler,
					{ "Log GPU and CPU times every 10 s.", "10초마다 GPU와 CPU 시간을 로그에 남깁니다." });

				UI::Spacing();
				// two clicks within 5 s: the first only arms it (a slip on the button would throw every setting away)
				const auto now = std::chrono::steady_clock::now();
				const bool armed = now < g_resetArmedUntil;
				if (UI::Button(Label(armed ? Tr{ "Click again to reset everything", "한 번 더 누르면 모두 되돌립니다" }
										   : Tr{ "Reset all settings to defaults", "모든 설정을 기본값으로 되돌리기" },
								   "ResetDefaults")
							   .c_str())) {
					if (armed) {
						g_resetResult = Settings::ResetToDefaults() ? 1 : -1;
						g_lastOutdoorPreset = 0;   // the "Applied: ..." label no longer describes the ini
						g_lastIndoorPreset = 0;
						g_resetArmedUntil = {};
					} else {
						g_resetArmedUntil = now + std::chrono::seconds(5);
						g_resetResult = 0;
					}
				}
				Hint({ "Puts the shipped GroundFog.ini back (the menu language and low-spec mode stay). The ini as it was is kept as "
					   "GroundFog.ini.bak. Settings read at game start take effect after a restart.",
					"모드와 함께 배포된 GroundFog.ini로 되돌립니다(메뉴 언어와 저사양 모드는 유지). 지금 설정은 GroundFog.ini.bak으로 "
					"남습니다. 게임 시작 때 읽는 설정은 다시 시작해야 반영됩니다." });
				if (g_resetResult == 1) {
					UI::TextWrapped("%s", T({ "Reset. The old settings are in GroundFog.ini.bak.", "되돌렸습니다. 이전 설정은 GroundFog.ini.bak에 있습니다." }));
				} else if (g_resetResult == -1) {
					UI::TextWrapped("%s", T({ "Could not reset: see GroundFog.log.", "되돌리지 못했습니다. GroundFog.log를 확인하세요." }));
				}
			}
		}

		void __stdcall Render()
		{
			g_anyActive = false;

			// Top bar: master Enable + compact Language selector, always visible above the tabs.
			Flag({ "Enable GroundFog", "GroundFog 켜기" }, "General", "Enable", Settings::enable,
				{ "Draw the ground fog.", "땅안개를 그립니다." });
			UI::SameLine(0.0f, 24.0f);
			UI::SetNextItemWidth(130.0f);
			Choice({ "Language", "언어" }, "General", "MenuLanguage", Settings::menuLanguage, { "English\0한국어\0\0", "English\0한국어\0\0" });
			UI::TextDisabled("%s", T({ "Changes apply live and save to GroundFog.ini on release.",
									   "바꾼 값은 바로 적용되고, 손을 떼면 GroundFog.ini에 저장됩니다." }));
			if (!g_running) {
				UI::TextWrapped("%s", T({ "GroundFog was off when the game started: tick Enable, then restart the game.",
										  "게임을 시작할 때 GroundFog가 꺼져 있었습니다. 'GroundFog 켜기'를 체크한 뒤 게임을 다시 시작하세요." }));
			}
			UI::Spacing();

			if (UI::BeginTabBar("GroundFogTabs", 0)) {
				if (Tab({ "Presets & Shared", "프리셋·공용" }, "TabStyleShared")) {
					RenderStyleSharedTab();
					UI::EndTabItem();
				}
				if (Tab({ "Outdoor", "야외 안개" }, "TabOutdoor")) {
					RenderOutdoorTab();
					UI::EndTabItem();
				}
				if (Tab({ "Interior", "실내 안개" }, "TabInterior")) {
					RenderInteriorTab();
					UI::EndTabItem();
				}
				if (Tab({ "Reactions", "반응·잠입" }, "TabReactions")) {
					RenderReactionsTab();
					UI::EndTabItem();
				}
				if (Tab({ "Light & Colour", "빛·색상" }, "TabLight")) {
					RenderLightTab();
					UI::EndTabItem();
				}
				if (Tab({ "Quality & Debug", "품질·진단" }, "TabQuality")) {
					RenderQualityDebugTab();
					UI::EndTabItem();
				}
				UI::EndTabBar();
			}

			// While a control is held, the ini is not re-read: a reload set off by the last save would put the old value
			// back into the one being edited (and could be what its release saves; Codex review 2026-11-17). The hold
			// lapses on its own when the page stops drawing (the menu closed with a control held).
			if (g_anyActive) {
				Settings::HoldReload();
			}
		}
	}

	void Register(bool a_running)
	{
		g_running = a_running;
		if (!SKSEMenuFramework::IsInstalled() || !GetMenuFrameworkModule()) {
			logger::info("[Menu] SKSE Menu Framework not found: no settings page (edit GroundFog.ini instead)");
			return;
		}
		SKSEMenuFramework::SetSection("GroundFog");
		SKSEMenuFramework::AddSectionItem("Settings", Render);
		logger::info("[Menu] settings page registered with SKSE Menu Framework");
	}
}
