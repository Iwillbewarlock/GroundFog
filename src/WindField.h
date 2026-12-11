#pragma once

// Game side of the shared wind + fog grid: gathers the base wind (Sky, written by Dynamic Wind, only read
// here), moving actors and magic impacts, and steps WindSim once per drawn frame (twice when the frame is longer
// than 1/30 s, WindRules::StepsPerFrame). The grid covers the same square as the terrain height grid and moves
// with it.

namespace WindField
{
	struct Stats
	{
		std::uint64_t steps{ 0 };           // frames the field stepped (one or two steps each)
		std::uint64_t substeps{ 0 };        // the steps themselves (0.4.1: the profiler's [WIND] line)
		std::uint64_t twoStepFrames{ 0 };   // frames longer than 1 / [Wind] SingleStepFps, taken in two steps
		std::uint64_t skippedFrames{ 0 };   // frames StepEvery 2 left as they were
		std::uint64_t shifts{ 0 };
		std::uint64_t resets{ 0 };
		std::uint64_t impacts{ 0 };    // projectile hits, explosions, shouts queued
		std::uint32_t lastActors{ 0 };
		std::uint32_t lastBlasts{ 0 };
		std::uint64_t projectilesSeen{ 0 };   // flying arrows and spell projectiles inside the field, summed over frames
		std::uint64_t arrowHits{ 0 };         // arrow and bolt hits queued as small holes
		std::uint32_t streakRows{ 0 };        // projectile grooves held this frame (StreakTracker.h)
		std::uint32_t streakRowsMax{ 0 };
		std::uint32_t streakEvicted{ 0 };     // grooves dropped early because the rows were full
		std::uint32_t pushers{ 0 };        // projectile air-push capsules this frame (FillPushers)
		float         windSpeedMin{ 1e9f };
		float         windSpeedMax{ -1e9f };
		float         windAngleMin{ 1e9f };
		float         windAngleMax{ -1e9f };
		bool          created{ false };
		std::string   error;
	};

	// Hooks projectile impacts and explosions. Call once at load.
	void Install();

	// Spell cast events (shouts). Call at kDataLoaded, when the event source exists.
	void RegisterEvents();

	// Decoupled grid input shared by outdoor Terrain::GetGrid() and indoor IndoorField (DESIGN-indoor-1a-draw.md section 3.3).
	struct GridInput
	{
		float                     originX{ 0.0f };
		float                     originY{ 0.0f };
		float                     cell{ 64.0f };         // outdoor height cell; indoor = sim texel
		int                       size{ 193 };           // outdoor height grid size; indoor = resolution + 1
		float                     extent{ 12288.0f };    // world side covered by the wind grid
		int                       shiftDx{ 0 };          // integer grid cell shift (outdoor: height cells; indoor: sim texels)
		int                       shiftDy{ 0 };
		bool                      rebuilt{ false };      // full reset of wind/fog/streaks
		bool                      indoor{ false };       // true = indoor 4-bit SideBits + CSIndoorLand + gentle curl drift
		bool                      indoorUploaded{ false }; // true on the frame new indoor floor textures were uploaded
		std::uint64_t             indoorEntryGen{ 0 };   // cell entry generation (clears indoor reaction caches on cell-to-cell transition)
		float                     indoorThickness{ 90.0f }; // current interior layer thickness for reaction height gating
		std::uint64_t             heightRev{ 0 };
		ID3D11ShaderResourceView* heights{ nullptr };    // outdoor InHeight or indoor IndoorFloorZ
		ID3D11ShaderResourceView* floorMeta{ nullptr };  // indoor IndoorFloorMeta (t8)
		ID3D11ShaderResourceView* sideBits{ nullptr };   // indoor IndoorSideBits (t10)
	};

	// One step. a_heights is the terrain height texture (walls come from it). Returns false if not ready.
	// True when this frame's Update left the field as it was ([Wind] StepEvery 2): the columns need no rebuilding.
	bool SkippedThisFrame();
	bool Update(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, ID3D11ShaderResourceView* a_heights, std::uint64_t a_heightRev = 0);
	bool UpdateWithGrid(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, const GridInput& a_grid);
	bool IndoorMode();

	void Reset();

	// Builds the fog columns (H, W, ground) for the raymarch from the current field. Call after Update.
	void BuildColumns(ID3D11DeviceContext* a_ctx, ID3D11ShaderResourceView* a_heights, ID3D11ShaderResourceView* a_place = nullptr,
		std::array<float, 4> a_placeParams = { 1.0f, 0.0f, 1.0f, 0.0f }, std::array<float, 4> a_steamParams = { 0.0f, 0.0f, 0.0f, 0.0f },
		std::array<float, 4> a_placeGrid = { 0.0f, 0.0f, 0.0f, 0.0f }, std::array<float, 4> a_look = { 0.0f, 0.0f, 0.0f, 0.0f },
		ID3D11ShaderResourceView* a_coarse = nullptr, std::array<float, 4> a_coarseGrid = { 0.0f, 0.0f, 0.0f, 0.0f },
		std::array<float, 4> a_coarseParams = { 0.0f, 0.0f, 0.0f, 0.0f }, std::uint64_t a_heightRev = 0, bool a_indoor = false,
		float a_thicknessOverride = 0.0f);
	std::uint64_t             LandCacheHits();
	std::uint64_t             LandCacheMisses();
	std::uint64_t             WallCacheHits();
	std::uint64_t             WallCacheMisses();
	ID3D11ShaderResourceView* ColumnSrv();
	ID3D11ShaderResourceView* UpperSrv();   // the tall layer (steam, pooled fog) next to ColumnSrv
	// Bumped whenever ColumnSrv or UpperSrv is written, cleared, or recreated (0 until ready).
	std::uint64_t             ColumnRevision();
	int                       ColumnResolution();   // side length in texels (0 until ready)
	ID3D11Texture2D*          ColumnTexture();   // the two maps' textures, for FogSight's CPU copy (nullptr until ready)
	ID3D11Texture2D*          UpperTexture();
	ID3D11ShaderResourceView* ReliefSrv();   // the column height factor - 1 (relief shading) next to ColumnSrv
	ID3D11ShaderResourceView* CascadeSrv();  // conservative cliff/ledge spillover curtain (topZ*m, botZ*m, m, phase)
	ID3D11ShaderResourceView* CarrySrv();   // cumulative origin - position displacement (world units)
	ID3D11ShaderResourceView* VelSrv();     // simulated air velocity (units/s) for churn lift / flow advection
	ID3D11ShaderResourceView* FlowGradSrv(); // precomputed 2D FlowGradient scalar (R16_FLOAT) for FlowNoise shear guard
	void ChurnBase(float& a_x, float& a_y, float& a_allowance);   // base wind and gust allowance (units/s) the churn is measured beyond
	ID3D11ShaderResourceView* FogSrv();     // simulated fog field (x = rho, y = delta) for settled-depth self-shading
	// Tunnel mode ([Wind] ProjectileTunnel 1): the grooves as round tubes for the march (RaymarchShaders TubeSetup): per row
	// a_out[i][0] = start x, y, z (world), radius there; a_out[i][1] = end x, y, z, radius there (the tube closes with age).
	// Returns the rows written, 0 when the mode is off. Render thread.
	int TubeRows(float (*a_out)[2][4], int a_max);
	// Sub-texel 3D player hand / forearm / blade capsules for HandParting (0 when off). Render thread.
	int HandRows(float (*a_out)[2][4], int a_max);

	// Where the field lies in the world, and whether it has been stepped.
	bool                      Ready();
	float                     OriginX();
	float                     OriginY();
	float                     Extent();
	float                     GustX();  // base wind travel, units (the fog shape drifts by it)
	float                     GustY();
	float                     DriftSpeed();   // base wind this frame, units/s: how fast the fog shape travels
	std::string               DescribeInput();   // the game's wind changes per frame since the last call ("wind input:" line); resets the window
	float                     SimTime();   // seconds the field has run (the column noise clock)

	const Stats& GetStats();
	// Profiler: read and reset fire/hazard reference scan peak times and counts since the last call.
	void         ConsumeScanTimes(double& a_fireMaxMs, double& a_hazardMaxMs, std::uint32_t& a_fireCount, std::uint32_t& a_hazardCount);
}
