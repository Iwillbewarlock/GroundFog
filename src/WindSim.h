#pragma once

// The shared wind + fog grid on the GPU. No game dependency: the plugin fills SimCB from game state, the
// offline check fills it by hand. All compute state it touches is saved and restored around each call.

#include "ShaderCache.h"
#include "WindShaders.h"

#include <d3d11.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

class WindSim
{
public:
	// a_fogSampling: [Wind] FogSampling, how CSAdvectFog reads the carried fog (0 = bilinear, 1 = Catmull-Rom held to the
	// 4 nearest texels, on the thin side only and only in air a body drags; WindShaders.h). It is compiled in, so a
	// change needs Create again.
	bool Create(ID3D11Device* a_device, int a_resolution, std::string& a_error, int a_fogSampling = 0);
	static std::string                   Source(int a_fogSampling);          // the shader text Create compiles
	static std::vector<ShaderCache::Job> ShaderJobs(int a_fogSampling = 0);   // what Create compiles, for the background compile
	void Release();
	[[nodiscard]] bool Ready() const { return _ready; }
	[[nodiscard]] bool IndoorLandReady() const { return _indoorLandReady; }
	[[nodiscard]] int  Resolution() const { return _res; }
	[[nodiscard]] int  FogSampling() const { return _fogSampling; }

	// Sets velocity 0, pressure 0, carry 0, fog (rho 1, delta 0).
	void Reset(ID3D11DeviceContext* a_ctx);

	// Moves every field by (a_sx, a_sy) texels: new(x, y) = old(x + sx, y + sy). Exposed texels get the rest state.
	void Shift(ID3D11DeviceContext* a_ctx, int a_sx, int a_sy);

	// One frame. a_heights may be null (no walls). a_pressureIterations Jacobi steps from a zero guess.
	// In indoor mode (a_cb.pushHead[2] > 0.5), pass the 4-bit SideBits SRV as a_sideBits (bound to t10).
	// a_wantCarry: run the 2-pass Carry (indoors and outdoors) on the last substep; it writes only the carry map, so false
	// leaves velocity and fog unchanged (the plugin passes [Render] FlowNoise > 0).
	void Step(ID3D11DeviceContext* a_ctx, const WindShaders::SimCB& a_cb, ID3D11ShaderResourceView* a_heights,
		int a_pressureIterations, ID3D11ShaderResourceView* a_sideBits = nullptr, std::uint64_t a_heightRev = 0,
		bool a_wantCarry = true, bool a_wantFlowGrad = true);
	// Multiple substeps in one frame with one ComputeGuard and one CSWall pass (a_heights and wallSlope stay unchanged across substeps).
	void StepMulti(ID3D11DeviceContext* a_ctx, const WindShaders::SimCB* a_cbs, int a_count, ID3D11ShaderResourceView* a_heights,
		int a_pressureIterations, ID3D11ShaderResourceView* a_sideBits = nullptr, std::uint64_t a_heightRev = 0,
		bool a_wantCarry = true, bool a_wantFlowGrad = true);

	// Populates _landCache and _wall from 1:1 indoor floor textures (CSIndoorLand) on indoor upload/recenter frames.
	void UpdateIndoorLand(ID3D11DeviceContext* a_ctx, const WindShaders::SimCB& a_cb, ID3D11ShaderResourceView* a_floorZ,
		ID3D11ShaderResourceView* a_floorMeta);

	[[nodiscard]] ID3D11ShaderResourceView* VelSrv() const { return _vel[_velCur].srv; }
	[[nodiscard]] ID3D11ShaderResourceView* FlowGradSrv() const { return _flowGrad.srv; }
	[[nodiscard]] ID3D11ShaderResourceView* CarrySrv() const { return _carry[_carryCur].srv; }
	[[nodiscard]] ID3D11Texture2D*          CarryTexture() const { return _carry[_carryCur].tex; }
	[[nodiscard]] ID3D11ShaderResourceView* FogSrv() const { return _fog[_fogCur].srv; }
	[[nodiscard]] ID3D11Texture2D*          FogTexture() const { return _fog[_fogCur].tex; }   // RG32F: x = rho, y = delta
	[[nodiscard]] ID3D11ShaderResourceView* ColumnSrv() const { return _column.srv; }
	[[nodiscard]] ID3D11Texture2D*          ColumnTexture() const { return _column.tex; }
	// Bumped on every Create, Release, Reset, and BuildColumns so callers can detect column / upper changes.
	[[nodiscard]] std::uint64_t             ColumnRevision() const { return _colRevision; }
	// The tall layer (steam, pooled fog): H, W per texel, same grid as the columns.
	[[nodiscard]] ID3D11ShaderResourceView* UpperSrv() const { return _upper.srv; }
	[[nodiscard]] ID3D11Texture2D*          UpperTexture() const { return _upper.tex; }
	// The column height factor's departure s - 1 per texel (CSColumn's height response; 0 while it is off), same grid,
	// for the composite's relief shading.
	[[nodiscard]] ID3D11ShaderResourceView* ReliefSrv() const { return _relief.srv; }
	[[nodiscard]] ID3D11Texture2D*          ReliefTexture() const { return _relief.tex; }
	[[nodiscard]] ID3D11ShaderResourceView* CascadeSrv() const { return _cascadeLastIndoor ? _cascade[_cascadeCur].srv : _cascadeSmooth.srv; }
	[[nodiscard]] ID3D11Texture2D*          CascadeTexture() const { return _cascade[_cascadeCur].tex; }

	// Fog columns for the raymarch from the current fog field and the height texture (see CSColumn).
	// a_place: PlacementRules grid at the height texture's size (nullptr = none); a_placeParams: PlaceCB
	// (radiation multiplier, steam cold, wind factor, unused). Defaults leave the columns as before.
	void BuildColumns(ID3D11DeviceContext* a_ctx, ID3D11ShaderResourceView* a_heights, float a_thickness, float a_time,
		float a_travelX, float a_travelY, ID3D11ShaderResourceView* a_place = nullptr, std::array<float, 4> a_placeParams = { 1.0f, 0.0f, 1.0f, 0.0f },
		std::array<float, 4> a_steamParams = { 0.0f, 0.0f, 0.0f, 0.0f },   // SteamP: evaporation, steam height, steam density, pool density
		std::array<float, 4> a_placeGrid = { 0.0f, 0.0f, 0.0f, 0.0f },     // PlaceG: placement texture origin x, y, cell, size (cell 0 = height grid)
		std::array<float, 4> a_look = { 0.0f, 0.0f, 0.0f, 0.0f },          // LookP: wisp amount, region value (RegionRules), height response (SurfaceResponse)
		ID3D11ShaderResourceView* a_coarse = nullptr,                        // coarse pools (ground, depth), RG32F
		std::array<float, 4> a_coarseGrid = { 0.0f, 0.0f, 0.0f, 0.0f },    // CoarseG: origin x, y, cell, size
		std::array<float, 4> a_coarseParams = { 0.0f, 0.0f, 0.0f, 0.0f },  // CoarseP: ground tolerance, depth limit
		std::uint64_t a_heightRev = 0,                                     // GPU height-texture revision (0 = always rebuild land cache)
		bool a_indoor = false);                                            // true = use UpdateIndoorLand cache and indoor CSColumn branch
	[[nodiscard]] std::uint64_t LandCacheHits() const { return _landCacheHits; }
	[[nodiscard]] std::uint64_t LandCacheMisses() const { return _landCacheMisses; }
	[[nodiscard]] std::uint64_t WallCacheHits() const { return _wallCacheHits; }
	[[nodiscard]] std::uint64_t WallCacheMisses() const { return _wallCacheMisses; }
	// BankDensity (PlaceCB FluffP.x) for the next BuildColumns: 0 = the banks scale the height only (as before), 1 = W too.
	void SetBankDensity(float a_value) { _bankDensity = a_value; }
	// Projectile grooves CSColumn applies from the next BuildColumns on (StreakTracker.h); count 0 = none.
	void SetStreaks(ID3D11DeviceContext* a_ctx, const WindShaders::StreakCB& a_rows);
	[[nodiscard]] ID3D11Texture2D*          VelTexture() const { return _vel[_velCur].tex; }
	[[nodiscard]] ID3D11Texture2D*          WallTexture() const { return _wall.tex; }

private:
	struct Target
	{
		ID3D11Texture2D*           tex{ nullptr };
		ID3D11ShaderResourceView*  srv{ nullptr };
		ID3D11UnorderedAccessView* uav{ nullptr };
	};

	enum Kernel
	{
		kShift,
		kWall,
		kCurl,
		kForce,
		kAdvectVel,
		kDivergence,
		kPressure,
		kSubtract,
		kAdvectFog,
		kAdvectCarryFwd,
		kAdvectCarry,
		kLandCache,
		kIndoorLand,
		kColumn,
		kFlowGrad,
		kCascadeMap,
		kCascadeStep,
		kCascadeSmooth,
		kKernelCount
	};

	struct LandCacheKey
	{
		ID3D11ShaderResourceView* heights{ nullptr };
		std::uint64_t             heightRev{ 0 };
		int                       res{ 0 };
		std::array<float, 4>      grid{};
		std::array<float, 4>      heightGrid{};
		float                     heightSize{ 0.0f };
		float                     wallSlope{ 0.0f };
		float                     cascadeMinDrop{ 0.0f };
		bool operator==(const LandCacheKey&) const = default;
	};

	bool CreateTarget(ID3D11Device* a_device, DXGI_FORMAT a_format, Target& a_out);
	void ReleaseTarget(Target& a_t);
	void SetIter(ID3D11DeviceContext* a_ctx, float a_x, float a_y, float a_z, float a_w);
	void Run(ID3D11DeviceContext* a_ctx, Kernel a_kernel);
	void RefreshCascadeSmooth(ID3D11DeviceContext* a_ctx);
	void ShiftOne(ID3D11DeviceContext* a_ctx, Target (&a_pair)[2], int& a_cur, std::array<float, 4> a_fill);

	std::array<ID3D11ComputeShader*, kKernelCount> _cs{};
	ID3D11Buffer*       _cb{ nullptr };
	ID3D11Buffer*       _iter{ nullptr };
	ID3D11Buffer*       _place{ nullptr };   // PlaceCB
	ID3D11Buffer*       _streak{ nullptr };  // StreakCB (b3, CSColumn)
	Target              _vel[2]{};
	Target              _fog[2]{};
	Target              _carry[2]{};    // RG16F: world-space origin - current position
	Target              _carryHat{};    // RG16F: MacCormack Pass A scratch
	Target              _pressure[2]{};
	Target              _div{};
	Target              _curl{};
	Target              _wall{};
	Target              _column{};
	Target              _upper{};      // R32G32: tall layer H, W
	Target              _relief{};     // R16: column height factor - 1 (CSColumn OutRelief)
	Target              _flowGrad{};   // R16: precomputed 2D FlowGradient scalar (CSFlowGrad -> Raymarch t22)
	Target              _landCache{};  // R32G32B32A32: cached ground/known, hollow, flat, wallFade (CSLandCache -> CSColumn)
	Target              _cascadeMap{};    // R32G32: static D8 steepest-descent code (dir + 16*role) and dropZ (CSCascadeMap)
	Target              _cascade[2]{};    // R32G32B32A32: pre-multiplied (topZ*m, botZ*m, m, phase) cliff spillover curtain
	Target              _cascadeSmooth{}; // R32G32B32A32: render-only 3x3 tent-smoothed outdoor cascade (CSCascadeSmooth)
	LandCacheKey        _landKey{};
	bool                _landCacheValid{ false };
	LandCacheKey        _wallKey{};
	bool                _wallCacheValid{ false };
	LandCacheKey        _cascadeMapKey{};
	bool                _cascadeMapValid{ false };
	bool                _cascadeDirty{ false };
	bool                _cascadeLastIndoor{ false };
	bool                _indoorLandReady{ false };
	std::uint64_t       _landCacheHits{ 0 };
	std::uint64_t       _landCacheMisses{ 0 };
	std::uint64_t       _wallCacheHits{ 0 };
	std::uint64_t       _wallCacheMisses{ 0 };
	int                 _velCur{ 0 };
	int                 _fogCur{ 0 };
	int                 _carryCur{ 0 };
	int                 _cascadeCur{ 0 };
	int                 _pressureCur{ 0 };
	int                 _res{ 0 };
	int                 _fogSampling{ 0 };
	bool                _ready{ false };
	WindShaders::SimCB  _lastCb{};
	float               _bankDensity{ 0.0f };
	std::uint64_t       _colRevision{ 0 };
};
