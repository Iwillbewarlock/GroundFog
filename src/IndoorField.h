#pragma once

// Runtime indoor floor field manager (DESIGN-indoor-1a-draw.md section 3):
//   - Main thread copies pure POD snapshots (navmeshes with changedDuringRead detection, waterHeight, authored mist OBBs)
//     and submits them to a lazy single background worker thread (never started when [Interior] Enable = 0).
//   - Worker thread builds the graph, runs Dijkstra flood, rasterises at dynamic Settings::simResolution, computes symmetric
//     4-bit SideBits + openness + poolFactor + mistSuppress, and publishes the result only if entryGen still matches.
//   - Render thread (FogRenderer::Draw) calls UploadIfReady() to lazily create/update the 3 GPU textures (IndoorFloorZ,
//     IndoorFloorMeta, IndoorSideBits) and feeds WindField::GridInput.

#include "IndoorFieldMath.h"

#include <d3d11.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace RE
{
	class BSLight;
	class TESObjectCELL;
}

namespace IndoorField
{
	struct GridState
	{
		bool          ready{ false };
		std::uint64_t entryGen{ 0 };
		std::uint64_t floorGen{ 0 };
		std::uint32_t cellFormId{ 0 };
		int           resolution{ 0 };
		float         originX{ 0.0f };
		float         originY{ 0.0f };
		float         texel{ 16.0f };
		float         worldSize{ 6144.0f };
		float         minZ{ 0.0f };
		float         maxZ{ 0.0f };
		int           shiftDx{ 0 };
		int           shiftDy{ 0 };
		bool          rebuilt{ false };       // true when simulation + temporal history should reset
		bool          uploaded{ false };      // true on the frame new floor textures were uploaded to GPU
	};

	// Invalidates the current indoor field immediately (bumps entryGen, discards any pending worker output).
	// Safe to call from main thread on cell exit, game load/reset, 300-tick on->off, or indoor settings change.
	std::uint64_t Invalidate();
	std::uint64_t CurrentGen();

	// Main thread only (InteriorGate::Tick): submits a POD snapshot build when needed, handles changedDuringRead retries,
	// 60-tick obstacle re-check, 30-tick multi-level hysteresis, recentering, and Way B vanilla floor mist culling sync.
	void TickMainThread(RE::TESObjectCELL* a_cell, float a_worldSize, int a_resolution, const IndoorFieldMath::MistConfig& a_mistCfg, float a_recenterDistance);

	// Main thread only: restores SetAppCulled(false) on every vanilla mist root 3D hidden by Way B, never touching refs
	// that were already culled by another mod. Pass a_clearForeign = true on cell exit / game load reset.
	void RestoreCulledMistMainThread(bool a_clearForeign = false);

	// Render thread -> main thread readiness gate for Way B late culling (cull only after indoor fog actually drew).
	void NotifyRendered(std::uint64_t a_floorGen, float a_fade);
	void NotifyNotRendered();
	bool HasCulledMist();

	// Render thread only (FogRenderer::Draw): uploads any completed worker grid matching a_expectedGen to the 3 GPU textures
	// and returns true when GPU resources are ready for a_expectedGen.
	bool UploadIfReady(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, std::uint64_t a_expectedGen);

	// Render thread only: inspects or acknowledges pending rebuilt / shiftDx / shiftDy flags (acknowledge only after
	// WindField::UpdateWithGrid succeeds so Wind Enable=0 or early returns never lose floor updates; GPT review #1).
	GridState PeekState();
	void      AcknowledgeState();
	GridState ConsumeState();
	bool      Ready(std::uint64_t a_expectedGen);

	ID3D11ShaderResourceView* FloorZSrv();
	ID3D11ShaderResourceView* FloorMetaSrv();
	ID3D11ShaderResourceView* SideBitsSrv();
	ID3D11ShaderResourceView* LightMaskSrv();

	// Render thread only: finds the nearest valid indoor floor texel within a_maxRadiusTexels (e.g. 2 for wall sconces).
	// When a_refZ is finite, prefers candidates matching a_refZ (within 128u) so wall braziers/actors do not snap onto
	// a different storey or an elevated room across a thin wall (Claude R2 B1).
	bool GroundAtNear(float a_wx, float a_wy, int a_maxRadiusTexels, float& a_outZ, int& a_outAx, int& a_outAy,
		float a_refZ = std::numeric_limits<float>::quiet_NaN());

	// Looks up up to 4 room indices for a BSLight tied to a_cell's portal graph (0 if no graph or another graph).
	int LookupLightRooms(const RE::TESObjectCELL* a_cell, const RE::BSLight* a_bs, std::array<int, 4>& a_outRooms);

	// Render thread only: updates IndoorLightMask (N x N R16_UINT) using LightMaskCache (0 uploads when unchanged).
	// Returns true when LightMaskSrv() is bound and valid for the current floor grid.
	bool UpdateLightMask(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, const std::vector<IndoorFieldMath::LightQuery>& a_lights, float a_reach);

	struct LightMaskStats
	{
		std::uint64_t hits{ 0 };
		std::uint64_t misses{ 0 };
		std::uint64_t repacks{ 0 };
		std::size_t   entries{ 0 };
	};
	LightMaskStats GetLightMaskStats();

	struct IndoorFire
	{
		float x{ 0.0f };
		float y{ 0.0f };
		float z{ 0.0f };
		float radius{ 0.0f };
	};
	// Render thread safe: copies the main-thread POD snapshot of static interior fires/braziers for the active cell.
	void CopyIndoorFires(std::vector<IndoorFire>& a_out, std::uint64_t& a_outEntryGen);

	// Releases GPU textures and signals the detached worker thread to exit.
	void Release();
}
