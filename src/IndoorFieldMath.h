#pragma once

// Pure CPU indoor floor field builder, recenter, multi-level hysteresis, obstacle summary, and 2D SideBits line test
// (DESIGN-indoor-1a-draw.md section 3). Header only, no game or D3D types: shared by IndoorField.cpp (background worker)
// and tools/offline/IndoorFieldCheck.cpp.

#include "IndoorNav.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace IndoorFieldMath
{
	inline constexpr float kInvalidFloorZ = -2.0e30f;   // matches WindShaders::kKnownLimit (-1e29)
	inline constexpr float kMaxStepUnits = 24.0f;       // step limit S for SideBits walk rule
	inline constexpr float kLevelGapUnits = 64.0f;      // multi-level height difference threshold
	inline constexpr float kJumpSwitchUnits = 256.0f;   // immediate re-flood threshold on vertical teleport/fall
	inline constexpr int   kSwitchConfirmTicks = 30;    // consecutive mismatch checks (or frames) before floor switch
	inline constexpr float kPartialOverlapRatio = 0.70f;
	inline constexpr float kPartialHeightTol = 16.0f;
	inline constexpr float kMistFeatherUnits = 16.0f;   // smooth OBB edge fade to avoid hard box seams
	inline constexpr float kWaterPoolMargin = 16.0f;    // navmesh floor at or near waterHeight counts as pooled
	inline constexpr float kHollowScaleUnits = 48.0f;   // local hollow depth that reaches poolFactor 1.0

	// Pure POD snapshot of an authored mist reference (FXMistLow* / FXVolumeMist*) copied on the main thread.
	struct MistObb
	{
		float pos[3]{};
		float rot[3]{};    // Skyrim Euler XYZ radians (NiMatrix3::SetEulerAnglesXYZ: Rx * Ry * Rz)
		float bmin[3]{};
		float bmax[3]{};
		float scale{ 1.0f };
	};

	struct NavSummary
	{
		std::size_t tris{ 0 };
		std::size_t verts{ 0 };
		std::size_t doorPortals{ 0 };
		std::size_t obstacles{ 0 };
		bool operator==(const NavSummary&) const = default;
	};

	inline NavSummary SummariseSnapshot(const IndoorNav::Snapshot& a_snap, std::size_t a_obstacles)
	{
		NavSummary s;
		s.obstacles = a_obstacles;
		for (const auto& m : a_snap.meshes) {
			s.tris += m.tris.size();
			s.verts += m.verts.size();
			s.doorPortals += m.doorTris.size();
		}
		return s;
	}

	struct SnapshotInput
	{
		std::uint64_t                     entryGen{ 0 };
		std::uint32_t                     cellFormId{ 0 };
		IndoorNav::Snapshot               nav;
		bool                              hasWater{ false };
		float                             waterHeight{ -1.0e30f };
		std::vector<MistObb>              mistObbs;
		IndoorNav::Vec3                   playerPos;
		float                             worldSize{ 6144.0f };
		int                               resolution{ 384 };
		float                             mistSuppression{ 0.6f };
		std::size_t                       obstacleCount{ 0 };
		// Optional portal-graph room POD (main thread QPointWithin): meshTriRoom[mesh][tri] = room id (-1 = none)
		int                               roomCount{ 0 };
		std::vector<std::vector<int>>     meshTriRoom;
		std::vector<std::pair<int, int>>  roomPortals;
	};

	struct BuiltGrid
	{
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
		bool          hasValidFloor{ false };
		bool          partialUpdate{ false };   // true when floor overlap >= 70% (keep wind sim / history)
		int           shiftDx{ 0 };             // integer texel shift if recentered (0 on full build)
		int           shiftDy{ 0 };
		int           startNode{ -1 };
		NavSummary    navSummary;

		std::shared_ptr<const IndoorNav::Graph>              graph;
		std::shared_ptr<const std::vector<int>>              nodeRoom;   // per graph node room id (-1 = none)
		std::shared_ptr<const std::vector<std::vector<int>>> roomAdj;    // 1-hop connected rooms via portals
		std::vector<float>                                   dist;
		IndoorNav::Choice                                    choice;

		// GPU upload buffers (resolution x resolution, row-major y * N + x):
		std::vector<float>         floorZ;      // R32_FLOAT: valid floor z or kInvalidFloorZ
		std::vector<std::uint32_t> floorMeta;   // R8G8B8A8_UNORM packed: R=valid, G=openness, B=poolFactor, A=mistSuppress
		std::vector<std::uint8_t>  sideBits;    // R8_UINT: 0=E, 1=N, 2=W, 3=S (1 = blocked; 0 on invalid texels)
		std::vector<int>           texelRoom;   // per texel room id (-1 = none / invalid), used by IndoorLightMask
	};

	inline std::uint32_t PackRgba8(float a_r, float a_g, float a_b, float a_a)
	{
		auto q = [](float a_v) -> std::uint32_t {
			const float c = std::clamp(a_v, 0.0f, 1.0f);
			return static_cast<std::uint32_t>(std::lround(c * 255.0f)) & 0xFFu;
		};
		return q(a_r) | (q(a_g) << 8) | (q(a_b) << 16) | (q(a_a) << 24);
	}

	// Smoothstep 0..1
	inline float SmoothStep(float a_e0, float a_e1, float a_x)
	{
		if (a_e1 <= a_e0) return a_x >= a_e1 ? 1.0f : 0.0f;
		const float t = std::clamp((a_x - a_e0) / (a_e1 - a_e0), 0.0f, 1.0f);
		return t * t * (3.0f - 2.0f * t);
	}

	// Mist suppression factor [0, a_strength] for a world point against authored mist OBBs (Way A).
	inline float MistSuppressAt(float a_wx, float a_wy, float a_wz, const std::vector<MistObb>& a_mists, float a_strength)
	{
		if (a_mists.empty() || !(a_strength > 0.0f)) return 0.0f;
		float best = 0.0f;
		for (const auto& m : a_mists) {
			const float invScale = 1.0f / std::max(m.scale, 1e-4f);
			const float dx = (a_wx - m.pos[0]) * invScale;
			const float dy = (a_wy - m.pos[1]) * invScale;
			const float dz = (a_wz - m.pos[2]) * invScale;
			// Matches CommonLibSSE-NG NiMatrix3::SetEulerAnglesXYZ(rx, ry, rz) (NiMatrix3.cpp:115-123);
			// world = pos + R * (scale * local) => local = R^T * ((world - pos) / scale).
			const float cx = std::cos(m.rot[0]), sx = std::sin(m.rot[0]);
			const float cy = std::cos(m.rot[1]), sy = std::sin(m.rot[1]);
			const float cz = std::cos(m.rot[2]), sz = std::sin(m.rot[2]);
			const float r00 = cy * cz;
			const float r01 = cy * sz;
			const float r02 = -sy;
			const float r10 = sx * sy * cz - cx * sz;
			const float r11 = sx * sy * sz + cx * cz;
			const float r12 = sx * cy;
			const float r20 = cx * sy * cz + sx * sz;
			const float r21 = cx * sy * sz - sx * cz;
			const float r22 = cx * cy;
			const float lx = r00 * dx + r10 * dy + r20 * dz;
			const float ly = r01 * dx + r11 * dy + r21 * dz;
			const float lz = r02 * dx + r12 * dy + r22 * dz;
			const float ox = std::max({ m.bmin[0] - lx, lx - m.bmax[0], 0.0f });
			const float oy = std::max({ m.bmin[1] - ly, ly - m.bmax[1], 0.0f });
			const float oz = std::max({ m.bmin[2] - lz, lz - m.bmax[2], 0.0f });
			const float outDist = std::sqrt(ox * ox + oy * oy + oz * oz) * std::max(m.scale, 1e-4f);
			if (outDist >= kMistFeatherUnits) continue;
			const float w = 1.0f - SmoothStep(0.0f, kMistFeatherUnits, outDist);
			best = std::max(best, w * a_strength);
			if (best >= a_strength) break;
		}
		return std::clamp(best, 0.0f, 1.0f);
	}

	// 2D SideBits visibility test from texel (a_x0, a_y0) to (a_x1, a_y1). Returns false if any crossed grid face is blocked
	// (0=E, 1=N, 2=W, 3=S) or either endpoint lies outside [0, a_n). At exact diagonal corners, allows passage only if at least
	// one of the two orthogonal two-step L-paths around the corner is open. O(|dx| + |dy|).
	inline bool LineVisible(const std::vector<std::uint8_t>& a_sideBits, int a_n, int a_x0, int a_y0, int a_x1, int a_y1)
	{
		if (a_n <= 0 || a_sideBits.size() < static_cast<std::size_t>(a_n) * static_cast<std::size_t>(a_n)) return false;
		if (a_x0 < 0 || a_y0 < 0 || a_x0 >= a_n || a_y0 >= a_n || a_x1 < 0 || a_y1 < 0 || a_x1 >= a_n || a_y1 >= a_n) return false;
		auto blocked = [&](int a_x, int a_y, std::uint8_t a_bit) {
			return (a_sideBits[static_cast<std::size_t>(a_y) * static_cast<std::size_t>(a_n) + static_cast<std::size_t>(a_x)] & a_bit) != 0;
		};
		int       x = a_x0, y = a_y0;
		const int dx = a_x1 - a_x0, dy = a_y1 - a_y0;
		const int sx = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
		const int sy = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
		const int adx = std::abs(dx), ady = std::abs(dy);
		if (adx == 0 && ady == 0) return true;
		const std::uint8_t bitX = sx > 0 ? IndoorNav::kSideE : IndoorNav::kSideW;
		const std::uint8_t bitY = sy > 0 ? IndoorNav::kSideN : IndoorNav::kSideS;

		// Walk grid-cell boundaries in exact parametric order (integer 2*adx*ady DDA)
		int tMaxX = adx > 0 ? ady : std::numeric_limits<int>::max();
		int tMaxY = ady > 0 ? adx : std::numeric_limits<int>::max();
		const int tDeltaX = 2 * ady;
		const int tDeltaY = 2 * adx;
		while (x != a_x1 || y != a_y1) {
			if (tMaxX < tMaxY) {
				if (blocked(x, y, bitX)) return false;
				x += sx;
				tMaxX += tDeltaX;
			} else if (tMaxY < tMaxX) {
				if (blocked(x, y, bitY)) return false;
				y += sy;
				tMaxY += tDeltaY;
			} else {
				// Exact diagonal corner: require at least one open L-path (X-then-Y or Y-then-X)
				const bool pathXY = !blocked(x, y, bitX) && !blocked(x + sx, y, bitY);
				const bool pathYX = !blocked(x, y, bitY) && !blocked(x, y + sy, bitX);
				if (!pathXY && !pathYX) return false;
				x += sx;
				y += sy;
				tMaxX += tDeltaX;
				tMaxY += tDeltaY;
			}
		}
		return true;
	}

	// Openness (0..1) at valid texel (a_i, a_j): fraction of 8 directions that stay unblocked up to 3 texels along SideBits.
	inline float ComputeOpenness(const std::vector<std::uint8_t>& a_sideBits, const std::vector<float>& a_floorZ, int a_n, int a_i, int a_j)
	{
		static constexpr int kDi[8] = { 1, 0, -1, 0, 1, -1, -1, 1 };
		static constexpr int kDj[8] = { 0, 1, 0, -1, 1, 1, -1, -1 };
		constexpr int        kSteps = 3;
		int                  openTotal = 0;
		for (int d = 0; d < 8; ++d) {
			int x = a_i, y = a_j;
			for (int s = 0; s < kSteps; ++s) {
				const int nx = x + kDi[d], ny = y + kDj[d];
				if (nx < 0 || ny < 0 || nx >= a_n || ny >= a_n) break;
				if (!LineVisible(a_sideBits, a_n, x, y, nx, ny)) break;
				const auto nt = static_cast<std::size_t>(ny) * static_cast<std::size_t>(a_n) + static_cast<std::size_t>(nx);
				if (!(a_floorZ[nt] > -1.0e29f)) break;
				++openTotal;
				x = nx;
				y = ny;
			}
		}
		return static_cast<float>(openTotal) / static_cast<float>(8 * kSteps);
	}

	// Bakes floorZ, sideBits, openness, poolFactor, mistSuppress, and minZ/maxZ from an already chosen floor grid.
	inline void BakeBuffers(const IndoorNav::Graph& a_g, const IndoorNav::Grid& a_grid, const IndoorNav::Choice& a_choice, bool a_hasWater,
		float a_waterHeight, const std::vector<MistObb>& a_mists, float a_mistSuppression, BuiltGrid& a_out)
	{
		const int         n = a_grid.n;
		const std::size_t count = a_grid.count();
		a_out.resolution = n;
		a_out.originX = a_grid.x0;
		a_out.originY = a_grid.y0;
		a_out.texel = a_grid.texel;
		a_out.worldSize = a_grid.texel * static_cast<float>(n);

		// Symmetric 4-bit SideBits via walk rule + 24-unit step limit (door-portal texels blocked on all sides)
		a_out.sideBits = IndoorNav::SideBits(a_g, a_choice, a_grid, 0, kMaxStepUnits, nullptr);
		a_out.floorZ.assign(count, kInvalidFloorZ);
		a_out.floorMeta.assign(count, 0u);
		a_out.texelRoom.assign(count, -1);

		float minZ = std::numeric_limits<float>::infinity();
		float maxZ = -std::numeric_limits<float>::infinity();
		bool  anyValid = false;
		const bool validWater = a_hasWater && std::isfinite(a_waterHeight) && std::fabs(a_waterHeight) < 1.0e6f;
		const bool haveRooms = a_out.nodeRoom && a_out.nodeRoom->size() == a_g.size();

		for (std::size_t t = 0; t < count; ++t) {
			const int node = a_choice.node[t];
			// Stage 1a leaves door-portal triangles unfogged (IndoorNav.h:575)
			if (node < 0 || a_g.door[static_cast<std::size_t>(node)] != 0) {
				a_out.sideBits[t] = 0;
				continue;
			}
			const float navZ = a_choice.z[t];
			if (!std::isfinite(navZ)) {
				a_out.sideBits[t] = 0;
				continue;
			}
			// Guard against cells with kHasWater set but an unauthored/bogus waterHeight far above the navmesh
			const bool  useWater = validWater && a_waterHeight <= navZ + 512.0f;
			const float fz = useWater ? std::max(navZ, a_waterHeight) : navZ;
			a_out.floorZ[t] = fz;
			if (haveRooms) a_out.texelRoom[t] = (*a_out.nodeRoom)[static_cast<std::size_t>(node)];
			minZ = std::min(minZ, fz);
			maxZ = std::max(maxZ, fz);
			anyValid = true;
		}
		a_out.hasValidFloor = anyValid;
		a_out.minZ = anyValid ? minZ : 0.0f;
		a_out.maxZ = anyValid ? maxZ : 0.0f;

		// Ensure neighbours bordering a invalidated door/non-finite texel keep their facing side blocked
		for (int j = 0; j < n; ++j) {
			for (int i = 0; i < n; ++i) {
				const auto t = static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
				if (!(a_out.floorZ[t] > -1.0e29f)) continue;
				if (i + 1 < n && !(a_out.floorZ[t + 1] > -1.0e29f)) a_out.sideBits[t] |= IndoorNav::kSideE;
				if (i > 0 && !(a_out.floorZ[t - 1] > -1.0e29f)) a_out.sideBits[t] |= IndoorNav::kSideW;
				if (j + 1 < n && !(a_out.floorZ[t + static_cast<std::size_t>(n)] > -1.0e29f)) a_out.sideBits[t] |= IndoorNav::kSideN;
				if (j > 0 && !(a_out.floorZ[t - static_cast<std::size_t>(n)] > -1.0e29f)) a_out.sideBits[t] |= IndoorNav::kSideS;
			}
		}

		// Second pass: openness, local hollow/water poolFactor, and authored mist suppression
		for (int j = 0; j < n; ++j) {
			const float cy = a_grid.cy(j);
			for (int i = 0; i < n; ++i) {
				const auto  t = static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
				const float fz = a_out.floorZ[t];
				if (!(fz > -1.0e29f)) continue;
				const float cx = a_grid.cx(i);
				const float open = ComputeOpenness(a_out.sideBits, a_out.floorZ, n, i, j);

				// Local hollow over visible neighbours up to radius 3 along open SideBits
				float sumZ = 0.0f;
				int   cntZ = 0;
				static constexpr int kDi[8] = { 1, 0, -1, 0, 1, -1, -1, 1 };
				static constexpr int kDj[8] = { 0, 1, 0, -1, 1, 1, -1, -1 };
				for (int d = 0; d < 8; ++d) {
					int x = i, y = j;
					for (int s = 0; s < 3; ++s) {
						const int nx = x + kDi[d], ny = y + kDj[d];
						if (nx < 0 || ny < 0 || nx >= n || ny >= n) break;
						if (!LineVisible(a_out.sideBits, n, x, y, nx, ny)) break;
						const auto  nt = static_cast<std::size_t>(ny) * static_cast<std::size_t>(n) + static_cast<std::size_t>(nx);
						const float nz = a_out.floorZ[nt];
						if (!(nz > -1.0e29f)) break;
						sumZ += nz;
						++cntZ;
						x = nx;
						y = ny;
					}
				}
				const float hollow = cntZ > 0 ? std::clamp((sumZ / static_cast<float>(cntZ) - fz) / kHollowScaleUnits, 0.0f, 1.0f) : 0.0f;
				const float waterPool = (validWater && a_choice.z[t] <= a_waterHeight + kWaterPoolMargin) ? 1.0f : 0.0f;
				const float pool = std::max(hollow, waterPool);
				const float mist = MistSuppressAt(cx, cy, fz + 24.0f, a_mists, a_mistSuppression);
				a_out.floorMeta[t] = PackRgba8(1.0f, open, pool, mist);
			}
		}
	}

	// Grid centred on player, snapped to integer texels so recenter shifts stay exact.
	inline IndoorNav::Grid MakeSnappedGrid(float a_x, float a_y, float a_worldSize, int a_resolution)
	{
		const int   n = std::clamp(a_resolution, 16, 512);
		const float texel = std::max(a_worldSize, 256.0f) / static_cast<float>(n);
		IndoorNav::Grid g;
		g.n = n;
		g.texel = texel;
		const float half = 0.5f * static_cast<float>(n) * texel;
		g.x0 = std::floor((a_x - half) / texel + 0.5f) * texel;
		g.y0 = std::floor((a_y - half) / texel + 0.5f) * texel;
		return g;
	}

	inline BuiltGrid BuildFromSnapshot(const SnapshotInput& a_in, std::uint64_t a_floorGen)
	{
		BuiltGrid out;
		out.entryGen = a_in.entryGen;
		out.floorGen = a_floorGen;
		out.cellFormId = a_in.cellFormId;
		out.navSummary = SummariseSnapshot(a_in.nav, a_in.obstacleCount);
		out.graph = std::make_shared<IndoorNav::Graph>(IndoorNav::Build(a_in.nav));
		if (!a_in.meshTriRoom.empty() && out.graph->size() > 0) {
			auto nr = std::make_shared<std::vector<int>>(out.graph->size(), -1);
			for (std::size_t node = 0; node < out.graph->size(); ++node) {
				const int m = out.graph->mesh[node];
				const auto lt = static_cast<std::size_t>(out.graph->localTri[node]);
				if (m >= 0 && static_cast<std::size_t>(m) < a_in.meshTriRoom.size() && lt < a_in.meshTriRoom[static_cast<std::size_t>(m)].size()) {
					(*nr)[node] = a_in.meshTriRoom[static_cast<std::size_t>(m)][lt];
				}
			}
			out.nodeRoom = std::move(nr);
		}
		if (a_in.roomCount > 0) {
			auto adj = std::make_shared<std::vector<std::vector<int>>>(static_cast<std::size_t>(a_in.roomCount));
			auto link = [&](int a_u, int a_v) {
				if (a_u < 0 || a_v < 0 || a_u >= a_in.roomCount || a_v >= a_in.roomCount || a_u == a_v) return;
				auto& vec = (*adj)[static_cast<std::size_t>(a_u)];
				if (std::find(vec.begin(), vec.end(), a_v) == vec.end()) vec.push_back(a_v);
			};
			for (const auto& [u, v] : a_in.roomPortals) {
				link(u, v);
				link(v, u);
			}
			out.roomAdj = std::move(adj);
		}
		const auto grid = MakeSnappedGrid(a_in.playerPos.x, a_in.playerPos.y, a_in.worldSize, a_in.resolution);
		out.startNode = IndoorNav::StartTriangle(*out.graph, a_in.playerPos.x, a_in.playerPos.y, a_in.playerPos.z);
		out.dist = IndoorNav::Flood(*out.graph, out.startNode);
		const auto  cov = IndoorNav::Rasterise(*out.graph, grid);
		std::size_t conflicts = 0;
		out.choice = IndoorNav::ChooseByFlood(cov, out.dist, kLevelGapUnits, conflicts);
		BakeBuffers(*out.graph, grid, out.choice, a_in.hasWater, a_in.waterHeight, a_in.mistObbs, a_in.mistSuppression, out);
		return out;
	}

	// Fraction of valid texels in a_prev that remain valid at the same height (|dz| <= kPartialHeightTol) in a_next.
	inline float FloorOverlapRatio(const BuiltGrid& a_prev, const BuiltGrid& a_next)
	{
		if (a_prev.resolution != a_next.resolution || a_prev.floorZ.size() != a_next.floorZ.size()) return 0.0f;
		std::size_t validPrev = 0, matched = 0;
		for (std::size_t t = 0; t < a_prev.floorZ.size(); ++t) {
			if (!(a_prev.floorZ[t] > -1.0e29f)) continue;
			++validPrev;
			if (a_next.floorZ[t] > -1.0e29f && std::fabs(a_prev.floorZ[t] - a_next.floorZ[t]) <= kPartialHeightTol) ++matched;
		}
		return validPrev > 0 ? static_cast<float>(matched) / static_cast<float>(validPrev) : 0.0f;
	}

	// Re-floods from a new start node on the kept graph (multi-level switch). Sets partialUpdate = true when >= 70% of
	// valid texels kept the same floor height.
	inline BuiltGrid RefloodFromGraph(const BuiltGrid& a_prev, int a_newStart, bool a_hasWater, float a_waterHeight,
		const std::vector<MistObb>& a_mists, float a_mistSuppression, std::uint64_t a_floorGen)
	{
		BuiltGrid out;
		out.entryGen = a_prev.entryGen;
		out.floorGen = a_floorGen;
		out.cellFormId = a_prev.cellFormId;
		out.navSummary = a_prev.navSummary;
		out.graph = a_prev.graph;
		out.nodeRoom = a_prev.nodeRoom;
		out.roomAdj = a_prev.roomAdj;
		out.startNode = a_newStart;
		if (!out.graph) return out;
		out.dist = IndoorNav::Flood(*out.graph, a_newStart);
		IndoorNav::Grid grid{ a_prev.originX, a_prev.originY, a_prev.texel, a_prev.resolution };
		const auto      cov = IndoorNav::Rasterise(*out.graph, grid);
		std::size_t     conflicts = 0;
		out.choice = IndoorNav::ChooseByFlood(cov, out.dist, kLevelGapUnits, conflicts);
		BakeBuffers(*out.graph, grid, out.choice, a_hasWater, a_waterHeight, a_mists, a_mistSuppression, out);
		out.partialUpdate = FloorOverlapRatio(a_prev, out) >= kPartialOverlapRatio;
		return out;
	}

	// Recenters the grid by integer texels (sx, sy) toward the player, preserving existing choices in the interior and
	// rasterising only the newly exposed strips (falls back to full rasterise when shift >= N/2).
	inline BuiltGrid RecenterGrid(const BuiltGrid& a_prev, float a_playerX, float a_playerY, bool a_hasWater, float a_waterHeight,
		const std::vector<MistObb>& a_mists, float a_mistSuppression, std::uint64_t a_floorGen)
	{
		const int   n = a_prev.resolution;
		const float texel = a_prev.texel;
		const auto  nextGrid = MakeSnappedGrid(a_playerX, a_playerY, a_prev.worldSize, n);
		const int   sx = static_cast<int>(std::lround((nextGrid.x0 - a_prev.originX) / texel));
		const int   sy = static_cast<int>(std::lround((nextGrid.y0 - a_prev.originY) / texel));

		BuiltGrid out;
		out.entryGen = a_prev.entryGen;
		out.floorGen = a_floorGen;
		out.cellFormId = a_prev.cellFormId;
		out.navSummary = a_prev.navSummary;
		out.graph = a_prev.graph;
		out.nodeRoom = a_prev.nodeRoom;
		out.roomAdj = a_prev.roomAdj;
		out.dist = a_prev.dist;
		out.startNode = a_prev.startNode;
		out.shiftDx = sx;
		out.shiftDy = sy;
		out.partialUpdate = std::abs(sx) < n && std::abs(sy) < n;
		if (!out.graph) return out;
		const auto& g = *out.graph;

		const std::size_t count = nextGrid.count();
		if (std::abs(sx) >= n / 2 || std::abs(sy) >= n / 2) {
			const auto  cov = IndoorNav::Rasterise(g, nextGrid);
			std::size_t conflicts = 0;
			out.choice = IndoorNav::ChooseByFlood(cov, out.dist, kLevelGapUnits, conflicts);
		} else {
			out.choice.node.assign(count, -1);
			out.choice.z.assign(count, 0.0f);
			std::vector<std::uint8_t> exposed(count, 1);
			for (int j = 0; j < n; ++j) {
				const int oj = j + sy;
				if (oj < 0 || oj >= n) continue;
				for (int i = 0; i < n; ++i) {
					const int oi = i + sx;
					if (oi < 0 || oi >= n) continue;
					const auto dst = static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
					const auto src = static_cast<std::size_t>(oj) * static_cast<std::size_t>(n) + static_cast<std::size_t>(oi);
					out.choice.node[dst] = a_prev.choice.node[src];
					out.choice.z[dst] = a_prev.choice.z[src];
					exposed[dst] = 0;
				}
			}
			// Fill exposed strips from the kept graph + dist (same shortest-path flood choice rule)
			std::vector<float> bestDist(count, IndoorNav::kUnreached);
			auto index = [hi = static_cast<float>(n) + 1.0f](float a_v) { return static_cast<int>(std::fmin(std::fmax(a_v, -2.0f), hi)); };
			for (std::size_t node = 0; node < g.size(); ++node) {
				const float d = out.dist[node];
				if (!(d < IndoorNav::kUnreached)) continue;
				const auto& a = g.a[node], &b = g.b[node], &c = g.c[node];
				const float minX = std::min({ a.x, b.x, c.x }), maxX = std::max({ a.x, b.x, c.x });
				const float minY = std::min({ a.y, b.y, c.y }), maxY = std::max({ a.y, b.y, c.y });
				const int   i0 = std::max(0, index(std::ceil((minX - nextGrid.x0) / texel - 0.5f)) - 1);
				const int   i1 = std::min(n - 1, index(std::floor((maxX - nextGrid.x0) / texel - 0.5f)) + 1);
				const int   j0 = std::max(0, index(std::ceil((minY - nextGrid.y0) / texel - 0.5f)) - 1);
				const int   j1 = std::min(n - 1, index(std::floor((maxY - nextGrid.y0) / texel - 0.5f)) + 1);
				for (int j = j0; j <= j1; ++j) {
					const float cy = nextGrid.cy(j);
					for (int i = i0; i <= i1; ++i) {
						const auto t = static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
						if (!exposed[t] || d >= bestDist[t]) continue;
						float z = 0.0f;
						if (IndoorNav::HeightAt(g, node, nextGrid.cx(i), cy, z)) {
							bestDist[t] = d;
							out.choice.node[t] = static_cast<int>(node);
							out.choice.z[t] = z;
						}
					}
				}
			}
		}
		BakeBuffers(g, nextGrid, out.choice, a_hasWater, a_waterHeight, a_mists, a_mistSuppression, out);
		return out;
	}

	// Multi-level switch hysteresis tracker (DESIGN-indoor-1a-draw.md section 3.2 #5):
	// First mismatch observation arms the timer (0 frames elapsed); subsequent consecutive mismatches accumulate
	// a_framesElapsed until >= kSwitchConfirmTicks (30). An immediate vertical jump >= kJumpSwitchUnits triggers at once.
	// Also recovers when the initial build had !hasValidFloor and the player walks back onto the navmesh.
	struct FloorSwitchTracker
	{
		bool  mismatchActive{ false };
		int   mismatchFrames{ 0 };
		float lastFloorZ{ 0.0f };
		bool  haveLastZ{ false };

		void Reset(float a_floorZ, bool a_valid)
		{
			mismatchActive = false;
			mismatchFrames = 0;
			lastFloorZ = a_floorZ;
			haveLastZ = a_valid;
		}

		// Returns the new start node (>= 0) when a re-flood should trigger, else -1.
		int Check(const BuiltGrid& a_cur, float a_px, float a_py, float a_pz, int a_framesElapsed)
		{
			if (!a_cur.graph || a_cur.graph->size() == 0) return -1;
			const auto& g = *a_cur.graph;

			// Recovery when initial start triangle search failed (GPT review #2)
			if (!a_cur.hasValidFloor) {
				const int found = IndoorNav::StartTriangle(g, a_px, a_py, a_pz, 48.0f, 128.0f, 256.0f, false);
				if (found >= 0) Reset(a_pz, true);
				return found;
			}

			// Bounded-Z search only so standing on a bridge/table never snaps to another storey (Claude review #4)
			const int curNode = IndoorNav::StartTriangle(g, a_px, a_py, a_pz, 48.0f, 128.0f, 256.0f, false);
			if (curNode < 0) return -1;

			float curZ = a_pz;
			IndoorNav::HeightAt(g, static_cast<std::size_t>(curNode), a_px, a_py, curZ);
			const bool bigJump = haveLastZ && std::fabs(a_pz - lastFloorZ) >= kJumpSwitchUnits;
			const bool unreached = !(a_cur.dist[static_cast<std::size_t>(curNode)] < IndoorNav::kUnreached);

			// Compare height at the player's actual XY (not triangle centroid) and only when a different triangle owns the texel
			// (fixes infinite slope reflood: Claude #3 & GPT #6)
			bool texelMismatch = false;
			const int ti = static_cast<int>(std::floor((a_px - a_cur.originX) / a_cur.texel));
			const int tj = static_cast<int>(std::floor((a_py - a_cur.originY) / a_cur.texel));
			if (ti >= 0 && tj >= 0 && ti < a_cur.resolution && tj < a_cur.resolution) {
				const auto t = static_cast<std::size_t>(tj) * static_cast<std::size_t>(a_cur.resolution) + static_cast<std::size_t>(ti);
				const float tz = a_cur.floorZ[t];
				if (tz > -1.0e29f && a_cur.choice.node[t] != curNode && std::fabs(curZ - tz) > kLevelGapUnits) {
					texelMismatch = true;
				}
			}

			if (bigJump && (unreached || texelMismatch)) {
				Reset(a_pz, true);
				return curNode;
			}
			if (unreached || texelMismatch) {
				if (!mismatchActive) {
					mismatchActive = true;
					mismatchFrames = 0;   // first observation only arms hysteresis; requires real elapsed time after it
				} else {
					mismatchFrames += std::max(a_framesElapsed, 1);
					if (mismatchFrames >= kSwitchConfirmTicks) {
						Reset(a_pz, true);
						return curNode;
					}
				}
			} else {
				mismatchActive = false;
				mismatchFrames = 0;
				lastFloorZ = a_pz;
				haveLastZ = true;
			}
			return -1;
		}
	};

	// ---- Indoor 16-light wall-leak blocking (IndoorLightMask, N x N R16_UINT; DESIGN-indoor-1a-draw.md section 4.2) ----

	struct LightKey
	{
		std::uintptr_t lightId{ 0 };
		int            texX{ 0 };
		int            texY{ 0 };
		std::uint64_t  roomsHash{ 0 };
		bool operator==(const LightKey&) const = default;
	};

	struct LightQuery
	{
		static constexpr int kMaxRooms = 4;

		std::uintptr_t        lightId{ 0 };
		float                 x{ 0.0f };
		float                 y{ 0.0f };
		float                 z{ 0.0f };
		float                 radius{ 0.0f };
		int                   anchorX{ -1 };   // optional precomputed valid anchor texel (-1 = resolve via FindLightAnchorTexel)
		int                   anchorY{ -1 };
		std::array<int, 4>    rooms{ -1, -1, -1, -1 };   // fixed-size room IDs (zero heap alloc per frame; Claude review #4)
		int                   roomCount{ 0 };
	};

	// Finds the nearest valid floor texel to (a_wx, a_wy) within a_maxRadius texels (2 for wall-mounted sconces).
	inline bool FindLightAnchorTexel(const BuiltGrid& a_grid, float a_wx, float a_wy, int a_maxRadius, float& a_outZ, int& a_outAx, int& a_outAy)
	{
		const int n = a_grid.resolution;
		if (n <= 0 || !(a_grid.texel > 0.0f) || a_grid.floorZ.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(n)) return false;
		const int cx = static_cast<int>(std::floor((a_wx - a_grid.originX) / a_grid.texel));
		const int cy = static_cast<int>(std::floor((a_wy - a_grid.originY) / a_grid.texel));
		if (cx >= 0 && cy >= 0 && cx < n && cy < n) {
			const float z = a_grid.floorZ[static_cast<std::size_t>(cy) * static_cast<std::size_t>(n) + static_cast<std::size_t>(cx)];
			if (z > -1.0e29f) {
				a_outZ = z;
				a_outAx = cx;
				a_outAy = cy;
				return true;
			}
		}
		int   bestX = -1, bestY = -1;
		float bestZ = 0.0f;
		float bestD2 = std::numeric_limits<float>::infinity();
		const int r = std::max(a_maxRadius, 0);
		for (int dy = -r; dy <= r; ++dy) {
			const int ny = cy + dy;
			if (ny < 0 || ny >= n) continue;
			for (int dx = -r; dx <= r; ++dx) {
				const int nx = cx + dx;
				if (nx < 0 || nx >= n) continue;
				const float z = a_grid.floorZ[static_cast<std::size_t>(ny) * static_cast<std::size_t>(n) + static_cast<std::size_t>(nx)];
				if (!(z > -1.0e29f)) continue;
				const float tx = a_grid.originX + (static_cast<float>(nx) + 0.5f) * a_grid.texel;
				const float ty = a_grid.originY + (static_cast<float>(ny) + 0.5f) * a_grid.texel;
				const float d2 = (tx - a_wx) * (tx - a_wx) + (ty - a_wy) * (ty - a_wy);
				if (d2 < bestD2) {
					bestD2 = d2;
					bestX = nx;
					bestY = ny;
					bestZ = z;
				}
			}
		}
		if (bestX < 0) return false;
		a_outZ = bestZ;
		a_outAx = bestX;
		a_outAy = bestY;
		return true;
	}

	inline std::uint64_t HashRooms(const std::array<int, 4>& a_rooms, int a_count)
	{
		std::uint64_t h = 14695981039346656037ull;
		const int n = std::clamp(a_count, 0, LightQuery::kMaxRooms);
		for (int i = 0; i < n; ++i) {
			h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(a_rooms[static_cast<std::size_t>(i)]));
			h *= 1099511628211ull;
		}
		return h;
	}

	inline LightKey MakeLightKey(const BuiltGrid& a_grid, const LightQuery& a_q)
	{
		LightKey k;
		k.lightId = a_q.lightId;
		k.texX = a_q.anchorX >= 0 ? a_q.anchorX : static_cast<int>(std::floor((a_q.x - a_grid.originX) / std::max(a_grid.texel, 1e-4f)));
		k.texY = a_q.anchorY >= 0 ? a_q.anchorY : static_cast<int>(std::floor((a_q.y - a_grid.originY) / std::max(a_grid.texel, 1e-4f)));
		k.roomsHash = HashRooms(a_q.rooms, a_q.roomCount);
		return k;
	}

	// Computes 1-byte-per-texel visibility bitmap for one light: room candidate filter (same or 1-hop connected room)
	// followed by exact 2D SideBits LineVisible within the light's 3 * reach * radius footprint.
	inline void ComputeLightVisibilityBitmap(const BuiltGrid& a_grid, const LightQuery& a_q, float a_reach, std::vector<std::uint8_t>& a_outMask)
	{
		const int n = a_grid.resolution;
		const std::size_t count = static_cast<std::size_t>(std::max(n, 0)) * static_cast<std::size_t>(std::max(n, 0));
		a_outMask.assign(count, 0u);
		if (n <= 0 || !(a_grid.texel > 0.0f) || a_grid.sideBits.size() < count || a_grid.floorZ.size() < count) return;

		int   ax = a_q.anchorX;
		int   ay = a_q.anchorY;
		float az = 0.0f;
		if (ax < 0 || ay < 0 || ax >= n || ay >= n || !(a_grid.floorZ[static_cast<std::size_t>(ay) * static_cast<std::size_t>(n) + static_cast<std::size_t>(ax)] > -1.0e29f)) {
			if (!FindLightAnchorTexel(a_grid, a_q.x, a_q.y, 2, az, ax, ay)) return;
		}

		// Build allowed room set (light's own rooms + 1-hop portal neighbours) when both light and grid carry room IDs
		std::vector<int> allowedRooms;
		const int        qRooms = std::clamp(a_q.roomCount, 0, LightQuery::kMaxRooms);
		const bool       useRooms = qRooms > 0 && a_grid.texelRoom.size() == count;
		if (useRooms) {
			allowedRooms.reserve(16);
			for (int ri = 0; ri < qRooms; ++ri) {
				const int r = a_q.rooms[static_cast<std::size_t>(ri)];
				if (r < 0) continue;
				if (std::find(allowedRooms.begin(), allowedRooms.end(), r) == allowedRooms.end()) allowedRooms.push_back(r);
				if (a_grid.roomAdj && static_cast<std::size_t>(r) < a_grid.roomAdj->size()) {
					for (int nb : (*a_grid.roomAdj)[static_cast<std::size_t>(r)]) {
						if (std::find(allowedRooms.begin(), allowedRooms.end(), nb) == allowedRooms.end()) allowedRooms.push_back(nb);
					}
				}
			}
		}

		const float glowR = 3.0f * std::max(a_reach, 0.25f) * std::max(a_q.radius, 1.0f);
		const int   radTex = static_cast<int>(std::ceil(glowR / a_grid.texel)) + 1;
		const int   i0 = std::max(0, ax - radTex);
		const int   i1 = std::min(n - 1, ax + radTex);
		const int   j0 = std::max(0, ay - radTex);
		const int   j1 = std::min(n - 1, ay + radTex);
		const float r2Max = (glowR + a_grid.texel) * (glowR + a_grid.texel);

		for (int j = j0; j <= j1; ++j) {
			const float wy = a_grid.originY + (static_cast<float>(j) + 0.5f) * a_grid.texel;
			const float dy = wy - a_q.y;
			for (int i = i0; i <= i1; ++i) {
				const float wx = a_grid.originX + (static_cast<float>(i) + 0.5f) * a_grid.texel;
				const float dx = wx - a_q.x;
				if (dx * dx + dy * dy > r2Max) continue;
				const auto t = static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
				if (!(a_grid.floorZ[t] > -1.0e29f)) continue;
				if (useRooms) {
					const int tr = a_grid.texelRoom[t];
					if (tr >= 0 && std::find(allowedRooms.begin(), allowedRooms.end(), tr) == allowedRooms.end()) continue;
				}
				if (LineVisible(a_grid.sideBits, n, ax, ay, i, j)) {
					a_outMask[t] = 1u;
				}
			}
		}
	}

	inline void PackLightMask16(int a_n, const std::array<const std::vector<std::uint8_t>*, 16>& a_bitmaps, int a_count,
		std::vector<std::uint16_t>& a_outR16)
	{
		const std::size_t count = static_cast<std::size_t>(std::max(a_n, 0)) * static_cast<std::size_t>(std::max(a_n, 0));
		a_outR16.assign(count, 0u);
		const int nLights = std::clamp(a_count, 0, 16);
		for (int s = 0; s < nLights; ++s) {
			const auto* bmp = a_bitmaps[static_cast<std::size_t>(s)];
			if (!bmp || bmp->size() < count) continue;
			const std::uint16_t bit = static_cast<std::uint16_t>(1u << s);
			for (std::size_t t = 0; t < count; ++t) {
				if ((*bmp)[t]) a_outR16[t] |= bit;
			}
		}
	}

	// Slot-reordering-safe cache for the 16-bit per-texel light visibility mask.
	// Keyed by (lightId, texX, texY, roomsHash); each entry keeps a monotonic radius ceiling rounded up to 64 units
	// so flickering dungeon torches/braziers hit 100% of frames without CPU raycast thrashing. The shader enforces the
	// exact per-frame XY radius cutoff in LocalGlowFog (Claude + Codex review 2026-12-01).
	struct LightMaskCache
	{
		static constexpr std::size_t kMaxEntries = 64;

		struct Entry
		{
			LightKey                  key;
			float                     computedRadius{ 0.0f };
			std::vector<std::uint8_t> mask;
		};

		std::uint64_t         floorGen{ 0 };
		float                 reach{ 0.0f };
		std::vector<LightKey> lastSlots;
		std::vector<Entry>    entries;
		std::uint64_t         cacheHits{ 0 };
		std::uint64_t         cacheMisses{ 0 };
		std::uint64_t         repacks{ 0 };

		static float BucketRadius(float a_r)
		{
			return std::ceil(std::max(a_r, 1.0f) / 64.0f) * 64.0f;
		}

		void Clear()
		{
			floorGen = 0;
			reach = 0.0f;
			lastSlots.clear();
			entries.clear();
		}

		bool Update(const BuiltGrid& a_grid, const std::vector<LightQuery>& a_lights, float a_reach, std::vector<std::uint16_t>& a_outR16)
		{
			const int n = a_grid.resolution;
			if (n <= 0 || !a_grid.hasValidFloor) {
				Clear();
				a_outR16.clear();
				return false;
			}
			const int count = std::min<int>(static_cast<int>(a_lights.size()), 16);
			if (floorGen != a_grid.floorGen || std::fabs(reach - a_reach) > 1e-4f) {
				entries.clear();
				lastSlots.clear();
				floorGen = a_grid.floorGen;
				reach = a_reach;
			}
			std::vector<LightKey> slots;
			slots.reserve(static_cast<std::size_t>(count));
			for (int i = 0; i < count; ++i) slots.push_back(MakeLightKey(a_grid, a_lights[static_cast<std::size_t>(i)]));

			const std::size_t expectedSize = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
			if (slots == lastSlots && a_outR16.size() == expectedSize) {
				// Check radius ceiling BEFORE early-out so expanding lights recompute and re-upload (Claude + Codex #4)
				bool expanded = false;
				for (int i = 0; i < count; ++i) {
					const LightKey& key = slots[static_cast<std::size_t>(i)];
					auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.key == key; });
					if (it == entries.end() || a_lights[static_cast<std::size_t>(i)].radius > it->computedRadius) {
						expanded = true;
						break;
					}
				}
				if (!expanded) {
					return false;   // unchanged and within cached radius ceiling: 0 recomputes, 0 GPU uploads
				}
			}

			// Pass 1: ensure every slot's bitmap exists and covers current radius before taking pointers.
			for (int i = 0; i < count; ++i) {
				const LightKey& key = slots[static_cast<std::size_t>(i)];
				const auto&     q = a_lights[static_cast<std::size_t>(i)];
				auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.key == key; });
				if (it != entries.end() && q.radius <= it->computedRadius) {
					++cacheHits;
				} else {
					++cacheMisses;
					const float compR = BucketRadius(q.radius);
					LightQuery  qComp = q;
					qComp.radius = compR;
					std::vector<std::uint8_t> mask;
					ComputeLightVisibilityBitmap(a_grid, qComp, a_reach, mask);
					if (it != entries.end()) {
						it->computedRadius = compR;
						it->mask = std::move(mask);
					} else {
						if (entries.size() >= kMaxEntries) {
							auto victim = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) {
								return std::find(slots.begin(), slots.end(), e.key) == slots.end();
							});
							entries.erase(victim != entries.end() ? victim : entries.begin());
						}
						entries.push_back(Entry{ key, compR, std::move(mask) });
					}
				}
			}
			// Pass 2: resolve stable pointers after all mutations to entries are complete
			std::array<const std::vector<std::uint8_t>*, 16> bmps{};
			for (int i = 0; i < count; ++i) {
				const LightKey& key = slots[static_cast<std::size_t>(i)];
				auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.key == key; });
				if (it != entries.end()) bmps[static_cast<std::size_t>(i)] = &it->mask;
			}
			PackLightMask16(n, bmps, count, a_outR16);
			lastSlots = std::move(slots);
			++repacks;
			return true;
		}
	};
}
