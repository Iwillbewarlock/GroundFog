#pragma once

// Pure CPU indoor floor field builder, recenter, multi-level hysteresis, obstacle summary, and 2D SideBits line test
// (DESIGN-indoor-1a-draw.md section 3). Header only, no game or D3D types: shared by IndoorField.cpp (background worker)
// and tools/offline/IndoorFieldCheck.cpp.

#include "IndoorNav.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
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
	inline constexpr float kMistFeatherUnits = 16.0f;   // smooth OBB edge fade to avoid hard box seams (Way A)
	inline constexpr float kMaxMistScale = 4.0f;        // IndoorFloorMeta.a encodes mistScale / kMaxMistScale in [0, 4]
	inline constexpr float kWaterPoolMargin = 16.0f;    // navmesh floor at or near waterHeight counts as pooled
	inline constexpr float kHollowScaleUnits = 48.0f;   // local hollow depth that reaches poolFactor 1.0

	inline float EncodeMistScale(float a_scale)
	{
		return std::clamp(a_scale, 0.0f, kMaxMistScale) / kMaxMistScale;
	}

	inline float DecodeMistScale(std::uint32_t a_packedMeta)
	{
		return (static_cast<float>((a_packedMeta >> 24) & 0xFFu) / 255.0f) * kMaxMistScale;
	}

	// Configuration for handling authored vanilla floor mist in fog-enabled interior cells.
	struct MistConfig
	{
		int   mode{ 1 };               // 0 = Way A suppress, 1 = Way B hybrid replace (default), 2 = keep both
		int   scope{ 0 };              // 0 = fxmistlow* only (safe default), 1 = extended floor/rolling mist
		float suppression{ 0.6f };     // Way A and unreplaced-fallback suppression [0, 1]
		float baseFloorScale{ 0.75f }; // Way B normal floor density multiplier [0, 2]
		float replaceBoost{ 1.5f };    // Way B replaced mist spot density multiplier [0.5, 3]
		bool operator==(const MistConfig&) const = default;
	};

	// Classifies whether a NIF model path is a floor-mist mesh eligible under a_scope (0 = fxmistlow* only, 1 = extended).
	// Explicitly excludes non-floor FX (light beams, waterfalls, large smoke, dust) in all scopes.
	inline bool ClassifyMistModel(std::string_view a_path, int a_scope)
	{
		const auto  cut = a_path.find_last_of("\\/");
		std::string file(cut == std::string_view::npos ? a_path : a_path.substr(cut + 1));
		for (auto& c : file) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		if (file.empty()) return false;

		static constexpr std::string_view kExcludes[] = { "ambbeam", "waterfall", "smokelarge", "dust" };
		for (const auto ex : kExcludes) {
			if (file.find(ex) != std::string::npos) return false;
		}
		if (a_scope <= 0) {
			return file.rfind("fxmistlow", 0) == 0;
		}
		static constexpr std::string_view kExtendedPrefixes[] = {
			"fxmistlow",
			"fxvolumemist",
			"fxsmokewetmist",
			"fxmiststreet",
			"fxfogrollingfacing",
			"fxfog01",
			"fxfogfacing",
			"fxambblowingfog"
		};
		for (const auto p : kExtendedPrefixes) {
			if (file.rfind(p, 0) == 0) return true;
		}
		return false;
	}

	// Pure POD snapshot of an authored mist reference (FXMistLow* etc.) copied on the main thread.
	struct MistObb
	{
		std::uint32_t refFormId{ 0 };
		float         pos[3]{};
		float         rot[3]{};    // Skyrim Euler XYZ radians (NiMatrix3::SetEulerAnglesXYZ: Rx * Ry * Rz)
		float         bmin[3]{};
		float         bmax[3]{};
		float         scale{ 1.0f };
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
		MistConfig                        mistCfg;
		std::vector<std::uint32_t>        previouslyCulledIds;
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
		std::vector<std::uint32_t> floorMeta;   // R8G8B8A8_UNORM packed: R=valid, G=openness, B=poolFactor, A=mistScale/4.0
		std::vector<std::uint8_t>  sideBits;    // R8_UINT: 0=E, 1=N, 2=W, 3=S (1 = blocked; 0 on invalid texels)
		std::vector<int>           texelRoom;   // per texel room id (-1 = none / invalid), used by IndoorLightMask
		// Sorted, deduplicated TESObjectREFR FormIDs eligible for Way B SetAppCulled(true) on this built grid.
		std::vector<std::uint32_t> replaceableMistIds;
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

	// Precomputed OBB transform and world bounds for fast per-texel MistSuppress / MistWeight2D evaluation.
	// Matches CommonLibSSE-NG NiMatrix3::SetEulerAnglesXYZ(rx, ry, rz) (NiMatrix3.cpp:115-123):
	//   world = pos + R * (scale * local),   local = R^T * ((world - pos) / scale).
	struct MistObbCache
	{
		MistObb obb;
		float   scale{ 1.0f };
		float   invScale{ 1.0f };
		float   r00{ 1.0f }, r01{ 0.0f }, r02{ 0.0f };
		float   r10{ 0.0f }, r11{ 1.0f }, r12{ 0.0f };
		float   r20{ 0.0f }, r21{ 0.0f }, r22{ 1.0f };
		float   cx{ 0.0f }, cy{ 0.0f }, cz{ 0.0f };     // local AABB centre
		float   hx{ 16.0f }, hy{ 16.0f };               // local XY half-extents (clamped >= 16)
		float   wcx{ 0.0f }, wcy{ 0.0f }, wcz{ 0.0f };  // world centre
		float   wMinX{ 0.0f }, wMaxX{ 0.0f };           // expanded world XY culling bounds
		float   wMinY{ 0.0f }, wMaxY{ 0.0f };
		float   wMinZ{ 0.0f }, wMaxZ{ 0.0f };           // exact OBB world Z interval

		static MistObbCache Build(const MistObb& a_m)
		{
			MistObbCache c;
			c.obb = a_m;
			c.scale = std::max(a_m.scale, 1e-4f);
			c.invScale = 1.0f / c.scale;
			const float cosX = std::cos(a_m.rot[0]), sinX = std::sin(a_m.rot[0]);
			const float cosY = std::cos(a_m.rot[1]), sinY = std::sin(a_m.rot[1]);
			const float cosZ = std::cos(a_m.rot[2]), sinZ = std::sin(a_m.rot[2]);
			c.r00 = cosY * cosZ;
			c.r01 = cosY * sinZ;
			c.r02 = -sinY;
			c.r10 = sinX * sinY * cosZ - cosX * sinZ;
			c.r11 = sinX * sinY * sinZ + cosX * cosZ;
			c.r12 = sinX * cosY;
			c.r20 = cosX * sinY * cosZ + sinX * sinZ;
			c.r21 = cosX * sinY * sinZ - sinX * cosZ;
			c.r22 = cosX * cosY;

			c.cx = 0.5f * (a_m.bmin[0] + a_m.bmax[0]);
			c.cy = 0.5f * (a_m.bmin[1] + a_m.bmax[1]);
			c.cz = 0.5f * (a_m.bmin[2] + a_m.bmax[2]);
			c.hx = std::max(0.5f * (a_m.bmax[0] - a_m.bmin[0]), 16.0f);
			c.hy = std::max(0.5f * (a_m.bmax[1] - a_m.bmin[1]), 16.0f);
			c.World(c.cx, c.cy, c.cz, c.wcx, c.wcy, c.wcz);

			c.wMinZ = std::numeric_limits<float>::infinity();
			c.wMaxZ = -std::numeric_limits<float>::infinity();
			for (int k = 0; k < 8; ++k) {
				const float lx = (k & 1) ? a_m.bmax[0] : a_m.bmin[0];
				const float ly = (k & 2) ? a_m.bmax[1] : a_m.bmin[1];
				const float lz = (k & 4) ? a_m.bmax[2] : a_m.bmin[2];
				float wx = 0.0f, wy = 0.0f, wz = 0.0f;
				c.World(lx, ly, lz, wx, wy, wz);
				c.wMinZ = std::min(c.wMinZ, wz);
				c.wMaxZ = std::max(c.wMaxZ, wz);
			}

			// Expanded XY bounding box covering both 1.15x XY ellipse and kMistFeatherUnits Way A margin
			const float ex = c.hx * 1.20f;
			const float ey = c.hy * 1.20f;
			const float ez = std::max(0.5f * (a_m.bmax[2] - a_m.bmin[2]), 1.0f);
			c.wMinX = std::numeric_limits<float>::infinity();
			c.wMaxX = -std::numeric_limits<float>::infinity();
			c.wMinY = std::numeric_limits<float>::infinity();
			c.wMaxY = -std::numeric_limits<float>::infinity();
			for (int k = 0; k < 8; ++k) {
				const float lx = c.cx + ((k & 1) ? ex : -ex);
				const float ly = c.cy + ((k & 2) ? ey : -ey);
				const float lz = c.cz + ((k & 4) ? ez : -ez);
				float wx = 0.0f, wy = 0.0f, wz = 0.0f;
				c.World(lx, ly, lz, wx, wy, wz);
				c.wMinX = std::min(c.wMinX, wx);
				c.wMaxX = std::max(c.wMaxX, wx);
				c.wMinY = std::min(c.wMinY, wy);
				c.wMaxY = std::max(c.wMaxY, wy);
			}
			c.wMinX -= kMistFeatherUnits;
			c.wMaxX += kMistFeatherUnits;
			c.wMinY -= kMistFeatherUnits;
			c.wMaxY += kMistFeatherUnits;
			return c;
		}

		void World(float a_lx, float a_ly, float a_lz, float& a_wx, float& a_wy, float& a_wz) const
		{
			const float sx = a_lx * scale;
			const float sy = a_ly * scale;
			const float sz = a_lz * scale;
			a_wx = obb.pos[0] + r00 * sx + r01 * sy + r02 * sz;
			a_wy = obb.pos[1] + r10 * sx + r11 * sy + r12 * sz;
			a_wz = obb.pos[2] + r20 * sx + r21 * sy + r22 * sz;
		}

		void Local(float a_wx, float a_wy, float a_wz, float& a_lx, float& a_ly, float& a_lz) const
		{
			const float dx = (a_wx - obb.pos[0]) * invScale;
			const float dy = (a_wy - obb.pos[1]) * invScale;
			const float dz = (a_wz - obb.pos[2]) * invScale;
			a_lx = r00 * dx + r10 * dy + r20 * dz;
			a_ly = r01 * dx + r11 * dy + r21 * dz;
			a_lz = r02 * dx + r12 * dy + r22 * dz;
		}

		float SuppressAt(float a_wx, float a_wy, float a_wz, float a_strength) const
		{
			if (!(a_strength > 0.0f)) return 0.0f;
			// Ignore ceiling/sub-floor mist whose reference origin is far from the floor sample (vanilla +-457..+-1273 cube bounds)
			if (wcz < a_wz - 88.0f || wcz > a_wz + 160.0f) return 0.0f;
			if (a_wx < wMinX || a_wx > wMaxX || a_wy < wMinY || a_wy > wMaxY) return 0.0f;
			if (a_wz < wMinZ - kMistFeatherUnits || a_wz > wMaxZ + kMistFeatherUnits) return 0.0f;
			float lx = 0.0f, ly = 0.0f, lz = 0.0f;
			Local(a_wx, a_wy, a_wz, lx, ly, lz);
			const float ox = std::max({ obb.bmin[0] - lx, lx - obb.bmax[0], 0.0f });
			const float oy = std::max({ obb.bmin[1] - ly, ly - obb.bmax[1], 0.0f });
			const float oz = std::max({ obb.bmin[2] - lz, lz - obb.bmax[2], 0.0f });
			const float outDist = std::sqrt(ox * ox + oy * oy + oz * oz) * scale;
			if (outDist >= kMistFeatherUnits) return 0.0f;
			return (1.0f - SmoothStep(0.0f, kMistFeatherUnits, outDist)) * a_strength;
		}

		// Way B floor-spot weight [0, 1]: checks reference centre Z (wcz) against floor [fz-64, fz+160] rather than
		// raw mesh bounds (vanilla FXMistLow* carry +-457..+-1273 cube bounds, mist_heights.md: 89% of real floor mist
		// sits within [-64, +128] of the floor while floating ceiling mist sits >= +240), then applies 2D XY ellipse feather
		// (1 - SmoothStep(0.45, 1.15, rNorm)). Vertically tilted cards (|r22| < 0.5) fall back to world-XY footprint ellipse.
		float Weight2D(float a_wx, float a_wy, float a_fz) const
		{
			if (wcz < a_fz - 64.0f || wcz > a_fz + 160.0f) return 0.0f;
			if (a_wx < wMinX || a_wx > wMaxX || a_wy < wMinY || a_wy > wMaxY) return 0.0f;
			float rNorm = 0.0f;
			if (std::fabs(r22) < 0.5f) {
				const float whx = std::max(0.5f * (wMaxX - wMinX) - kMistFeatherUnits, 16.0f);
				const float why = std::max(0.5f * (wMaxY - wMinY) - kMistFeatherUnits, 16.0f);
				rNorm = std::hypot((a_wx - wcx) / whx, (a_wy - wcy) / why);
			} else {
				float lx = 0.0f, ly = 0.0f, lz = 0.0f;
				Local(a_wx, a_wy, wcz, lx, ly, lz);
				const float nx = (lx - cx) / hx;
				const float ny = (ly - cy) / hy;
				rNorm = std::hypot(nx, ny);
			}
			return 1.0f - SmoothStep(0.45f, 1.15f, rNorm);
		}
	};

	// Convenience helper for unit tests and single-OBB Way B weight queries.
	inline float MistWeight2D(const MistObb& a_m, float a_wx, float a_wy, float a_fz)
	{
		return MistObbCache::Build(a_m).Weight2D(a_wx, a_wy, a_fz);
	}

	// Mist suppression factor [0, a_strength] for a world point against authored mist OBBs (Way A).
	inline float MistSuppressAt(float a_wx, float a_wy, float a_wz, const std::vector<MistObb>& a_mists, float a_strength)
	{
		if (a_mists.empty() || !(a_strength > 0.0f)) return 0.0f;
		float best = 0.0f;
		for (const auto& m : a_mists) {
			best = std::max(best, MistObbCache::Build(m).SuppressAt(a_wx, a_wy, a_wz, a_strength));
			if (best >= a_strength) break;
		}
		return std::clamp(best, 0.0f, 1.0f);
	}

	// Evaluates which authored mist OBBs are eligible for Way B replacement on the current floor grid, applying radial and
	// footprint-coverage hysteresis against a_previouslyCulledIds so recentering never flickers.
	inline std::vector<std::uint8_t> EvaluateMistReplaceable(const IndoorNav::Grid& a_grid, const std::vector<float>& a_floorZ,
		const std::vector<MistObbCache>& a_cached, const MistConfig& a_mistCfg, const std::vector<std::uint32_t>& a_previouslyCulledIds,
		std::vector<std::uint32_t>& a_outReplaceableIds)
	{
		a_outReplaceableIds.clear();
		std::vector<std::uint8_t> replaced(a_cached.size(), 0u);
		if (a_mistCfg.mode != 1 || a_cached.empty() || a_grid.n <= 0 || !(a_grid.texel > 0.0f)) return replaced;

		const int   n = a_grid.n;
		const float halfWorld = std::max(0.5f * static_cast<float>(n) * a_grid.texel, 1.0f);
		const float gxMid = a_grid.x0 + halfWorld;
		const float gyMid = a_grid.y0 + halfWorld;

		static constexpr float kGrid5[5] = { -0.8f, -0.4f, 0.0f, 0.4f, 0.8f };
		for (std::size_t idx = 0; idx < a_cached.size(); ++idx) {
			const auto& c = a_cached[idx];
			if (c.obb.refFormId == 0) continue;

			const bool  wasCulled = std::find(a_previouslyCulledIds.begin(), a_previouslyCulledIds.end(), c.obb.refFormId) != a_previouslyCulledIds.end();
			const float rCenter = std::hypot(c.wcx - gxMid, c.wcy - gyMid) / halfWorld;
			const float rLimit = wasCulled ? 0.80f : 0.70f;
			if (rCenter > rLimit) continue;

			int totalSamples = 0;
			int covered = 0;
			int bakedTexels = 0;
			int lastTi = -1, lastTj = -1;
			for (float v : kGrid5) {
				for (float u : kGrid5) {
					if (u * u + v * v > 1.001f) continue;   // 21 samples inside unit disk
					++totalSamples;
					float sx = 0.0f, sy = 0.0f, sz = 0.0f;
					c.World(c.cx + u * c.hx, c.cy + v * c.hy, c.cz, sx, sy, sz);
					const float rTex = std::hypot(sx - gxMid, sy - gyMid) / halfWorld;
					if (rTex > 0.80f) continue;
					const int ti = static_cast<int>(std::floor((sx - a_grid.x0) / a_grid.texel));
					const int tj = static_cast<int>(std::floor((sy - a_grid.y0) / a_grid.texel));
					if (ti < 0 || tj < 0 || ti >= n || tj >= n) continue;
					const float fz = a_floorZ[static_cast<std::size_t>(tj) * static_cast<std::size_t>(n) + static_cast<std::size_t>(ti)];
					if (!(fz > -1.0e29f)) continue;
					// Evaluate Weight2D at actual baked texel centre so tiny OBBs between coarse texels are never culled with 0 baked boost
					const float tcx = a_grid.cx(ti);
					const float tcy = a_grid.cy(tj);
					if (c.Weight2D(tcx, tcy, fz) > 0.1f) {
						++covered;
						if (ti != lastTi || tj != lastTj) {
							++bakedTexels;
							lastTi = ti;
							lastTj = tj;
						}
					}
				}
			}
			const float coverage = totalSamples > 0 ? static_cast<float>(covered) / static_cast<float>(totalSamples) : 0.0f;
			// Vanilla fxmistlow01 boxes are 914u wide and routinely overhang cave walls (dungeon median navmesh share 0.48,
			// corridor spots 0.32..0.47 per mist_heights.md); 0.30 enter / 0.22 keep replaces corridor mist while rejecting cliff/off-nav mist.
			const bool  pass = bakedTexels >= 1 && (wasCulled ? (covered >= 3 && coverage >= 0.22f) : (covered >= 4 && coverage >= 0.30f));
			if (pass) {
				replaced[idx] = 1u;
				a_outReplaceableIds.push_back(c.obb.refFormId);
			}
		}
		std::sort(a_outReplaceableIds.begin(), a_outReplaceableIds.end());
		a_outReplaceableIds.erase(std::unique(a_outReplaceableIds.begin(), a_outReplaceableIds.end()), a_outReplaceableIds.end());
		return replaced;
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

	// Bakes floorZ, sideBits, openness, poolFactor, mistScale (A channel = mistScale / 4.0), replaceableMistIds, and minZ/maxZ.
	inline void BakeBuffers(const IndoorNav::Graph& a_g, const IndoorNav::Grid& a_grid, const IndoorNav::Choice& a_choice, bool a_hasWater,
		float a_waterHeight, const std::vector<MistObb>& a_mists, const MistConfig& a_mistCfg,
		const std::vector<std::uint32_t>& a_previouslyCulledIds, BuiltGrid& a_out)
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
		a_out.replaceableMistIds.clear();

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

		// Upper 4 bits of sideBits (kDropE/N/W/S): one-way downhill spillover drops for indoor cascade (2026-12-06).
		// Only set across navmesh-connected stairs/steps (kStep/kOpen); never set across kNotAdjacent (even within the
		// same RoomBound, where interior partition walls can separate floors) or doors -> guarantees zero cross-wall leak.
		constexpr float kIndoorCascadeMinDrop = 18.0f;
		for (int j = 0; j < n; ++j) {
			for (int i = 0; i < n; ++i) {
				const auto t = static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
				if (!(a_out.floorZ[t] > -1.0e29f)) continue;
				for (int s = 0; s < 2; ++s) {   // 0 = East (t -> u), 1 = North (t -> u)
					const int ni = i + (s == 0 ? 1 : 0);
					const int nj = j + (s == 1 ? 1 : 0);
					if (ni >= n || nj >= n) continue;
					const auto u = static_cast<std::size_t>(nj) * static_cast<std::size_t>(n) + static_cast<std::size_t>(ni);
					if (!(a_out.floorZ[u] > -1.0e29f)) continue;
					const float dz = a_out.floorZ[t] - a_out.floorZ[u];
					if (std::fabs(dz) < kIndoorCascadeMinDrop) continue;
					const auto r = IndoorNav::Side(a_g, a_choice, a_grid, t, u, 0, kMaxStepUnits);
					if (r != IndoorNav::SideReason::kStep && r != IndoorNav::SideReason::kOpen) continue;
					if (dz > 0.0f) {
						a_out.sideBits[t] |= (s == 0 ? IndoorNav::kDropE : IndoorNav::kDropN);
					} else {
						a_out.sideBits[u] |= (s == 0 ? IndoorNav::kDropW : IndoorNav::kDropS);
					}
				}
			}
		}

		// Precompute OBB caches and Way B replaceable set before baking per-texel mistScale
		std::vector<MistObbCache> cachedMists;
		cachedMists.reserve(a_mists.size());
		for (const auto& m : a_mists) cachedMists.push_back(MistObbCache::Build(m));
		const auto replacedMask = EvaluateMistReplaceable(a_grid, a_out.floorZ, cachedMists, a_mistCfg, a_previouslyCulledIds, a_out.replaceableMistIds);
		const float baseScale = std::clamp(a_mistCfg.baseFloorScale, 0.0f, kMaxMistScale);
		const float boostScale = std::max(baseScale, std::clamp(a_mistCfg.replaceBoost, 0.0f, kMaxMistScale));
		const float supStrength = std::clamp(a_mistCfg.suppression, 0.0f, 1.0f);

		// Second pass: openness, local hollow/water poolFactor, and authored mist scaling (Way A / Way B / Keep)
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

				// Steep indoor stairs / spiral staircases: attenuate floor fog on steep treads so elevated steps do not
				// stack into a floating vertical fog column while flat floors and gentle ramps (<= ~20 deg) stay full.
				float triSlope = 0.0f;
				const int node = a_choice.node[t];
				if (node >= 0 && static_cast<std::size_t>(node) < a_g.size()) {
					const auto& pa = a_g.a[static_cast<std::size_t>(node)];
					const auto& pb = a_g.b[static_cast<std::size_t>(node)];
					const auto& pc = a_g.c[static_cast<std::size_t>(node)];
					const float e1x = pb.x - pa.x, e1y = pb.y - pa.y, e1z = pb.z - pa.z;
					const float e2x = pc.x - pa.x, e2y = pc.y - pa.y, e2z = pc.z - pa.z;
					const float nx = e1y * e2z - e1z * e2y;
					const float ny = e1z * e2x - e1x * e2z;
					const float nz = e1x * e2y - e1y * e2x;
					const float nv = std::fabs(nz);
					if (nv > 1.0e-4f) {
						triSlope = std::hypot(nx, ny) / nv;
					}
				}
				float gradSum = 0.0f;
				int   gradCnt = 0;
				for (int d = 0; d < 4; ++d) {
					const int nx = i + kDi[d], ny = j + kDj[d];
					if (nx < 0 || ny < 0 || nx >= n || ny >= n) continue;
					if (!LineVisible(a_out.sideBits, n, i, j, nx, ny)) continue;
					const float nz = a_out.floorZ[static_cast<std::size_t>(ny) * static_cast<std::size_t>(n) + static_cast<std::size_t>(nx)];
					if (!(nz > -1.0e29f)) continue;
					gradSum += std::fabs(nz - fz) / std::max(a_grid.texel, 1.0f);
					++gradCnt;
				}
				const float localSlope = std::max(triSlope, gradCnt > 0 ? (gradSum / static_cast<float>(gradCnt)) : 0.0f);
				const float stairKeep = 1.0f - 0.92f * SmoothStep(0.36f, 0.78f, localSlope);

				float mistScale = 1.0f;
				if (a_mistCfg.mode == 0) {
					float sup = 0.0f;
					for (const auto& cm : cachedMists) {
						sup = std::max(sup, cm.SuppressAt(cx, cy, fz + 24.0f, supStrength));
						if (sup >= supStrength) break;
					}
					mistScale = std::clamp(1.0f - sup, 0.0f, 1.0f);
				} else if (a_mistCfg.mode == 1) {
					float replaceW = 0.0f;
					float remainSup = 0.0f;
					for (std::size_t k = 0; k < cachedMists.size(); ++k) {
						if (replacedMask[k]) {
							replaceW = std::max(replaceW, cachedMists[k].Weight2D(cx, cy, fz));
						} else if (supStrength > 0.0f) {
							remainSup = std::max(remainSup, cachedMists[k].SuppressAt(cx, cy, fz + 24.0f, supStrength));
						}
					}
					const float target = baseScale + replaceW * (boostScale - baseScale);
					mistScale = std::clamp(target * (1.0f - std::clamp(remainSup, 0.0f, 1.0f)), 0.0f, kMaxMistScale);
				}
				mistScale *= stairKeep;
				a_out.floorMeta[t] = PackRgba8(1.0f, open, pool, EncodeMistScale(mistScale));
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
		BakeBuffers(*out.graph, grid, out.choice, a_in.hasWater, a_in.waterHeight, a_in.mistObbs, a_in.mistCfg, a_in.previouslyCulledIds, out);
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

	// Re-floods from a new start node on the kept graph (multi-level switch or disconnected room). Also recenters the
	// grid onto (a_playerX, a_playerY) whenever the player is past recenter distance or a_prev had !hasValidFloor so a
	// far teleport/jump to another room never leaves the grid stuck at the old origin with !hasValidFloor forever.
	// Sets partialUpdate = true when unshifted and >= 70% of valid texels kept the same floor height.
	inline BuiltGrid RefloodFromGraph(const BuiltGrid& a_prev, int a_newStart, bool a_hasWater, float a_waterHeight,
		const std::vector<MistObb>& a_mists, const MistConfig& a_mistCfg, const std::vector<std::uint32_t>& a_previouslyCulledIds,
		std::uint64_t a_floorGen,
		float a_playerX = std::numeric_limits<float>::quiet_NaN(),
		float a_playerY = std::numeric_limits<float>::quiet_NaN(),
		float a_recenterDistance = 0.0f)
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
		bool            shifted = false;
		if (std::isfinite(a_playerX) && std::isfinite(a_playerY) && a_prev.resolution > 0) {
			const float cx = a_prev.originX + 0.5f * a_prev.worldSize;
			const float cy = a_prev.originY + 0.5f * a_prev.worldSize;
			const float recenter = std::max(a_recenterDistance, a_prev.texel * 2.0f);
			if (!a_prev.hasValidFloor || std::fabs(a_playerX - cx) >= recenter || std::fabs(a_playerY - cy) >= recenter) {
				grid = MakeSnappedGrid(a_playerX, a_playerY, a_prev.worldSize, a_prev.resolution);
				out.shiftDx = static_cast<int>(std::lround((grid.x0 - a_prev.originX) / grid.texel));
				out.shiftDy = static_cast<int>(std::lround((grid.y0 - a_prev.originY) / grid.texel));
				shifted = (out.shiftDx != 0 || out.shiftDy != 0);
			}
		}
		const auto  cov = IndoorNav::Rasterise(*out.graph, grid);
		std::size_t conflicts = 0;
		out.choice = IndoorNav::ChooseByFlood(cov, out.dist, kLevelGapUnits, conflicts);
		BakeBuffers(*out.graph, grid, out.choice, a_hasWater, a_waterHeight, a_mists, a_mistCfg, a_previouslyCulledIds, out);
		out.partialUpdate = !shifted && FloorOverlapRatio(a_prev, out) >= kPartialOverlapRatio;
		return out;
	}

	// Recenters the grid by integer texels (sx, sy) toward the player, preserving existing choices in the interior and
	// rasterising only the newly exposed strips (falls back to full rasterise when shift >= N/2).
	inline BuiltGrid RecenterGrid(const BuiltGrid& a_prev, float a_playerX, float a_playerY, bool a_hasWater, float a_waterHeight,
		const std::vector<MistObb>& a_mists, const MistConfig& a_mistCfg, const std::vector<std::uint32_t>& a_previouslyCulledIds,
		std::uint64_t a_floorGen)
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
		BakeBuffers(g, nextGrid, out.choice, a_hasWater, a_waterHeight, a_mists, a_mistCfg, a_previouslyCulledIds, out);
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
