#pragma once

// Indoor floors from the cell's navmeshes (PLAN-indoor-1a.md A6, B1, B2). Header only, no game types: the plugin's
// indoor probe ([Debug] IndoorProbe) fills a Snapshot from the engine's BSNavmesh arrays, the offline check and
// IndoorDumpReport fill it from a dump file, and both get the same numbers from the same code.
//
// Adjacency encoding (BSNavmesh.h:40-50, 74-79): each triangle has three neighbour slots. Working hypothesis, checked by
// Graph::stats in game: with the edge's kEdgeN_Link flag clear the slot is a triangle index in the same navmesh (0xFFFF =
// none); with it set the slot is an index into the navmesh's extraEdgeInfo, whose portal entry names the other navmesh
// and its triangle. Ledge up / down entries are not joined (a drop is not the same floor).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace IndoorNav
{
	struct Vec3
	{
		float x{ 0.0f };
		float y{ 0.0f };
		float z{ 0.0f };
	};

	// BSNavmeshTriangle::TriangleFlag
	constexpr std::uint16_t kEdgeLink0 = 1 << 0;
	constexpr std::uint16_t kDeleted = 1 << 3;
	constexpr std::uint16_t kOverlapping = 1 << 5;
	constexpr std::uint16_t kNone16 = 0xFFFF;

	// EDGE_EXTRA_INFO_TYPE
	constexpr std::uint32_t kEdgePortal = 0;
	constexpr std::uint32_t kEdgeLedgeUp = 1;
	constexpr std::uint32_t kEdgeLedgeDown = 2;
	constexpr std::uint32_t kEdgeEnableDisablePortal = 3;

	struct Tri
	{
		std::uint16_t v[3]{};
		std::uint16_t adj[3]{ kNone16, kNone16, kNone16 };
		std::uint16_t flags{ 0 };
	};

	struct EdgeInfo
	{
		std::uint32_t type{ 0 };
		std::uint32_t otherMesh{ 0 };   // form id
		std::uint16_t tri{ kNone16 };
		std::int8_t   edge{ -1 };
	};

	struct Mesh
	{
		std::uint32_t              formId{ 0 };
		std::vector<Vec3>          verts;
		std::vector<Tri>           tris;
		std::vector<EdgeInfo>      edges;
		std::vector<std::uint16_t> doorTris;     // doorPortals[].owningTriangleIndex
		std::vector<std::uint16_t> closedTris;   // closedDoors[].triangleIndex
	};

	struct Snapshot
	{
		std::vector<Mesh> meshes;
	};

	// ---- the graph over every usable triangle of the cell ----

	struct GraphStats
	{
		std::size_t triangles{ 0 };       // all, deleted included
		std::size_t deleted{ 0 };
		std::size_t overlapping{ 0 };
		std::size_t badVertex{ 0 };       // a vertex index out of range: triangle left out
		std::size_t nonFinite{ 0 };       // a corner with a NaN or infinite coordinate: triangle left out
		std::size_t plainEdges{ 0 };      // slots without the link flag, not 0xFFFF
		std::size_t plainValid{ 0 };      //   of those: a valid triangle index
		std::size_t plainShared{ 0 };     //   of those: the neighbour holds both vertices of edge e = v[e] -> v[(e + 1) % 3]
		std::size_t slot00FF{ 0 };        // slots equal to 0x00FF in a navmesh with no triangle 255 (the header comment's "0xFF == NONE")
		std::size_t linkEdges{ 0 };       // slots with the link flag
		std::size_t linkInEdgeInfo{ 0 };  //   of those: index below extraEdgeInfo.size() (the hypothesis)
		std::size_t linkInTris{ 0 };      //   of those: index below triangles.size() (the other reading)
		std::size_t linkJoined{ 0 };      //   joined to a triangle of another navmesh of this cell
		std::size_t linkShared{ 0 };      //   of those: the other triangle has both edge corners within 1 unit
		std::size_t linkOutside{ 0 };     //   portal to a navmesh not in the snapshot (another cell)
		std::size_t ledges{ 0 };          //   ledge up / down entries, not joined
		std::size_t doorTris{ 0 };
		std::size_t closedTris{ 0 };
		std::size_t oneWay{ 0 };          // a -> b joined but b does not name a
	};

	struct Graph
	{
		std::vector<Vec3>          a, b, c;      // corners per node
		std::vector<Vec3>          centroid;
		std::vector<int>           nbr;          // 3 per node, -1 none
		std::vector<std::uint8_t>  door;         // 1 = a door-portal triangle
		std::vector<int>           mesh;         // snapshot mesh index
		std::vector<std::uint16_t> localTri;
		GraphStats                 stats;

		[[nodiscard]] std::size_t size() const { return centroid.size(); }
	};

	struct BuildOptions
	{
		bool allowEnableDisablePortal{ true };   // 1a: true; weather-depth (5a): false
		bool dropOneWay{ false };                // 1a: false; weather-depth (5a): true
	};

	inline Graph Build(const Snapshot& a_snap, const BuildOptions& a_opt = {})
	{
		Graph g;
		// node id per (mesh, triangle); -1 for triangles left out
		std::vector<std::vector<int>> id(a_snap.meshes.size());
		std::unordered_map<std::uint32_t, std::size_t> meshByForm;
		for (std::size_t m = 0; m < a_snap.meshes.size(); ++m) {
			const auto& mesh = a_snap.meshes[m];
			meshByForm.emplace(mesh.formId, m);
			id[m].assign(mesh.tris.size(), -1);
			g.stats.triangles += mesh.tris.size();
			for (std::size_t t = 0; t < mesh.tris.size(); ++t) {
				const auto& tri = mesh.tris[t];
				if (tri.flags & kDeleted) {
					++g.stats.deleted;
					continue;
				}
				if (tri.v[0] >= mesh.verts.size() || tri.v[1] >= mesh.verts.size() || tri.v[2] >= mesh.verts.size()) {
					++g.stats.badVertex;
					continue;
				}
				const Vec3 a = mesh.verts[tri.v[0]], b = mesh.verts[tri.v[1]], c = mesh.verts[tri.v[2]];
				auto       finite = [](const Vec3& p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); };
				if (!finite(a) || !finite(b) || !finite(c)) {
					++g.stats.nonFinite;
					continue;
				}
				if (tri.flags & kOverlapping) {
					++g.stats.overlapping;
				}
				id[m][t] = static_cast<int>(g.centroid.size());
				g.a.push_back(a);
				g.b.push_back(b);
				g.c.push_back(c);
				g.centroid.push_back({ (a.x + b.x + c.x) / 3.0f, (a.y + b.y + c.y) / 3.0f, (a.z + b.z + c.z) / 3.0f });
				g.mesh.push_back(static_cast<int>(m));
				g.localTri.push_back(static_cast<std::uint16_t>(t));
				g.door.push_back(0);
			}
		}
		g.nbr.assign(g.size() * 3, -1);
		for (std::size_t m = 0; m < a_snap.meshes.size(); ++m) {
			const auto& mesh = a_snap.meshes[m];
			for (const auto t : mesh.doorTris) {
				if (t < id[m].size() && id[m][t] >= 0) {
					g.door[static_cast<std::size_t>(id[m][t])] = 1;
					++g.stats.doorTris;
				}
			}
			for (const auto t : mesh.closedTris) {
				if (t < id[m].size() && id[m][t] >= 0) {
					++g.stats.closedTris;
				}
			}
		}
		for (std::size_t n = 0; n < g.size(); ++n) {
			const auto  m = static_cast<std::size_t>(g.mesh[n]);
			const auto& mesh = a_snap.meshes[m];
			const auto& tri = mesh.tris[g.localTri[n]];
			const Vec3  corner[3] = { g.a[n], g.b[n], g.c[n] };
			for (int e = 0; e < 3; ++e) {
				const std::uint16_t slot = tri.adj[e];
				if (tri.flags & (kEdgeLink0 << e)) {
					++g.stats.linkEdges;
					if (slot < mesh.tris.size()) ++g.stats.linkInTris;
					if (slot >= mesh.edges.size()) continue;
					++g.stats.linkInEdgeInfo;
					const auto& info = mesh.edges[slot];
					if (info.type == kEdgeLedgeUp || info.type == kEdgeLedgeDown) {
						++g.stats.ledges;
						continue;
					}
					if (info.type != kEdgePortal && (!a_opt.allowEnableDisablePortal || info.type != kEdgeEnableDisablePortal)) continue;
					const auto other = meshByForm.find(info.otherMesh);
					if (other == meshByForm.end()) {
						++g.stats.linkOutside;
						continue;
					}
					const auto& ids = id[other->second];
					if (info.tri < ids.size() && ids[info.tri] >= 0) {
						const auto o = static_cast<std::size_t>(ids[info.tri]);
						g.nbr[n * 3 + e] = ids[info.tri];
						++g.stats.linkJoined;
						const Vec3 q[3] = { g.a[o], g.b[o], g.c[o] };
						auto       near = [&q](const Vec3& p) {
                            for (const auto& r : q) {
                                if (std::fabs(p.x - r.x) < 1.0f && std::fabs(p.y - r.y) < 1.0f && std::fabs(p.z - r.z) < 1.0f) return true;
                            }
                            return false;
						};
						if (near(corner[e]) && near(corner[(e + 1) % 3])) ++g.stats.linkShared;
					}
				} else if (slot != kNone16) {
					// 0xFF beyond the triangles: a sentinel, not an index (only plain slots: a link slot indexes the edge info; Neon review)
					if (slot == 0x00FF && slot >= mesh.tris.size()) ++g.stats.slot00FF;
					++g.stats.plainEdges;
					if (slot < id[m].size() && id[m][slot] >= 0) {
						g.nbr[n * 3 + e] = id[m][slot];
						++g.stats.plainValid;
						const auto& other = mesh.tris[slot];
						auto        has = [&other](std::uint16_t v) { return other.v[0] == v || other.v[1] == v || other.v[2] == v; };
						if (has(tri.v[e]) && has(tri.v[(e + 1) % 3])) ++g.stats.plainShared;
					}
				}
			}
		}
		for (std::size_t n = 0; n < g.size(); ++n) {
			for (int e = 0; e < 3; ++e) {
				const int o = g.nbr[n * 3 + e];
				if (o < 0) continue;
				const auto ou = static_cast<std::size_t>(o);
				if (g.nbr[ou * 3] != static_cast<int>(n) && g.nbr[ou * 3 + 1] != static_cast<int>(n) && g.nbr[ou * 3 + 2] != static_cast<int>(n)) {
					++g.stats.oneWay;
					if (a_opt.dropOneWay) g.nbr[n * 3 + e] = -1;
				}
			}
		}
		return g;
	}

	// The height of node a_n's plane at (x, y) when the point lies inside its 2D outline (with a small margin), else false.
	inline bool HeightAt(const Graph& a_g, std::size_t a_n, float a_x, float a_y, float& a_z)
	{
		const Vec3& a = a_g.a[a_n];
		const Vec3& b = a_g.b[a_n];
		const Vec3& c = a_g.c[a_n];
		const float d = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
		if (std::fabs(d) < 1e-6f) return false;   // vertical or degenerate
		const float w0 = ((b.y - c.y) * (a_x - c.x) + (c.x - b.x) * (a_y - c.y)) / d;
		const float w1 = ((c.y - a.y) * (a_x - c.x) + (a.x - c.x) * (a_y - c.y)) / d;
		const float w2 = 1.0f - w0 - w1;
		constexpr float kEps = -1e-4f;
		if (w0 < kEps || w1 < kEps || w2 < kEps) return false;
		a_z = w0 * a.z + w1 * b.z + w2 * c.z;
		return true;
	}

	// The triangle under a point: of those whose height lies in [a_z - a_below, a_z + a_above], the one nearest a_z (a low
	// bridge 40 units over the feet does not win over the floor stood on; Neon plan review 2026-11-27); none: -1.
	// O(nodes); the start of a flood only.
	inline int TriangleUnder(const Graph& a_g, float a_x, float a_y, float a_z, float a_above = 48.0f, float a_below = 128.0f)
	{
		int   best = -1;
		float bestGap = std::numeric_limits<float>::infinity();
		for (std::size_t n = 0; n < a_g.size(); ++n) {
			float z = 0.0f;
			if (HeightAt(a_g, n, a_x, a_y, z) && z <= a_z + a_above && z >= a_z - a_below && std::fabs(z - a_z) < bestGap) {
				bestGap = std::fabs(z - a_z);
				best = static_cast<int>(n);
			}
		}
		return best;
	}

	// Fallback when TriangleUnder finds nothing directly beneath the player (e.g. Severio Pelagia's House in Step 0):
	// picks the nearest triangle centroid within horizontal radius a_maxRadius (preferring |dz| <= a_maxDz first;
	// only falls back to unbounded Z when a_allowUnbounded is true, so FloorSwitchTracker never latches onto another floor).
	inline int TriangleNear(const Graph& a_g, float a_x, float a_y, float a_z, float a_maxRadius = 256.0f, float a_maxDz = 192.0f,
		bool a_allowUnbounded = true)
	{
		const float maxR2 = a_maxRadius * a_maxRadius;
		int         bestBand = -1;
		float       bestBandD2 = std::numeric_limits<float>::infinity();
		int         bestAny = -1;
		float       bestAnyD2 = std::numeric_limits<float>::infinity();
		for (std::size_t n = 0; n < a_g.size(); ++n) {
			const auto& c = a_g.centroid[n];
			const float dx = c.x - a_x;
			const float dy = c.y - a_y;
			const float dz = c.z - a_z;
			const float r2 = dx * dx + dy * dy;
			if (r2 > maxR2) continue;
			const float d3 = r2 + dz * dz;
			if (std::fabs(dz) <= a_maxDz && d3 < bestBandD2) {
				bestBandD2 = d3;
				bestBand = static_cast<int>(n);
			}
			if (a_allowUnbounded && d3 < bestAnyD2) {
				bestAnyD2 = d3;
				bestAny = static_cast<int>(n);
			}
		}
		return bestBand >= 0 ? bestBand : (a_allowUnbounded ? bestAny : -1);
	}

	inline int StartTriangle(const Graph& a_g, float a_x, float a_y, float a_z, float a_above = 48.0f, float a_below = 128.0f,
		float a_fallbackRadius = 256.0f, bool a_allowUnbounded = true)
	{
		const int under = TriangleUnder(a_g, a_x, a_y, a_z, a_above, a_below);
		return under >= 0 ? under : TriangleNear(a_g, a_x, a_y, a_z, a_fallbackRadius, 192.0f, a_allowUnbounded);
	}
	inline Vec3 SharedEdgeMiddle(const Graph& a_g, std::size_t a_n, int a_o)
	{
		const Vec3 v[3] = { a_g.a[a_n], a_g.b[a_n], a_g.c[a_n] };
		for (int e = 0; e < 3; ++e) {
			if (a_g.nbr[a_n * 3 + e] == a_o) {
				const Vec3& p = v[e];
				const Vec3& q = v[(e + 1) % 3];
				return { 0.5f * (p.x + q.x), 0.5f * (p.y + q.y), 0.5f * (p.z + q.z) };
			}
		}
		return a_g.centroid[a_n];
	}

	constexpr float kUnreached = std::numeric_limits<float>::infinity();

	// Path length from a_start to every node over the adjacency: centroid -> middle of the shared edge -> centroid, so long thin
	// triangles on stairs do not count as zig-zags (Neon plan review 2026-11-27). Dijkstra, O(E log V).
	inline std::vector<float> Flood(const Graph& a_g, int a_start)
	{
		std::vector<float> dist(a_g.size(), kUnreached);
		if (a_start < 0 || static_cast<std::size_t>(a_start) >= a_g.size()) return dist;
		using Item = std::pair<float, int>;
		std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
		dist[static_cast<std::size_t>(a_start)] = 0.0f;
		open.push({ 0.0f, a_start });
		while (!open.empty()) {
			const auto [d, n] = open.top();
			open.pop();
			const auto nu = static_cast<std::size_t>(n);
			if (d > dist[nu]) continue;
			for (int e = 0; e < 3; ++e) {
				const int o = a_g.nbr[nu * 3 + e];
				if (o < 0) continue;
				const auto  ou = static_cast<std::size_t>(o);
				const auto& p = a_g.centroid[nu];
				const auto& q = a_g.centroid[ou];
				const Vec3  m = SharedEdgeMiddle(a_g, nu, o);
				auto        len = [](const Vec3& s, const Vec3& t) { return std::sqrt((s.x - t.x) * (s.x - t.x) + (s.y - t.y) * (s.y - t.y) + (s.z - t.z) * (s.z - t.z)); };
				const float step = len(p, m) + len(m, q);
				if (d + step < dist[ou]) {
					dist[ou] = d + step;
					open.push({ dist[ou], o });
				}
			}
		}
		return dist;
	}

	// ---- the grid ----

	struct Grid
	{
		float x0{ 0.0f };     // world x of texel (0, 0)'s lower corner
		float y0{ 0.0f };
		float texel{ 16.0f };
		int   n{ 0 };         // texels per side

		static Grid Centred(float a_x, float a_y, float a_size, float a_texel)
		{
			Grid g;
			g.texel = a_texel;
			g.n = std::max(1, static_cast<int>(std::lround(a_size / a_texel)));
			g.x0 = a_x - 0.5f * static_cast<float>(g.n) * a_texel;
			g.y0 = a_y - 0.5f * static_cast<float>(g.n) * a_texel;
			return g;
		}
		[[nodiscard]] float       cx(int a_i) const { return x0 + (static_cast<float>(a_i) + 0.5f) * texel; }
		[[nodiscard]] float       cy(int a_j) const { return y0 + (static_cast<float>(a_j) + 0.5f) * texel; }
		[[nodiscard]] std::size_t count() const { return static_cast<std::size_t>(n) * static_cast<std::size_t>(n); }
	};

	struct Candidate
	{
		int   node;
		float z;
	};

	// Every node covering each texel centre, CSR: texel t's candidates are items[start[t] .. start[t + 1]).
	struct Coverage
	{
		std::vector<std::size_t> start;
		std::vector<Candidate>   items;
	};

	// O(sum over nodes of the texels in its bounding box). The box is one texel wider each side: a centre on an edge is decided
	// by HeightAt's margin, not lost to rounding (Neon review 2026-11-27). The texel bounds are clamped to [-2, n + 1] before
	// the cast to int, NaN to -2 (a corner far out must not overflow it; code review 2026-11-28): every bound inside that range
	// is unchanged and a box wholly outside the grid still loops zero times.
	inline Coverage Rasterise(const Graph& a_g, const Grid& a_grid)
	{
		Coverage cov;
		cov.start.assign(a_grid.count() + 1, 0);
		auto index = [hi = static_cast<float>(a_grid.n) + 1.0f](float a_v) { return static_cast<int>(std::fmin(std::fmax(a_v, -2.0f), hi)); };
		auto each = [&](auto&& a_visit) {
			for (std::size_t n = 0; n < a_g.size(); ++n) {
				const Vec3& a = a_g.a[n];
				const Vec3& b = a_g.b[n];
				const Vec3& c = a_g.c[n];
				const float minX = std::min({ a.x, b.x, c.x }), maxX = std::max({ a.x, b.x, c.x });
				const float minY = std::min({ a.y, b.y, c.y }), maxY = std::max({ a.y, b.y, c.y });
				const int   i0 = std::max(0, index(std::ceil((minX - a_grid.x0) / a_grid.texel - 0.5f)) - 1);
				const int   i1 = std::min(a_grid.n - 1, index(std::floor((maxX - a_grid.x0) / a_grid.texel - 0.5f)) + 1);
				const int   j0 = std::max(0, index(std::ceil((minY - a_grid.y0) / a_grid.texel - 0.5f)) - 1);
				const int   j1 = std::min(a_grid.n - 1, index(std::floor((maxY - a_grid.y0) / a_grid.texel - 0.5f)) + 1);
				for (int j = j0; j <= j1; ++j) {
					for (int i = i0; i <= i1; ++i) {
						float z = 0.0f;
						if (HeightAt(a_g, n, a_grid.cx(i), a_grid.cy(j), z)) {
							a_visit(static_cast<std::size_t>(j) * static_cast<std::size_t>(a_grid.n) + static_cast<std::size_t>(i), static_cast<int>(n), z);
						}
					}
				}
			}
		};
		each([&](std::size_t a_t, int, float) { ++cov.start[a_t + 1]; });
		for (std::size_t t = 0; t < a_grid.count(); ++t) cov.start[t + 1] += cov.start[t];
		cov.items.resize(cov.start.back());
		std::vector<std::size_t> fill(cov.start.begin(), cov.start.end() - 1);
		each([&](std::size_t a_t, int a_n, float a_z) { cov.items[fill[a_t]++] = { a_n, a_z }; });
		return cov;
	}

	// ---- choices per texel ----

	struct Choice
	{
		std::vector<int>   node;   // -1 = no floor
		std::vector<float> z;
	};

	// The flood's choice: of the reached nodes covering the texel, the one with the shortest path. a_conflicts counts the
	// texels where a reached node more than a_levelGap away in height lost (a second level the flood also reached).
	inline Choice ChooseByFlood(const Coverage& a_cov, const std::vector<float>& a_dist, float a_levelGap, std::size_t& a_conflicts)
	{
		const std::size_t texels = a_cov.start.size() - 1;
		Choice c{ std::vector<int>(texels, -1), std::vector<float>(texels, 0.0f) };
		a_conflicts = 0;
		for (std::size_t t = 0; t < texels; ++t) {
			float best = kUnreached;
			for (std::size_t k = a_cov.start[t]; k < a_cov.start[t + 1]; ++k) {
				const auto& it = a_cov.items[k];
				const float d = a_dist[static_cast<std::size_t>(it.node)];
				if (d < best) {
					best = d;
					c.node[t] = it.node;
					c.z[t] = it.z;
				}
			}
			if (c.node[t] < 0) continue;
			for (std::size_t k = a_cov.start[t]; k < a_cov.start[t + 1]; ++k) {
				const auto& it = a_cov.items[k];
				if (a_dist[static_cast<std::size_t>(it.node)] < kUnreached && std::fabs(it.z - c.z[t]) > a_levelGap) {
					++a_conflicts;
					break;
				}
			}
		}
		return c;
	}

	// The height band's choice (the method the flood replaces): of the nodes covering the texel with a height in
	// [a_z - a_down, a_z + a_up], the one nearest a_z.
	inline Choice ChooseByBand(const Coverage& a_cov, float a_z, float a_down, float a_up)
	{
		const std::size_t texels = a_cov.start.size() - 1;
		Choice c{ std::vector<int>(texels, -1), std::vector<float>(texels, 0.0f) };
		for (std::size_t t = 0; t < texels; ++t) {
			float best = kUnreached;
			for (std::size_t k = a_cov.start[t]; k < a_cov.start[t + 1]; ++k) {
				const auto& it = a_cov.items[k];
				if (it.z < a_z - a_down || it.z > a_z + a_up) continue;
				const float d = std::fabs(it.z - a_z);
				if (d < best) {
					best = d;
					c.node[t] = it.node;
					c.z[t] = it.z;
				}
			}
		}
		return c;
	}

	// Distinct heights at a texel: candidates sorted by height, a new level after a gap above a_levelGap.
	inline int LevelsAt(const Coverage& a_cov, std::size_t a_t, float a_levelGap)
	{
		const std::size_t s = a_cov.start[a_t], e = a_cov.start[a_t + 1];
		if (s == e) return 0;
		std::vector<float> zs;
		zs.reserve(e - s);
		for (std::size_t k = s; k < e; ++k) zs.push_back(a_cov.items[k].z);
		std::sort(zs.begin(), zs.end());
		int levels = 1;
		for (std::size_t k = 1; k < zs.size(); ++k) {
			if (zs[k] - zs[k - 1] > a_levelGap) ++levels;
		}
		return levels;
	}

	// ---- side bits ----

	constexpr std::uint8_t kSideE = 1, kSideN = 2, kSideW = 4, kSideS = 8;        // bits 0..3: symmetric 2D wall block (set = blocked)
	constexpr std::uint8_t kDropE = 16, kDropN = 32, kDropW = 64, kDropS = 128;  // bits 4..7: one-way downhill cascade drop (set = allowed downhill)

	enum class SideReason
	{
		kOpen,
		kNoFloor,
		kNotAdjacent,
		kStep,
		kDoor
	};

	inline bool Adjacent(const Graph& a_g, int a_t, int a_u, int a_hops)
	{
		if (a_t == a_u) return true;
		const auto tu = static_cast<std::size_t>(a_t);
		for (int e = 0; e < 3; ++e) {
			const int o = a_g.nbr[tu * 3 + e];
			if (o == a_u) return true;
			if (a_hops >= 2 && o >= 0) {
				const auto ou = static_cast<std::size_t>(o);
				for (int f = 0; f < 3; ++f) {
					if (a_g.nbr[ou * 3 + f] == a_u) return true;
				}
			}
		}
		return false;
	}

	// Whether the straight line from (a_ax, a_ay) in node a_from to (a_bx, a_by) stays on the navmesh and arrives on the floor
	// at height a_bz: walks from triangle to triangle across the edge the line leaves by (GPT plan review 2026-11-27: hop counts
	// give false walls on finely cut floors and miss thin walls). Where the line passes exactly through a vertex or runs along
	// an edge, more than one edge qualifies: each one with a neighbour is tried, depth first in edge order, with one budget of
	// a_maxSteps triangles in all (code review 2026-11-28: committing to the first one reported a wall on connected floor when
	// it led nowhere). A branch ends at outer edges only (off the navmesh), on B's outline on another level (Codex review
	// 2026-11-27: a bridge over a corridor) or at a door triangle between two non-door texels (Neon review). a_why (optional):
	// kOpen when a branch arrives, else kDoor when a branch met a door triangle whose inside the line crosses, else
	// kNotAdjacent. O(triangles visited).
	inline bool Walk(const Graph& a_g, int a_from, float a_ax, float a_ay, float a_bx, float a_by, float a_bz, int a_maxSteps = 64, SideReason* a_why = nullptr)
	{
		constexpr float kSameFloor = 8.0f;   // units: B's height on the triangle reached against the chosen floor's
		constexpr int   kCap = 256;          // stack and visited entries (no heap: this runs for every side of the grid)
		auto orient = [](float px, float py, float qx, float qy, float rx, float ry) { return (qx - px) * (ry - py) - (qy - py) * (rx - px); };
		auto finish = [a_why](SideReason a_r) {
			if (a_why) *a_why = a_r;
			return a_r == SideReason::kOpen;
		};
		if (a_from < 0 || static_cast<std::size_t>(a_from) >= a_g.size()) return finish(SideReason::kNotAdjacent);
		int  stack[kCap], seen[kCap];
		int  top = 0, seenCount = 0;
		bool door = false;
		auto isSeen = [&](int a_t) { return std::find(seen, seen + seenCount, a_t) != seen + seenCount; };
		stack[top++] = a_from;
		seen[seenCount++] = a_from;
		const int budget = std::min(a_maxSteps, (kCap - 1) / 3);   // at most three pushes per triangle visited
		for (int step = 0; step < budget && top > 0; ++step) {
			const int  t = stack[--top];
			const auto tu = static_cast<std::size_t>(t);
			if (t != a_from && a_g.door[tu]) {   // never walked through; a door way between two non-door texels when the line
				// crosses the triangle's inside (its corners on both sides of A-B), not when it only touches a corner or runs
				// along an edge (second review I7: a door triangle touched at the vertex the line left by filed a wall as a door)
				bool left = false, right = false;
				for (const Vec3* p : { &a_g.a[tu], &a_g.b[tu], &a_g.c[tu] }) {
					const float o = orient(a_ax, a_ay, a_bx, a_by, p->x, p->y);
					left = left || o > 0.0f;
					right = right || o < 0.0f;
				}
				door = door || (left && right);
				continue;
			}
			float z = 0.0f;
			if (HeightAt(a_g, tu, a_bx, a_by, z)) {
				if (std::fabs(z - a_bz) <= kSameFloor) return finish(SideReason::kOpen);
				continue;   // B's outline on another level
			}
			const Vec3 v[3] = { a_g.a[tu], a_g.b[tu], a_g.c[tu] };
			int        next[3]{}, count = 0;
			for (int e = 0; e < 3; ++e) {
				const int o = a_g.nbr[tu * 3 + e];
				if (o < 0 || isSeen(o)) continue;   // an outer edge, or a triangle already tried (the way it came included)
				const Vec3& p = v[e];
				const Vec3& q = v[(e + 1) % 3];
				const Vec3& r = v[(e + 2) % 3];
				const float d1 = orient(a_ax, a_ay, a_bx, a_by, p.x, p.y);
				const float d2 = orient(a_ax, a_ay, a_bx, a_by, q.x, q.y);
				if (d1 != 0.0f || d2 != 0.0f) {   // else the line A-B lies on this edge, which borders both its triangles
					const float inside = orient(p.x, p.y, q.x, q.y, r.x, r.y);
					const float endB = orient(p.x, p.y, q.x, q.y, a_bx, a_by);
					if (inside == 0.0f || endB == 0.0f || (endB > 0.0f) == (inside > 0.0f)) continue;   // B is not beyond this edge
					if ((d1 > 0.0f && d2 > 0.0f) || (d1 < 0.0f && d2 < 0.0f)) continue;                 // the line A-B misses segment p-q
				}
				next[count++] = o;
			}
			for (int k = count - 1; k >= 0; --k) {   // reversed: the first qualifying edge is tried first
				if (top >= kCap || seenCount >= kCap) break;
				if (isSeen(next[k])) continue;   // one neighbour on two edges of a degenerate triangle
				stack[top++] = next[k];
				seen[seenCount++] = next[k];
			}
		}
		return finish(door ? SideReason::kDoor : SideReason::kNotAdjacent);
	}

	// Why the side between texel a_t and its neighbour a_u (both with a chosen node in a_c) is open or blocked.
	// a_hops 1 or 2: the neighbour's triangle within that many hops (the design's rule); 0: the straight line between the two
	// texel centres walks across the navmesh (Walk). a_connected (optional): true when the floor is connected (open or step).
	inline SideReason Side(const Graph& a_g, const Choice& a_c, const Grid& a_grid, std::size_t a_t, std::size_t a_u, int a_hops, float a_maxStep)
	{
		const int t = a_c.node[a_t], u = a_c.node[a_u];
		if (t < 0 || u < 0) return SideReason::kNoFloor;
		// Stage 1a is conservative at doors (GPT plan review 2026-11-27): owningTriangleIndex names the triangle, not where in it
		// the door stands, so every side of a door-portal triangle's texels is blocked (1a also leaves those texels unfogged).
		if (a_g.door[static_cast<std::size_t>(t)] || a_g.door[static_cast<std::size_t>(u)]) return SideReason::kDoor;
		if (a_hops > 0 && !Adjacent(a_g, t, u, a_hops)) return SideReason::kNotAdjacent;
		if (a_hops == 0) {
			const auto n = static_cast<std::size_t>(a_grid.n);
			const int  ti = static_cast<int>(a_t % n), tj = static_cast<int>(a_t / n);
			const int  ui = static_cast<int>(a_u % n), uj = static_cast<int>(a_u / n);
			SideReason why = SideReason::kOpen;
			if (!Walk(a_g, t, a_grid.cx(ti), a_grid.cy(tj), a_grid.cx(ui), a_grid.cy(uj), a_c.z[a_u], 64, &why)) return why;   // kNotAdjacent or kDoor
		}
		if (std::fabs(a_c.z[a_t] - a_c.z[a_u]) > a_maxStep) return SideReason::kStep;
		return SideReason::kOpen;
	}

	struct SideCounts
	{
		std::size_t        open{ 0 }, noFloor{ 0 }, notAdjacent{ 0 }, step{ 0 }, door{ 0 };
		std::vector<float> connectedSteps;   // |dz| over sides whose floors connect (open or blocked by step), before the step limit
		std::vector<std::pair<std::size_t, std::size_t>> notAdjacentPairs;   // (texel, neighbour) for the wall test rays
	};

	// Blocked bits per texel (kSideE..kSideS; set = blocked); 0 for texels without floor. Each side between two texels is
	// judged once (from its west / south texel) and written to both, so the bits are symmetric (Neon plan review
	// 2026-11-27: one-way adjacency would make E(x, y) and W(x + 1, y) disagree). Sides at the grid's edge are blocked.
	inline std::vector<std::uint8_t> SideBits(const Graph& a_g, const Choice& a_c, const Grid& a_grid, int a_hops, float a_maxStep, SideCounts* a_counts = nullptr)
	{
		const int                 n = a_grid.n;
		std::vector<std::uint8_t> bits(a_c.node.size(), 0);
		auto at = [n](int i, int j) { return static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i); };
		for (int j = 0; j < n; ++j) {
			for (int i = 0; i < n; ++i) {
				const auto t = at(i, j);
				if (i == 0) bits[t] |= kSideW;
				if (j == 0) bits[t] |= kSideS;
				if (i == n - 1) bits[t] |= kSideE;
				if (j == n - 1) bits[t] |= kSideN;
				for (int s = 0; s < 2; ++s) {   // east, north
					const int ni = i + (s == 0 ? 1 : 0), nj = j + (s == 1 ? 1 : 0);
					if (ni >= n || nj >= n) continue;
					const auto u = at(ni, nj);
					if (a_c.node[t] < 0 && a_c.node[u] < 0) continue;
					const SideReason r = Side(a_g, a_c, a_grid, t, u, a_hops, a_maxStep);
					if (r != SideReason::kOpen) {
						bits[t] |= s == 0 ? kSideE : kSideN;
						bits[u] |= s == 0 ? kSideW : kSideS;
					}
					if (!a_counts) continue;
					if (r == SideReason::kOpen || r == SideReason::kStep) a_counts->connectedSteps.push_back(std::fabs(a_c.z[t] - a_c.z[u]));
					switch (r) {
					case SideReason::kOpen: ++a_counts->open; break;
					case SideReason::kNoFloor: ++a_counts->noFloor; break;
					case SideReason::kNotAdjacent:
						++a_counts->notAdjacent;
						a_counts->notAdjacentPairs.push_back({ t, u });
						break;
					case SideReason::kStep: ++a_counts->step; break;
					case SideReason::kDoor: ++a_counts->door; break;
					}
				}
			}
		}
		for (std::size_t t = 0; t < bits.size(); ++t) {
			if (a_c.node[t] < 0) bits[t] = 0;
		}
		return bits;
	}

	// ---- blind widening ----

	// Texels without floor within a_by texels (8-neighbour rings) of a texel with floor. Returns, per texel, the ring it
	// was added in (1 .. a_by) or 0. O(texels x a_by).
	inline std::vector<std::uint8_t> Widen(const Choice& a_c, int a_n, int a_by)
	{
		std::vector<std::uint8_t> ring(a_c.node.size(), 0);
		std::vector<std::uint8_t> filled(a_c.node.size(), 0);
		for (std::size_t t = 0; t < filled.size(); ++t) filled[t] = a_c.node[t] >= 0 ? 1 : 0;
		for (int r = 1; r <= a_by; ++r) {
			std::vector<std::uint8_t> next = filled;
			for (int j = 0; j < a_n; ++j) {
				for (int i = 0; i < a_n; ++i) {
					const auto t = static_cast<std::size_t>(j) * a_n + i;
					if (filled[t]) continue;
					bool near = false;
					for (int dj = -1; dj <= 1 && !near; ++dj) {
						for (int di = -1; di <= 1 && !near; ++di) {
							const int ni = i + di, nj = j + dj;
							near = ni >= 0 && nj >= 0 && ni < a_n && nj < a_n && filled[static_cast<std::size_t>(nj) * a_n + ni];
						}
					}
					if (near) {
						next[t] = 1;
						ring[t] = static_cast<std::uint8_t>(r);
					}
				}
			}
			filled.swap(next);
		}
		return ring;
	}

	// ---- one summary per grid ----

	struct Summary
	{
		float       texel{ 0.0f };
		int         n{ 0 };
		int         start{ -1 };           // the node under the player
		std::size_t texelsAny{ 0 };        // texels with any triangle
		std::size_t levels[3]{};           // texels with 1, 2, 3+ levels
		std::size_t reachedNodes{ 0 };
		std::size_t reachedDoors{ 0 };
		std::size_t seamsCrossed{ 0 };     // reached joins between two navmeshes
		std::size_t floodTexels{ 0 };
		std::size_t floodConflicts{ 0 };
		std::size_t bandTexels{ 0 };
		std::size_t onlyBand{ 0 };
		std::size_t onlyFlood{ 0 };
		std::size_t bothDiffer{ 0 };
		SideCounts  sides1;                // 1-hop adjacency (the design's rule)
		SideCounts  sides2;                // 2-hop adjacency
		SideCounts  sidesWalk;             // the line between the two centres walks across the navmesh
		std::size_t widen1{ 0 };
		std::size_t widen2{ 0 };
	};

	struct Params
	{
		float levelGap{ 64.0f };
		float bandDown{ 128.0f };
		float bandUp{ 256.0f };
		float stepPerTexel{ 1.5f };   // maximum height step across an open side, in texels
	};

	inline float Percentile(std::vector<float> a_values, float a_p)
	{
		if (a_values.empty()) return 0.0f;
		const auto k = static_cast<std::size_t>(std::clamp(a_p, 0.0f, 1.0f) * static_cast<float>(a_values.size() - 1) + 0.5f);
		std::nth_element(a_values.begin(), a_values.begin() + static_cast<std::ptrdiff_t>(k), a_values.end());
		return a_values[k];
	}

	struct Analysis
	{
		Grid     grid;
		Coverage cov;
		Choice   flood;
		Choice   band;
		std::vector<float> dist;   // path length per node from the start
		Summary  sum;
	};

	inline Analysis Analyse(const Graph& a_g, const Vec3& a_player, float a_size, float a_texel, const Params& a_p = {})
	{
		Analysis out;
		out.grid = Grid::Centred(a_player.x, a_player.y, a_size, a_texel);
		out.cov = Rasterise(a_g, out.grid);
		auto& s = out.sum;
		s.texel = a_texel;
		s.n = out.grid.n;
		s.start = TriangleUnder(a_g, a_player.x, a_player.y, a_player.z);
		out.dist = Flood(a_g, s.start);
		const auto& dist = out.dist;
		for (std::size_t n = 0; n < a_g.size(); ++n) {
			if (dist[n] == kUnreached) continue;
			++s.reachedNodes;
			s.reachedDoors += a_g.door[n];
			for (int e = 0; e < 3; ++e) {
				const int o = a_g.nbr[n * 3 + e];
				if (o > static_cast<int>(n) && a_g.mesh[static_cast<std::size_t>(o)] != a_g.mesh[n]) ++s.seamsCrossed;
			}
		}
		for (std::size_t t = 0; t < out.grid.count(); ++t) {
			const int l = LevelsAt(out.cov, t, a_p.levelGap);
			if (l > 0) {
				++s.texelsAny;
				++s.levels[std::min(l, 3) - 1];
			}
		}
		out.flood = ChooseByFlood(out.cov, dist, a_p.levelGap, s.floodConflicts);
		out.band = ChooseByBand(out.cov, a_player.z, a_p.bandDown, a_p.bandUp);
		for (std::size_t t = 0; t < out.grid.count(); ++t) {
			const bool f = out.flood.node[t] >= 0, b = out.band.node[t] >= 0;
			s.floodTexels += f;
			s.bandTexels += b;
			s.onlyBand += b && !f;
			s.onlyFlood += f && !b;
			s.bothDiffer += f && b && out.flood.node[t] != out.band.node[t];
		}
		const float maxStep = a_p.stepPerTexel * a_texel;
		SideBits(a_g, out.flood, out.grid, 1, maxStep, &s.sides1);
		SideBits(a_g, out.flood, out.grid, 2, maxStep, &s.sides2);
		SideBits(a_g, out.flood, out.grid, 0, maxStep, &s.sidesWalk);
		const auto ring = Widen(out.flood, out.grid.n, 2);
		for (const auto r : ring) {
			s.widen1 += r == 1;
			s.widen2 += r == 2;
		}
		return out;
	}

	// Up to a_most active texels (0 = all), spread in two dimensions for the collision height samples: the active texels in
	// Morton (Z) order over their bounding box, cut into a_most equal runs, one texel from each run at a fixed pseudo-random
	// offset (deterministic). A run in Z order is a compact patch, so an every-n-th subset of the result (InSubset) is spread
	// in two dimensions too (code review 2026-11-28: striding along raster order put the 64 character-controller samples of a
	// 64 x 64 floor in one column). At most a_most active texels come back whole, also in Z order (second review I2: in raster
	// order the subset of a 4 x 64 corridor fell in one column; in Z order every 4th is one per 2 x 2 patch, so 2 columns and
	// every other row). The grid is square (Grid::count()). O(active log active).
	inline std::vector<std::size_t> SpreadSample(const Choice& a_c, std::size_t a_most)
	{
		std::vector<std::size_t> active;
		for (std::size_t t = 0; t < a_c.node.size(); ++t) {
			if (a_c.node[t] >= 0) active.push_back(t);
		}
		if (active.empty()) return active;
		auto n = static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(a_c.node.size()))));
		if (n * n != a_c.node.size()) n = a_c.node.size();   // not square: one row (raster order)
		std::size_t minI = n, minJ = n;
		for (const auto t : active) {
			minI = std::min(minI, t % n);
			minJ = std::min(minJ, t / n);
		}
		auto spread = [](std::uint32_t a_v) {   // the low 16 bits to every other bit
			a_v &= 0xFFFFu;
			a_v = (a_v | (a_v << 8)) & 0x00FF00FFu;
			a_v = (a_v | (a_v << 4)) & 0x0F0F0F0Fu;
			a_v = (a_v | (a_v << 2)) & 0x33333333u;
			a_v = (a_v | (a_v << 1)) & 0x55555555u;
			return a_v;
		};
		std::vector<std::pair<std::uint32_t, std::size_t>> order;
		order.reserve(active.size());
		for (const auto t : active) {
			order.push_back({ spread(static_cast<std::uint32_t>(t % n - minI)) | (spread(static_cast<std::uint32_t>(t / n - minJ)) << 1), t });
		}
		std::sort(order.begin(), order.end());
		std::vector<std::size_t> out;
		if (order.size() <= a_most || a_most == 0) {
			out.reserve(order.size());
			for (const auto& o : order) out.push_back(o.second);
			return out;
		}
		out.reserve(a_most);
		for (std::size_t k = 0; k < a_most; ++k) {
			const std::size_t   s = k * order.size() / a_most, e = (k + 1) * order.size() / a_most;   // e > s: more active than a_most
			const std::uint32_t mix = (static_cast<std::uint32_t>(k) * 2654435761u) >> 16;         // Knuth's multiplicative hash
			out.push_back(order[s + mix % (e - s)].second);
		}
		return out;
	}

	// Whether sample a_k of a_size is in the every-n-th subset of at most about a_most (all when a_size <= a_most).
	inline bool InSubset(std::size_t a_k, std::size_t a_size, std::size_t a_most)
	{
		return a_size <= a_most || a_k % ((a_size + a_most - 1) / a_most) == 0;
	}

	// The level ray of the wall test across the side between texels a_t and a_u (a side the walk rule blocked).
	struct LevelRay
	{
		Vec3 from, to;
		bool stepPair{ false };   // the two floors differ by more than a_maxStep
	};

	constexpr float kLevelPairClearance = 6.0f;   // units: a level pair's wall ray passes at least this far over the higher floor

	inline LevelRay WallRay(const Grid& a_grid, const Choice& a_c, std::size_t a_t, std::size_t a_u, float a_level, float a_maxStep)
	{
		const auto n = static_cast<std::size_t>(a_grid.n);
		auto       centre = [&](std::size_t a_i, float a_z) { return Vec3{ a_grid.cx(static_cast<int>(a_i % n)), a_grid.cy(static_cast<int>(a_i / n)), a_z }; };
		// From the lower texel toward the higher one at the lower floor + a_level: over the higher floor the ray flew over every
		// step's wall (code review 2026-11-28). Equal heights: from a_t to a_u, as before. A level pair (within the step limit)
		// more than a_level apart would end inside the higher floor and count a wall on a slope (second review I3), so it is cast
		// at least kLevelPairClearance over the higher floor; step pairs keep the lower floor + a_level.
		const bool  tLower = a_c.z[a_t] <= a_c.z[a_u];
		const auto  lo = tLower ? a_t : a_u, hi = tLower ? a_u : a_t;
		const bool  stepPair = std::fabs(a_c.z[a_t] - a_c.z[a_u]) > a_maxStep;
		const float z = stepPair ? a_c.z[lo] + a_level : std::max(a_c.z[lo] + a_level, a_c.z[hi] + kLevelPairClearance);
		return { centre(lo, z), centre(hi, z), stepPair };
	}

	// Ring-1 widened texels with the active neighbour they grew from (sides before corners), up to a_most (0 = all), evenly spread.
	inline std::vector<std::pair<std::size_t, std::size_t>> WidenSample(const Choice& a_c, const std::vector<std::uint8_t>& a_ring, int a_n, std::size_t a_most)
	{
		std::vector<std::pair<std::size_t, std::size_t>> all;
		for (int j = 0; j < a_n; ++j) {
			for (int i = 0; i < a_n; ++i) {
				const auto t = static_cast<std::size_t>(j) * a_n + i;
				if (a_ring[t] != 1) continue;
				// the four sides first, then the corners (Neon review 2026-11-27: the wall ray is then one texel long where it can be)
				static constexpr int kDi[8] = { 1, -1, 0, 0, 1, 1, -1, -1 }, kDj[8] = { 0, 0, 1, -1, 1, -1, 1, -1 };
				for (int k = 0; k < 8; ++k) {
					const int ni = i + kDi[k], nj = j + kDj[k];
					if (ni < 0 || nj < 0 || ni >= a_n || nj >= a_n) continue;
					const auto u = static_cast<std::size_t>(nj) * a_n + ni;
					if (a_c.node[u] >= 0) {
						all.push_back({ t, u });
						break;
					}
				}
			}
		}
		if (all.size() <= a_most || a_most == 0) return all;
		std::vector<std::pair<std::size_t, std::size_t>> out;
		for (std::size_t k = 0; k < a_most; ++k) out.push_back(all[k * all.size() / a_most]);
		return out;
	}
}
