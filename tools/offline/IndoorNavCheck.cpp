// Offline check of src/IndoorNav.h and src/IndoorDump.h (PLAN-indoor-1a.md A6) on synthetic navmeshes, built to separate
// the connectivity flood from a height band: a corridor under its own bridge, a ramp taller than the band, two rooms at
// one height with no adjacency, two navmeshes joined by an edge link (and the same link to a navmesh not loaded), a door
// portal, deleted triangles and out-of-range indices, a steep step, blind widening, and a dump round trip.

#include "IndoorDump.h"
#include "IndoorNav.h"
#include "ResidentialRule.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) ++g_fail;
	}

	using IndoorNav::Mesh;
	using IndoorNav::Snapshot;
	using IndoorNav::Vec3;

	// Builds one navmesh from rectangular patches; vertices at the same position are shared, so patches that touch along
	// a grid line are adjacent. Finish() fills the in-mesh adjacency from shared edges (edge e = v[e] -> v[(e + 1) % 3]).
	struct Builder
	{
		Mesh                                                     mesh;
		std::map<std::tuple<long, long, long>, std::uint16_t>    weld;

		explicit Builder(std::uint32_t a_form) { mesh.formId = a_form; }

		std::uint16_t Vert(float a_x, float a_y, float a_z)
		{
			const auto key = std::make_tuple(std::lround(a_x * 8.0f), std::lround(a_y * 8.0f), std::lround(a_z * 8.0f));
			const auto it = weld.find(key);
			if (it != weld.end()) return it->second;
			const auto id = static_cast<std::uint16_t>(mesh.verts.size());
			mesh.verts.push_back({ a_x, a_y, a_z });
			weld.emplace(key, id);
			return id;
		}

		// nx x ny quads of side a_step from (a_x0, a_y0), height a_z(x, y) at the corners
		void Patch(float a_x0, float a_y0, int a_nx, int a_ny, float a_step, const std::function<float(float, float)>& a_z)
		{
			for (int j = 0; j < a_ny; ++j) {
				for (int i = 0; i < a_nx; ++i) {
					const float x0 = a_x0 + a_step * static_cast<float>(i), x1 = x0 + a_step;
					const float y0 = a_y0 + a_step * static_cast<float>(j), y1 = y0 + a_step;
					const auto  a = Vert(x0, y0, a_z(x0, y0)), b = Vert(x1, y0, a_z(x1, y0));
					const auto  c = Vert(x1, y1, a_z(x1, y1)), d = Vert(x0, y1, a_z(x0, y1));
					IndoorNav::Tri t1, t2;
					t1.v[0] = a, t1.v[1] = b, t1.v[2] = c;
					t2.v[0] = a, t2.v[1] = c, t2.v[2] = d;
					mesh.tris.push_back(t1);
					mesh.tris.push_back(t2);
				}
			}
		}

		std::uint16_t AddTri(std::uint16_t a_a, std::uint16_t a_b, std::uint16_t a_c)
		{
			IndoorNav::Tri t;
			t.v[0] = a_a, t.v[1] = a_b, t.v[2] = a_c;
			mesh.tris.push_back(t);
			return static_cast<std::uint16_t>(mesh.tris.size() - 1);
		}

		// one flat quad at z 0, cut along (a_x0, a_y0) - (a_x1, a_y1) as Patch cuts
		void Quad(float a_x0, float a_y0, float a_x1, float a_y1)
		{
			const auto a = Vert(a_x0, a_y0, 0.0f), b = Vert(a_x1, a_y0, 0.0f), c = Vert(a_x1, a_y1, 0.0f), d = Vert(a_x0, a_y1, 0.0f);
			AddTri(a, b, c);
			AddTri(a, c, d);
		}

		void Finish()
		{
			std::map<std::pair<std::uint16_t, std::uint16_t>, std::pair<std::size_t, int>> open;
			for (std::size_t t = 0; t < mesh.tris.size(); ++t) {
				for (int e = 0; e < 3; ++e) {
					const auto p = mesh.tris[t].v[e], q = mesh.tris[t].v[(e + 1) % 3];
					const auto key = std::make_pair(std::min(p, q), std::max(p, q));
					const auto it = open.find(key);
					if (it == open.end()) {
						open.emplace(key, std::make_pair(t, e));
					} else {
						mesh.tris[t].adj[e] = static_cast<std::uint16_t>(it->second.first);
						mesh.tris[it->second.first].adj[it->second.second] = static_cast<std::uint16_t>(t);
					}
				}
			}
		}
	};

	float Flat(float, float) { return 0.0f; }

	// Joins the open edges of a_a and a_b that lie on the same segment with edge links and portal entries (both ways).
	int Link(Mesh& a_a, Mesh& a_b)
	{
		int joined = 0;
		auto same = [](const Vec3& p, const Vec3& q) { return std::fabs(p.x - q.x) < 0.01f && std::fabs(p.y - q.y) < 0.01f && std::fabs(p.z - q.z) < 0.01f; };
		for (std::size_t s = 0; s < a_a.tris.size(); ++s) {
			for (int e = 0; e < 3; ++e) {
				if (a_a.tris[s].adj[e] != IndoorNav::kNone16) continue;
				const Vec3 p = a_a.verts[a_a.tris[s].v[e]], q = a_a.verts[a_a.tris[s].v[(e + 1) % 3]];
				for (std::size_t t = 0; t < a_b.tris.size(); ++t) {
					for (int f = 0; f < 3; ++f) {
						if (a_b.tris[t].adj[f] != IndoorNav::kNone16) continue;
						const Vec3 r = a_b.verts[a_b.tris[t].v[f]], u = a_b.verts[a_b.tris[t].v[(f + 1) % 3]];
						if (!((same(p, r) && same(q, u)) || (same(p, u) && same(q, r)))) continue;
						a_a.tris[s].flags |= static_cast<std::uint16_t>(IndoorNav::kEdgeLink0 << e);
						a_a.tris[s].adj[e] = static_cast<std::uint16_t>(a_a.edges.size());
						a_a.edges.push_back({ IndoorNav::kEdgePortal, a_b.formId, static_cast<std::uint16_t>(t), static_cast<std::int8_t>(f) });
						a_b.tris[t].flags |= static_cast<std::uint16_t>(IndoorNav::kEdgeLink0 << f);
						a_b.tris[t].adj[f] = static_cast<std::uint16_t>(a_b.edges.size());
						a_b.edges.push_back({ IndoorNav::kEdgePortal, a_a.formId, static_cast<std::uint16_t>(s), static_cast<std::int8_t>(e) });
						++joined;
					}
				}
			}
		}
		return joined;
	}

	constexpr float kField = 4096.0f;

	// Chosen height at a world point (the texel holding it), NaN without floor.
	float ChosenZ(const IndoorNav::Analysis& a_a, const IndoorNav::Choice& a_c, float a_x, float a_y)
	{
		const int i = static_cast<int>(std::floor((a_x - a_a.grid.x0) / a_a.grid.texel));
		const int j = static_cast<int>(std::floor((a_y - a_a.grid.y0) / a_a.grid.texel));
		if (i < 0 || j < 0 || i >= a_a.grid.n || j >= a_a.grid.n) return NAN;
		const auto t = static_cast<std::size_t>(j) * a_a.grid.n + i;
		return a_c.node[t] >= 0 ? a_c.z[t] : NAN;
	}

	// Corridor (z 0, along x) and a bridge over it (z 256, along y) reached by floor strips and a ramp: one surface.
	Snapshot Bridge()
	{
		Builder b(0x100);
		b.Patch(0, 0, 16, 2, 64, Flat);          // corridor x 0..1024, y 0..128
		b.Patch(0, -576, 1, 9, 64, Flat);        // strip x 0..64 down to y -576
		b.Patch(0, -640, 9, 1, 64, Flat);        // strip y -640..-576 to x 576
		b.Patch(512, -576, 1, 19, 64, [](float, float y) {   // bridge x 512..576 from y -576 to 640: ramp to -192, then 256
			return y <= -192.0f ? 256.0f * (y + 576.0f) / 384.0f : 256.0f;
		});
		b.Finish();
		return { { b.mesh } };
	}

	void TestBridge()
	{
		const auto snap = Bridge();
		const auto g = IndoorNav::Build(snap);
		const auto low = IndoorNav::Analyse(g, { 900.0f, 64.0f, 0.0f }, kField, 16.0f);
		const auto high = IndoorNav::Analyse(g, { 544.0f, 400.0f, 256.0f }, kField, 16.0f);
		const float lowZ = ChosenZ(low, low.flood, 544.0f, 64.0f), highZ = ChosenZ(high, high.flood, 544.0f, 64.0f);
		Check(low.sum.reachedNodes == g.size() && low.sum.floodConflicts > 0 && lowZ == 0.0f && highZ == 256.0f && low.sum.levels[1] > 0,
			"indoor flood: corridor under its own bridge keeps the nearer level",
			std::format("reached {} of {}, conflicts {}, two-level texels {}, at the crossing from below z {} and from the bridge z {}", low.sum.reachedNodes,
				g.size(), low.sum.floodConflicts, low.sum.levels[1], lowZ, highZ));
		// From the bridge, corridor texels beside the bridge's own: the line between them lies on the corridor in 2D but ends on
		// the bridge 256 units up, so the walk must block it as not connected, never as a step (Codex review 2026-11-27).
		Check(high.sum.sidesWalk.step == 0 && high.sum.sidesWalk.notAdjacent > 0, "indoor sides: the walk does not join a corridor to the bridge above it",
			std::format("from the bridge: step-blocked {} not adjacent {}", high.sum.sidesWalk.step, high.sum.sidesWalk.notAdjacent));
	}

	void TestRampTallerThanBand()
	{
		Builder b(0x200);
		b.Patch(0, 0, 20, 2, 64, [](float x, float) { return x <= 512.0f ? 0.0f : x >= 1024.0f ? 400.0f : 400.0f * (x - 512.0f) / 512.0f; });
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 64.0f, 64.0f, 0.0f }, kField, 16.0f);
		// the platform x 1024..1280, y 0..128 is 16 x 8 texels above the band (+256)
		const float topFlood = ChosenZ(a, a.flood, 1200.0f, 64.0f), topBand = ChosenZ(a, a.band, 1200.0f, 64.0f);
		Check(a.sum.onlyFlood >= 128 && a.sum.onlyBand == 0 && topFlood == 400.0f && std::isnan(topBand), "indoor flood: a ramp taller than the band stays one surface",
			std::format("only in flood {}, only in band {}, platform z flood {} band {}", a.sum.onlyFlood, a.sum.onlyBand, topFlood, topBand));
	}

	void TestTwoRooms()
	{
		Builder b(0x300);
		b.Patch(0, 0, 4, 4, 64, Flat);     // room 1, x 0..256
		b.Patch(320, 0, 4, 4, 64, Flat);   // room 2, x 320..576 (a 64-unit wall between, no shared vertex)
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		Check(a.sum.floodTexels == 256 && a.sum.bandTexels == 512 && a.sum.onlyBand == 256 && a.sum.reachedNodes == g.size() / 2,
			"indoor flood: a room at the same height behind a wall stays out", std::format("flood {} band {} only band {} reached {} of {}", a.sum.floodTexels,
				a.sum.bandTexels, a.sum.onlyBand, a.sum.reachedNodes, g.size()));
	}

	void TestLinkedMeshes()
	{
		Builder one(0x400), two(0x401);
		one.Patch(0, 0, 4, 4, 64, Flat);
		two.Patch(256, 0, 4, 4, 64, Flat);
		one.Finish();
		two.Finish();
		const int joined = Link(one.mesh, two.mesh);
		const Snapshot both{ { one.mesh, two.mesh } };
		const auto     g = IndoorNav::Build(both);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		const Snapshot alone{ { one.mesh } };
		const auto     g1 = IndoorNav::Build(alone);
		const auto     a1 = IndoorNav::Analyse(g1, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		Check(joined == 4 && a.sum.floodTexels == 512 && a.sum.seamsCrossed == 4 && g.stats.linkJoined == 8 && g.stats.linkInEdgeInfo == 8 && g.stats.oneWay == 0 &&
				  g1.stats.linkOutside == 4 && a1.sum.floodTexels == 256,
			"indoor flood: two navmeshes joined by edge links are one surface; a link to a navmesh not loaded is counted, not followed",
			std::format("links {}, flood {} texels, seams {}, joined {} (in edge info {}), one-way {}; alone: outside {}, flood {}", joined, a.sum.floodTexels,
				a.sum.seamsCrossed, g.stats.linkJoined, g.stats.linkInEdgeInfo, g.stats.oneWay, g1.stats.linkOutside, a1.sum.floodTexels));
	}

	void TestDoor()
	{
		Builder b(0x500);
		b.Patch(0, 0, 4, 4, 64, Flat);      // room 1
		b.Patch(256, 64, 1, 1, 64, Flat);   // door way x 256..320, y 64..128
		b.Patch(320, 0, 4, 4, 64, Flat);    // room 2
		b.Finish();
		const std::size_t doorFirst = 32;   // the door way's two triangles follow room 1's 32
		b.mesh.doorTris = { static_cast<std::uint16_t>(doorFirst), static_cast<std::uint16_t>(doorFirst + 1) };
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		// 4 x 4 door texels: 12 inner east sides + 4 into each room + 12 inner north sides = 32 (1a blocks every side there)
		Check(a.sum.reachedNodes == g.size() && a.sum.reachedDoors == 2 && a.sum.sides1.door == 32 && g.stats.doorTris == 2,
			"indoor sides: a door portal passes the flood and blocks every side of its texels",
			std::format("reached {} of {}, doors reached {}, door sides {}", a.sum.reachedNodes, g.size(), a.sum.reachedDoors, a.sum.sides1.door));
	}

	void TestBadData()
	{
		Builder b(0x600);
		b.Patch(0, 0, 4, 4, 64, Flat);
		b.Finish();
		b.mesh.tris[0].flags |= IndoorNav::kDeleted;
		b.mesh.tris[1].v[0] = 9999;
		b.mesh.tris[5].adj[0] = 5000;
		b.mesh.tris[6].flags |= static_cast<std::uint16_t>(IndoorNav::kEdgeLink0 << 1);   // a link flag with no edge info entry
		b.mesh.doorTris = { 7000 };
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		Check(g.size() == 30 && g.stats.deleted == 1 && g.stats.badVertex == 1 && g.stats.linkEdges == 1 && g.stats.linkInEdgeInfo == 0 && g.stats.doorTris == 0 &&
				  g.stats.plainValid < g.stats.plainEdges && a.sum.floodTexels > 0,
			"indoor graph: deleted triangles, bad indices and a link without an entry are counted and left out",
			std::format("nodes {}, deleted {}, bad vertex {}, plain {} valid {}, link {} in edge info {}, flood {}", g.size(), g.stats.deleted, g.stats.badVertex,
				g.stats.plainEdges, g.stats.plainValid, g.stats.linkEdges, g.stats.linkInEdgeInfo, a.sum.floodTexels));
		const Snapshot none{};
		const auto     g0 = IndoorNav::Build(none);
		const auto     a0 = IndoorNav::Analyse(g0, { 0.0f, 0.0f, 0.0f }, kField, 32.0f);
		Check(g0.size() == 0 && a0.sum.start == -1 && a0.sum.floodTexels == 0 && a0.sum.texelsAny == 0, "indoor graph: no navmesh, no floor and no crash",
			std::format("start {} flood {}", a0.sum.start, a0.sum.floodTexels));
	}

	void TestStep()
	{
		Builder b(0x700);
		// a 100-unit rise within the column x 120..136; texel centres at x 112 (0), 128 (50), 144 (100)
		b.Patch(8, 0, 16, 4, 16, [](float x, float) { return x < 128.0f ? 0.0f : 100.0f; });
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 40.0f, 32.0f, 0.0f }, kField, 16.0f);
		const auto     steps = IndoorNav::Percentile(a.sum.sidesWalk.connectedSteps, 1.0f);
		Check(a.sum.reachedNodes == g.size() && a.sum.sidesWalk.step == 8 && a.sum.sidesWalk.notAdjacent == 0 && steps >= 50.0f,
			"indoor sides: a steep rise blocks by step; the step list keeps the steps over the limit",
			std::format("step-blocked sides {} (walk), not adjacent {}, largest connected step {:.1f}", a.sum.sidesWalk.step, a.sum.sidesWalk.notAdjacent, steps));
	}

	// One floor cut into 8-unit quads: texel centres 16 apart lie several triangles apart, so the hop rules see walls that
	// are not there, and the walk does not (GPT plan review 2026-11-27).
	void TestFineFloor()
	{
		Builder b(0x900);
		b.Patch(0, 0, 32, 32, 8, Flat);
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		Check(a.sum.sidesWalk.notAdjacent == 0 && a.sum.sides1.notAdjacent > 0 && g.stats.plainShared == g.stats.plainValid && g.stats.slot00FF == 0,
			"indoor sides: a finely cut floor has no false walls by the walk rule",
			std::format("not adjacent: walk {}, 1-hop {}, 2-hop {} of {} open by walk", a.sum.sidesWalk.notAdjacent, a.sum.sides1.notAdjacent, a.sum.sides2.notAdjacent,
				a.sum.sidesWalk.open));
	}

	// Two strips 8 units apart (a thin wall) joined at the east end: one surface, but the sides across the wall are blocked
	// and the sides in the joining piece are open.
	void TestThinWall()
	{
		Builder b(0xA00);
		b.Patch(0, 0, 64, 8, 8, Flat);      // x 0..512, y 0..64
		b.Patch(0, 72, 64, 8, 8, Flat);     // x 0..512, y 72..136
		b.Patch(512, 0, 8, 17, 8, Flat);    // x 512..576, y 0..136
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 36.0f, 0.0f }, kField, 16.0f);   // centres at y 60 and 76: off the 8-unit lines
		const float    across = ChosenZ(a, a.flood, 100.0f, 100.0f);
		Check(a.sum.reachedNodes == g.size() && across == 0.0f && a.sum.sidesWalk.notAdjacent == 32, "indoor sides: a thin wall blocks the sides across it",
			std::format("reached {} of {}, sides across the wall blocked by walk {} (32 expected)", a.sum.reachedNodes, g.size(), a.sum.sidesWalk.notAdjacent));
	}

	void TestWiden()
	{
		Builder b(0x800);
		b.Patch(0, 0, 1, 1, 64, Flat);   // 64 x 64 on texel lines: 4 x 4 texels
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 32.0f, 32.0f, 0.0f }, kField, 16.0f);
		Check(a.sum.floodTexels == 16 && a.sum.widen1 == 20 && a.sum.widen2 == 28, "indoor widening: rings round a 4 x 4 floor",
			std::format("floor {} ring 1 {} ring 2 {}", a.sum.floodTexels, a.sum.widen1, a.sum.widen2));
		const auto ring = IndoorNav::Widen(a.flood, a.grid.n, 1);
		const auto sample = IndoorNav::WidenSample(a.flood, ring, a.grid.n, 8);
		bool       grewFromFloor = sample.size() == 8;
		for (const auto& [t, u] : sample) grewFromFloor = grewFromFloor && ring[t] == 1 && a.flood.node[u] >= 0;
		const auto spread = IndoorNav::SpreadSample(a.flood, 5);
		Check(grewFromFloor && spread.size() == 5, "indoor widening: probe samples pair each widened texel with a floor texel",
			std::format("{} widening samples, {} height samples", sample.size(), spread.size()));
	}

	void TestDumpRoundTrip()
	{
		IndoorDump::Dump d;
		d.cell = "Skyrim.esm 0001FB2A BleakFallsBarrow01";
		d.player = { 1234.5f, -98765.25f, 12.75f };
		d.snap = Bridge();
		d.snap.meshes[0].doorTris = { 3 };
		d.snap.meshes[0].closedTris = { 4 };
		d.snap.meshes[0].edges.push_back({ IndoorNav::kEdgeLedgeDown, 0x1234, 7, 2 });
		d.rooms = 2;
		d.roomTestSkipped = true;
		d.triRoom = { { 0, 1, 1 }, { 5, -1, 0 } };
		d.portals = { { 0, 1 } };
		d.lights = { { 1.5f, 2.5f, 3.5f, 400.0f, IndoorDump::kLightPoint | IndoorDump::kLightPortalStrict, 2, { 0, 1 } }, { 0.0f, 0.0f, 0.0f, 50.0f, IndoorDump::kLightOtherGraph, 0, {} } };
		d.mist = { { 10.0f, 20.0f, 30.0f, 0.5f, 0.0f, 1.25f, 1.5f, -128.0f, -64.0f, 0.0f, 128.0f, 64.0f, 32.0f, IndoorDump::kMistLoaded3D | IndoorDump::kMistCulled } };
		d.probes = { { 'H', 1.0f, 2.0f, 3.0f, 1, 2.5f, 1 }, { 'W', 4.0f, 5.0f, 6.0f, 0, 0.0f, -1 }, { 'Y', 7.0f, 8.0f, 9.0f, 1, 3.0f, 1 } };
		std::stringstream s;
		IndoorDump::Write(s, d);
		IndoorDump::Dump back;
		std::string      error;
		const bool       ok = IndoorDump::Read(s, back, error);
		const auto&      m0 = d.snap.meshes[0];
		const auto&      m1 = ok && !back.snap.meshes.empty() ? back.snap.meshes[0] : IndoorNav::Mesh{};
		const bool       same = ok && back.cell == d.cell && back.player.y == d.player.y && m1.verts.size() == m0.verts.size() && m1.tris.size() == m0.tris.size() &&
		                  m1.tris[7].adj[1] == m0.tris[7].adj[1] && m1.edges.size() == 1 && m1.edges[0].edge == 2 && m1.doorTris == m0.doorTris &&
		                  back.triRoom.size() == 2 && back.triRoom[1].room == -1 && back.portals.size() == 1 && back.portals[0].exit == 1 && back.lights.size() == 2 &&
		                  back.lights[0].rooms == std::vector<int>{ 0, 1 } && back.lights[1].rooms.empty() && back.lights[1].flags == IndoorDump::kLightOtherGraph && back.roomTestSkipped && back.lights[0].flags == 9 && back.mist.size() == 1 &&
		                  back.mist[0].rz == 1.25f && back.mist[0].minX == -128.0f && back.mist[0].state == 6 && back.probes.size() == 3 &&
		                  back.probes[1].kind == 'W' && back.probes[2].kind == 'Y' && back.version == IndoorDump::kVersion;
		Check(same, "indoor dump: write and read back", ok ? std::format("{} vertices, {} triangles", m1.verts.size(), m1.tris.size()) : error);
		// cut at a line boundary (only END missing: the missing-END test) and in the middle of a line
		std::string full = s.str(), atLine = full.substr(0, full.rfind("END\n")), midLine = full.substr(0, full.size() / 2);
		IndoorDump::Dump  broken;
		std::string       why, whyMid;
		std::stringstream lineCut{ atLine }, midCut{ midLine };
		const bool        rejected = !IndoorDump::Read(lineCut, broken, why) && why.find("no END") != std::string::npos;
		const bool        rejectedMid = !IndoorDump::Read(midCut, broken, whyMid);
		Check(rejected && rejectedMid, "indoor dump: a file cut short is refused", std::format("at a line end: {}; mid-line: {}", why, whyMid));
	}

	// A dump as 2cb128f wrote it (version 1: plain ROOM line, no light graph bits, X rays only) still reads.
	void TestDumpVersion1()
	{
		std::stringstream s{ "H 1\nCELL Skyrim.esm 000800 Old\nPLAYER 1 2 3\nNAV 0 256 3 1\nV 0 0 0\nV 64 0 0\nV 0 64 0\nT 0 1 2 65535 65535 65535 0\n"
							 "ROOM 3\nTR 0 -1 0\nL 1 2 3 400 9 0 -\nM 1 2 3 0 0 0 1 -1 -1 -1 1 1 1 2\nP X 1 2 3 1 5 2\nEND\n" };
		IndoorDump::Dump  d;
		std::string       why;
		const bool        ok = IndoorDump::Read(s, d, why);
		Check(ok && d.version == 1 && d.rooms == 3 && !d.roomTestSkipped && d.triRoom.size() == 1 && d.lights.size() == 1 && d.lights[0].flags == 9 && d.probes.size() == 1 &&
				  d.probes[0].kind == 'X' && d.snap.meshes.size() == 1 && d.snap.meshes[0].tris.size() == 1,
			"indoor dump: a version 1 dump (2cb128f) still reads", ok ? std::format("version {}, rooms {}, skipped {}", d.version, d.rooms, d.roomTestSkipped) : why);
	}

	// A bad count in a NAV line must be refused as a bad file, never thrown out of Read (it ended IndoorDumpReport).
	void TestDumpAbsurdCount()
	{
		std::stringstream s{ "H 1\nCELL x\nPLAYER 0 0 0\nNAV 0 1 18446744073709551615 0\nEND\n" };
		IndoorDump::Dump  d;
		std::string       why;
		bool              refused = false, threw = false;
		try {
			refused = !IndoorDump::Read(s, d, why);
		} catch (const std::exception& e) {
			threw = true;
			why = std::string("threw: ") + e.what();
		}
		Check(refused && !threw, "indoor dump: an absurd navmesh count is refused, not thrown", why);
	}

	// ---- the walk across vertices and doors, samples, bad vertices, the wall ray (code review 2026-11-28) ----

	// A 2 x 2 grid of a_texel whose texel 0 is centred on (a_x, a_y); node and floor height per texel (-1: no floor).
	struct Cells
	{
		IndoorNav::Grid   grid;
		IndoorNav::Choice choice;
	};

	Cells TwoByTwo(float a_x, float a_y, float a_texel, const std::vector<int>& a_nodes, const std::vector<float>& a_zs)
	{
		Cells c;
		c.grid.texel = a_texel;
		c.grid.n = 2;
		c.grid.x0 = a_x - 0.5f * a_texel;
		c.grid.y0 = a_y - 0.5f * a_texel;
		c.choice.node = a_nodes;
		c.choice.z = a_zs;
		return c;
	}

	const char* ReasonText(IndoorNav::SideReason a_r)
	{
		switch (a_r) {
		case IndoorNav::SideReason::kOpen: return "open";
		case IndoorNav::SideReason::kNoFloor: return "no floor";
		case IndoorNav::SideReason::kNotAdjacent: return "not adjacent";
		case IndoorNav::SideReason::kStep: return "step";
		case IndoorNav::SideReason::kDoor: return "door";
		}
		return "?";
	}

	// The walk from texel 0 to texel a_u, and the side judged from each end (they must agree).
	std::string WalkBothWays(const IndoorNav::Graph& a_g, const Cells& a_c, std::size_t a_u, bool& a_ok)
	{
		const auto& gr = a_c.grid;
		const auto  n = static_cast<std::size_t>(gr.n);
		const bool  walk = IndoorNav::Walk(a_g, a_c.choice.node[0], gr.cx(0), gr.cy(0), gr.cx(static_cast<int>(a_u % n)), gr.cy(static_cast<int>(a_u / n)), a_c.choice.z[a_u]);
		const auto  there = IndoorNav::Side(a_g, a_c.choice, gr, 0, a_u, 0, 24.0f);
		const auto  back = IndoorNav::Side(a_g, a_c.choice, gr, a_u, 0, 0, 24.0f);
		a_ok = walk && there == IndoorNav::SideReason::kOpen && back == IndoorNav::SideReason::kOpen;
		return std::format("walk {}, side there {}, back {}", walk ? "arrives" : "stops", ReasonText(there), ReasonText(back));
	}

	// GPT's case: the line (-8, 0) -> (8, 0) passes exactly through O; t0's first qualifying edge (O-U) leads to t1, which
	// leaves only through an outer edge, while t0 -> t2 -> t3 carries the line.
	void TestWalkThroughVertex()
	{
		Builder    b(0xB00);
		const auto o = b.Vert(0, 0, 0), u = b.Vert(-16, 16, 0), l = b.Vert(-16, -16, 0), c = b.Vert(0, 16, 0), d = b.Vert(16, -16, 0), e = b.Vert(16, 16, 0);
		b.AddTri(o, u, l);   // t0
		b.AddTri(o, c, u);   // t1
		b.AddTri(o, l, d);   // t2
		b.AddTri(o, d, e);   // t3
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		bool           ok = false;
		const auto     detail = WalkBothWays(g, TwoByTwo(-8.0f, 0.0f, 16.0f, { 0, 3, -1, -1 }, { 0.0f, 0.0f, 0.0f, 0.0f }), 1, ok);
		Check(ok && g.stats.plainValid == 6, "indoor walk: a line through a shared vertex tries every edge there (the first one leads nowhere)", detail);
	}

	// The line (16, 8) -> (16, 24) passes through V = (16, 16). The first qualifying edge of T0 leads through T1 to T4, which
	// leaves only through an outer edge (a dead end two triangles deep); T0 -> T2 -> T3 carries the line.
	void TestWalkDeadEndBranch()
	{
		Builder    b(0xB10);
		const auto p0 = b.Vert(0, 0, 0), p1 = b.Vert(32, 0, 0), v = b.Vert(16, 16, 0), q = b.Vert(32, 16, 0), x = b.Vert(32, 24, 0), r = b.Vert(0, 16, 0),
				   w = b.Vert(24, 40, 0);
		b.AddTri(p0, p1, v);   // T0 (node 0): edges p0-p1 outer, p1-v to T1, v-p0 to T2
		b.AddTri(p1, q, v);    // T1
		b.AddTri(v, q, x);     // T4: x-v is an outer edge
		b.AddTri(p0, v, r);    // T2
		b.AddTri(r, v, w);     // T3 (node 4) holds B
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		bool           ok = false;
		const auto     detail = WalkBothWays(g, TwoByTwo(16.0f, 8.0f, 16.0f, { 0, -1, 4, -1 }, { 0.0f, 0.0f, 0.0f, 0.0f }), 2, ok);
		Check(ok, "indoor walk: a branch through a vertex that dead-ends deeper is left for the next one", detail);
	}

	// The line (8, 0) -> (24, 0) runs along the shared edge (0, 0) - V and on along V - (32, 0). Top's other edge at V is an
	// outer edge, so the line must cross to Bot along the edge it lies on and go round V below.
	void TestWalkAlongSharedEdge()
	{
		Builder    b(0xB20);
		const auto o = b.Vert(0, 0, 0), v = b.Vert(16, 0, 0), top = b.Vert(8, 16, 0), bl = b.Vert(8, -16, 0), br = b.Vert(24, -16, 0), far = b.Vert(32, 0, 0),
				   tr = b.Vert(24, 16, 0);
		b.AddTri(o, v, top);    // Top (node 0): v-top is an outer edge
		b.AddTri(o, bl, v);     // Bot
		b.AddTri(v, bl, br);    // T5
		b.AddTri(v, br, far);   // T4 (node 3): B lies on its edge v-far
		b.AddTri(v, far, tr);   // T3
		b.Finish();
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		bool           ok = false;
		const auto     detail = WalkBothWays(g, TwoByTwo(8.0f, 0.0f, 16.0f, { 0, 3, -1, -1 }, { 0.0f, 0.0f, 0.0f, 0.0f }), 1, ok);
		Check(ok, "indoor walk: a line along a shared edge crosses it", detail);
	}

	// A door way 8 units wide between two plain texels 16 apart: the walk meets the door triangle between them. The side
	// stays blocked and is filed as a door, not as floor that does not connect (no wall-test ray for it).
	void TestDoorBetweenTexels()
	{
		Builder b(0xB30);
		b.Quad(0, 0, 12, 16);    // triangles 0, 1
		b.Quad(12, 0, 20, 16);   // triangles 2, 3: the door way
		b.Quad(20, 0, 40, 16);   // triangles 4, 5
		b.Finish();
		b.mesh.doorTris = { 2, 3 };
		const Snapshot snap{ { b.mesh } };
		const auto     g = IndoorNav::Build(snap);
		const int      left = IndoorNav::TriangleUnder(g, 8.0f, 8.0f, 0.0f), right = IndoorNav::TriangleUnder(g, 24.0f, 8.0f, 0.0f);
		const auto     c = TwoByTwo(8.0f, 8.0f, 16.0f, { left, right, -1, -1 }, { 0.0f, 0.0f, 0.0f, 0.0f });
		IndoorNav::SideCounts counts;
		const auto            bits = IndoorNav::SideBits(g, c.choice, c.grid, 0, 24.0f, &counts);
		const bool            blocked = (bits[0] & IndoorNav::kSideE) != 0 && (bits[1] & IndoorNav::kSideW) != 0;
		Check(left >= 0 && right >= 0 && !g.door[static_cast<std::size_t>(left)] && !g.door[static_cast<std::size_t>(right)] && counts.door == 1 && counts.notAdjacent == 0 &&
				  counts.notAdjacentPairs.empty() && blocked,
			"indoor sides: a door way narrower than a texel between two plain texels is filed as a door",
			std::format("door {}, not adjacent {}, side blocked both ways {}", counts.door, counts.notAdjacent, blocked));
	}

	// A 64 x 64 floor block: the 256 height samples and the every-4th character-controller subset must spread over columns
	// and rows (raster-order striding put the 64 in one column).
	void TestSpreadSample()
	{
		constexpr int     n = 200;
		IndoorNav::Choice c{ std::vector<int>(static_cast<std::size_t>(n) * n, -1), std::vector<float>(static_cast<std::size_t>(n) * n, 0.0f) };
		for (int j = 70; j < 134; ++j) {
			for (int i = 50; i < 114; ++i) c.node[static_cast<std::size_t>(j) * n + i] = 0;
		}
		const auto            h = IndoorNav::SpreadSample(c, 256);
		std::set<std::size_t> unique(h.begin(), h.end());
		std::set<std::size_t> cols, rows, subCols, subRows;
		std::size_t           sub = 0;
		for (std::size_t k = 0; k < h.size(); ++k) {
			cols.insert(h[k] % n);
			rows.insert(h[k] / n);
			if (!IndoorNav::InSubset(k, h.size(), 64)) continue;
			++sub;
			subCols.insert(h[k] % n);
			subRows.insert(h[k] / n);
		}
		Check(h.size() == 256 && unique.size() == 256 && sub == 64 && cols.size() >= 48 && rows.size() >= 48 && subCols.size() >= 24 && subRows.size() >= 24,
			"indoor samples: height and character-controller samples spread in two dimensions",
			std::format("height samples {} ({} distinct) in {} columns x {} rows; subset {} in {} columns x {} rows (64 x 64 block; at least 48 / 24 each)", h.size(),
				unique.size(), cols.size(), rows.size(), sub, subCols.size(), subRows.size()));
	}

	// A triangle with a NaN corner is left out and counted; one with a corner far out (1e12, past int range in texels) is
	// kept and still rasterised where it covers the grid.
	void TestNonFiniteVertex()
	{
		Builder b(0xB40);
		b.Patch(0, 0, 4, 4, 64, Flat);   // 32 triangles, x and y 0..256
		b.Finish();
		auto&      m = b.mesh;
		const auto at = [&m](float a_x, float a_y) {
			m.verts.push_back({ a_x, a_y, 0.0f });
			return static_cast<std::uint16_t>(m.verts.size() - 1);
		};
		IndoorNav::Tri bad, huge;
		bad.v[0] = at(NAN, 400.0f), bad.v[1] = at(500.0f, 400.0f), bad.v[2] = at(500.0f, 464.0f);
		huge.v[0] = at(300.0f, 600.0f), huge.v[1] = at(1e12f, 600.0f), huge.v[2] = at(300.0f, 664.0f);
		m.tris.push_back(bad);
		m.tris.push_back(huge);
		const Snapshot snap{ { m } };
		const auto     g = IndoorNav::Build(snap);
		const auto     a = IndoorNav::Analyse(g, { 100.0f, 100.0f, 0.0f }, kField, 16.0f);
		Check(g.size() == 33 && g.stats.nonFinite == 1 && a.sum.floodTexels == 256 && a.sum.texelsAny > a.sum.floodTexels + 100,
			"indoor graph: a NaN corner is left out and counted; a corner far out is clamped, not cast past int",
			std::format("nodes {} (33 expected), non-finite {}, flood {} texels, texels with any triangle {}", g.size(), g.stats.nonFinite, a.sum.floodTexels, a.sum.texelsAny));
	}

	// The wall test's level ray: from the lower texel toward the higher one at the lower floor + the level (so it meets a
	// step's wall); equal heights as before.
	void TestWallRay()
	{
		const auto stepCells = TwoByTwo(8.0f, 8.0f, 16.0f, { 0, 0, -1, -1 }, { 100.0f, 0.0f, 0.0f, 0.0f });   // texel 0 is the upper floor
		const auto step = IndoorNav::WallRay(stepCells.grid, stepCells.choice, 0, 1, 16.0f, 24.0f);
		const auto levelCells = TwoByTwo(8.0f, 8.0f, 16.0f, { 0, 0, -1, -1 }, { 5.0f, 5.0f, 0.0f, 0.0f });
		const auto level = IndoorNav::WallRay(levelCells.grid, levelCells.choice, 0, 1, 16.0f, 24.0f);
		const bool ok = step.from.x == 24.0f && step.to.x == 8.0f && step.from.z == 16.0f && step.to.z == 16.0f && step.stepPair && level.from.x == 8.0f &&
		                level.to.x == 24.0f && level.from.z == 21.0f && level.to.z == 21.0f && !level.stepPair;
		Check(ok, "indoor rays: the wall test starts at the lower texel at its floor + the level",
			std::format("step pair: ({}, {}) -> ({}, {}) step {}; level pair: ({}, {}) -> ({}, {}) step {}", step.from.x, step.from.z, step.to.x, step.to.z, step.stepPair,
				level.from.x, level.from.z, level.to.x, level.to.z, level.stepPair));
		// A level pair 20 apart (under the 24 step limit, over the 16 level): at the lower floor + 16 the ray would end 4 units
		// inside the upper floor and count a wall (second review I3); it must pass over the upper floor.
		const auto riseCells = TwoByTwo(8.0f, 8.0f, 16.0f, { 0, 0, -1, -1 }, { 0.0f, 20.0f, 0.0f, 0.0f });
		const auto rise = IndoorNav::WallRay(riseCells.grid, riseCells.choice, 0, 1, 16.0f, 24.0f);
		Check(!rise.stepPair && rise.from.z >= 26.0f && rise.to.z == rise.from.z && rise.from.x == 8.0f && rise.to.x == 24.0f,
			"indoor rays: a level pair 20 units apart is cast over the upper floor",
			std::format("floors 0 and 20: ({}, {}) -> ({}, {}) step {} (z 26 or more expected)", rise.from.x, rise.from.z, rise.to.x, rise.to.z, rise.stepPair));
	}

	// ---- second review (2026-11-28) ----

	// Float fields written as nan / inf (a NaN vertex Build leaves out, a light with no floor under it) must read back: MSVC's
	// stream extraction refuses those tokens, which made the whole dump unreadable (I1).
	void TestDumpNonFinite()
	{
		Builder b(0xC00);
		b.Patch(0, 0, 2, 2, 64, Flat);   // 8 triangles
		b.Finish();
		auto&      m = b.mesh;
		const auto at = [&m](float a_x, float a_y) {
			m.verts.push_back({ a_x, a_y, 0.0f });
			return static_cast<std::uint16_t>(m.verts.size() - 1);
		};
		IndoorNav::Tri bad;
		bad.v[0] = at(NAN, 400.0f), bad.v[1] = at(500.0f, 400.0f), bad.v[2] = at(500.0f, 464.0f);
		m.tris.push_back(bad);
		IndoorDump::Dump d;
		d.cell = "test 000C00 NaN";
		d.snap.meshes.push_back(m);
		d.lights = { { 1.0f, 2.0f, 3.0f, INFINITY, IndoorDump::kLightPoint, 0, {} } };
		d.probes = { { 'H', 1.0f, 2.0f, -NAN, 0, NAN, -1 } };
		std::stringstream s;
		IndoorDump::Write(s, d);
		IndoorDump::Dump back;
		std::string      error;
		const bool       ok = IndoorDump::Read(s, back, error);
		const auto       g = ok && !back.snap.meshes.empty() ? IndoorNav::Build(back.snap) : IndoorNav::Graph{};
		Check(ok && g.stats.nonFinite == 1 && g.size() == 8 && back.lights.size() == 1 && std::isinf(back.lights[0].radius) && back.probes.size() == 1 &&
				  std::isnan(back.probes[0].z) && std::isnan(back.probes[0].hitZ),
			"indoor dump: a NaN vertex, an infinite radius and NaN probe heights write and read back",
			ok ? std::format("nodes {} (8 expected), non-finite {} (1 expected)", g.size(), g.stats.nonFinite) : error);
		// the literal tokens MSVC writes, and a token with trailing junk that must still be refused
		std::stringstream lit{ "H 2\nCELL x\nPLAYER 0 0 0\nNAV 0 1 3 1\nV -nan(ind) 0 0\nV inf 0 0\nV 0 nan -inf\nT 0 1 2 65535 65535 65535 0\nEND\n" };
		IndoorDump::Dump  l;
		std::string       whyLit, whyJunk;
		const bool        litOk = IndoorDump::Read(lit, l, whyLit);
		const auto*       v = litOk && !l.snap.meshes.empty() && l.snap.meshes[0].verts.size() == 3 ? l.snap.meshes[0].verts.data() : nullptr;
		std::stringstream junk{ "H 2\nCELL x\nPLAYER 0 0 0\nNAV 0 1 1 0\nV 1.5x 0 0\nEND\n" };
		IndoorDump::Dump  j;
		const bool        junkRefused = !IndoorDump::Read(junk, j, whyJunk);
		Check(v && std::isnan(v[0].x) && std::isinf(v[1].x) && v[1].x > 0.0f && std::isnan(v[2].y) && std::isinf(v[2].z) && v[2].z < 0.0f && junkRefused,
			"indoor dump: the tokens nan, -nan(ind), inf and -inf read; 1.5x is refused", std::format("literal: {}; junk: {}", litOk ? "read" : whyLit, whyJunk));
	}

	// Version 3 (step 0b): the residential records write and read back (a kit key with a space, a kit reference row whose key
	// holds a space and a '%', an empty parent list, form ids in hex); a version 2 dump (a0cb0b2) still reads, without them.
	void TestDumpResidential()
	{
		IndoorDump::Dump d;
		d.cell = "Skyrim.esm 01605E WhiterunBanneredMare";
		auto& r = d.residential;
		r.present = true;
		r.values = { { "scope", "residential" }, { "beds", "9" }, { "line", "off" } };
		r.own = { "LocTypeDwelling", "LocTypeInn" };
		r.refs = { { 0x0005D66Bu, 0x00012345u, "fire", 0 }, { 0xFE62D002u, 0x0A000801u, "bed", 1 }, { 0x0010B148u, 0x00028B10u, ResidentialRule::KitSignal("fuzzbeed 100% folder"), 0 } };
		r.kits = { { 12, "architecture/whiterun" }, { 3, "fuzzbeed folder" } };
		r.doors = { { 0x000465A3u, "exterior", 0x00000D74u, 0, "save" }, { 0x01000001u, "unresolved", 0u, 0, "none" } };
		std::stringstream s;
		IndoorDump::Write(s, d);
		IndoorDump::Dump back;
		std::string      error;
		const bool       ok = IndoorDump::Read(s, back, error);
		const auto&      b = back.residential;
		const bool same = ok && back.version == IndoorDump::kVersion && b.present && b.values == r.values && b.own == r.own && b.parent.empty() && b.refs.size() == 3 && b.refs[1].ref == 0xFE62D002u &&
		                  b.refs[1].base == 0x0A000801u && b.refs[1].signal == "bed" && b.refs[1].disabled == 1 && b.refs[2].signal == "kit:fuzzbeed%20100%25%20folder" && b.refs[2].disabled == 0 && b.kits == r.kits && b.doors.size() == 2 &&
		                  b.doors[0].target == 0x00000D74u && b.doors[0].route == "save" && b.doors[1].cls == "unresolved";
		std::stringstream v2{ "H 2\nCELL Skyrim.esm 000800 Old\nPLAYER 1 2 3\nROOM 3 skipped\nP Y 1 2 3 1 5 2\nEND\n" };
		IndoorDump::Dump  old;
		std::string       whyOld;
		const bool        oldOk = IndoorDump::Read(v2, old, whyOld) && old.version == 2 && !old.residential.present && old.roomTestSkipped && old.probes.size() == 1;
		std::stringstream badHex{ "H 3\nCELL x\nRR 0005D66G 00000001 bed 0\nEND\n" };
		IndoorDump::Dump  bad;
		std::string       whyBad;
		const bool        badRefused = !IndoorDump::Read(badHex, bad, whyBad);
		Check(same && oldOk && badRefused, "indoor dump: the residential records write and read back (a kit reference row stays one token); a version 2 dump still reads; a bad hex id is refused",
			std::format("{}; version 2: {}; bad hex: {}", ok ? std::format("{} refs, {} kits, {} doors", b.refs.size(), b.kits.size(), b.doors.size()) : error,
				oldOk ? "read" : whyOld, whyBad));
	}

	// A 4 x 64 corridor of 256 floor texels (= the height sample budget): the samples come back whole, and the every-4th
	// character-controller subset must not fall in one column (second review I2: raster order gave column 50 only).
	void TestSpreadSampleSmall()
	{
		constexpr int     n = 200;
		IndoorNav::Choice c{ std::vector<int>(static_cast<std::size_t>(n) * n, -1), std::vector<float>(static_cast<std::size_t>(n) * n, 0.0f) };
		for (int j = 70; j < 134; ++j) {
			for (int i = 50; i < 54; ++i) c.node[static_cast<std::size_t>(j) * n + i] = 0;
		}
		const auto            h = IndoorNav::SpreadSample(c, 256);
		std::set<std::size_t> unique(h.begin(), h.end()), subCols, subRows;
		std::size_t           sub = 0;
		for (std::size_t k = 0; k < h.size(); ++k) {
			if (!IndoorNav::InSubset(k, h.size(), 64)) continue;
			++sub;
			subCols.insert(h[k] % n);
			subRows.insert(h[k] / n);
		}
		std::size_t gap = 0, last = 70;   // the largest step between rows the subset covers, from the corridor's first row
		for (const auto r : subRows) gap = std::max(gap, r - last), last = r;
		gap = std::max(gap, std::size_t{ 133 } - last);
		Check(h.size() == 256 && unique.size() == 256 && sub == 64 && subCols.size() >= 2 && *subCols.begin() < 52 && *subCols.rbegin() >= 52 && subRows.size() >= 32 &&
			gap <= 2,
			"indoor samples: on a 4 x 64 corridor the character-controller subset covers both halves of its width and every other row of its length (32 of 64)",
			std::format("height samples {} ({} distinct); subset {} in {} columns x {} rows, largest row gap {} (columns on both sides of 52, 32 rows, gap 2 or less)", h.size(),
				unique.size(), sub, subCols.size(), subRows.size(), gap));
	}

	// The reviewer's case (I7): the line (-8, 0) -> (8, 0) leaves t0 through the vertex (0, 0); t0 shares its edge (0, 0) -
	// (-16, 16) with the door triangle t1, which lies at y >= 0 and holds no part of the line but that vertex. Past (0, 0) the
	// line leaves the navmesh (t2, which holds B, is not joined), so the side does not connect: not a door.
	void TestWalkDoorTouchedAtVertex()
	{
		IndoorNav::Graph g;
		auto add = [&g](Vec3 a_a, Vec3 a_b, Vec3 a_c, std::uint8_t a_door) {
			g.a.push_back(a_a), g.b.push_back(a_b), g.c.push_back(a_c);
			g.centroid.push_back({ (a_a.x + a_b.x + a_c.x) / 3.0f, (a_a.y + a_b.y + a_c.y) / 3.0f, 0.0f });
			g.door.push_back(a_door), g.mesh.push_back(0), g.localTri.push_back(0);
		};
		add({ 0, 0, 0 }, { -16, 16, 0 }, { -16, -16, 0 }, 0);   // t0 holds A
		add({ 0, 0, 0 }, { 0, 16, 0 }, { -16, 16, 0 }, 1);      // t1, the door triangle
		add({ 4, -16, 0 }, { 16, -16, 0 }, { 16, 16, 0 }, 0);   // t2 holds B, not joined
		g.nbr.assign(9, -1);
		g.nbr[0] = 1;       // t0 edge 0 = (0, 0) -> (-16, 16)
		g.nbr[3 + 2] = 0;   // t1 edge 2 = (-16, 16) -> (0, 0)
		IndoorNav::SideReason why = IndoorNav::SideReason::kOpen;
		const bool            arrives = IndoorNav::Walk(g, 0, -8.0f, 0.0f, 8.0f, 0.0f, 0.0f, 64, &why);
		Check(!arrives && why == IndoorNav::SideReason::kNotAdjacent, "indoor walk: a door triangle the line only touches at a vertex is not a door on the way",
			std::format("walk {}, reason {}", arrives ? "arrives" : "stops", ReasonText(why)));
	}
}

int RunIndoorNavChecks()
{
	g_fail = 0;
	TestBridge();
	TestRampTallerThanBand();
	TestTwoRooms();
	TestLinkedMeshes();
	TestDoor();
	TestBadData();
	TestStep();
	TestFineFloor();
	TestThinWall();
	TestWiden();
	TestDumpRoundTrip();
	TestDumpVersion1();
	TestDumpAbsurdCount();
	TestWalkThroughVertex();
	TestWalkDeadEndBranch();
	TestWalkAlongSharedEdge();
	TestDoorBetweenTexels();
	TestSpreadSample();
	TestNonFiniteVertex();
	TestWallRay();
	TestDumpNonFinite();
	TestSpreadSampleSmall();
	TestWalkDoorTouchedAtVertex();
	TestDumpResidential();
	return g_fail;
}
