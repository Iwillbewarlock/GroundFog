// Reads the indoor probe's dumps ([Debug] IndoorProbe, PLAN-indoor-1a.md A5) and prints, per cell, the floor numbers at
// 16- and 32-unit texels (the same code the plugin logs with, src/IndoorNav.h), the navmesh-vs-collision height errors
// and the false positives of blind widening from the probe rays.
//
//   IndoorDumpReport <dump file or folder> [...]
//
// A folder is read for *.txt; a file that cannot be read is reported and the rest are still read. Exit code 1 when no
// dump could be read.

#include "IndoorDump.h"
#include "IndoorNav.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

namespace
{
	constexpr float kField = 6144.0f;         // [Interior] WorldSize in the design
	constexpr float kFloorMatch = 24.0f;      // a widening floor ray "finds the floor" within this of the navmesh height

	std::string Pct(std::size_t a_part, std::size_t a_whole)
	{
		return a_whole ? std::format("{:.1f}%", 100.0 * static_cast<double>(a_part) / static_cast<double>(a_whole)) : std::string("-");
	}

	void Grid(const IndoorNav::Graph& a_g, const IndoorDump::Dump& a_d, float a_texel)
	{
		const auto  a = IndoorNav::Analyse(a_g, a_d.player, kField, a_texel);
		const auto& s = a.sum;
		std::printf("  texel %2.0f: start %d, any %zu, levels 1/2/3+ %zu/%zu/%zu; flood %zu (reached %zu nodes, %zu doors, %zu seams, conflicts %zu); "
					"band %zu, only band %zu, only flood %zu, differ %zu\n",
			a_texel, s.start, s.texelsAny, s.levels[0], s.levels[1], s.levels[2], s.floodTexels, s.reachedNodes, s.reachedDoors, s.seamsCrossed, s.floodConflicts,
			s.bandTexels, s.onlyBand, s.onlyFlood, s.bothDiffer);
		const char*                  names[3] = { "1-hop", "2-hop", "walk" };
		const IndoorNav::SideCounts* rules[3] = { &s.sides1, &s.sides2, &s.sidesWalk };
		for (int k = 0; k < 3; ++k) {
			const auto& c = *rules[k];
			const auto  all = c.open + c.noFloor + c.notAdjacent + c.step + c.door;
			std::printf("    sides (%s): open %s, no floor %s, not adjacent %s, step %s, door %s; connected steps median %.1f p90 %.1f p99 %.1f max %.1f\n",
				names[k], Pct(c.open, all).c_str(), Pct(c.noFloor, all).c_str(), Pct(c.notAdjacent, all).c_str(), Pct(c.step, all).c_str(), Pct(c.door, all).c_str(),
				IndoorNav::Percentile(c.connectedSteps, 0.5f), IndoorNav::Percentile(c.connectedSteps, 0.9f), IndoorNav::Percentile(c.connectedSteps, 0.99f),
				IndoorNav::Percentile(c.connectedSteps, 1.0f));
		}
		std::printf("    widening (blind): ring 1 +%zu (%s of the floor), ring 2 +%zu\n", s.widen1, Pct(s.widen1, s.floodTexels).c_str(), s.widen2);
	}

	void Probes(const IndoorDump::Dump& a_d)
	{
		std::vector<float> err, errChar;
		std::size_t        h = 0, hMiss = 0, g = 0, gMiss = 0, w = 0, wWall = 0, f = 0, fNoFloor = 0, x = 0, xWall = 0, y = 0, yWall = 0;
		for (const auto& p : a_d.probes) {
			if (p.kind == 'H') {
				++h;
				if (p.hit) err.push_back(std::fabs(p.z - p.hitZ));
				else ++hMiss;
			} else if (p.kind == 'G') {
				++g;
				if (p.hit) errChar.push_back(std::fabs(p.z - p.hitZ));
				else ++gMiss;
			} else if (p.kind == 'X') {
				++x;
				xWall += p.hit != 0;
			} else if (p.kind == 'Y') {
				++y;
				yWall += p.hit != 0;
			} else if (p.kind == 'W') {
				++w;
				wWall += p.hit != 0;
			} else if (p.kind == 'F') {
				++f;
				fNoFloor += !p.hit || std::fabs(p.hitZ - p.z) > kFloorMatch;
			}
		}
		std::printf("  height rays: %zu, missed %zu; |navmesh - collision| median %.1f p90 %.1f max %.1f\n", h, hMiss, IndoorNav::Percentile(err, 0.5f),
			IndoorNav::Percentile(err, 0.9f), IndoorNav::Percentile(err, 1.0f));
		std::printf("  height rays (character-controller layer): %zu, missed %zu; |navmesh - collision| median %.1f p90 %.1f max %.1f\n", g, gMiss,
			IndoorNav::Percentile(errChar, 0.5f), IndoorNav::Percentile(errChar, 0.9f), IndoorNav::Percentile(errChar, 1.0f));
		if (a_d.version < 2) {
			std::printf("  sides blocked by the walk rule (version 1 dump: level and step pairs mixed, the ray over the higher floor): a wall found across %zu of "
						"%zu (%s)\n",
				xWall, x, Pct(xWall, x).c_str());
		} else {
			std::printf("  sides blocked by the walk rule, floors within the step limit: a wall found across %zu of %zu (%s); the rest are false walls or gaps the "
						"ray missed\n",
				xWall, x, Pct(xWall, x).c_str());
			std::printf("  sides blocked by the walk rule, a step between the floors (ray from the lower floor): a wall found across %zu of %zu (%s)\n", yWall, y,
				Pct(yWall, y).c_str());
		}
		std::printf("  widening rays: wall between %zu of %zu (%s), no floor within %.0f %zu of %zu (%s)\n", wWall, w, Pct(wWall, w).c_str(), kFloorMatch, fNoFloor, f,
			Pct(fNoFloor, f).c_str());
	}

	bool ReportFile(const std::filesystem::path& a_file)
	{
		std::ifstream in{ a_file };
		if (!in) {
			std::printf("%s: cannot open\n", a_file.string().c_str());
			return false;
		}
		IndoorDump::Dump d;
		std::string      error;
		if (!IndoorDump::Read(in, d, error)) {
			std::printf("%s: not read: %s\n", a_file.string().c_str(), error.c_str());
			return false;
		}
		const auto g = IndoorNav::Build(d.snap);
		const auto& st = g.stats;
		std::printf("%s (version %d)\n  cell %s; player (%.0f, %.0f, %.0f); %zu navmeshes, %zu triangles (%zu deleted, %zu overlapping, %zu bad vertex, %zu non-finite)\n",
			a_file.filename().string().c_str(), d.version, d.cell.c_str(), d.player.x, d.player.y, d.player.z, d.snap.meshes.size(), st.triangles, st.deleted, st.overlapping,
			st.badVertex, st.nonFinite);
		std::printf("  adjacency: plain %zu (valid %zu, sharing the edge's vertices %zu); link %zu (index in edge info %zu, in triangles %zu; joined %zu, "
					"corners matching %zu, to other cells %zu, ledges %zu); slots equal to 0x00FF %zu; one-way %zu; doors %zu, closed %zu\n",
			st.plainEdges, st.plainValid, st.plainShared, st.linkEdges, st.linkInEdgeInfo, st.linkInTris, st.linkJoined, st.linkShared, st.linkOutside, st.ledges, st.slot00FF,
			st.oneWay, st.doorTris, st.closedTris);
		std::size_t inRoom = 0, inSeveral = 0, lightsNoRoom = 0, strict = 0, otherGraph = 0, noGraph = 0;
		for (const auto& r : d.triRoom) {
			inRoom += r.room >= 0;
			inSeveral += r.count > 1;
		}
		for (const auto& l : d.lights) {
			// a light of another portal graph has no rooms read, which is not "in no room"
			const bool other = (l.flags & IndoorDump::kLightOtherGraph) != 0;
			otherGraph += other;
			noGraph += (l.flags & IndoorDump::kLightNoGraph) != 0;
			lightsNoRoom += l.rooms.empty() && !other;
			strict += (l.flags & IndoorDump::kLightPortalStrict) != 0;
		}
		std::size_t mistOff = 0;
		for (const auto& m : d.mist) mistOff += (m.state & (IndoorDump::kMistDisabled | IndoorDump::kMistCulled)) != 0;
		const std::string roomTest = d.roomTestSkipped ? std::string("floor triangles in a room: not measured (the room test was over its budget)") :
		                                                 std::format("floor triangles in a room {} of {} (in several {})", inRoom, d.triRoom.size(), inSeveral);
		std::printf("  rooms %d, portals seen through lights %zu; %s; lights %zu (no room %zu, of them with no portal graph %zu; tied to another portal graph %zu, "
					"rooms not read; portal-strict %zu); mist references %zu (disabled or culled %zu)\n",
			d.rooms, d.portals.size(), roomTest.c_str(), d.lights.size(), lightsNoRoom, noGraph, otherGraph, strict, d.mist.size(), mistOff);
		if (const auto& r = d.residential; r.present) {   // version 3 and later; compared with the table by residential_compare.py
			std::string values;
			for (const auto& [k, v] : r.values) values += (values.empty() ? "" : " ") + k + "=" + v;
			std::printf("  residential: %s; counted reference rows %zu, kit keys %zu, load doors %zu\n", values.c_str(), r.refs.size(), r.kits.size(), r.doors.size());
		}
		Grid(g, d, 16.0f);
		Grid(g, d, 32.0f);
		Probes(d);
		return true;
	}

	// One file; whatever it holds, the next file is still read.
	bool Report(const std::filesystem::path& a_file)
	{
		try {
			return ReportFile(a_file);
		} catch (const std::exception& e) {
			std::printf("%s: not read: %s\n", a_file.string().c_str(), e.what());
			return false;
		}
	}
}

int main(int argc, char** argv)
{
	if (argc < 2) {
		std::printf("usage: IndoorDumpReport <dump file or folder> [...]\n");
		return 1;
	}
	int read = 0;
	for (int i = 1; i < argc; ++i) {
		const std::filesystem::path arg{ argv[i] };
		std::error_code             ec;
		if (std::filesystem::is_directory(arg, ec)) {
			for (const auto& e : std::filesystem::directory_iterator(arg, ec)) {
				if (e.path().extension() == ".txt") read += Report(e.path()) ? 1 : 0;
			}
		} else {
			read += Report(arg) ? 1 : 0;
		}
	}
	std::printf("%d dump(s) read\n", read);
	return read > 0 ? 0 : 1;
}
