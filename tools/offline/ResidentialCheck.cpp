// Offline check of src/ResidentialRule.h (PLAN-indoor-1a.md B5, draft 4) against the table it was measured on: the fixture
// tools/offline/residential_fixture.txt, written by residential_fixture.py from the indoor-residential handoff folder (the
// 577 cells of cells_primary.csv with configuration Q of provisional2.py, model names with the signals the table counted
// them toward, static model paths with the table's kit key), plus synthetic cases for the tie rule, line 0 and A9's
// unresolved-door condition. TestGateFixture runs the same cells through the interior gate (src/GateRule.h), alone and with the
// [InteriorCells] list of the shipped ini (DefaultIni.h, generated from dist/SKSE/Plugins/GroundFog.ini).

#include "DefaultIni.h"
#include "GateRule.h"
#include "ResidentialRule.h"

#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#ifndef GROUNDFOG_SOURCE_DIR
#	define GROUNDFOG_SOURCE_DIR "."
#endif

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) ++g_fail;
	}

	namespace R = ResidentialRule;

	std::vector<std::string> Split(const std::string& a_text, char a_sep)
	{
		std::vector<std::string> out;
		std::size_t              start = 0;
		for (std::size_t cut = a_text.find(a_sep); cut != std::string::npos; cut = a_text.find(a_sep, start)) {
			out.push_back(a_text.substr(start, cut - start));
			start = cut + 1;
		}
		out.push_back(a_text.substr(start));
		return out;
	}

	std::vector<std::string> List(const std::string& a_field) { return a_field == "-" ? std::vector<std::string>{} : Split(a_field, ','); }

	std::string FlagText(const R::KitRanks& a_k)
	{
		std::string s;
		for (const bool b : { a_k.caveFirst, a_k.mineFirst, a_k.nordicFirst, a_k.imperialFirst, a_k.riftenFirst, a_k.caveTop3 }) s += b ? '1' : '0';
		return s;
	}

	R::KitRanks FromFlags(const std::string& a_f)
	{
		R::KitRanks k;
		k.caveFirst = a_f[0] == '1', k.mineFirst = a_f[1] == '1', k.nordicFirst = a_f[2] == '1', k.imperialFirst = a_f[3] == '1', k.riftenFirst = a_f[4] == '1',
		k.caveTop3 = a_f[5] == '1';
		return k;
	}

	R::Kind KindOf(const std::string& a_code)
	{
		static constexpr std::pair<const char*, R::Kind> kKinds[] = { { "static", R::Kind::kStatic }, { "movable", R::Kind::kMovableStatic },
			{ "activator", R::Kind::kActivator }, { "talking", R::Kind::kTalkingActivator }, { "container", R::Kind::kContainer },
			{ "furniture", R::Kind::kFurniture }, { "door", R::Kind::kDoor }, { "light", R::Kind::kLight } };
		for (const auto& [c, k] : kKinds) {
			if (a_code == c) return k;
		}
		return R::Kind::kOther;
	}

	std::string TagText(unsigned a_t)
	{
		std::string s;   // sorted as the fixture writes them: b c f l o r s
		if (a_t & R::kBed) s += 'b';
		if (a_t & R::kCraft) s += 'c';
		if (a_t & R::kFire) s += 'f';
		if (a_t & R::kLightRef) s += 'l';
		if (a_t & R::kCoffin) s += 'o';
		if (a_t & R::kBedroll) s += 'r';
		if (a_t & R::kStaticRef) s += 's';
		return s.empty() ? std::string("-") : s;
	}

	std::string Sorted(std::string a_s)
	{
		std::sort(a_s.begin(), a_s.end());
		return a_s;
	}

	void TestFixture()
	{
		const auto    path = std::filesystem::path(GROUNDFOG_SOURCE_DIR) / "tools" / "offline" / "residential_fixture.txt";
		std::ifstream in{ path };
		if (!in) {
			Check(false, "residential rule: the fixture is readable", path.string() + " not found (write it with tools/offline/residential_fixture.py)");
			return;
		}
		std::size_t cells = 0, allowed = 0, outOfScope = 0, lineDiff = 0, lineDiffTop = 0, plainDiffers = 0, tieCells = 0, tieWrong = 0, flagWrong = 0, bad = 0;
		std::size_t models = 0, tagWrong = 0, kits = 0, kitWrong = 0, meshesPaths = 0;
		std::string firstDiff, firstTag, firstKit, firstBad;
		std::string line;
		while (std::getline(in, line)) {
			if (line.empty() || line[0] == '#') continue;
			const auto f = Split(line, '|');
			if (f[0] == "C" && f.size() == 21) {
				++cells;
				R::Signals s;
				s.own = List(f[3]);
				s.parent = List(f[4]);
				int* const nums[] = { &s.lights, &s.beds, &s.bedrolls, &s.crafting, &s.fire, &s.coffins, &s.merchantContainers, &s.doorsExterior, &s.doorsInterior,
					&s.doorsSame, &s.doorsUnresolved };
				for (std::size_t i = 0; i < std::size(nums); ++i) *nums[i] = std::stoi(f[5 + i]);
				std::vector<std::pair<std::string, int>> counts;
				if (f[17] != "-") {
					for (const auto& kv : Split(f[17], ';')) {
						const auto eq = kv.rfind('=');
						counts.push_back({ kv.substr(0, eq), std::stoi(kv.substr(eq + 1)) });
					}
				}
				const auto exact = R::RankKits(counts);
				const bool tieSame = f[20] == "1";
				tieCells += !tieSame;
				if (tieSame && FlagText(exact) != f[16]) ++flagWrong;
				if (!tieSame && FlagText(exact) == f[16]) ++tieWrong;   // the fixture says the strict rule differs here
				s.kits = exact;
				const auto d = R::Decide(s);
				s.kits = FromFlags(f[16]);
				const auto dTop = R::Decide(s);
				allowed += d.fog;
				outOfScope += d.scope == R::Scope::kOut;
				plainDiffers += f[18] != f[19];
				if (d.line != f[19]) {
					++lineDiff;
					if (firstDiff.empty()) firstDiff = std::format("{} {}: C++ {} table {}", f[1], f[2], d.line, f[19]);
				}
				lineDiffTop += dTop.line != f[19];
			} else if (f[0] == "M" && f.size() == 6) {
				++models;
				R::Base b;
				b.kind = KindOf(f[1]);
				b.model = f[2];
				const auto kws = List(f[3]);
				for (const auto& k : kws) b.keywords.push_back(k);
				b.bench = std::stoi(f[4]);
				const auto got = TagText(R::TagsOf(b));
				if (got != Sorted(f[5]) && !(got == "-" && f[5] == "-")) {
					++tagWrong;
					if (firstTag.empty()) firstTag = std::format("{} {}: C++ {} table {}", f[1], f[2], got, f[5]);
				}
			} else if (f[0] == "K" && f.size() == 3) {
				++kits;
				const std::string norm = R::NormalPath(f[1]);
				std::string       want = f[2] == "-" ? std::string() : f[2];
				// draft 4 strips a leading "meshes/" that the table's builder kept: for such a path the expected key is that of the rest
				if (norm.rfind("meshes/", 0) == 0) {
					++meshesPaths;
					want = R::KitKey(norm.substr(7));
				}
				if (R::KitKey(f[1]) != want) {
					++kitWrong;
					if (firstKit.empty()) firstKit = std::format("{}: C++ '{}' expected '{}'", f[1], R::KitKey(f[1]), want);
				}
			} else {
				++bad;
				if (firstBad.empty()) firstBad = line.substr(0, 120);
			}
		}
		Check(bad == 0 && cells == 577 && models > 1000 && kits > 500, "residential rule: the fixture reads", std::format("{} cells, {} model lines, {} kit lines, {} malformed {}", cells, models, kits, bad, firstBad));
		Check(cells == 577 && lineDiff == 0 && lineDiffTop == 0 && outOfScope == 0 && allowed == 68,
			"residential rule: the C++ decision and line equal configuration Q of provisional2.py without A6 on all 577 cells",
			std::format("{} cells, {} allowed (68: draft 4 without A6, decided 2026-11-28), line differs {} (kit ranks from the exact counts) / {} (from kit_top), out of scope {}; A9's unresolved-door "
						"condition changes the reference on {} cells{}",
				cells, allowed, lineDiff, lineDiffTop, outOfScope, plainDiffers, firstDiff.empty() ? "" : "; first: " + firstDiff));
		Check(flagWrong == 0 && tieWrong == 0 && tieCells == 1, "residential rule: kit ranks from the exact counts equal kit_top's but where the tie rule says otherwise",
			std::format("flags differ {} where they should not, {} cells where the strict tie rule changes kit_top's flags (1 expected: zzzRevSfRmFurrier, a player home, "
						"decided by line 2), {} of them not reproduced",
				flagWrong, tieCells, tieWrong));
		Check(models > 0 && tagWrong == 0, "residential rule: bed, bedroll, crafting, fire and coffin patterns count what the table counted",
			std::format("{} model lines (every tagged base, plus near-miss names), {} differ{}", models, tagWrong, firstTag.empty() ? "" : "; first: " + firstTag));
		Check(kits > 0 && kitWrong == 0 && meshesPaths == 1, "residential rule: the kit key of every static model folder in the 577 cells",
			std::format("{} folders, {} differ{}; {} path(s) under meshes/ (draft 4 strips it, the table's builder did not; no kit flag in the 577 cells changes)", kits,
				kitWrong, firstKit.empty() ? "" : "; first: " + firstKit, meshesPaths));
	}

	void TestTies()
	{
		using C = std::vector<std::pair<std::string, int>>;
		const auto tieFirst = R::RankKits(C{ { "dungeons/caves", 10 }, { "clutter", 10 } });
		const auto clear = R::RankKits(C{ { "dungeons/caves", 11 }, { "clutter", 10 } });
		const auto tieThird = R::RankKits(C{ { "dungeons/mines", 12 }, { "clutter", 9 }, { "dungeons/caves", 5 }, { "furniture", 5 } });
		const auto third = R::RankKits(C{ { "dungeons/mines", 12 }, { "clutter", 9 }, { "dungeons/caves", 5 }, { "furniture", 4 } });
		const auto fourth = R::RankKits(C{ { "a", 9 }, { "b", 8 }, { "c", 7 }, { "dungeons/caves", 6 } });
		const auto none = R::RankKits(C{ { "clutter", 3 } });
		const bool ok = !tieFirst.caveFirst && !tieFirst.caveTop3 && clear.caveFirst && clear.caveTop3 && !tieThird.caveTop3 && third.caveTop3 && third.mineFirst &&
		                !fourth.caveTop3 && !none.caveTop3 && !none.caveFirst;
		Check(ok, "residential rule: a kit tied for its rank never counts",
			std::format("tie for first {}, clear first {}, tie for third {}, clear third {}, fourth {}, absent {}", FlagText(tieFirst), FlagText(clear), FlagText(tieThird),
				FlagText(third), FlagText(fourth), FlagText(none)));
	}

	void TestPatterns()
	{
		const bool bed = R::IsBedName("bed01.nif") && !R::IsBedName("bedrock01.nif") && R::IsBedName("bedrockbed.nif") && R::IsBedName("noblebed01.nif");
		const bool coffin = R::IsCoffinName("urn01.nif") && R::IsCoffinName("urn.nif") && !R::IsCoffinName("urnlid01.nif") && R::IsCoffinName("ruins_largeurn01.nif") &&
		                    R::IsCoffinName("ruinslargeurn01.nif") && !R::IsCoffinName("loadscreencoffin.nif") && R::IsCoffinName("norsarcophagus01.nif") &&
		                    !R::IsCoffinName("turnip01.nif");
		const bool fire = R::IsFireName("fireplace01.nif") && !R::IsFireName("fireplaceoff01.nif") && !R::IsFireName("campfire01off01burnt.nif") &&
		                  R::IsFireName("offering_brazier.nif") && !R::IsFireName("candlehearthhall.nif") && !R::IsFireName("traphearth.nif") && R::IsFireName("fxfirewithembers01.nif");
		R::Base forge{ R::Kind::kFurniture, "furniture\\blacksmithforge01.nif", { "CraftingSmithingForge" }, 0 };
		R::Base anvil{ R::Kind::kFurniture, "furniture\\blacksmithanvil01.nif", { "CraftingSmithingForge" }, 0 };
		R::Base bedroll{ R::Kind::kFurniture, "furniture\\bedrolls\\bedrollground01.nif", {}, 0 };
		R::Base alchemy{ R::Kind::kFurniture, "furniture\\alchemylab01.nif", {}, 5 };
		R::Base staticBed{ R::Kind::kStatic, "architecture\\bed01.nif", {}, 0 };
		const bool tags = R::TagsOf(forge) == (R::kCraft | R::kFire) && R::TagsOf(anvil) == R::kCraft && R::TagsOf(bedroll) == R::kBedroll && R::TagsOf(alchemy) == R::kCraft &&
		                  R::TagsOf(staticBed) == R::kStaticRef;
		const bool kit = R::KitKey("Dungeons\\Caves\\CaveFloor01.nif") == "dungeons/caves" && R::KitKey("meshes\\dungeons\\caves\\x.nif") == "dungeons/caves" &&
		                 R::KitKey("_pgpatcher_dups/1/architecture/riften/clutter/rtfireplace01.nif") == "architecture/riften" && R::KitKey("clutter\\bucket.nif") == "clutter" &&
		                 R::KitKey("loose.nif").empty() && R::KitKey("dungeons\\x.nif") == "dungeons";
		Check(bed && coffin && fire && tags && kit, "residential rule: near-miss names and the kit key's edge cases",
			std::format("bed {} coffin {} fire {} base tags {} kit {}", bed, coffin, fire, tags, kit));
	}

	void TestLines()
	{
		R::Signals cave;
		cave.own = { "LocTypeDwelling" };
		cave.lights = 3;
		cave.doorsInterior = 1;
		const auto a9 = R::Decide(cave);
		cave.doorsUnresolved = 1;
		const auto unresolved = R::Decide(cave);
		R::Signals out;
		out.own = { "LocTypeDungeon" };
		out.lights = 1;
		const auto outside = R::Decide(out);
		out.exception = 1;
		const auto forcedOn = R::Decide(out);
		R::Signals cem;
		cem.own = { "LocTypeTemple", "LocTypeCemetery" };
		cem.lights = 1;
		const auto a1 = R::Decide(cem);
		cem.exception = 0;
		const auto forcedOff = R::Decide(cem);
		R::Signals dark;
		dark.own = { "LocTypeHouse" };
		const auto noLight = R::Decide(dark);
		const bool ok = std::string(a9.line) == "A9" && a9.fog && std::string(unresolved.line) == "off" && !unresolved.fog && std::string(outside.line) == "out-of-scope" &&
		                !outside.fog && std::string(forcedOn.line) == "0-on" && forcedOn.fog && std::string(a1.line) == "A1" && std::string(forcedOff.line) == "0-off" &&
		                !forcedOff.fog && std::string(noLight.line) == "1";
		Check(ok, "residential rule: A9 needs no unresolved load door; line 0 comes before the scope test",
			std::format("A9 cell {} -> with an unresolved door {}; dungeon cell {} -> listed on {}; cemetery {} -> listed off {}; no light {}", a9.line, unresolved.line,
				outside.line, forcedOn.line, a1.line, forcedOff.line, noLight.line));
	}

	// The 577 cells through the gate's decide step, compared cell by cell: rule only, then with the shipped list read from the
	// shipped ini through the real list parser. The expected values are fixed here (the fixture's line, the two cells the
	// shipped list names), so a changed rule or a removed list entry fails on the cells it changes.
	void TestGateFixture()
	{
		namespace G = GateRule;
		const auto    path = std::filesystem::path(GROUNDFOG_SOURCE_DIR) / "tools" / "offline" / "residential_fixture.txt";
		std::ifstream in{ path };
		if (!in) {
			Check(false, "interior gate: the fixture is readable", path.string());
			return;
		}
		struct Cell
		{
			std::string name, line;
			G::CellKey  key;
			G::Input    input;
		};
		std::vector<Cell> cells;
		std::string       text;
		while (std::getline(in, text)) {
			if (text.empty() || text[0] == '#') continue;
			const auto f = Split(text, '|');
			if (f[0] != "C" || f.size() != 21) continue;
			Cell c;
			c.name = f[2];
			c.line = f[19];
			const auto colon = f[1].find(':');
			c.key = { G::LowerAscii(f[1].substr(colon + 1)), static_cast<std::uint32_t>(std::stoul(f[1].substr(0, colon), nullptr, 16)) };
			c.input.chain.push_back({ List(f[3]), true });
			c.input.directParent = { List(f[4]), true };
			if (!c.input.directParent.keywords.empty()) c.input.chain.push_back(c.input.directParent);
			auto&      s = c.input.signals;
			int* const nums[] = { &s.lights, &s.beds, &s.bedrolls, &s.crafting, &s.fire, &s.coffins, &s.merchantContainers, &s.doorsExterior, &s.doorsInterior,
				&s.doorsSame, &s.doorsUnresolved };
			for (std::size_t i = 0; i < std::size(nums); ++i) *nums[i] = std::stoi(f[5 + i]);
			std::vector<std::pair<std::string, int>> counts;
			if (f[17] != "-") {
				for (const auto& kv : Split(f[17], ';')) {
					const auto eq = kv.rfind('=');
					counts.push_back({ kv.substr(0, eq), std::stoi(kv.substr(eq + 1)) });
				}
			}
			s.kits = R::RankKits(counts);
			cells.push_back(std::move(c));
		}
		static constexpr const char* kListed[] = { "DLC2RRTempleTomb", "WhiterunUnderforge" };   // the shipped list's two cells
		static constexpr const char* kSanctuaries[] = { "DarkBrotherhoodSanctuary", "DawnstarSanctuary", "WyrmstoothDBSanctuary" };
		auto listed = [](const std::string& a_name) {
			for (const auto* n : kListed) {
				if (a_name == n) return true;
			}
			return false;
		};
		// every differing cell is named, so a mutation shows exactly which cells it changes
		auto run = [&](const G::CellList& a_list, bool a_withList, std::size_t& a_on, std::string& a_differ, std::string& a_detail) {
			std::size_t sanctuariesOff = 0, listOn = 0, listResidential = 0;
			std::string kinds;
			for (auto& c : cells) {
				c.input.listed = G::Lookup(a_list, c.key);
				const auto r = G::Decide(c.input);
				const bool isListed = a_withList && listed(c.name);
				const bool wantOn = isListed || c.line[0] == 'A';
				const auto wantTag = isListed ? std::string("list-on") : "res:" + c.line;
				a_on += r.state == G::State::kOn;
				if ((r.state == G::State::kOn) != wantOn || r.tag != wantTag) {
					a_differ += std::format("{}{} ({} {}, expected {})", a_differ.empty() ? "" : ", ", c.name, G::StateText(r.state), r.tag, wantTag);
				}
				for (const auto* n : kSanctuaries) sanctuariesOff += c.name == n && r.state == G::State::kOff;
				if (isListed && r.state == G::State::kOn) {
					++listOn;
					listResidential += r.kind == G::Kind::kResidential;   // the fixture: no dungeon keyword on their own or parent locations
					kinds += std::format("{}{} kind {}", kinds.empty() ? "" : ", ", c.name, G::KindText(r.kind));
				}
			}
			a_detail = std::format("sanctuaries off {} of 3; listed cells on {}{}{}", sanctuariesOff, listOn, kinds.empty() ? "" : ": ", kinds);
			return listResidential;
		};
		std::size_t on = 0;
		std::string differ, detail;
		run({}, false, on, differ, detail);
		Check(cells.size() == 577 && on == 68 && differ.empty(), "interior gate: rule only, every one of the 577 cells decides as its fixture line (68 on)",
			std::format("{} cells, {} on, {}; differ: {}", cells.size(), on, detail, differ.empty() ? "none" : differ));
		// through Settings' own list step (BuildList), with no user file
		const std::string_view shipped(reinterpret_cast<const char*>(kDefaultIni), sizeof(kDefaultIni));
		const auto             built = G::BuildList(shipped, "");
		const auto&            list = built.cells;
		std::string            warnings;
		for (const auto& w : built.warnings) warnings += (warnings.empty() ? "" : " | ") + w;
		Check(built.warnings.empty() && list.size() == 2, "interior gate: the shipped ini's [InteriorCells] reads without a warning",
			std::format("{} entries, warnings: {}", list.size(), warnings.empty() ? "none" : warnings));
		on = 0;
		differ.clear();
		const auto residential = run(list, true, on, differ, detail);
		Check(cells.size() == 577 && on == 70 && differ.empty() && residential == 2,
			"interior gate: with the shipped list the two listed cells are list-on with kind residential, every other cell unchanged (70 on)",
			std::format("{} cells, {} on, {} listed cells of kind residential (2 expected), {}; differ: {}", cells.size(), on, residential, detail,
				differ.empty() ? "none" : differ));
	}
}

int RunResidentialChecks()
{
	g_fail = 0;
	TestFixture();
	TestTies();
	TestPatterns();
	TestLines();
	TestGateFixture();
	return g_fail;
}
