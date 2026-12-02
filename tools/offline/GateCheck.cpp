// Offline check of the interior gate (src/GateRule.h, PLAN-indoor-1a-gate.md): synthetic cases for the order of the steps, the
// [InteriorCells] list (keys, values, conflicts, user over shipped), ResidentialFog, the parent walk, the kinds, unread
// signals, readability, the runtime key arithmetic, the log line, the list merge Settings calls and the per-cell tick state
// InteriorGate::Tick drives. The 577-cell comparison is in ResidentialCheck.cpp.

#include "DefaultIni.h"
#include "GateRule.h"

#include <cstdio>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) ++g_fail;
	}

	namespace G = GateRule;
	namespace R = ResidentialRule;

	std::string Text(const G::Result& a_r) { return std::format("{} {} kind {}", G::StateText(a_r.state), a_r.tag, a_r.state == G::State::kOn ? G::KindText(a_r.kind) : "-"); }

	// Every input decided here also checks that the references are read exactly when the decision uses them: NeedsSignals is
	// true if and only if the tag is res:<...>, except res:unread:parent (step 2 reached, rule not run, nothing read).
	int         g_decided = 0;
	std::string g_needsWrong;

	G::Result D(const G::Input& a_in)
	{
		const auto r = G::Decide(a_in);
		++g_decided;
		const bool usesSignals = r.tag.starts_with("res:") && r.tag != "res:unread:parent";
		if (usesSignals != G::NeedsSignals(a_in)) g_needsWrong += std::format("{}{} with NeedsSignals {}", g_needsWrong.empty() ? "" : ", ", Text(r), G::NeedsSignals(a_in));
		return r;
	}

	// A residential cell the rule allows by A10 (a house, no bed, craft, fire or merchant), and variants.
	G::Input House()
	{
		G::Input in;
		in.chain = { { { "LocTypeHouse" }, true } };
		in.signals.lights = 2;
		return in;
	}

	G::Input Own(std::vector<std::string> a_own)
	{
		G::Input in;
		in.chain = { { std::move(a_own), true } };
		return in;
	}

	std::string RR_Scope(const G::Input& a_in) { return R::ScopeText(G::ScopeOfInput(a_in)); }

	void TestOrder()
	{
		auto list = Own({ "LocTypeHouse", "LocTypePlayerHouse" });   // the rule says off (line 2): the list wins
		list.signals.lights = 2;
		list.listed = 1;
		const auto res = House();
		auto       dungeon = Own({ "LocTypeDungeon" });
		auto       parent = Own({ "LocTypeHabitation" });
		parent.chain.push_back({ { "LocTypeMine" }, true });
		const auto none = Own({ "LocTypeHabitation" });
		const auto rList = D(list), rRes = D(res), rDun = D(dungeon), rPar = D(parent), rNone = D(none);
		const bool ok = rList.tag == "list-on" && rList.state == G::State::kOn && rRes.tag == "res:A10" &&
		                rRes.state == G::State::kOn && rDun.tag == "dungeon:LocTypeDungeon" && rDun.state == G::State::kOn && rPar.tag == "parent:LocTypeMine" &&
		                rPar.state == G::State::kOn && rNone.tag == "none" && rNone.state == G::State::kOff;
		Check(ok, "interior gate: each step wins in order (list, residential rule, own dungeon keyword, parent, none)",
			std::format("listed player home {} | house {} | dungeon {} | under a mine {} | other {}", Text(rList), Text(rRes), Text(rDun), Text(rPar), Text(rNone)));
	}

	void TestListWins()
	{
		auto home = Own({ "LocTypeHouse", "LocTypePlayerHouse" });
		home.signals.lights = 3;
		const auto homeRule = D(home);
		home.listed = 1;
		const auto homeListed = D(home);
		auto out = Own({ "LocTypeHabitation" });
		out.listed = 1;
		const auto outListed = D(out);
		G::Input   noLocation;
		noLocation.listed = 1;
		const auto bare = D(noLocation);
		auto       dun = Own({ "LocTypeDungeon", "LocTypeDraugrCrypt" });
		dun.listed = 0;
		const auto dunOff = D(dun);
		const bool ok = homeRule.tag == "res:2" && homeRule.state == G::State::kOff && homeListed.tag == "list-on" && homeListed.state == G::State::kOn &&
		                outListed.tag == "list-on" && bare.tag == "list-on" && bare.kind == G::Kind::kDungeon && dunOff.tag == "list-off" &&
		                dunOff.state == G::State::kOff;
		Check(ok, "interior gate: the list beats a player home and out-of-scope; list-off beats a dungeon; list-on without a location is kind dungeon",
			std::format("player home {} -> listed {}; out of scope {}; no location {}; crypt listed 0 {}", Text(homeRule), Text(homeListed), Text(outListed), Text(bare),
				Text(dunOff)));
	}

	// Step 1 (UseSkyLighting = off) is gone (author, 2026-11-29: Helios windowSync sets the flag at run time on windowed
	// interiors). The gate has no sky input at all, so a sky test cannot come back without this check failing; and cells shaped
	// like three of the windowed ones toured in session-1129 run B decide by their rule lines.
	template <class T>
	constexpr bool kHasSkyInput = requires(T a_t) { a_t.skyLighting; };

	void TestNoSky()
	{
		auto temple = Own({ "LocTypeCemetery", "LocTypeTemple" });   // Hall of the Dead
		temple.signals.lights = 4;
		const auto rTemple = D(temple);
		auto       inn = Own({ "LocTypeInn" });   // the Bannered Mare: an inn with beds
		inn.signals.lights = 6;
		inn.signals.beds = 4;
		inn.signals.fire = 1;
		const auto rInn = D(inn);
		auto       home = Own({ "LocTypeHouse", "LocTypePlayerHouse" });   // Breezehome
		home.signals.lights = 3;
		home.signals.beds = 2;
		const auto rHome = D(home);
		const bool ok = !kHasSkyInput<G::Input> && rTemple.state == G::State::kOn && rTemple.tag == "res:A1" && rTemple.kind == G::Kind::kResidential &&
		                rInn.state == G::State::kOff && rInn.tag == "res:off" && rHome.state == G::State::kOff && rHome.tag == "res:2";
		Check(ok, "interior gate: no sky step (removed 2026-11-29): the gate has no sky input; windowed residential cells decide by their rule lines",
			std::format("sky input {}; temple + cemetery {}; inn with beds {}; player home {}", kHasSkyInput<G::Input> ? "PRESENT" : "none", Text(rTemple), Text(rInn),
				Text(rHome)));
	}

	void TestListParse()
	{
		const auto conflict = G::ParseListText("[InteriorCells]\r\nSkyrim.esm|0165A6 = 1\r\nskyrim.esm|0x165a6 = 0\r\nSKYRIM.ESM|165A6=1\r\n", "user");
		const auto same = G::ParseListText("[InteriorCells]\nSkyrim.esm|0165A6 = 1\nskyrim.esm|165a6 = 1 ; again\n", "user");
		const G::CellKey k{ "skyrim.esm", 0x165A6 };
		const bool conflictOk = conflict.values.size() == 1 && G::Lookup(conflict.values, k) == 0 && conflict.warnings.size() == 1;
		const bool sameOk = same.values.size() == 1 && G::Lookup(same.values, k) == 1 && same.warnings.empty();
		Check(conflictOk && sameOk, "interior gate: one cell listed 0 and 1 in one file (any spelling) is off with one warning; the same value twice is no warning",
			std::format("conflict -> {} with {} warning(s) ({}); same twice -> {} with {} warnings", G::Lookup(conflict.values, k), conflict.warnings.size(),
				conflict.warnings.empty() ? "" : conflict.warnings.front(), G::Lookup(same.values, k), same.warnings.size()));

		const auto shipped = G::ParseListText("[InteriorCells]\nSkyrim.esm|0165A6 = 1\nDragonborn.esm|024D9D = 1\n[Other]\nSkyrim.esm|000001 = 1\n", "shipped");
		const auto user = G::ParseListText("[InteriorCells]\nSkyrim.esm|0165A6 = 0\nMy.esp|000800 = 1\n", "user");
		const auto merged = G::MergeLists(shipped, user);
		const bool mergeOk = merged.size() == 3 && G::Lookup(merged, k) == 0 && G::Lookup(merged, { "dragonborn.esm", 0x024D9D }) == 1 &&
		                     G::Lookup(merged, { "my.esp", 0x800 }) == 1 && G::Lookup(merged, { "skyrim.esm", 1 }) == -1;
		Check(mergeOk, "interior gate: the user's file overrides the shipped list (a user 0 turns a shipped entry off); other sections are not read",
			std::format("{} entries; Skyrim.esm|0165A6 {}, Dragonborn.esm|024D9D {}, My.esp|000800 {}, [Other] line {}", merged.size(), G::Lookup(merged, k),
				G::Lookup(merged, { "dragonborn.esm", 0x024D9D }), G::Lookup(merged, { "my.esp", 0x800 }), G::Lookup(merged, { "skyrim.esm", 1 })));

		const auto bom = G::ParseListText("\xEF\xBB\xBF[InteriorCells]\r\nSkyrim.esm|0165A6 = 1\r\n", "user");
		Check(bom.values.size() == 1 && G::Lookup(bom.values, k) == 1 && bom.warnings.empty(),
			"interior gate: a user file saved with a UTF-8 BOM still reads its first section",
			std::format("{} entries, Skyrim.esm|0165A6 {}, {} warnings", bom.values.size(), G::Lookup(bom.values, k), bom.warnings.size()));

		// the merge Settings::ParseFile calls: shipped text first, user text second
		const std::string_view shippedOn = "[InteriorCells]\nSkyrim.esm|0165A6 = 1\nDragonborn.esm|024D9D = 1\n", userOff = "[InteriorCells]\nSkyrim.esm|0165A6 = 0\nbad line\n";
		const auto             built = G::BuildList(shippedOn, userOff);
		const auto             swapped = G::BuildList(userOff, shippedOn);
		const auto             alone = G::BuildList(shippedOn, "");
		const bool builtOk = G::Lookup(built.cells, k) == 0 && G::Lookup(built.cells, { "dragonborn.esm", 0x024D9D }) == 1 && built.warnings.size() == 1 &&
		                     built.warnings.front().find("GroundFog.ini") != std::string::npos && G::Lookup(swapped.cells, k) == 1 && G::Lookup(alone.cells, k) == 1 &&
		                     alone.warnings.empty();
		Check(builtOk, "interior gate: Settings' list step (BuildList): the user's = 0 beats the shipped = 1, the argument order matters, warnings name the file",
			std::format("shipped 1 + user 0 -> {}; the same texts swapped -> {}; shipped alone -> {}; warnings {} ({})", G::Lookup(built.cells, k), G::Lookup(swapped.cells, k),
				G::Lookup(alone.cells, k), built.warnings.size(), built.warnings.empty() ? "" : built.warnings.front()));

		const auto refused = G::ParseListText("[InteriorCells]\nWhiterunUnderforge = 1\nSkyrim.esm|WhiterunUnderforge = 1\nSkyrim.esm|10165A6 = 1\n"
											  "Skyrim.esm|FE123800 = 1\n|0165A6 = 1\nSkyrim.esm| = 1\nSkyrim.esm|0165A6 = 2\nSkyrim.esm|0165A7 = true\n"
											  "Skyrim.esm|0165A8\nLight.esp|0x800 = 1\n",
			"user");
		const bool refusedOk = refused.values.size() == 1 && refused.warnings.size() == 9 && G::Lookup(refused.values, { "light.esp", 0x800 }) == 1;
		const bool lightOk = G::CheckAgainstFile(0xFFF, true, true) == G::FileCheck::kOk && G::CheckAgainstFile(0x1000, true, true) == G::FileCheck::kOverLight &&
		                     G::CheckAgainstFile(0x1000, true, false) == G::FileCheck::kOk && G::CheckAgainstFile(0x800, false, true) == G::FileCheck::kNotLoaded;
		std::string all;
		for (const auto& w : refused.warnings) all += (all.empty() ? "" : " | ") + w;
		Check(refusedOk && lightOk,
			"interior gate: refused, one warning each: no '|', an editor id, 7 and 8 hex digits, no plugin, no id, value 2 and true, no value; a light plugin over FFF "
			"at data load",
			std::format("{} kept, {} warnings (9 expected); light FFF / 1000 / full 1000 / not loaded: {} {} {} {}; {}", refused.values.size(), refused.warnings.size(),
				static_cast<int>(G::CheckAgainstFile(0xFFF, true, true)), static_cast<int>(G::CheckAgainstFile(0x1000, true, true)),
				static_cast<int>(G::CheckAgainstFile(0x1000, true, false)), static_cast<int>(G::CheckAgainstFile(0x800, false, true)), all));
	}

	// The shipped ini sets ResidentialFog = 1 and Enable = 0; the user's file over it with no ResidentialFog line keeps 1
	// (Settings::ParseFile reads the shipped ini first), and the default for no line at all is 1 too.
	std::string ShippedValue(std::string_view a_section, std::string_view a_key)
	{
		const std::string text(reinterpret_cast<const char*>(kDefaultIni), sizeof(kDefaultIni));
		std::string       section, value;
		std::size_t       start = 0;
		while (start <= text.size()) {
			auto cut = text.find('\n', start);
			if (cut == std::string::npos) cut = text.size();
			std::string_view line(text.data() + start, cut - start);
			start = cut + 1;
			if (const auto c = line.find_first_of(";#"); c != std::string_view::npos) line = line.substr(0, c);
			line = G::TrimView(line);
			if (line.empty()) continue;
			if (line.front() == '[' && line.back() == ']') {
				section = G::LowerAscii(G::TrimView(line.substr(1, line.size() - 2)));
				continue;
			}
			const auto eq = line.find('=');
			if (eq != std::string_view::npos && section == G::LowerAscii(a_section) && G::LowerAscii(G::TrimView(line.substr(0, eq))) == G::LowerAscii(a_key)) {
				value = std::string(G::TrimView(line.substr(eq + 1)));
			}
		}
		return value;
	}

	void TestResidentialFog()
	{
		const auto fog = ShippedValue("Interior", "ResidentialFog"), enable = ShippedValue("Interior", "Enable");
		auto       house = House();
		const auto allowedOn = D(house);
		house.residentialFog = false;
		const auto allowedOff = D(house);
		auto       dark = Own({ "LocTypeHouse" });
		dark.residentialFog = false;
		const auto ruleOff = D(dark);
		auto       listed = House();
		listed.residentialFog = false;
		listed.listed = 1;
		const auto listOn = D(listed);
		auto       dungeon = Own({ "LocTypeDungeon" });
		dungeon.residentialFog = false;
		const auto dunOn = D(dungeon);
		const bool ok = fog == "1" && enable == "0" && G::kResidentialFogDefault && G::Input{}.residentialFog && allowedOn.state == G::State::kOn &&
		                allowedOff.state == G::State::kOff && allowedOff.tag == "res:A10:switch-off" && ruleOff.tag == "res:1" && listOn.tag == "list-on" &&
		                dunOn.tag == "dungeon:LocTypeDungeon" && dunOn.state == G::State::kOn;
		Check(ok, "interior gate: ResidentialFog is 1 when no line sets it; 0 turns rule-allowed cells off (:switch-off), not list-on or dungeon cells",
			std::format("shipped ResidentialFog '{}' Enable '{}', default {}; allowed {} -> with 0 {}; rule-off with 0 {}; listed with 0 {}; dungeon with 0 {}", fog, enable,
				G::kResidentialFogDefault, Text(allowedOn), Text(allowedOff), Text(ruleOff), Text(listOn), Text(dunOn)));
	}

	void TestScopes()
	{
		auto underDungeon = Own({ "LocTypeHouse" });   // no light: line 1
		underDungeon.directParent = { { "LocTypeDungeon" }, true };
		underDungeon.chain.push_back(underDungeon.directParent);
		const auto houseOff = D(underDungeon);
		auto       civicDun = Own({ "LocTypeCastle", "LocTypeMilitaryFort" });
		const auto civic = D(civicDun);
		auto       civicOnly = Own({ "LocTypeCastle" });
		const bool civicNeeds = G::NeedsSignals(civicOnly) && !G::NeedsSignals(civicDun);
		const bool ok = houseOff.tag == "res:1" && houseOff.state == G::State::kOff && civic.tag == "dungeon:LocTypeMilitaryFort" && civic.kind == G::Kind::kFortCellar &&
		                civicNeeds;
		Check(ok, "interior gate: a residential cell the rule turns off stays off under a dungeon parent; civic + dungeon keywords go to step 3",
			std::format("house under a dungeon {}; castle + military fort {}; signals read for a castle {} / castle + fort {}", Text(houseOff), Text(civic),
				G::NeedsSignals(civicOnly), G::NeedsSignals(civicDun)));
	}

	struct TestLoc
	{
		std::uint32_t            id;
		std::vector<std::string> keywords;
		const TestLoc*           parent{ nullptr };
	};

	G::Input FromWalk(const TestLoc* a_own)
	{
		G::Input in;
		for (const auto* l : G::Walk(a_own, [](const TestLoc* a_l) { return a_l->id; }, [](const TestLoc* a_l) { return a_l->parent; })) in.chain.push_back({ l->keywords, true });
		return in;
	}

	void TestWalk()
	{
		// nearest first: own (none) -> mine -> crypt
		TestLoc crypt{ 3, { "LocTypeDraugrCrypt" } }, mine{ 2, { "LocTypeMine" }, &crypt }, own{ 1, { "LocTypeHabitation" }, &mine };
		const auto near = D(FromWalk(&own));
		// a chain of 10: the dungeon keyword on parent 8 is found, on parent 9 not
		std::vector<TestLoc> deep(10);
		for (std::uint32_t i = 0; i < 10; ++i) deep[i] = { 100 + i, { "LocTypeHabitation" }, i + 1 < 10 ? &deep[i + 1] : nullptr };
		deep[9].keywords = { "LocTypeDungeon" };
		const auto at9 = D(FromWalk(&deep[0]));
		const auto walked9 = FromWalk(&deep[0]).chain.size();
		deep[8].keywords = { "LocTypeDungeon" };
		const auto at8 = D(FromWalk(&deep[0]));
		// a loop: own -> a -> b -> a ...; walked once each, then off; with a dungeon keyword on b it is found
		TestLoc b{ 12, { "LocTypeHabitation" } }, a{ 11, { "LocTypeHabitation" }, &b }, looped{ 10, { "LocTypeHabitation" }, &a };
		b.parent = &a;
		const auto loopWalk = FromWalk(&looped).chain.size();
		const auto loopNone = D(FromWalk(&looped));
		b.keywords = { "LocTypeFalmerHive" };
		const auto loopFound = D(FromWalk(&looped));
		const bool ok = near.tag == "parent:LocTypeMine" && near.kind == G::Kind::kMine && walked9 == 9 && at9.tag == "none" && at8.tag == "parent:LocTypeDungeon" &&
		                loopWalk == 3 && loopNone.tag == "none" && loopFound.tag == "parent:LocTypeFalmerHive" && loopFound.kind == G::Kind::kHive;
		Check(ok, "interior gate: the parent walk goes nearest first, at most 8 parents, and stops at a location already seen",
			std::format("under a mine under a crypt {}; chain of 10: {} walked, keyword on parent 9 {}, on parent 8 {}; loop: {} walked, {}, hive on the loop {}", Text(near),
				walked9, Text(at9), Text(at8), loopWalk, Text(loopNone), Text(loopFound)));
	}

	void TestKinds()
	{
		// the table is ResidentialRule::kDungeon split: every keyword once, nothing else
		bool        split = std::size(G::kKindKeywords) == std::size(R::kDungeon);
		std::string missing;
		for (const auto k : R::kDungeon) {
			int n = 0;
			for (const auto& e : G::kKindKeywords) n += e.keyword == k;
			if (n != 1) {
				split = false;
				missing += std::format(" {}x{}", k, n);
			}
		}
		std::string table;
		for (int kind = 0; kind <= static_cast<int>(G::Kind::kDungeon); ++kind) {
			int n = 0;
			for (const auto& e : G::kKindKeywords) n += static_cast<int>(e.kind) == kind;
			table += std::format("{}{} {}", table.empty() ? "" : ", ", G::KindText(static_cast<G::Kind>(kind)), n);
		}
		const auto priority = D(Own({ "LocTypeDungeon", "LocTypeMine", "LocTypeMilitaryFort", "LocTypeDraugrCrypt" }));
		auto       nearer = Own({ "LocTypeDungeon" });
		nearer.chain.push_back({ { "LocTypeDraugrCrypt" }, true });
		const auto nearWins = D(nearer);
		auto       resUnder = House();
		resUnder.chain.push_back({ { "LocTypeFalmerHive" }, true });
		const auto resKind = D(resUnder);
		const auto resPlain = D(House());
		const auto hive = D(Own({ "LocTypeBanditCamp", "LocTypeFalmerHive" }));
		const bool ok = split && priority.tag == "dungeon:LocTypeDraugrCrypt" && priority.kind == G::Kind::kCrypt && nearWins.kind == G::Kind::kDungeon &&
		                resKind.kind == G::Kind::kHive && resPlain.kind == G::Kind::kResidential && hive.kind == G::Kind::kHive;
		Check(ok, "interior gate: kinds: the keyword table splits kDungeon exactly; priority within one location, a nearer location wins",
			std::format("table {} ({} keywords{}{}); crypt+mine+fort+dungeon {}; dungeon over a crypt parent {}; allowed house under a hive {}; allowed house {}; bandit "
						"camp + hive {}",
				split ? "complete" : "WRONG", std::size(G::kKindKeywords), missing.empty() ? "" : ";", missing, Text(priority), Text(nearWins), Text(resKind),
				Text(resPlain), Text(hive)) + "; per kind: " + table);
	}

	void TestUnread()
	{
		auto vendors = House();
		vendors.unread = "vendors";
		const auto rVendors = D(vendors);
		auto       location = House();
		location.chain.front().readable = false;
		const auto rLocation = D(location);
		auto       parentLoc = House();
		parentLoc.directParent.readable = false;
		const auto rParent = D(parentLoc);
		auto       listed = House();
		listed.unread = "base";
		listed.listed = 1;
		const auto rListed = D(listed);
		auto       dungeon = Own({ "LocTypeDungeon" });
		dungeon.unread = "base";   // not read for a dungeon: step 2 does not run
		const auto rDungeon = D(dungeon);
		const bool ok = rVendors.tag == "res:unread:vendors" && rVendors.state == G::State::kOff && rLocation.tag == "unread:location" &&
		                rLocation.state == G::State::kOff && rParent.tag == "res:unread:parent" && rParent.state == G::State::kOff && rListed.tag == "list-on" &&
		                rDungeon.tag == "dungeon:LocTypeDungeon" && !G::NeedsSignals(location) && !G::NeedsSignals(parentLoc);
		Check(ok, "interior gate: a signal that could not be read decides off (res:unread:<signal>), never zeros to the rule",
			std::format("vendor index {}; own location {}; parent location {}; listed {}; dungeon {}", Text(rVendors), Text(rLocation), Text(rParent), Text(rListed),
				Text(rDungeon)));
	}

	// Each step blocks only on what it reads (code review of caff8ba). The direct parent is read twice in the plugin (chain[1] and
	// directParent), so "unreadable direct parent" sets both.
	void TestReadable()
	{
		auto dunParent = Own({ "LocTypeDungeon" });
		dunParent.chain.push_back({ { "LocTypeHabitation" }, false });
		dunParent.directParent = { {}, false };
		const auto rDunParent = D(dunParent);
		auto       houseFar = House();
		houseFar.directParent = { { "LocTypeHabitation" }, true };
		houseFar.chain.push_back(houseFar.directParent);
		houseFar.chain.push_back({ { "LocTypeDraugrCrypt" }, false });   // a partial read: its keywords must not give the kind
		const auto rHouseFar = D(houseFar);
		auto       mineFar = Own({ "LocTypeHabitation" });
		mineFar.directParent = { { "LocTypeMine" }, true };
		mineFar.chain.push_back(mineFar.directParent);
		mineFar.chain.push_back({ {}, false });
		const auto rMineFar = D(mineFar);
		auto       farFirst = Own({ "LocTypeHabitation" });
		farFirst.directParent = { {}, false };
		farFirst.chain.push_back(farFirst.directParent);
		farFirst.chain.push_back({ { "LocTypeMine" }, true });
		const auto rFarFirst = D(farFirst);
		auto       ownGone = Own({ "LocTypeDungeon" });
		ownGone.chain.front().readable = false;
		const auto rOwnGone = D(ownGone);
		auto       resDunOff = Own({ "LocTypeHouse", "LocTypeDraugrCrypt" });   // no light: line 1
		const auto rResDunOff = D(resDunOff);
		auto       resDunOn = resDunOff;
		resDunOn.signals.lights = 2;   // A10
		const auto rResDunOn = D(resDunOn);
		const bool ok = rDunParent.state == G::State::kOn && rDunParent.tag == "dungeon:LocTypeDungeon" && rDunParent.kind == G::Kind::kDungeon &&
		                rHouseFar.state == G::State::kOn && rHouseFar.tag == "res:A10" && rHouseFar.kind == G::Kind::kResidential && rMineFar.state == G::State::kOn &&
		                rMineFar.tag == "parent:LocTypeMine" && rMineFar.kind == G::Kind::kMine && rFarFirst.state == G::State::kOff &&
		                rFarFirst.tag == "unread:location" && rOwnGone.state == G::State::kOff && rOwnGone.tag == "unread:location" &&
		                RR_Scope(resDunOff) == "residential+dungeon" && rResDunOff.state == G::State::kOff && rResDunOff.tag == "res:1" &&
		                rResDunOn.state == G::State::kOn && rResDunOn.tag == "res:A10" && rResDunOn.kind == G::Kind::kCrypt;
		Check(ok,
			"interior gate: readability blocks only what a step reads (unreadable direct parent under a dungeon, unreadable farther parents after a hit or under a "
			"house; an unreadable location met first or the own one is off unread:location); house + crypt own: rule-off stays off, rule-on is kind crypt",
			std::format("dungeon, parent unreadable {}; house, parent 2 unreadable {}; habitation under a mine, parent 2 unreadable {}; habitation, unreadable parent "
						"before a mine {}; own unreadable {}; house + crypt ({}) no light {}, lit {}",
				Text(rDunParent), Text(rHouseFar), Text(rMineFar), Text(rFarFirst), Text(rOwnGone), RR_Scope(resDunOff), Text(rResDunOff), Text(rResDunOn)));
	}

	// Literal expectations only (TESForm::GetLocalFormID's arithmetic worked out by hand for each case): the defining file comes
	// first and fixes the key whatever overrides it; a light plugin's local id is the low 12 bits.
	void TestKeys()
	{
		const G::FileInfo skyrim{ "Skyrim.esm", false, 0x00, 0 }, dragonborn{ "Dragonborn.esm", false, 0x04, 0 }, light{ "MyLight.esp", true, 0xFE, 0x012 },
			patch{ "SomePatch.esp", false, 0x2A, 0 }, lightPatch{ "OtherLight.esp", true, 0xFE, 0x0A7 }, full{ "Some.esp", false, 0x05, 0 };
		const G::FileInfo skyOver[] = { skyrim, patch }, dbOver[] = { dragonborn, patch }, lightOver[] = { light, lightPatch, patch }, onlyFull[] = { full };
		const auto        kSky = G::KeyOf(0x000165A6, skyOver);
		const auto        kDb = G::KeyOf(0x04024D9D, dbOver);
		const auto        kLight = G::KeyOf(0xFE012ABC, lightOver);
		const auto        kFull = G::KeyOf(0x05001234, onlyFull);
		const auto        kNone = G::KeyOf(0xFF000123, {});
		const bool        ok = kSky && kSky->plugin == "skyrim.esm" && kSky->local == 0x0165A6 && kDb && kDb->plugin == "dragonborn.esm" && kDb->local == 0x024D9D &&
		                kLight && kLight->plugin == "mylight.esp" && kLight->local == 0xABC && kFull && kFull->plugin == "some.esp" && kFull->local == 0x001234 && !kNone;
		auto text = [](const std::optional<G::CellKey>& a_k) { return a_k ? std::format("{}|{:06X}", a_k->plugin, a_k->local) : std::string("no key"); };
		Check(ok,
			"interior gate: the runtime key is the defining file's name and its local id (Skyrim and Dragonborn (index 04) overridden by a patch, a light plugin "
			"(FE, small index 012) overridden by two, a full plugin at 05; no file: no key)",
			std::format("Skyrim 000165A6 + patch -> {}; Dragonborn 04024D9D + patch -> {}; light FE012ABC + 2 overrides -> {}; Some.esp 05001234 -> {}; no file -> {}",
				text(kSky), text(kDb), text(kLight), text(kFull), text(kNone)));

		// light detection and the list's file check: ESL flag or compile index FE; entries over FFF of a light plugin are removed
		struct FileState
		{
			bool loaded, light;
		};
		const std::map<std::string, FileState> files = { { "light.esp", { true, G::IsLightFile(true, 0xFE) } }, { "byindex.esp", { true, G::IsLightFile(false, 0xFE) } },
			{ "full.esp", { true, G::IsLightFile(false, 0x05) } } };
		auto fileOf = [&files](const std::string& a_plugin) {
			const auto it = files.find(a_plugin);
			return it == files.end() ? std::pair{ false, false } : std::pair{ it->second.loaded, it->second.light };
		};
		const G::CellList list = { { { "light.esp", 0x1000 }, 1 }, { { "light.esp", 0x800 }, 1 }, { { "byindex.esp", 0x1000 }, 1 }, { { "full.esp", 0x1000 }, 1 },
			{ { "missing.esp", 0x1000 }, 1 } };
		const auto kept = G::KeepUsable(list, fileOf);
		const bool keptOk = kept.size() == 3 && G::Lookup(kept, { "light.esp", 0x1000 }) == -1 && G::Lookup(kept, { "byindex.esp", 0x1000 }) == -1 &&
		                    G::Lookup(kept, { "light.esp", 0x800 }) == 1 && G::Lookup(kept, { "full.esp", 0x1000 }) == 1 && G::Lookup(kept, { "missing.esp", 0x1000 }) == 1;
		const bool lightOk = G::IsLightFile(false, 0xFE) && G::IsLightFile(true, 0x03) && !G::IsLightFile(false, 0x05);
		const auto t1 = G::KeyText("light.esp", 0xA, true), t2 = G::KeyText("full.esp", 0xA, false);
		std::string keptText;
		for (const auto& [k, v] : kept) keptText += std::format("{}{}|{:X}", keptText.empty() ? "" : ", ", k.plugin, k.local);
		Check(keptOk && lightOk && t1 == "light.esp|00A" && t2 == "full.esp|00000A",
			"interior gate: a light plugin (ESL flag, or compile index FE alone) refuses ids over FFF and those entries leave the live list; log keys 3 / 6 digits",
			std::format("kept {} of 5 ({}); light by index {}, by flag {}, full {}; key text {} / {}", kept.size(), keptText, G::IsLightFile(false, 0xFE),
				G::IsLightFile(true, 0x03), G::IsLightFile(false, 0x05), t1, t2));
	}

	void TestLogLine()
	{
		G::Result on{ G::State::kOn, "list-on", G::Kind::kResidential }, off{ G::State::kOff, "res:2", G::Kind::kDungeon }, pending{ G::State::kPending, "not-ready", G::Kind::kDungeon };
		const auto a = G::LogLine("Skyrim.esm", 0x0165A6, false, true, "WhiterunUnderforge", on);
		const auto b = G::LogLine("MyLight.esp", 0xA, true, true, "", off);
		const auto c = G::LogLine("", 0xFF000801, false, false, "", pending);
		const bool ok = a == "[Indoor] gate Skyrim.esm|0165A6 WhiterunUnderforge: on list-on kind residential" && b == "[Indoor] gate MyLight.esp|00A -: off res:2 kind -" &&
		                c == "[Indoor] gate -|FF000801 -: pending not-ready kind -";
		Check(ok, "interior gate: the log line (6 hex digits, 3 for a light plugin, '-' for no editor id)", a + " | " + b + " | " + c);
	}

	// The tick state InteriorGate::Tick drives (GateRule::Step and Record), tick by tick.
	struct Sim
	{
		G::Track    t;
		std::string log;      // what the gate would log: P (pending), W (warning), D (dropped), and each logged decision as tag[note]
		std::string stamps;   // the same with the tick of each: P@5 W@905 res:A10@995 (no D)

		G::Action Tick(std::uint32_t a_cell, bool a_ready, std::uint64_t a_tick, const G::Result& a_r, bool a_reload = false, bool a_reset = false,
			bool a_interior = true)
		{
			const auto out = G::Step(t, { a_cell, a_cell != 0 && a_interior, a_ready, a_reload, a_reset, a_tick });
			if (out.dropped) log += "D ";
			if (out.action == G::Action::kPending) {
				log += "P ";
				stamps += std::format("P@{} ", a_tick);
			}
			if (out.action == G::Action::kDecide || out.action == G::Action::kReload || out.action == G::Action::kRecheck) {
				if (const auto note = G::Record(t, out.action, a_r, a_tick)) {
					log += std::format("{}[{}] ", a_r.tag, *note);
					stamps += std::format("{}@{} ", a_r.tag, a_tick);
				}
			}
			if (out.warn) {
				log += "W ";
				stamps += std::format("W@{} ", a_tick);
			}
			return out.action;
		}
	};

	void TestTick()
	{
		const G::Result on{ G::State::kOn, "res:A10", G::Kind::kResidential }, off{ G::State::kOff, "res:off", G::Kind::kDungeon },
			other{ G::State::kOn, "list-on", G::Kind::kDungeon };
		constexpr std::uint32_t kA = 0x1000, kB = 0x2000;

		// enter ready at tick 100: decided at once; the recheck at 400 runs once (different result: logged with its note)
		Sim         recheck;
		int         rechecks = 0;
		std::string when;
		for (std::uint64_t tick = 100; tick <= 2000; ++tick) {
			const auto a = recheck.Tick(kA, true, tick, tick < 400 ? on : off);
			if (a == G::Action::kRecheck) {
				++rechecks;
				when += std::format("{} ", tick);
			}
		}
		Sim same;   // equal at the recheck: nothing logged
		for (std::uint64_t tick = 100; tick <= 500; ++tick) same.Tick(kA, true, tick, on);
		Sim late;   // first decided at 300 ticks or later: no recheck
		int lateRechecks = 0;
		for (std::uint64_t tick = 100; tick <= 1500; ++tick) lateRechecks += late.Tick(kA, tick >= 450, tick, on) == G::Action::kRecheck;
		Sim waitRecheck;   // unready at the recheck tick: waits for the cell at the retry interval
		std::string waitWhen;
		for (std::uint64_t tick = 100; tick <= 600; ++tick) {
			if (waitRecheck.Tick(kA, tick < 395 || tick > 455, tick, tick < 300 ? on : off) == G::Action::kRecheck) waitWhen += std::format("{} ", tick);
		}
		Check(rechecks == 1 && when == "400 " && recheck.log == "res:A10[] res:off[ (recheck at 300 ticks)] " && same.log == "res:A10[] " && lateRechecks == 0 &&
		          late.log == "P res:A10[] " && waitWhen == "460 " && waitRecheck.log == "res:A10[] res:off[ (recheck at 300 ticks)] ",
			"interior gate: the recheck 300 ticks after entry runs once, logs only a changed result, not after a first decision at 300+, waits for a ready cell",
			std::format("rechecks {} at {}| log '{}'; equal '{}'; ready from 350 ticks: {} rechecks, log '{}'; unready at 395..455: recheck at {}| log '{}'", rechecks,
				when, recheck.log, same.log, lateRechecks, late.log, waitWhen, waitRecheck.log));

		// a reload on a decided cell re-decides: a change is logged with its note, no change logs nothing
		Sim reload;
		reload.Tick(kA, true, 10, on);
		const auto rSame = reload.Tick(kA, true, 11, on, true);
		const auto rChange = reload.Tick(kA, true, 12, off, true);
		const bool reloadOk = rSame == G::Action::kReload && rChange == G::Action::kReload && reload.log == "res:A10[] res:off[ (settings reloaded)] ";
		// a reload while unready: pending (waits from the reload), then decided when ready; logged after the pending line
		Sim unready;
		unready.Tick(kA, true, 10, on);
		const auto u1 = unready.Tick(kA, false, 20, on, true);
		const auto u2 = unready.Tick(kA, true, 35, on);   // not a retry tick (20 + 30 = 50)
		const auto u3 = unready.Tick(kA, true, 50, on);
		const auto u4 = unready.Tick(kA, true, 80, on);
		const bool unreadyOk = u1 == G::Action::kPending && u2 == G::Action::kNothing && u3 == G::Action::kDecide && u4 == G::Action::kNothing && unready.t.decided &&
		                       unready.log == "res:A10[] P res:A10[ (settings reloaded)] ";
		Check(reloadOk && unreadyOk, "interior gate: a reload re-decides a decided cell (logged only when changed); a reload meeting an unready cell waits, then decides",
			std::format("reload: {} {}, log '{}'; reload while unready: {} {} {} {}, log '{}'", static_cast<int>(rSame), static_cast<int>(rChange), reload.log,
				static_cast<int>(u1), static_cast<int>(u2), static_cast<int>(u3), static_cast<int>(u4), unready.log));

		// a reset makes the same cell decide again; a cell change drops the state and decides the new cell
		Sim reset;
		reset.Tick(kA, true, 10, on);
		const auto r1 = reset.Tick(kA, true, 11, on);
		const auto r2 = reset.Tick(kA, true, 12, on, false, true);
		Sim change;
		change.Tick(kA, true, 10, on);
		const auto c1 = change.Tick(kB, true, 11, other);
		const bool onB = change.t.id == kB && change.t.decided;
		const auto c2 = change.Tick(0, false, 12, other);
		const bool outside = !change.t.interior && !change.t.decided;
		const auto c3 = change.Tick(kA, true, 13, on);
		const bool resetOk = r1 == G::Action::kNothing && r2 == G::Action::kDecide && reset.log == "res:A10[] D res:A10[] ";
		const bool changeOk = c1 == G::Action::kDecide && onB && c2 == G::Action::kNothing && outside && c3 == G::Action::kDecide &&
		                      change.log == "res:A10[] D list-on[] D res:A10[] ";
		// unready at entry: one pending line, one warning at 900 ticks, decided when ready (at a retry tick)
		Sim wait;
		for (std::uint64_t tick = 0; tick <= 1000; ++tick) wait.Tick(kA, tick >= 975, tick + 5, on);
		Check(resetOk && changeOk && wait.log == "P W res:A10[] " && wait.stamps == "P@5 W@905 res:A10@995 ",
			"interior gate: a reset decides the same cell again; a cell change drops; an unready cell logs pending once, warns once at 900, decides when ready",
			std::format("reset: {} then {}, log '{}'; change: {} {} {}, log '{}'; unready 975 ticks: log '{}' ({})", static_cast<int>(r1), static_cast<int>(r2),
				reset.log, static_cast<int>(c1), static_cast<int>(c2), static_cast<int>(c3), change.log, wait.log, wait.stamps));

		// round 2 (review of bf55bea): the edges of reload, recheck and outdoor cells
		// a reload meeting an unready decided cell restarts the wait: pending at the reload, the warning 900 ticks after it
		Sim rewait;
		for (std::uint64_t tick = 0; tick <= 1200; ++tick) rewait.Tick(kA, tick == 0 || tick >= 1050, tick, on, tick == 100);
		// a late reload (300+ ticks after entry, before the recheck could run) counts as the recheck
		Sim lateReload;
		int lateReloadRechecks = 0;
		G::Action at345 = G::Action::kNothing;
		for (std::uint64_t tick = 0; tick <= 1000; ++tick) {
			const auto a = lateReload.Tick(kA, tick < 290 || tick > 340, tick, on, tick == 345);
			if (tick == 345) at345 = a;
			lateReloadRechecks += a == G::Action::kRecheck;
		}
		// a reload while undecided changes nothing: the cell decides at its own retry slot, without the reload note
		Sim undecided;
		G::Action at40 = G::Action::kNothing;
		for (std::uint64_t tick = 0; tick <= 100; ++tick) {
			const auto a = undecided.Tick(kA, tick >= 50, tick, on, tick == 40);
			if (tick == 40) at40 = a;
		}
		// a reload on the recheck's tick: the reload runs, it counts as the recheck
		Sim both;
		int bothRechecks = 0;
		G::Action at300 = G::Action::kNothing;
		for (std::uint64_t tick = 0; tick <= 1000; ++tick) {
			const auto a = both.Tick(kA, true, tick, tick < 300 ? on : off, tick == 300);
			if (tick == 300) at300 = a;
			bothRechecks += a == G::Action::kRecheck;
		}
		// inside -> an outdoor cell (an id, not interior) -> inside: dropped, nothing outside, decided again
		Sim outdoor;
		int outsideActions = 0;
		outdoor.Tick(kA, true, 10, on);
		for (std::uint64_t tick = 11; tick <= 50; ++tick) outsideActions += outdoor.Tick(0x3000, false, tick, other, false, false, false) != G::Action::kNothing;
		const auto reenter = outdoor.Tick(kA, true, 51, on);
		// a first decision exactly 300 ticks after entry: no recheck
		Sim boundary;
		int boundaryRechecks = 0;
		for (std::uint64_t tick = 100; tick <= 2000; ++tick) boundaryRechecks += boundary.Tick(kA, tick >= 400, tick, on) == G::Action::kRecheck;
		const bool ok = rewait.stamps == "res:A10@0 P@100 W@1000 res:A10@1060 " && rewait.log == "res:A10[] P W res:A10[ (settings reloaded)] " &&
		                at345 == G::Action::kReload && lateReloadRechecks == 0 && at40 == G::Action::kNothing && undecided.log == "P res:A10[] " &&
		                undecided.stamps == "P@0 res:A10@60 " && at300 == G::Action::kReload && bothRechecks == 0 &&
		                both.log == "res:A10[] res:off[ (settings reloaded)] " && outsideActions == 0 && reenter == G::Action::kDecide &&
		                outdoor.log == "res:A10[] D res:A10[] " && boundaryRechecks == 0 && boundary.stamps == "P@100 res:A10@400 ";
		Check(ok,
			"interior gate: tick edges: an unready reload restarts the wait (warning 900 after it); a late reload or one on the recheck's tick counts as the recheck; a "
			"reload while undecided changes nothing; an outdoor cell drops and does nothing; a first decision at exactly 300 ticks is not rechecked",
			std::format("unready reload '{}'; late reload {} then {} rechecks; reload while undecided {}, '{}'; reload on tick 300 {}, {} rechecks, '{}'; outdoor: {} "
						"actions, re-entry {}, '{}'; decided at 300: {} rechecks, '{}'",
				rewait.stamps, static_cast<int>(at345), lateReloadRechecks, static_cast<int>(at40), undecided.stamps, static_cast<int>(at300), bothRechecks, both.log,
				outsideActions, static_cast<int>(reenter), outdoor.log, boundaryRechecks, boundary.stamps));
	}

	// The reload test TakeConfig uses (GateRule::CompareConfig).
	void TestConfigChange()
	{
		const G::CellList a = { { { "skyrim.esm", 0x165A6 }, 1 } }, b = { { { "skyrim.esm", 0x165A6 }, 0 } };
		const auto        equal = G::CompareConfig(a, true, true, a, true, a);
		const auto        fogOnly = G::CompareConfig(a, false, true, a, true, a);
		const auto        list = G::CompareConfig(b, true, true, a, true, a);
		const auto        firstSame = G::CompareConfig(a, true, false, {}, false, a);
		const auto        firstOther = G::CompareConfig(b, true, false, {}, false, a);
		auto text = [](const G::ConfigChange& a_c) { return std::format("{}{}{}", a_c.changed ? "C" : "-", a_c.listChanged ? "L" : "-", a_c.logList ? "G" : "-"); };
		const bool ok = !equal.changed && !equal.listChanged && !equal.logList && fogOnly.changed && !fogOnly.listChanged && !fogOnly.logList && list.changed &&
		                list.listChanged && list.logList && !firstSame.changed && firstSame.listChanged && !firstSame.logList && !firstOther.changed &&
		                firstOther.listChanged && firstOther.logList;
		Check(ok,
			"interior gate: a reload as TakeConfig sees it: equal = no change; ResidentialFog alone = change, list not checked; a list change is checked and logged; the "
			"first take is no change, logged only when its list differs from the one Register logged",
			std::format("changed/list/log: equal {}, ResidentialFog {}, list {}, first take of Register's list {}, first take of another list {}", text(equal),
				text(fogOnly), text(list), text(firstSame), text(firstOther)));
	}

	// The kind walk stops at the first unreadable location (code review round 2).
	void TestKindStops()
	{
		auto ownGone = Own({ "LocTypeHouse" });
		ownGone.chain.front().readable = false;
		ownGone.listed = 1;
		const auto rOwnGone = D(ownGone);
		auto       farCrypt = House();
		farCrypt.listed = 1;
		farCrypt.chain.push_back({ { "LocTypeHabitation" }, false });
		farCrypt.chain.push_back({ { "LocTypeDraugrCrypt" }, true });
		const auto rFarCrypt = D(farCrypt);
		const bool ok = rOwnGone.tag == "list-on" && rOwnGone.kind == G::Kind::kDungeon && rFarCrypt.tag == "list-on" && rFarCrypt.kind == G::Kind::kResidential;
		Check(ok,
			"interior gate: the kind walk stops at the first unreadable location: a listed cell whose own house location is unreadable is kind dungeon; a listed house "
			"with an unreadable parent under a crypt is residential, not crypt",
			std::format("own house unreadable {}; house, unreadable parent, crypt beyond {}", Text(rOwnGone), Text(rFarCrypt)));
	}

	void TestNeedsSignals()
	{
		Check(g_needsWrong.empty() && g_decided >= 40, "interior gate: for every input above, NeedsSignals is true exactly when the decision is a res: tag from the rule or read signals",
			std::format("{} inputs, wrong: {}", g_decided, g_needsWrong.empty() ? "none" : g_needsWrong));
	}
}

int RunGateChecks()
{
	g_fail = 0;
	TestOrder();
	TestListWins();
	TestNoSky();
	TestListParse();
	TestResidentialFog();
	TestScopes();
	TestWalk();
	TestKinds();
	TestUnread();
	TestReadable();
	TestKeys();
	TestLogLine();
	TestKindStops();
	TestTick();
	TestConfigChange();
	TestNeedsSignals();
	return g_fail;
}
