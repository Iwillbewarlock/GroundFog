// Offline check of indoor preset kind classification and starting presets (DESIGN-indoor-1a-draw.md section 2):
//   1. VanillaLgtmTable.h integrity: strictly sorted keys, 100% lookup round-trip, out-of-range / non-vanilla rejection,
//      and representative vanilla cells across Skyrim.esm and Dragonborn.esm.
//   2. GateRule::KindOf priority: LocSet* -> static vanilla LGTM table / runtime LGTM fallback -> LocType* -> default.
//   3. User decision (2026-11-30): generic LocSetCave / LocSetRootCave yields to LocTypeMine / LocTypeFalmerHive on the
//      same or own location, while specific LocSets (LocSetCaveIce, LocSetDwarvenRuin) still win.
//   4. Lighting-mod immunity for vanilla cells (Lux template replacement ignored) and token-boundary safety for non-vanilla
//      mod cells (no false positives on 'Jasmine', 'Illuminate', 'Scavenger').
//   5. IndoorPresets.h numeric sanity for all 9 kinds and Style 1 / 2 / 3 (sRGB floorFloor bounds and fallback).

#include "GateRule.h"
#include "IndoorPresets.h"
#include "VanillaLgtmTable.h"

#include <cmath>
#include <cstdio>
#include <format>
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
	namespace VL = VanillaLgtm;
	namespace IP = IndoorPresets;

	G::Input Own(std::vector<std::string> a_own)
	{
		G::Input in;
		in.chain = { { std::move(a_own), true } };
		return in;
	}

	void TestVanillaTableIntegrity()
	{
		bool sorted = !VL::kEntries.empty();
		bool roundTrip = true;
		for (std::size_t i = 0; i < VL::kEntries.size(); ++i) {
			if (i > 0 && VL::kEntries[i - 1].key >= VL::kEntries[i].key) sorted = false;
			const std::uint8_t  pidx = static_cast<std::uint8_t>(VL::kEntries[i].key >> 24);
			const std::uint32_t local = VL::kEntries[i].key & 0x00FFFFFFu;
			if (pidx >= VL::kVanillaPlugins.size()) {
				roundTrip = false;
				continue;
			}
			const auto found = VL::LookupCell(VL::kVanillaPlugins[pidx], local);
			if (!found || *found != VL::kEntries[i].kind) roundTrip = false;
		}
		const bool rejectBad = !VL::LookupCell("skyrim.esm", 0x01000000u).has_value() && !VL::LookupCell("mymod.esp", 0x0371DEu).has_value() &&
		                       !VL::LookupCell("skyrim.esm", 0x000001u).has_value();

		// Representative vanilla cells (including 8 control-cell set + DLC)
		const auto bfb = VL::LookupCell("skyrim.esm", 0x0371DEu);         // BleakFallsBarrow01 -> crypt
		const auto ember = VL::LookupCell("skyrim.esm", 0x0B6BE6u);       // EmbershardMine01 -> mine
		const auto mzin = VL::LookupCell("skyrim.esm", 0x01523Du);        // Mzinchaleft01 -> dwemer
		const auto bleak = VL::LookupCell("skyrim.esm", 0x0152BAu);       // BleakcoastCave01 -> icecave
		const auto fort = VL::LookupCell("skyrim.esm", 0x01527Cu);        // FortGreymoor01 -> fortcellar
		const auto shimmer = VL::LookupCell("skyrim.esm", 0x01521Cu);     // ShimmermistCave01 -> hive
		const auto midden = VL::LookupCell("skyrim.esm", 0x02BCD7u);      // WinterholdCollegeMidden01 -> icecave
		const auto karstaag = VL::LookupCell("dragonborn.esm", 0x0142FBu); // DLC2CastleKarstaagRuins01 -> icecave
		const bool samplesOk = bfb == VL::PresetKind::kCrypt && ember == VL::PresetKind::kMine && mzin == VL::PresetKind::kDwemer &&
		                       bleak == VL::PresetKind::kIceCave && fort == VL::PresetKind::kFortCellar && shimmer == VL::PresetKind::kHive &&
		                       midden == VL::PresetKind::kIceCave && karstaag == VL::PresetKind::kIceCave;

		Check(sorted && roundTrip && rejectBad && samplesOk,
			"indoor kind: VanillaLgtmTable is strictly sorted, every entry round-trips, bad keys rejected, representative vanilla cells match",
			std::format("{} entries, sorted {}, roundTrip {}, rejectBad {}, samples {}", VL::kEntries.size(), sorted, roundTrip, rejectBad, samplesOk));
	}

	void TestLocSetAndMineHiveException()
	{
		// Specific LocSet wins over generic LocSetCave and LocTypeFalmerHive
		auto sightless = Own({ "LocSetCave", "LocSetCaveIce", "LocTypeDungeon", "LocTypeFalmerHive" });
		auto arkngthamz = Own({ "LocSetCave", "LocSetDwarvenRuin", "LocTypeDungeon", "LocTypeFalmerHive" });
		auto nordic = Own({ "LocSetNordicRuin", "LocTypeBanditCamp" });
		auto fort = Own({ "LocSetMilitaryFort", "LocTypeBanditCamp" });
		auto rootCave = Own({ "LocSetRootCave", "LocTypeBanditCamp" });
		auto plainCave = Own({ "LocSetCave", "LocTypeBanditCamp" });

		// Generic LocSetCave yields to LocTypeMine / LocTypeFalmerHive (user decision 2026-11-30)
		auto northwind = Own({ "LocTypeDungeon", "LocTypeMine", "LocSetCave" });
		auto shimmermist = Own({ "LocTypeDungeon", "LocTypeFalmerHive", "LocSetCave" });
		// SoljundsSinkhole shape: own has LocTypeMine (no LocSet), parent has LocSetCave
		auto soljund = Own({ "LocTypeDwelling", "LocTypeMine" });
		soljund.chain.push_back({ { "LocTypeDungeon", "LocTypeDraugrCrypt", "LocSetCave" }, true });
		soljund.listed = 1;
		// Parent LocSet still applies when own has no LocSet and no mine/hive override
		auto childUnderNordic = Own({ "LocTypeBanditCamp" });
		childUnderNordic.chain.push_back({ { "LocSetNordicRuin" }, true });
		// Unreadable parent stops LocSet walk (must not read past unreadable parent)
		auto stopAtUnread = Own({ "LocTypeDungeon" });
		stopAtUnread.chain.push_back({ {}, false });
		stopAtUnread.chain.push_back({ { "LocSetCaveIce" }, true });

		const auto rSight = G::Decide(sightless), rArk = G::Decide(arkngthamz), rNord = G::Decide(nordic), rFort = G::Decide(fort), rRoot = G::Decide(rootCave),
		           rPlain = G::Decide(plainCave), rNorth = G::Decide(northwind), rShim = G::Decide(shimmermist), rSol = G::Decide(soljund),
		           rChild = G::Decide(childUnderNordic), rStop = G::Decide(stopAtUnread);

		const bool ok = rSight.kind == G::Kind::kIceCave && rArk.kind == G::Kind::kDwemer && rNord.kind == G::Kind::kCrypt && rFort.kind == G::Kind::kFortCellar &&
		                rRoot.kind == G::Kind::kCave && rPlain.kind == G::Kind::kCave && rNorth.kind == G::Kind::kMine && rShim.kind == G::Kind::kHive &&
		                rSol.kind == G::Kind::kMine && rChild.kind == G::Kind::kCrypt && rStop.kind == G::Kind::kDungeon;

		Check(ok,
			"indoor kind: LocSet priority + mine/FalmerHive exception over generic LocSetCave + unreadable walk stop",
			std::format("Sightless {}, Arkngthamz {}, Nordic {}, Fort {}, RootCave {}, PlainCave {}, Northwind {}, Shimmermist {}, Soljund {}, ChildNordic {}, UnreadStop {}",
				G::KindText(rSight.kind), G::KindText(rArk.kind), G::KindText(rNord.kind), G::KindText(rFort.kind), G::KindText(rRoot.kind),
				G::KindText(rPlain.kind), G::KindText(rNorth.kind), G::KindText(rShim.kind), G::KindText(rSol.kind), G::KindText(rChild.kind),
				G::KindText(rStop.kind)));
	}

	void TestLgtmPriorityAndModFallback()
	{
		// 1. Vanilla cell without LocSet, whose LGTM was overwritten at runtime by Lux -> static vanilla table wins!
		auto luxOverwritten = Own({ "LocTypeDungeon", "LocTypeBanditCamp" });
		luxOverwritten.cellKey = G::CellKey{ "skyrim.esm", 0x0152BAu };   // BleakcoastCave01 (vanilla IceCaveClose)
		luxOverwritten.lgtmEditorId = "Lux_LTDungeonBrighterLowNorth";
		const auto rLux = G::Decide(luxOverwritten);

		// 2. Vanilla cell with LocSet beats vanilla LGTM (LocSet priority > LGTM)
		auto locSetOverLgtm = Own({ "LocSetDwarvenRuin", "LocTypeDungeon" });
		locSetOverLgtm.cellKey = G::CellKey{ "skyrim.esm", 0x0152BAu };   // vanilla LGTM is icecave, LocSet is dwemer
		const auto rLocSetWins = G::Decide(locSetOverLgtm);

		// 3. Vanilla cell NOT in static table (e.g. DefaultLightingTemplate): ignores runtime Lux override, falls back to LocType
		auto vanillaNeutral = Own({ "LocTypeMine" });
		vanillaNeutral.cellKey = G::CellKey{ "skyrim.esm", 0x000001u };
		vanillaNeutral.lgtmEditorId = "Lux_LTCold_IceCaves";   // must NOT hijack a vanilla cell
		const auto rVanNeutral = G::Decide(vanillaNeutral);

		// 4. Non-vanilla mod cell without LocSet -> uses runtime LGTM EditorID fallback
		auto modIce = Own({ "LocTypeDungeon" });
		modIce.cellKey = G::CellKey{ "mymod.esp", 0x000800u };
		modIce.lgtmEditorId = "Lux_LTCold_IceCaves";
		auto modDwemer = Own({ "LocTypeDungeon" });
		modDwemer.cellKey = G::CellKey{ "mymod.esp", 0x000801u };
		modDwemer.lgtmEditorId = "Lux_LTDwemerColdDark";
		auto modMine = Own({ "LocTypeDungeon" });
		modMine.cellKey = G::CellKey{ "mymod.esp", 0x000802u };
		modMine.lgtmEditorId = "ERDPShatterstoneMine01LightingTemplate01";
		auto modCave = Own({ "LocTypeDungeon" });
		modCave.cellKey = G::CellKey{ "mymod.esp", 0x000803u };
		modCave.lgtmEditorId = "aaaMan_caveLightTemplate";

		// 5. Non-vanilla mod cell false-positive guard: leading & trailing word boundaries
		auto modFalse1 = Own({ "LocTypeDungeon" });
		modFalse1.cellKey = G::CellKey{ "mymod.esp", 0x000810u };
		modFalse1.lgtmEditorId = "JasmineInteriorTemplate";
		auto modFalse2 = Own({ "LocTypeDungeon" });
		modFalse2.cellKey = G::CellKey{ "mymod.esp", 0x000811u };
		modFalse2.lgtmEditorId = "IlluminateHallLT";
		auto modFalse3 = Own({ "LocTypeDungeon" });
		modFalse3.cellKey = G::CellKey{ "mymod.esp", 0x000812u };
		modFalse3.lgtmEditorId = "ScavengerDenLT";
		auto modFalse4 = Own({ "LocTypeDungeon" });
		modFalse4.cellKey = G::CellKey{ "mymod.esp", 0x000813u };
		modFalse4.lgtmEditorId = "JASMINE_HALL_LT";
		auto modFalse5 = Own({ "LocTypeDungeon" });
		modFalse5.cellKey = G::CellKey{ "mymod.esp", 0x000814u };
		modFalse5.lgtmEditorId = "MineralHallLT";
		auto modFalse6 = Own({ "LocTypeDungeon" });
		modFalse6.cellKey = G::CellKey{ "mymod.esp", 0x000815u };
		modFalse6.lgtmEditorId = "CaveatSanctumLT";
		auto modFalse7 = Own({ "LocTypeDungeon" });
		modFalse7.cellKey = G::CellKey{ "mymod.esp", 0x000816u };
		modFalse7.lgtmEditorId = "MINERAL_HALL_LT";
		auto modFalse8 = Own({ "LocTypeDungeon" });
		modFalse8.cellKey = G::CellKey{ "mymod.esp", 0x000817u };
		modFalse8.lgtmEditorId = "CAVEAT_SANCTUM_LT";
		auto modCapsMine = Own({ "LocTypeDungeon" });
		modCapsMine.cellKey = G::CellKey{ "mymod.esp", 0x000818u };
		modCapsMine.lgtmEditorId = "MINES_01_LT";

		// 6. Residential-scoped cells and unreadable own-location list-on cells skip Step 2 (LGTM);
		//    inherited parent mine yields generic cave LGTM to mine, while icecave LGTM stays icecave.
		auto orcHouse = Own({ "LocTypeDwelling", "LocTypeHouse" });
		orcHouse.cellKey = G::CellKey{ "skyrim.esm", 0x01525Cu };   // LargashburShagrolsLonghouse (vanilla GreenCaveClose)
		orcHouse.signals.lights = 2;                                // allowed by A10
		auto unreadListed = Own({ "LocTypeHouse" });
		unreadListed.chain.front().readable = false;
		unreadListed.listed = 1;
		unreadListed.cellKey = G::CellKey{ "skyrim.esm", 0x01525Cu };   // must stay dungeon when own location is unreadable
		auto resMine = Own({ "LocTypeDwelling", "LocTypeMine" });
		resMine.cellKey = G::CellKey{ "skyrim.esm", 0x02E760u };    // StonehillsMine (vanilla IceCave_HobsFall_LightingTemplate)
		resMine.signals.lights = 2;
		auto dunMineCaveLgtm = Own({ "LocTypeDungeon", "LocTypeMine" });
		dunMineCaveLgtm.cellKey = G::CellKey{ "mymod.esp", 0x000820u };
		dunMineCaveLgtm.lgtmEditorId = "GreenCaveMedium";
		auto parentMineCaveLgtm = Own({ "LocTypeHabitation" });
		parentMineCaveLgtm.chain.push_back({ { "LocTypeMine" }, true });
		parentMineCaveLgtm.cellKey = G::CellKey{ "mymod.esp", 0x000822u };
		parentMineCaveLgtm.lgtmEditorId = "GreenCaveMedium";
		auto dunHiveIceLgtm = Own({ "LocTypeDungeon", "LocTypeFalmerHive" });
		dunHiveIceLgtm.cellKey = G::CellKey{ "mymod.esp", 0x000821u };
		dunHiveIceLgtm.lgtmEditorId = "IceCaveMedium";

		const auto rModIce = G::Decide(modIce), rModDwe = G::Decide(modDwemer), rModMine = G::Decide(modMine), rModCave = G::Decide(modCave),
		           rCapsMine = G::Decide(modCapsMine);
		const auto rF1 = G::Decide(modFalse1), rF2 = G::Decide(modFalse2), rF3 = G::Decide(modFalse3), rF4 = G::Decide(modFalse4), rF5 = G::Decide(modFalse5),
		           rF6 = G::Decide(modFalse6), rF7 = G::Decide(modFalse7), rF8 = G::Decide(modFalse8);
		const auto rOrc = G::Decide(orcHouse), rUnread = G::Decide(unreadListed), rResMine = G::Decide(resMine), rDunMineCave = G::Decide(dunMineCaveLgtm),
		           rParMineCave = G::Decide(parentMineCaveLgtm), rDunHiveIce = G::Decide(dunHiveIceLgtm);

		const bool ok = rLux.kind == G::Kind::kIceCave && rLocSetWins.kind == G::Kind::kDwemer && rVanNeutral.kind == G::Kind::kMine &&
		                rModIce.kind == G::Kind::kIceCave && rModDwe.kind == G::Kind::kDwemer && rModMine.kind == G::Kind::kMine &&
		                rModCave.kind == G::Kind::kCave && rCapsMine.kind == G::Kind::kMine && rF1.kind == G::Kind::kDungeon && rF2.kind == G::Kind::kDungeon &&
		                rF3.kind == G::Kind::kDungeon && rF4.kind == G::Kind::kDungeon && rF5.kind == G::Kind::kDungeon && rF6.kind == G::Kind::kDungeon &&
		                rF7.kind == G::Kind::kDungeon && rF8.kind == G::Kind::kDungeon && rOrc.state == G::State::kOn && rOrc.kind == G::Kind::kResidential &&
		                rUnread.state == G::State::kOn && rUnread.kind == G::Kind::kDungeon && rResMine.state == G::State::kOn &&
		                rResMine.kind == G::Kind::kMine && rDunMineCave.kind == G::Kind::kMine && rParMineCave.kind == G::Kind::kMine &&
		                rDunHiveIce.kind == G::Kind::kIceCave;

		Check(ok,
			"indoor kind: vanilla static LGTM immune to Lux override, residential/unread skips LGTM, LocSet > LGTM > LocType, token-boundary safety",
			std::format("LuxOver {}, LocSetOver {}, VanNeutral {}, Mod(ice/dwe/mine/cave/CAPS)={}/{}/{}/{}/{}, FalseGuard={}/{}/{}/{}/{}/{}/{}/{}, OrcHouse {}, Unread {}, ResMine {}, DunMineCave {}, ParMineCave {}, DunHiveIce {}",
				G::KindText(rLux.kind), G::KindText(rLocSetWins.kind), G::KindText(rVanNeutral.kind), G::KindText(rModIce.kind), G::KindText(rModDwe.kind),
				G::KindText(rModMine.kind), G::KindText(rModCave.kind), G::KindText(rCapsMine.kind), G::KindText(rF1.kind), G::KindText(rF2.kind),
				G::KindText(rF3.kind), G::KindText(rF4.kind), G::KindText(rF5.kind), G::KindText(rF6.kind), G::KindText(rF7.kind), G::KindText(rF8.kind),
				G::KindText(rOrc.kind), G::KindText(rUnread.kind), G::KindText(rResMine.kind), G::KindText(rDunMineCave.kind), G::KindText(rParMineCave.kind),
				G::KindText(rDunHiveIce.kind)));
	}

	void TestPresets()
	{
		bool kindsOk = static_cast<std::size_t>(G::Kind::kCount) == 9;
		for (int i = 0; i < static_cast<int>(G::Kind::kCount); ++i) {
			const auto  k = static_cast<G::Kind>(i);
			const auto& p = IP::ForKind(k);
			const bool  sane = std::isfinite(p.thickness) && p.thickness >= 50.0f && p.thickness <= 150.0f && std::isfinite(p.densityScale) &&
			                  p.densityScale > 0.0f && p.densityScale <= 2.0f && std::isfinite(p.poolScale) && p.poolScale >= 1.0f && p.poolScale <= 2.5f &&
			                  std::isfinite(p.tintStrength) && p.tintStrength > 0.0f && p.tintStrength <= 1.0f && p.neutralTint[0] >= 0.5f &&
			                  p.neutralTint[0] <= 1.0f && p.neutralTint[1] >= 0.5f && p.neutralTint[1] <= 1.0f && p.neutralTint[2] >= 0.5f &&
			                  p.neutralTint[2] <= 1.0f;
			if (!sane) kindsOk = false;
		}
		const auto& ice = IP::ForKind(G::Kind::kIceCave);
		const auto& res = IP::ForKind(G::Kind::kResidential);
		const bool  orderOk = ice.thickness > res.thickness && ice.densityScale > res.densityScale;

		const auto& s1 = IP::ForStyle(1);
		const auto& s2 = IP::ForStyle(2);
		const auto& s3 = IP::ForStyle(3);
		const auto& sBad = IP::ForStyle(99);
		const bool  stylesOk = s1.style == 1 && s1.floorFloorSrgb == 0.0f && !s1.hasUpperHaze && s2.style == 2 && s2.hasUpperHaze && s2.upperHazeHeight > 0.0f &&
		                      s3.style == 3 && !s3.hasUpperHaze && s3.floorFloorSrgb > 0.0f && s3.floorFloorSrgb <= (1.5f / 255.0f) + 1e-6f && sBad.style == 3 &&
		                      IP::kDarkAlphaFloor <= 0.10f + 1e-6f;

		Check(kindsOk && orderOk && stylesOk,
			"indoor presets: all 9 KindPresets in bounds, Style 1/2/3 sRGB floorFloor and darkAlphaFloor contracts hold, invalid style falls back to 3",
			std::format("kinds {} (ice H={}, res H={}), styles s1.floor={} s2.upper={} s3.floor={:.5f} bad->{}", kindsOk && orderOk, ice.thickness, res.thickness,
				s1.floorFloorSrgb, s2.hasUpperHaze, s3.floorFloorSrgb, sBad.style));
	}
}

int RunKindChecks()
{
	g_fail = 0;
	TestVanillaTableIntegrity();
	TestLocSetAndMineHiveException();
	TestLgtmPriorityAndModFallback();
	TestPresets();
	return g_fail;
}
