#pragma once

// The residential fog rule (PLAN-indoor-1a.md B5; B5 draft 4 of 2026-11-28 in GroundFog-handoff/indoor-residential/decide,
// configuration "Q" of provisional2.py, without A6 since the author's decision of 2026-11-28): which references count toward which signal (by model file name, furniture keyword
// or bench type), the kit key of a model path, the scope test and the first-match decision. Header only, no game types: the
// measurement build ([Debug] IndoorProbe) counts the signals from a cell's references and logs the decision, and
// tools/offline/ResidentialCheck.cpp proves the port against the table the rule was measured on. The patterns are those of
// the table's builder (indoor-residential/scripts/build.py), written out by hand (no std::regex in the plugin).

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ResidentialRule
{
	using namespace std::string_view_literals;

	// ---- keywords (editor ids; location keyword editor ids are kept by the engine) ----

	inline constexpr std::string_view kResidential[] = { "LocTypeHouse"sv, "LocTypeInn"sv, "LocTypeStore"sv, "LocTypePlayerHouse"sv, "LocTypeDwelling"sv };
	inline constexpr std::string_view kCivic[] = { "LocTypeCastle"sv, "LocTypeTemple"sv, "LocTypeJail"sv, "LocTypeBarracks"sv, "LocTypeGuild"sv,
		"LocTypeStewardsDwelling"sv };
	inline constexpr std::string_view kDungeon[] = { "LocTypeDungeon"sv, "LocTypeDraugrCrypt"sv, "LocTypeDwarvenAutomatons"sv, "LocTypeDragonPriestLair"sv,
		"LocTypeBanditCamp"sv, "LocTypeWarlockLair"sv, "LocTypeMilitaryFort"sv, "LocTypeFalmerHive"sv, "LocTypeVampireLair"sv, "LocTypeMine"sv, "LocTypeAnimalDen"sv,
		"LocTypeHagravenNest"sv, "LocTypeForswornCamp"sv, "LocTypeWerewolfLair"sv, "LocTypeWerebearLair"sv, "LocTypeSprigganGrove"sv, "LocTypeGiantCamp"sv,
		"LocTypeDragonLair"sv };
	// the other location keywords the lines read
	inline constexpr std::string_view kLineKeywords[] = { "LocTypeCemetery"sv, "LocSetCave"sv, "LocSetCaveIce"sv, "LocTypeClearable"sv };
	inline constexpr std::string_view kBedrollKeyword = "FurnitureBedRoll"sv;
	inline constexpr std::string_view kCraftKeywords[] = { "CraftingSmithingForge"sv, "CraftingSmithingSkyforge"sv, "DLC2CraftingSmithingSkaalForge"sv,
		"DLC1LD_CraftingForgeAetherium"sv, "DLC1CraftingDawnguard"sv, "CraftingSmithingArmorTable"sv, "CraftingSmithingSharpeningWheel"sv, "CraftingSmelter"sv,
		"CraftingTanningRack"sv, "CraftingCookpot"sv, "BYOHCraftingOven"sv, "isAlchemy"sv, "isEnchanting"sv, "WICraftingAlchemy"sv, "WICraftingEnchanting"sv,
		"WICraftingSmithing"sv, "WICraftingSmithingTempering"sv };
	// furniture that is a fire source by keyword (a subset of kCraftKeywords)
	inline constexpr std::string_view kForgeKeywords[] = { "CraftingSmithingForge"sv, "CraftingSmithingSkyforge"sv, "DLC2CraftingSmithingSkaalForge"sv,
		"DLC1LD_CraftingForgeAetherium"sv, "CraftingSmelter"sv, "BYOHCraftingOven"sv };

	// TESFurniture::WorkBenchData::BenchType values that make a crafting station: SmithingWeapon, Enchanting, Alchemy, SmithingArmor
	inline constexpr int kCraftBenches[] = { 2, 3, 5, 7 };

	template <class List, class Item>
	bool Has(const List& a_list, const Item& a_item)
	{
		return std::find(std::begin(a_list), std::end(a_list), a_item) != std::end(a_list);
	}

	template <class List, class Set>
	bool HasAny(const List& a_list, const Set& a_set)
	{
		for (const auto& k : a_set) {
			if (Has(a_list, k)) return true;
		}
		return false;
	}

	// ---- model names ----

	// Lower case, '\' as '/'.
	inline std::string NormalPath(std::string_view a_model)
	{
		std::string p(a_model);
		for (auto& c : p) c = c == '\\' ? '/' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		return p;
	}

	// The last path component of a normalised path.
	inline std::string_view FileName(std::string_view a_path)
	{
		const auto cut = a_path.find_last_of('/');
		return cut == std::string_view::npos ? a_path : a_path.substr(cut + 1);
	}

	inline bool Contains(std::string_view a_text, std::string_view a_part) { return a_text.find(a_part) != std::string_view::npos; }

	inline bool ContainsAny(std::string_view a_text, std::initializer_list<std::string_view> a_parts)
	{
		for (const auto p : a_parts) {
			if (Contains(a_text, p)) return true;
		}
		return false;
	}

	// bed(?!rock): some "bed" not followed by "rock" (a file name, lower case)
	inline bool IsBedName(std::string_view a_file)
	{
		for (auto i = a_file.find("bed"); i != std::string_view::npos; i = a_file.find("bed", i + 1)) {
			if (a_file.substr(i + 3, 4) != "rock") return true;
		}
		return false;
	}

	inline bool IsBedrollName(std::string_view a_file) { return Contains(a_file, "bedroll"); }

	// coffin|sarcophag or a burial urn pattern (burialurn, ruins_?largeurn, ruinsurn, darkelfurn, dwemerurn, goblinurn, cyrurn,
	// ^urn\d*\.nif), not a load-screen model
	inline bool IsCoffinName(std::string_view a_file)
	{
		if (Contains(a_file, "loadscreen")) return false;
		if (ContainsAny(a_file, { "coffin", "sarcophag", "burialurn", "ruins_largeurn", "ruinslargeurn", "ruinsurn", "darkelfurn", "dwemerurn", "goblinurn", "cyrurn" })) {
			return true;
		}
		if (a_file.substr(0, 3) != "urn") return false;
		std::size_t i = 3;
		while (i < a_file.size() && std::isdigit(static_cast<unsigned char>(a_file[i]))) ++i;
		return a_file.substr(i, 4) == ".nif";
	}

	// An unlit or inn-name model: empty|trap|frozenhearth|candlehearth|anvil, or off\d*[a-z]*\.nif at the end
	inline bool IsFireOffName(std::string_view a_file)
	{
		if (ContainsAny(a_file, { "empty", "trap", "frozenhearth", "candlehearth", "anvil" })) return true;
		for (auto i = a_file.find("off"); i != std::string_view::npos; i = a_file.find("off", i + 1)) {
			std::size_t j = i + 3;
			while (j < a_file.size() && std::isdigit(static_cast<unsigned char>(a_file[j]))) ++j;
			while (j < a_file.size() && a_file[j] >= 'a' && a_file[j] <= 'z') ++j;
			if (a_file.substr(j) == ".nif") return true;
		}
		return false;
	}

	inline bool IsFireName(std::string_view a_file)
	{
		return ContainsAny(a_file, { "fireplace", "hearth", "firepit", "campfire", "brazier", "fxfire", "firealcove" }) && !IsFireOffName(a_file);
	}

	// The kit key of a Static's model path: lower case, '/' separators, a leading "meshes/" removed, and "_pgpatcher_dups/<n>/"
	// removed only when at least one more folder follows (as the table's builder does: "_pgpatcher_dups/<n>/file.nif" keys as
	// "_pgpatcher_dups"); then the first folder, or the first two when the first is dungeons, architecture or landscape; empty
	// for a model in no folder.
	inline std::string KitKey(std::string_view a_model)
	{
		std::string p = NormalPath(a_model);
		if (p.rfind("meshes/", 0) == 0) p.erase(0, 7);
		std::vector<std::string_view> parts;   // the folders, the file name left out
		std::string_view              rest = p;
		for (auto cut = rest.find('/'); cut != std::string_view::npos; cut = rest.find('/')) {
			parts.push_back(rest.substr(0, cut));
			rest.remove_prefix(cut + 1);
		}
		std::size_t first = 0;
		if (parts.size() > 2 && parts[0] == "_pgpatcher_dups") first = 2;
		if (first >= parts.size()) return {};
		const auto top = parts[first];
		if ((top == "dungeons" || top == "architecture" || top == "landscape") && parts.size() > first + 1) {
			return std::string(top) + "/" + std::string(parts[first + 1]);
		}
		return std::string(top);
	}

	// The RR signal of a Static reference counted toward a kit: "kit:" and its key, with '%' written as %25 and ' ' as %20 so
	// that the record stays one token (kit keys are folder names and may hold spaces; RR is "ref base signal disabled").
	inline std::string KitSignal(std::string_view a_key)
	{
		std::string s = "kit:";
		for (const char c : a_key) s += c == '%' ? "%25" : c == ' ' ? "%20" : std::string(1, c);
		return s;
	}

	// ---- one base form ----

	enum class Kind
	{
		kStatic,
		kMovableStatic,
		kActivator,
		kTalkingActivator,
		kContainer,
		kFurniture,
		kDoor,
		kLight,
		kOther
	};

	enum Tag : unsigned
	{
		kBed = 1 << 0,
		kBedroll = 1 << 1,
		kCraft = 1 << 2,
		kFire = 1 << 3,
		kCoffin = 1 << 4,
		kLightRef = 1 << 5,
		kStaticRef = 1 << 6
	};

	struct Base
	{
		Kind                          kind{ Kind::kOther };
		std::string_view              model;      // as the record has it
		std::vector<std::string_view> keywords;   // editor ids of the base's keywords (furniture only is read)
		int                           bench{ 0 }; // furniture bench type
	};

	// The signals a reference of this base counts toward (Tag bits).
	inline unsigned TagsOf(const Base& a_b)
	{
		const std::string    path = NormalPath(a_b.model);
		const std::string_view file = FileName(path);
		unsigned             tags = 0;
		if (a_b.kind == Kind::kFurniture) {
			if (Has(a_b.keywords, kBedrollKeyword) || IsBedrollName(file)) {
				tags |= kBedroll;
			} else if (IsBedName(file)) {
				tags |= kBed;
			}
			if (HasAny(a_b.keywords, kCraftKeywords) || Has(kCraftBenches, a_b.bench)) tags |= kCraft;
			if (HasAny(a_b.keywords, kForgeKeywords) && !IsFireOffName(file)) tags |= kFire;
		}
		if (a_b.kind != Kind::kOther) {   // the structural types: every kind above
			if (IsCoffinName(file)) tags |= kCoffin;
			if (IsFireName(file)) tags |= kFire;
		}
		if (a_b.kind == Kind::kLight) tags |= kLightRef;
		if (a_b.kind == Kind::kStatic) tags |= kStaticRef;
		return tags;
	}

	// ---- kits ----

	inline constexpr std::string_view kKitCave = "dungeons/caves"sv, kKitMine = "dungeons/mines"sv, kKitNordic = "dungeons/nordic"sv,
									  kKitImperial = "dungeons/imperial"sv, kKitRiften = "dungeons/riften"sv;

	struct KitRanks
	{
		bool caveFirst{ false }, mineFirst{ false }, nordicFirst{ false }, imperialFirst{ false }, riftenFirst{ false }, caveTop3{ false };
	};

	// Static references per kit key. A key is first / among the three largest when fewer than 1 / 3 keys have more references
	// and no other key has as many: a key tied with another for its rank does not count (draft 4: ties never allow).
	inline KitRanks RankKits(const std::vector<std::pair<std::string, int>>& a_counts)
	{
		auto within = [&a_counts](std::string_view a_key, int a_top) {
			int count = 0;
			for (const auto& [k, n] : a_counts) {
				if (k == a_key) count = n;
			}
			if (count <= 0) return false;
			int larger = 0, equal = 0;
			for (const auto& [k, n] : a_counts) {
				if (k == a_key) continue;
				larger += n > count;
				equal += n == count;
			}
			return larger < a_top && equal == 0;
		};
		KitRanks r;
		r.caveFirst = within(kKitCave, 1);
		r.mineFirst = within(kKitMine, 1);
		r.nordicFirst = within(kKitNordic, 1);
		r.imperialFirst = within(kKitImperial, 1);
		r.riftenFirst = within(kKitRiften, 1);
		r.caveTop3 = within(kKitCave, 3);
		return r;
	}

	// ---- scope and decision ----

	enum class Scope
	{
		kOut,
		kResidential,
		kResidentialDungeon,
		kCivic
	};

	inline const char* ScopeText(Scope a_s)
	{
		switch (a_s) {
		case Scope::kResidential: return "residential";
		case Scope::kResidentialDungeon: return "residential+dungeon";
		case Scope::kCivic: return "civic";
		default: return "out";
		}
	}

	// By the cell's own location's keywords only (parent locations are not used).
	inline Scope ScopeOf(const std::vector<std::string>& a_own)
	{
		const bool res = HasAny(a_own, kResidential), dun = HasAny(a_own, kDungeon), civ = HasAny(a_own, kCivic);
		if (res) return dun ? Scope::kResidentialDungeon : Scope::kResidential;
		return civ && !dun ? Scope::kCivic : Scope::kOut;
	}

	struct Signals
	{
		std::vector<std::string> own;      // keyword editor ids of the cell's own location
		std::vector<std::string> parent;   // of its direct parent location
		int      lights{ 0 }, beds{ 0 }, bedrolls{ 0 }, crafting{ 0 }, fire{ 0 }, coffins{ 0 };
		int      merchantContainers{ 0 };   // references in the cell a vendor faction names as its merchant container
		int      doorsExterior{ 0 }, doorsInterior{ 0 }, doorsSame{ 0 }, doorsUnresolved{ 0 };
		KitRanks kits;
		int      exception{ -1 };   // the ini exception list (line 0): -1 not listed, 0 forced off, 1 forced on
	};

	struct Decision
	{
		Scope       scope{ Scope::kOut };
		bool        fog{ false };
		const char* line{ "off" };   // "0-on", "0-off", "out-of-scope", "1", "2", "A1" .. "A10" (A6 unused since 2026-11-28), "off"
	};

	// First match wins; a signal the plugin could not read must be passed so that it never allows (no fog unless a line allows).
	inline Decision Decide(const Signals& a_s)
	{
		Decision d;
		d.scope = ScopeOf(a_s.own);
		auto done = [&d](bool a_fog, const char* a_line) {
			d.fog = a_fog;
			d.line = a_line;
			return d;
		};
		if (a_s.exception == 1) return done(true, "0-on");   // before the scope test: the user's explicit choice
		if (a_s.exception == 0) return done(false, "0-off");
		if (d.scope == Scope::kOut) return done(false, "out-of-scope");
		auto own = [&a_s](std::string_view a_k) { return Has(a_s.own, a_k); };
		if (a_s.lights == 0) return done(false, "1");
		if (own("LocTypePlayerHouse")) return done(false, "2");
		const bool inn = own("LocTypeInn"), store = own("LocTypeStore");
		const bool merchant = a_s.merchantContainers > 0 || inn || store;
		const auto& k = a_s.kits;
		if (own("LocTypeCemetery")) return done(true, "A1");
		if (a_s.coffins >= 15 && a_s.beds <= 1 && !merchant) return done(true, "A2");
		if (own("LocTypeMine") || own("LocSetCave") || own("LocSetCaveIce")) return done(true, "A3");
		if (own("LocTypeClearable")) return done(true, "A4");
		if (((k.caveFirst || k.mineFirst) && !(inn && a_s.beds >= 2)) || (k.caveTop3 && a_s.beds == 0)) return done(true, "A5");
		// A6 ((nordic or imperial kit first) and cave kit in the top three, not an inn) removed by the author's decision of
		// 2026-11-28: lived-in cave and ruin cells such as the Dark Brotherhood sanctuaries get no fog (71 allowed -> 68)
		if ((own("LocTypeJail") && (a_s.beds <= 1 || a_s.fire == 0)) ||
			(own("LocTypeBarracks") && a_s.beds <= 1 && a_s.bedrolls >= 2 && a_s.fire == 0 && a_s.doorsInterior >= 1)) {
			return done(true, "A7");
		}
		if (k.riftenFirst && a_s.beds == 0 && !own("LocTypeHouse") && !store) return done(true, "A8");
		if (a_s.doorsExterior == 0 && a_s.doorsUnresolved == 0 && a_s.doorsInterior >= 1 && a_s.beds == 0 && !merchant && a_s.fire == 0) return done(true, "A9");
		if ((own("LocTypeHouse") || Has(a_s.parent, "LocTypeDungeon")) && a_s.beds == 0 && a_s.crafting == 0 && a_s.fire == 0 && !merchant) return done(true, "A10");
		return done(false, "off");
	}
}
