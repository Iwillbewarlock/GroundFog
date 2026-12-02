#pragma once

// The interior gate (PLAN-indoor-1a-gate.md, DESIGN-indoor-1a-draw.md slices 1-2): whether an interior cell would get fog
// and with which preset kind (LocSet -> vanilla LGTM table / runtime LGTM fallback -> LocType -> default). Header only,
// no game types: the plugin (InteriorGate.cpp) gathers the inputs from the game and logs the result, tools/offline/GateCheck.cpp,
// KindCheck.cpp, and ResidentialCheck.cpp check it. Draws nothing.

#include "ResidentialRule.h"
#include "VanillaLgtmTable.h"

#include <cctype>
#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace GateRule
{
	using namespace std::string_view_literals;
	namespace RR = ResidentialRule;

	inline constexpr bool kResidentialFogDefault = true;   // [Interior] ResidentialFog when no ini sets it
	inline constexpr int  kMaxParents = 8;                 // parent locations walked above the cell's own

	// ---- kinds ----

	enum class Kind
	{
		kCrypt,
		kIceCave,
		kHive,
		kDwemer,
		kMine,
		kCave,
		kFortCellar,
		kDungeon,
		kResidential,
		kCount
	};

	inline const char* KindText(Kind a_k)
	{
		switch (a_k) {
		case Kind::kCrypt: return "crypt";
		case Kind::kIceCave: return "icecave";
		case Kind::kHive: return "hive";
		case Kind::kDwemer: return "dwemer";
		case Kind::kMine: return "mine";
		case Kind::kCave: return "cave";
		case Kind::kFortCellar: return "fortcellar";
		case Kind::kResidential: return "residential";
		default: return "dungeon";
		}
	}

	struct KindKeyword
	{
		std::string_view keyword;
		Kind             kind;
	};

	// Architectural kit keywords (LocSet*): checked nearest location first before LGTM / LocType (DESIGN-indoor-1a-draw.md
	// section 2.2). Priority within a single location: specific kits (ice cave, Nordic, Dwemer, fort) beat generic cave.
	inline constexpr KindKeyword kLocSetKeywords[] = {
		{ "LocSetCaveIce"sv, Kind::kIceCave },
		{ "LocSetNordicRuin"sv, Kind::kCrypt },
		{ "LocSetDwarvenRuin"sv, Kind::kDwemer },
		{ "LocSetMilitaryFort"sv, Kind::kFortCellar },
		{ "LocSetRootCave"sv, Kind::kCave },
		{ "LocSetCave"sv, Kind::kCave },
	};

	inline const KindKeyword* TopLocSetKeyword(const std::vector<std::string>& a_keywords)
	{
		for (const auto& k : kLocSetKeywords) {
			if (RR::Has(a_keywords, k.keyword)) return &k;
		}
		return nullptr;
	}

	inline Kind FromVanillaPresetKind(VanillaLgtm::PresetKind a_k)
	{
		switch (a_k) {
		case VanillaLgtm::PresetKind::kCrypt: return Kind::kCrypt;
		case VanillaLgtm::PresetKind::kIceCave: return Kind::kIceCave;
		case VanillaLgtm::PresetKind::kHive: return Kind::kHive;
		case VanillaLgtm::PresetKind::kDwemer: return Kind::kDwemer;
		case VanillaLgtm::PresetKind::kMine: return Kind::kMine;
		case VanillaLgtm::PresetKind::kCave: return Kind::kCave;
		case VanillaLgtm::PresetKind::kFortCellar: return Kind::kFortCellar;
		default: return Kind::kDungeon;
		}
	}

	// ResidentialRule::kDungeon split into kinds. Table order is the priority when one location has several (crypt, hive,
	// Dwemer, mine, cave, fort cellar, plain dungeon: DESIGN-dungeon-fog.md section 1). Keywords that may stand for more
	// than one kind of place (bandit camps, warlock and vampire lairs, ...) are plain dungeon.
	inline constexpr KindKeyword kKindKeywords[] = {
		{ "LocTypeDraugrCrypt"sv, Kind::kCrypt },
		{ "LocTypeDragonPriestLair"sv, Kind::kCrypt },
		{ "LocTypeFalmerHive"sv, Kind::kHive },
		{ "LocTypeDwarvenAutomatons"sv, Kind::kDwemer },
		{ "LocTypeMine"sv, Kind::kMine },
		{ "LocTypeAnimalDen"sv, Kind::kCave },
		{ "LocTypeSprigganGrove"sv, Kind::kCave },
		{ "LocTypeWerewolfLair"sv, Kind::kCave },
		{ "LocTypeWerebearLair"sv, Kind::kCave },
		{ "LocTypeMilitaryFort"sv, Kind::kFortCellar },
		{ "LocTypeDungeon"sv, Kind::kDungeon },
		{ "LocTypeBanditCamp"sv, Kind::kDungeon },
		{ "LocTypeWarlockLair"sv, Kind::kDungeon },
		{ "LocTypeVampireLair"sv, Kind::kDungeon },
		{ "LocTypeHagravenNest"sv, Kind::kDungeon },
		{ "LocTypeForswornCamp"sv, Kind::kDungeon },
		{ "LocTypeGiantCamp"sv, Kind::kDungeon },
		{ "LocTypeDragonLair"sv, Kind::kDungeon },
	};

	// The dungeon keyword of a location that ranks first, or null when it has none.
	inline const KindKeyword* TopDungeonKeyword(const std::vector<std::string>& a_keywords)
	{
		for (const auto& k : kKindKeywords) {
			if (RR::Has(a_keywords, k.keyword)) return &k;
		}
		return nullptr;
	}

	// ---- text ----

	inline std::string LowerAscii(std::string_view a_text)
	{
		std::string s(a_text);
		for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		return s;
	}

	inline std::string_view TrimView(std::string_view a_text)
	{
		constexpr std::string_view kSpace = " \t\r\n";
		const auto                 first = a_text.find_first_not_of(kSpace);
		if (first == std::string_view::npos) return {};
		return a_text.substr(first, a_text.find_last_not_of(kSpace) - first + 1);
	}

	// ---- the list [InteriorCells] ----

	inline constexpr std::size_t   kFullDigits = 6, kLightDigits = 3;
	inline constexpr std::uint32_t kLightMax = 0xFFF;

	struct CellKey
	{
		std::string   plugin;   // the defining plugin's file name, lower case
		std::uint32_t local{ 0 };
		auto operator<=>(const CellKey&) const = default;
	};

	// "DefiningPlugin|LocalFormID": a non-empty plugin name and 1 - 6 hex digits (optional 0x). Range checks, no masking: a
	// runtime id (FE123800) or an editor id is refused, not cut down to something else.
	inline std::optional<CellKey> ParseKey(std::string_view a_key, std::string& a_why)
	{
		const auto bar = a_key.find('|');
		if (bar == std::string_view::npos) {
			a_why = "no '|' (the key is DefiningPlugin|LocalFormID, e.g. Skyrim.esm|0165A6)";
			return std::nullopt;
		}
		const auto plugin = TrimView(a_key.substr(0, bar));
		auto       id = TrimView(a_key.substr(bar + 1));
		if (plugin.empty()) {
			a_why = "no plugin name before '|'";
			return std::nullopt;
		}
		if (id.size() > 2 && id[0] == '0' && (id[1] == 'x' || id[1] == 'X')) id.remove_prefix(2);
		bool hex = !id.empty();
		for (const char c : id) hex = hex && std::isxdigit(static_cast<unsigned char>(c));
		if (!hex || id.size() > kFullDigits) {
			a_why = std::format("the local form id '{}' is not 1 to {} hex digits (the plugin-local id as xEdit shows it, at most FFFFFF; at most FFF for a light "
								"plugin; not a runtime id such as FE123800 or an editor id)",
				id, kFullDigits);
			return std::nullopt;
		}
		return CellKey{ LowerAscii(plugin), static_cast<std::uint32_t>(std::stoul(std::string(id), nullptr, 16)) };
	}

	inline std::optional<int> ParseValue(std::string_view a_value)
	{
		const auto v = TrimView(a_value);
		if (v == "0") return 0;
		if (v == "1") return 1;
		return std::nullopt;
	}

	// One file's [InteriorCells], read from its raw lines (the settings map keeps only the last value of a key, and two
	// spellings of one cell are two keys there). Comments and sections as Settings.cpp ParseText reads them.
	struct FileList
	{
		std::map<CellKey, int>   values;
		std::vector<std::string> warnings;
	};

	inline FileList ParseListText(std::string_view a_text, std::string_view a_source)
	{
		FileList           out;
		std::set<CellKey>  conflicts;
		std::string        section;
		std::size_t        lineNo = 0;
		if (a_text.starts_with("\xEF\xBB\xBF"sv)) a_text.remove_prefix(3);   // a UTF-8 BOM (Notepad's "UTF-8 with BOM"): the first line is still a section
		for (std::size_t start = 0; start <= a_text.size();) {
			auto cut = a_text.find('\n', start);
			if (cut == std::string_view::npos) cut = a_text.size();
			auto line = a_text.substr(start, cut - start);
			start = cut + 1;
			++lineNo;
			if (const auto c = line.find_first_of(";#"); c != std::string_view::npos) line = line.substr(0, c);
			line = TrimView(line);
			if (line.empty()) continue;
			if (line.front() == '[' && line.back() == ']') {
				section = LowerAscii(TrimView(line.substr(1, line.size() - 2)));
				continue;
			}
			if (section != "interiorcells") continue;
			const auto eq = line.find('=');
			if (eq == std::string_view::npos) {
				out.warnings.push_back(std::format("ini [InteriorCells] ({} line {}): '{}' refused: no '= 0' or '= 1'", a_source, lineNo, line));
				continue;
			}
			const auto  keyText = TrimView(line.substr(0, eq));
			const auto  valueText = TrimView(line.substr(eq + 1));
			std::string why;
			const auto  key = ParseKey(keyText, why);
			if (!key) {
				out.warnings.push_back(std::format("ini [InteriorCells] ({} line {}): '{}' refused: {}", a_source, lineNo, keyText, why));
				continue;
			}
			const auto value = ParseValue(valueText);
			if (!value) {
				out.warnings.push_back(std::format("ini [InteriorCells] ({} line {}): '{}' refused: the value '{}' is not 0 or 1", a_source, lineNo, keyText, valueText));
				continue;
			}
			const auto [it, added] = out.values.try_emplace(*key, *value);
			if (!added && it->second != *value && !conflicts.contains(*key)) {
				conflicts.insert(*key);
				out.warnings.push_back(std::format("ini [InteriorCells] ({} line {}): {}|{:06X} is listed both 0 and 1 in this file: off", a_source, lineNo, key->plugin,
					key->local));
			}
			if (conflicts.contains(*key)) it->second = 0;
		}
		return out;
	}

	using CellList = std::map<CellKey, int>;

	// The user's file over the shipped one: a user "= 0" turns a shipped entry off.
	inline CellList MergeLists(const FileList& a_shipped, const FileList& a_user)
	{
		CellList out = a_shipped.values;
		for (const auto& [k, v] : a_user.values) out[k] = v;
		return out;
	}

	// Settings' whole list step: the shipped ini's text and the user's file's text (empty when there is none) to the list the
	// gate reads and the warnings of both files (Settings::ParseFile calls this; GateCheck checks it).
	struct BuiltList
	{
		CellList                 cells;
		std::vector<std::string> warnings;
	};

	inline BuiltList BuildList(std::string_view a_shippedText, std::string_view a_userText)
	{
		auto       shipped = ParseListText(a_shippedText, "shipped ini");
		const auto user = ParseListText(a_userText, "GroundFog.ini");
		BuiltList  out{ MergeLists(shipped, user), std::move(shipped.warnings) };
		out.warnings.insert(out.warnings.end(), user.warnings.begin(), user.warnings.end());
		return out;
	}

	inline int Lookup(const CellList& a_list, const CellKey& a_key)
	{
		const auto it = a_list.find(a_key);
		return it == a_list.end() ? -1 : it->second;
	}

	// At kDataLoaded, against the loaded file: a light plugin's local ids have 12 bits.
	enum class FileCheck
	{
		kOk,
		kNotLoaded,
		kOverLight
	};

	inline FileCheck CheckAgainstFile(std::uint32_t a_local, bool a_loaded, bool a_light)
	{
		if (!a_loaded) return FileCheck::kNotLoaded;
		return a_light && a_local > kLightMax ? FileCheck::kOverLight : FileCheck::kOk;
	}

	// A loaded file is light when it carries the ESL flag or sits at compile index FE (TESFile::IsLight, GetCompileIndex):
	// the one test for both the 12-bit check and the 3-digit log form.
	inline bool IsLightFile(bool a_eslFlag, std::uint8_t a_compileIndex) { return a_eslFlag || a_compileIndex == 0xFE; }

	// The list without the entries the loaded files refuse (a light plugin's id over FFF): they would never match a cell, and
	// none may match one later. a_fileOf(plugin) gives { loaded, light }. Entries of a plugin not loaded stay (they match
	// nothing). The removed ones are logged by the caller (InteriorGate.cpp CheckList).
	template <class FileOf>
	CellList KeepUsable(const CellList& a_list, FileOf a_fileOf)
	{
		CellList out;
		for (const auto& [key, value] : a_list) {
			const auto [loaded, light] = a_fileOf(key.plugin);
			if (CheckAgainstFile(key.local, loaded, light) != FileCheck::kOverLight) out.emplace(key, value);
		}
		return out;
	}

	// plugin|LOCALID as the log writes it: 3 hex digits for a light plugin, 6 otherwise.
	inline std::string KeyText(std::string_view a_plugin, std::uint32_t a_local, bool a_light)
	{
		return a_light ? std::format("{}|{:03X}", a_plugin, a_local) : std::format("{}|{:06X}", a_plugin, a_local);
	}

	// ---- the runtime key of a cell ----

	struct FileInfo
	{
		std::string_view name;
		bool             light{ false };
		std::uint8_t     compileIndex{ 0 };
		std::uint16_t    smallFileCompileIndex{ 0 };
	};

	// a_files: the form's files in order, the defining one first (TESForm::GetFile(0)), so a later override does not change
	// the key. The local id is TESForm::GetLocalFormID's arithmetic (CommonLib TESForm.h:295). No file (created at run time):
	// no key.
	inline std::optional<CellKey> KeyOf(std::uint32_t a_formId, std::span<const FileInfo> a_files)
	{
		if (a_files.empty()) return std::nullopt;
		const auto&   f = a_files.front();
		std::uint32_t fileIndex = static_cast<std::uint32_t>(f.compileIndex) << (3 * 8);
		fileIndex += static_cast<std::uint32_t>(f.smallFileCompileIndex) << ((1 * 8) + 4);
		return CellKey{ LowerAscii(f.name), a_formId & ~fileIndex };
	}

	// ---- the walk over locations ----

	// The cell's own location, then its parents nearest first: at most kMaxParents parents, stopping at a location already seen
	// (a broken chain cannot loop). a_id(node) is a location's form id, a_parent(node) its parent (or a null node).
	template <class Node, class IdOf, class ParentOf>
	std::vector<Node> Walk(Node a_own, IdOf a_id, ParentOf a_parent)
	{
		std::vector<Node>          out;
		std::vector<std::uint32_t> seen;
		Node                       n = a_own;
		for (int depth = 0; n && depth <= kMaxParents; ++depth, n = a_parent(n)) {
			const std::uint32_t id = a_id(n);
			if (RR::Has(seen, id)) break;
			seen.push_back(id);
			out.push_back(n);
		}
		return out;
	}

	// ---- the decision ----

	struct Location
	{
		std::vector<std::string> keywords;   // editor ids
		bool                     readable{ true };
	};

	struct Input
	{
		int                      listed{ -1 };   // [InteriorCells]: -1 not listed, 0, 1
		std::optional<CellKey>   cellKey;        // defining plugin|local FormID (used for the static vanilla LGTM table)
		std::string              lgtmEditorId;   // runtime LightingTemplate EditorID (fallback for non-vanilla mod cells)
		std::vector<Location>    chain;          // Walk's result: own first, then parents
		Location                 directParent;   // the own location's parent as such (Signals::parent), read even past a loop stop
		bool                     residentialFog{ kResidentialFogDefault };
		RR::Signals              signals;        // read only when NeedsSignals; own, parent and exception are set by Decide
		std::string              unread;         // a signal that could not be read: decides off, never zeros to the rule
	};

	enum class State
	{
		kOff,
		kOn,
		kPending
	};

	inline const char* StateText(State a_s) { return a_s == State::kOn ? "on" : a_s == State::kPending ? "pending" : "off"; }

	struct Result
	{
		State       state{ State::kOff };
		std::string tag;
		Kind        kind{ Kind::kDungeon };   // meaningful only when on
		bool operator==(const Result&) const = default;
	};

	// Readability is checked where a step reads (code review of caff8ba): the own location for every step after the list, the
	// direct parent only for step 2 (Signals::parent), the farther parents only while the walk of steps 3 / 4 reaches them.
	inline bool OwnReadable(const Input& a_in) { return a_in.chain.empty() || a_in.chain.front().readable; }

	inline RR::Scope ScopeOfInput(const Input& a_in) { return RR::ScopeOf(a_in.chain.empty() ? std::vector<std::string>{} : a_in.chain.front().keywords); }

	// Whether step 2 runs and gets as far as the rule, so the cell's references are read only then (with an unreadable direct
	// parent step 2 decides res:unread:parent without them).
	inline bool NeedsSignals(const Input& a_in)
	{
		return a_in.listed < 0 && OwnReadable(a_in) && ScopeOfInput(a_in) != RR::Scope::kOut && a_in.directParent.readable;
	}

	// Preset kind for a cell already decided on (DESIGN-indoor-1a-draw.md section 2.2):
	//   1. LocSet* architectural keywords (own -> parents, stopping at the first unreadable location).
	//      User decision (2026-11-30): generic LocSetCave / LocSetRootCave yields to LocTypeFalmerHive / LocTypeMine on the
	//      same location (or on the cell's own location) so mines and Falmer caves keep their own presets; specific LocSets
	//      (LocSetCaveIce, LocSetNordicRuin, LocSetDwarvenRuin, LocSetMilitaryFort) still win.
	//   2. Static vanilla LGTM family table for the 5 official master plugins (immune to lighting-mod template overrides);
	//      non-vanilla mod cells fall back to runtime LightingTemplate EditorID matching. Requires a readable own location
	//      and non-residential scope (OwnReadable && ScopeOfInput == kOut) so unreadable list-on cells stay dungeon and
	//      houses/temples/palaces keep their residential/LocType classification. Also yields generic cave LGTM to
	//      chainCaveOverride (mine / Falmer hive) while keeping icecave distinct.
	//   3. LocType* dungeon keywords (own -> parents, stopping at the first unreadable location).
	//   4. Default fallback: residential when the own location was read and is in the residential scope, otherwise dungeon.
	inline Kind KindOf(const Input& a_in)
	{
		std::optional<Kind> chainCaveOverride;
		for (const auto& l : a_in.chain) {
			if (!l.readable) break;
			if (RR::Has(l.keywords, "LocTypeFalmerHive"sv)) {
				chainCaveOverride = Kind::kHive;
				break;
			}
			if (RR::Has(l.keywords, "LocTypeMine"sv)) {
				chainCaveOverride = Kind::kMine;
				break;
			}
		}
		for (const auto& l : a_in.chain) {
			if (!l.readable) break;
			if (const auto* s = TopLocSetKeyword(l.keywords)) {
				if (s->kind == Kind::kCave) {
					if (RR::Has(l.keywords, "LocTypeFalmerHive"sv)) return Kind::kHive;
					if (RR::Has(l.keywords, "LocTypeMine"sv)) return Kind::kMine;
					if (chainCaveOverride) return *chainCaveOverride;
				}
				return s->kind;
			}
		}
		if (OwnReadable(a_in) && ScopeOfInput(a_in) == RR::Scope::kOut) {
			std::optional<VanillaLgtm::PresetKind> lgtmKind;
			if (a_in.cellKey && VanillaLgtm::IsVanillaPlugin(a_in.cellKey->plugin)) {
				lgtmKind = VanillaLgtm::LookupCell(a_in.cellKey->plugin, a_in.cellKey->local);
			} else if (!a_in.lgtmEditorId.empty()) {
				lgtmKind = VanillaLgtm::KindFromEditorId(a_in.lgtmEditorId);
			}
			if (lgtmKind) {
				const Kind k = FromVanillaPresetKind(*lgtmKind);
				if (k == Kind::kCave && chainCaveOverride) return *chainCaveOverride;
				return k;
			}
		}
		for (const auto& l : a_in.chain) {
			if (!l.readable) break;
			if (const auto* k = TopDungeonKeyword(l.keywords)) return k->kind;
		}
		return OwnReadable(a_in) && ScopeOfInput(a_in) != RR::Scope::kOut ? Kind::kResidential : Kind::kDungeon;
	}

	// First decisive step wins (PLAN-indoor-1a-gate.md "The gate").
	inline Result Decide(const Input& a_in)
	{
		Result r;
		auto   done = [&](State a_state, std::string a_tag) {
			r.state = a_state;
			r.tag = std::move(a_tag);
			if (r.state == State::kOn) r.kind = KindOf(a_in);
			return r;
		};
		if (a_in.listed == 1) return done(State::kOn, "list-on");   // 0: the user's choice, any interior cell
		if (a_in.listed == 0) return done(State::kOff, "list-off");
		// 1 (UseSkyLighting = off) removed 2026-11-29 (author): Helios windowSync sets the flag at run time on windowed interiors,
		// and 9 of 15 toured residential cells were off for that alone (session-1129 run B)
		if (!OwnReadable(a_in)) return done(State::kOff, "unread:location");   // steps 2 - 4 all read the own location
		if (ScopeOfInput(a_in) != RR::Scope::kOut) {   // 2: the residential rule decides and ends here
			if (!a_in.directParent.readable) return done(State::kOff, "res:unread:parent");
			if (!a_in.unread.empty()) return done(State::kOff, "res:unread:" + a_in.unread);
			auto s = a_in.signals;
			s.own = a_in.chain.front().keywords;
			s.parent = a_in.directParent.keywords;
			s.exception = -1;   // the list is step 0 here
			const auto d = RR::Decide(s);
			const std::string tag = std::string("res:") + d.line;
			if (d.fog && !a_in.residentialFog) return done(State::kOff, tag + ":switch-off");
			return done(d.fog ? State::kOn : State::kOff, tag);
		}
		for (std::size_t i = 0; i < a_in.chain.size(); ++i) {   // 3: own (civic + dungeon lands here), 4: parents nearest first
			if (!a_in.chain[i].readable) return done(State::kOff, "unread:location");   // met before any dungeon keyword
			if (const auto* k = TopDungeonKeyword(a_in.chain[i].keywords)) return done(State::kOn, std::string(i == 0 ? "dungeon:" : "parent:") + std::string(k->keyword));
		}
		return done(State::kOff, "none");   // 5
	}

	// [Indoor] gate <plugin>|<LOCALID> <editorid|->: <on|off|pending> <tag> kind <kind|->. A cell without a file shows its form id.
	inline std::string LogLine(std::string_view a_plugin, std::uint32_t a_local, bool a_light, bool a_hasFile, std::string_view a_editorId, const Result& a_r)
	{
		const std::string id = !a_hasFile ? std::format("-|{:08X}", a_local) : KeyText(a_plugin, a_local, a_light);
		return std::format("[Indoor] gate {} {}: {} {} kind {}", id, a_editorId.empty() ? "-"sv : a_editorId, StateText(a_r.state), a_r.tag,
			a_r.state == State::kOn ? KindText(a_r.kind) : "-");
	}

	// ---- a settings reload as the gate sees it (InteriorGate.cpp TakeConfig) ----

	struct ConfigChange
	{
		bool changed{ false };       // a reload changed what a decided cell depends on (the first take is not one)
		bool listChanged{ false };   // the list must be checked again against the loaded files (the first take always)
		bool logList{ false };       // ... and its lines logged: not for a first take of the very list Register checked and logged
	};

	// a_raw / a_residentialFog: the settings now; a_had: the gate took a config before, a_prevRaw / a_prevResidentialFog what it
	// took; a_registered: the list Register checked at kDataLoaded.
	inline ConfigChange CompareConfig(const CellList& a_raw, bool a_residentialFog, bool a_had, const CellList& a_prevRaw, bool a_prevResidentialFog,
		const CellList& a_registered)
	{
		ConfigChange c;
		if (a_had && a_raw == a_prevRaw && a_residentialFog == a_prevResidentialFog) return c;
		c.changed = a_had;
		c.listChanged = !a_had || a_raw != a_prevRaw;
		c.logList = c.listChanged && (a_had || a_raw != a_registered);
		return c;
	}

	// ---- the per-cell state over ticks (InteriorGate::Tick drives it; GateCheck checks it) ----

	inline constexpr std::uint64_t kRetryTicks = 30;     // an unready cell is tried again about twice a second
	inline constexpr std::uint64_t kWarnTicks = 900;     // still unready after this many ticks: one warning, the retries go on
	inline constexpr std::uint64_t kRecheckTicks = 300;  // the step-0 residential signals were read this long after entry (IndoorProbe kSeq2Ticks)

	inline const Result kPendingResult{ State::kPending, "not-ready", Kind::kDungeon };

	enum class Action
	{
		kNothing,
		kPending,   // not ready: log the pending line (once per wait)
		kDecide,    // ready and undecided: evaluate, log
		kReload,    // a settings reload changed what the gate reads: evaluate, log when the result changed
		kRecheck    // 300 ticks after entry: evaluate once more, log and use it when it changed
	};

	struct Track
	{
		std::uint32_t         id{ 0 };
		bool                  interior{ false };
		std::uint64_t         entryTick{ 0 };   // the cell entry: the recheck counts from here
		std::uint64_t         waitTick{ 0 };    // start of the current wait for readiness (the entry, or a reload that met an unready cell)
		bool                  decided{ false }, pendingLogged{ false }, warned{ false }, rechecked{ false }, reloadWait{ false };
		std::optional<Result> logged;   // the last line logged for this entry, pending lines included; while decided, the decision in effect
	};

	struct TickIn
	{
		std::uint32_t cellId{ 0 };   // the player's parent cell, 0 for none
		bool          interior{ false };
		bool          ready{ false };    // InteriorGate's Ready (attached, not detached, loaded data, references loaded)
		bool          reload{ false };   // a settings reload changed [Interior] or [InteriorCells]
		bool          reset{ false };    // kPreLoadGame / kNewGame / kPostLoadGame since the last tick
		std::uint64_t tick{ 0 };
	};

	struct TickOut
	{
		Action action{ Action::kNothing };
		bool   dropped{ false };   // the previous interior cell's state was dropped (left it, or a reset)
		bool   warn{ false };      // the unready warning, once per wait
	};

	// One tick. A reset clears everything first, so a load into the same cell decides again; a new cell id drops the old state;
	// a reload on a decided cell re-evaluates when ready and otherwise returns the cell to undecided (the normal retry path
	// decides it); the recheck waits for a ready cell at the retry interval and runs once (not at all when the first decision
	// came 300 ticks or more after entry, see Record).
	inline TickOut Step(Track& a_t, const TickIn& a_in)
	{
		TickOut out;
		if (a_in.reset) {
			out.dropped = a_t.interior;
			a_t = Track{};
		}
		if (a_in.cellId != a_t.id) {
			out.dropped = out.dropped || a_t.interior;
			a_t = Track{};
			a_t.id = a_in.cellId;
			a_t.interior = a_in.interior;
			a_t.entryTick = a_t.waitTick = a_in.tick;
		}
		if (!a_t.interior || a_in.cellId == 0) return out;
		if (a_t.decided) {
			if (!a_in.reload) {
				const auto age = a_in.tick - a_t.entryTick;
				if (!a_t.rechecked && a_in.ready && age >= kRecheckTicks && (age - kRecheckTicks) % kRetryTicks == 0) out.action = Action::kRecheck;
				return out;
			}
			if (a_in.ready) {
				out.action = Action::kReload;
				return out;
			}
			a_t.decided = a_t.pendingLogged = a_t.warned = false;   // the normal retry path below decides it
			a_t.reloadWait = true;
			a_t.waitTick = a_in.tick;
		}
		const auto wait = a_in.tick - a_t.waitTick;
		if (wait % kRetryTicks != 0) return out;
		if (a_in.ready) {
			out.action = Action::kDecide;
			return out;
		}
		if (!a_t.pendingLogged) {
			a_t.pendingLogged = true;
			a_t.logged = kPendingResult;
			out.action = Action::kPending;
		}
		if (!a_t.warned && wait >= kWarnTicks) {
			a_t.warned = true;
			out.warn = true;
		}
		return out;
	}

	// After the gate evaluated the cell for a_action (kDecide, kReload or kRecheck): keeps a_r as the decision in effect and
	// returns the note to log it with, or nothing when it equals the last line logged for this entry (a pending line in
	// between counts, so a decision after it is always logged).
	inline std::optional<std::string_view> Record(Track& a_t, Action a_action, const Result& a_r, std::uint64_t a_tick)
	{
		a_t.decided = true;
		if (a_action == Action::kRecheck || a_tick - a_t.entryTick >= kRecheckTicks) a_t.rechecked = true;   // late enough already
		const bool afterReload = a_action == Action::kReload || a_t.reloadWait;
		a_t.reloadWait = false;
		if (a_t.logged && *a_t.logged == a_r) return std::nullopt;
		a_t.logged = a_r;
		if (a_action == Action::kRecheck) return " (recheck at 300 ticks)"sv;
		return afterReload ? " (settings reloaded)"sv : ""sv;
	}
}
