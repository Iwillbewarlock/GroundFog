#include "PCH.h"

#include "IndoorProbe.h"

#include "EditorID.h"
#include "FogRenderer.h"
#include "Hooks.h"
#include "IndoorDump.h"
#include "IndoorNav.h"
#include "ResidentialRule.h"
#include "Settings.h"
#include "WeatherFog.h"

#include <Windows.h>

#include <fstream>
#include <map>
#include <span>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

// Step 0 of the indoor fog (PLAN-indoor-1a.md Part A). Everything here only reads engine state and writes the log and a
// dump file; nothing the game saves or draws changes. Every read of a structure that might not be ready is preceded by a
// "begin" line (the log flushes on info), so a crash names its section.
namespace IndoorProbe
{
	namespace
	{
		// The schedule counts ticks (frames); the seconds hold at 60 fps only, so the log prints real seconds beside the ticks.
		constexpr std::uint64_t kSeq1Ticks = 60;      // about 1 s after entering
		constexpr std::uint64_t kSeq2Ticks = 300;     // about 5 s: the full capture and the dump
		constexpr std::uint64_t kHooksTicks = 600;    // about 10 s: hook counts over the stay
		constexpr std::uint64_t kLastTry = 900;       // the full capture is retried until here when the cell is not ready
		constexpr std::uint64_t kTrackEvery = 30;     // track lines: the player's triangle checked twice a second
		constexpr float         kField = 6144.0f;     // the design's [Interior] WorldSize
		constexpr std::size_t   kHeightRays = 256;
		constexpr std::size_t   kCharRays = 64;       // the same down rays again with the character-controller layer
		constexpr std::size_t   kWidenRays = 128;
		constexpr std::size_t   kWallRays = 64;       // sides the walk rule blocked: is there a wall?
		constexpr std::size_t   kFilterRays = 64;     // down rays cast again with the shape collection filter on (PLAN: code review record, step 0, not verified)
		constexpr float         kFilterFraction = 1e-4f;   // a hit fraction differing by more than this counts as different
		constexpr float         kRayUp = 48.0f;       // down rays start this far over the navmesh height
		constexpr float         kRayDown = 96.0f;     //   and end this far under it
		constexpr float         kRayLevel = 16.0f;    // level rays this far over the floor
		constexpr std::size_t   kLightsLogged = 32;
		constexpr std::size_t   kMistLogged = 64;
		constexpr std::size_t   kRoomTestBudget = 4'000'000;   // triangles x rooms point tests at most

		struct Track
		{
			RE::FormID    id{ 0 };
			bool          interior{ false };
			std::uint64_t enterTick{ 0 };
			std::chrono::steady_clock::time_point enterTime{};
			bool          fullDone{ false };
			bool          hooksDone{ false };
			std::uint64_t calls{ 0 }, draws{ 0 }, noWorld{ 0 }, notMain{ 0 }, otherCamera{ 0 }, duplicates{ 0 }, notReady{ 0 };
			std::uint64_t effects{ 0 }, water{ 0 };
			// kept from the full capture for the track lines
			IndoorNav::Graph   graph;
			std::vector<float> dist;
			int                lastStatus{ -2 };
		};

		std::atomic<std::uint64_t> g_tick{ 0 };   // frames seen by Tick; read by the event sink on any thread
		Track                     g_cell;        // the main thread's (Tick and what it calls) only
		int                       g_mode{ 0 };   // [Debug] IndoorProbe as read at game start (Latch)
		// The last TESCellFullyLoadedEvent of an interior cell: cell form id (high 32 bits) and the low 32 bits of the tick, in
		// one atomic, read once per use, so the two are never taken from different events (Neon review 2026-11-27).
		std::atomic<std::uint64_t> g_loaded{ 0 };
		std::atomic<bool>          g_resetPending{ false };     // a game load or a new game: Tick clears the per-cell state
		std::atomic<bool>          g_offThreadLogged{ false };  // the frame hook ran off the main thread (logged once per run)
		std::atomic<RE::FormID>    g_renderCell{ 0 };           // the cell the render line was last logged for
		// IndoorProbe 2: cells whose authored mist this probe culled in this loaded game (main thread; cleared on a load), and of
		// those the ones whose first dump (made before the culling) was written, so it is kept (second review I6)
		std::unordered_set<RE::FormID> g_hiddenCells;
		std::unordered_set<RE::FormID> g_firstDumpCells;

		std::string LoadedEventText(RE::FormID a_id)
		{
			const auto v = g_loaded.load();
			if (static_cast<RE::FormID>(v >> 32) != a_id) return "not seen";
			const auto ago = static_cast<std::uint32_t>(static_cast<std::uint32_t>(g_tick.load()) - static_cast<std::uint32_t>(v));   // wraps, never negative
			return std::format("{} ticks ago", ago);
		}

		// Real seconds since the cell was entered, and the ticks.
		std::string Since()
		{
			const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_cell.enterTime).count();
			return std::format("{:.1f} s, {} ticks", seconds, g_tick - g_cell.enterTick);
		}

		std::string Hex(RE::FormID a_id) { return std::format("{:08X}", a_id); }

		std::string Name(const RE::TESForm* a_form)
		{
			if (!a_form) return "-";
			auto e = EditorIDOf(a_form);
			return e.empty() ? std::string("-") : e;
		}

		std::string Keywords(const RE::BGSKeywordForm* a_form)
		{
			if (!a_form || !a_form->keywords) return {};
			std::string out;
			for (std::uint32_t i = 0; i < a_form->numKeywords; ++i) {
				const auto* k = a_form->keywords[i];
				out += (out.empty() ? "" : ",") + (k ? Name(k) : std::string("null"));
			}
			return out;
		}

		std::string Lower(std::string a_text)
		{
			for (auto& c : a_text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
			return a_text;
		}

		std::string FileOf(const std::string& a_path)
		{
			const auto cut = a_path.find_last_of("\\/");
			return cut == std::string::npos ? a_path : a_path.substr(cut + 1);
		}

		bool OnMainThread()
		{
			auto* main = RE::Main::GetSingleton();
			return main && main->threadID == GetCurrentThreadId();
		}

		std::string ThreadText()
		{
			auto* main = RE::Main::GetSingleton();
			return std::format("thread {} (main {})", GetCurrentThreadId(), main ? main->threadID : 0u);
		}

		// The cell the player stands in, only when attached with its loaded data (Neon plan review 2026-11-27: re-checked at
		// every capture, never kept as a pointer between frames).
		RE::TESObjectCELL* ReadyCell(RE::FormID a_id, std::string& a_why)
		{
			auto* player = RE::PlayerCharacter::GetSingleton();
			auto* cell = player ? player->GetParentCell() : nullptr;
			if (!cell || cell->GetFormID() != a_id) {
				a_why = "the player's cell changed";
				return nullptr;
			}
			if (!cell->IsInteriorCell()) {
				a_why = "not an interior";
				return nullptr;
			}
			if (cell->cellState != RE::TESObjectCELL::CellState::kAttached || cell->cellDetached) {
				a_why = std::format("cell state {} detached {}", static_cast<int>(cell->cellState.underlying()), cell->cellDetached);
				return nullptr;
			}
			if (!cell->GetRuntimeData().loadedData) {
				a_why = "no loaded data";
				return nullptr;
			}
			return cell;
		}

		std::string CellTag(RE::TESObjectCELL* a_cell)
		{
			const auto* file = a_cell->GetFile(0);
			return std::format("{} {:06X} {}", file ? std::string(file->GetFilename()) : std::string("?"), a_cell->GetLocalFormID(), Name(a_cell));
		}

		// ---- counts (every seq) ----

		void LogCounts(RE::TESObjectCELL* a_cell, int a_seq, std::string_view a_note = {})
		{
			logger::info("[Indoor] begin counts seq {}", a_seq);
			const auto& rt = a_cell->GetRuntimeData();
			const auto* loaded = rt.loadedData;
			std::size_t navmeshes = 0, triangles = 0;
			if (rt.navMeshes) {
				for (const auto& nm : rt.navMeshes->navMeshes) {
					if (!nm) continue;
					++navmeshes;
					triangles += nm->triangles.size();
				}
			}
			const auto* graph = loaded ? loaded->portalGraph.get() : nullptr;
			std::size_t lights = 0, shadowLights = 0;
			if (auto* ssn = RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0]) {
				lights = ssn->GetRuntimeData().activeLights.size();
				shadowLights = ssn->GetRuntimeData().activeShadowLights.size();
			}
			logger::info("[Indoor] seq {} {}: {}, {}; state {}, refsFullyLoaded {}, fully-loaded event {}; navmeshes {} ({} triangles), portal graph {} ({} rooms), "
						 "active lights {} + {} shadow{}",
				a_seq, Hex(a_cell->GetFormID()), Since(), ThreadText(), static_cast<int>(a_cell->cellState.underlying()), loaded ? loaded->refsFullyLoaded : false,
				LoadedEventText(a_cell->GetFormID()), navmeshes, triangles, graph ? "yes" : "no", graph ? graph->rooms.size() : 0, lights, shadowLights, a_note);
		}

		// ---- identity, ownership, location, furniture ----

		void LogCell(RE::TESObjectCELL* a_cell)
		{
			logger::info("[Indoor] begin cell");
			const auto& rt = a_cell->GetRuntimeData();
			const auto  flags = a_cell->cellFlags;
			using F = RE::TESObjectCELL::Flag;
			const bool cantWait = (a_cell->GetFormFlags() & RE::TESObjectCELL::RecordFlags::kCantWait) != 0;
			auto*      owner = a_cell->GetOwner();
			const auto water = rt.waterHeight;
			logger::info("[Indoor] cell {} = {} '{}': ShowSky {} UseSkyLighting {} HasWater {} PublicArea {} CantWait {}; water height {} (finite {}), water objects {}, "
						 "water node {}; lighting template {}; owner {} {} ({})",
				Hex(a_cell->GetFormID()), CellTag(a_cell), a_cell->GetName() ? a_cell->GetName() : "", flags.all(F::kShowSky), flags.all(F::kUseSkyLighting),
				flags.all(F::kHasWater), flags.all(F::kPublicArea), cantWait, water, std::isfinite(water), rt.waterObjects.size(),
				rt.loadedData && rt.loadedData->waterNode ? "yes" : "no", rt.lightingTemplate ? Hex(rt.lightingTemplate->GetFormID()) + " " + Name(rt.lightingTemplate) : "none",
				owner ? Hex(owner->GetFormID()) : "-", Name(owner), owner ? static_cast<int>(owner->GetFormType()) : -1);
			auto* loc = a_cell->GetLocation();
			int   depth = 0;
			for (auto* l = loc; l && depth < 8; l = l->parentLoc, ++depth) {
				logger::info("[Indoor] location {} {} {} '{}': keywords {}", depth == 0 ? "own" : std::format("parent {}", depth), Hex(l->GetFormID()), Name(l),
					l->GetName() ? l->GetName() : "", Keywords(l));
			}
			if (!loc) logger::info("[Indoor] location: none");
		}

		struct MistRef
		{
			RE::FormID   base{ 0 };
			int          type{ 0 };
			std::string  model;
			RE::NiPoint3 pos, angle, bmin, bmax;
			float        scale{ 1.0f };
			bool         disabled{ false }, loaded3D{ false }, culled{ false };
			RE::NiAVObject* root{ nullptr };   // valid during this capture only (IndoorProbe 2: the save test)
		};

		bool IsMistModel(const std::string& a_file)
		{
			static constexpr std::string_view kPrefixes[] = { "fxmistlow", "fxvolumemist", "fxsmokewetmist", "fxmiststreet" };
			for (const auto p : kPrefixes) {
				if (a_file.rfind(p, 0) == 0) return true;
			}
			return false;
		}

		// References: furniture keywords, crypt / bed signs in model names, actors, and the authored mist.
		void ScanReferences(RE::TESObjectCELL* a_cell, std::vector<MistRef>& a_mist)
		{
			logger::info("[Indoor] begin references");
			std::map<std::string, int> furnitureKeywords, candidates;
			std::map<std::string, int> modelSigns;
			std::map<int, int>         types;
			int                        actors = 0, refs = 0, furniture = 0, containers = 0;
			static constexpr std::string_view kSigns[] = { "coffin", "urn", "sarcophag", "shrine", "altar", "bed", "throne", "anvil", "forge", "counter" };
			// ForEachReference holds the cell's spin lock for the whole walk: only the references are copied there (held by
			// NiPointer), the reading is done after (Neon review 2026-11-27).
			std::vector<RE::NiPointer<RE::TESObjectREFR>> held;
			held.reserve(4096);
			a_cell->ForEachReference([&held](RE::TESObjectREFR* a_ref) {
				held.emplace_back(a_ref);
				return RE::BSContainer::ForEachResult::kContinue;
			});
			for (const auto& ptr : held) {
				RE::TESObjectREFR* a_ref = ptr.get();
				if (!a_ref) continue;
				++refs;
				if (a_ref->As<RE::Actor>()) ++actors;
				auto* base = a_ref->GetBaseObject();
				if (!base) continue;
				const int type = static_cast<int>(base->GetFormType());
				++types[type];
				if (base->GetFormType() == RE::FormType::Furniture) {
					++furniture;
					if (const auto* kw = base->As<RE::BGSKeywordForm>(); kw && kw->keywords) {
						for (std::uint32_t i = 0; i < kw->numKeywords; ++i) ++furnitureKeywords[Name(kw->keywords[i])];
					}
				}
				if (base->GetFormType() == RE::FormType::Container) ++containers;
				const auto* model = base->As<RE::TESModel>();
				if (!model || !model->GetModel() || !*model->GetModel()) continue;
				const std::string path = Lower(model->GetModel());
				const std::string file = FileOf(path);
				for (const auto s : kSigns) {
					if (file.find(s) != std::string::npos) ++modelSigns[std::string(s)];
				}
				if (IsMistModel(file)) {
					MistRef m;
					m.base = base->GetFormID();
					m.type = type;
					m.model = path;
					m.pos = a_ref->GetPosition();
					m.angle = a_ref->GetAngle();
					m.bmin = a_ref->GetBoundMin();
					m.bmax = a_ref->GetBoundMax();
					m.scale = a_ref->GetScale();
					m.disabled = a_ref->IsDisabled();
					const auto* node = a_ref->Get3D();
					m.loaded3D = node != nullptr;
					m.culled = node && node->GetAppCulled();
					m.root = const_cast<RE::NiAVObject*>(node);
					a_mist.push_back(std::move(m));
				} else if (path.find("effects") != std::string::npos &&
						   (file.find("fog") != std::string::npos || file.find("mist") != std::string::npos || file.find("smoke") != std::string::npos)) {
					++candidates[file];
				}
			}
			auto top = [](const std::map<std::string, int>& a_counts, std::size_t a_most) {
				std::vector<std::pair<std::string, int>> v(a_counts.begin(), a_counts.end());
				std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
				std::string out;
				for (std::size_t i = 0; i < v.size() && i < a_most; ++i) out += std::format("{}{} {}", out.empty() ? "" : ", ", v[i].first, v[i].second);
				return out.empty() ? std::string("none") : out;
			};
			std::string typeText;
			for (const auto& [t, n] : types) typeText += std::format("{}{}:{}", typeText.empty() ? "" : " ", t, n);
			logger::info("[Indoor] references {}: actors {}, furniture {}, containers {}; base form types {}", refs, actors, furniture, containers, typeText);
			logger::info("[Indoor] furniture keywords: {}", top(furnitureKeywords, 24));
			logger::info("[Indoor] model-name signs (names only, not a rule): {}", top(modelSigns, 16));
			logger::info("[Indoor] mist: {} references with a listed model; other effects models named fog / mist / smoke: {}", a_mist.size(), top(candidates, 10));
			for (std::size_t i = 0; i < a_mist.size() && i < kMistLogged; ++i) {
				const auto& m = a_mist[i];
				const auto  size = (m.bmax - m.bmin) * m.scale;
				logger::info("[Indoor] mist {}: base {} type {} {} at ({:.0f}, {:.0f}, {:.0f}) angle ({:.2f}, {:.2f}, {:.2f}) scale {:.2f} bound ({:.0f}, {:.0f}, {:.0f})..({:.0f}, "
							 "{:.0f}, {:.0f}) scaled size {:.0f} x {:.0f} x {:.0f}; disabled {} 3D {} culled {}",
					i, Hex(m.base), m.type, m.model, m.pos.x, m.pos.y, m.pos.z, m.angle.x, m.angle.y, m.angle.z, m.scale, m.bmin.x, m.bmin.y, m.bmin.z, m.bmax.x, m.bmax.y,
					m.bmax.z, size.x, size.y, size.z, m.disabled, m.loaded3D, m.culled);
			}
		}

		// ---- residential signals (step 0b, PLAN B5: the rule of draft 4, read the way the gate would) ----

		struct ResidentialSession
		{
			std::unordered_set<RE::FormID> merchantContainers;   // references a vendor faction names as its merchant container
			bool                           built{ false };       // the data handler was there: the index can be trusted
		};

		// Built and logged once per session, at the first capture (a function-local static: nothing of it exists at
		// IndoorProbe 0): the vendor factions and their containers, the rule's keywords by editor id, the game version, po3 Tweaks.
		const ResidentialSession& Session()
		{
			static const ResidentialSession session = [] {
				logger::info("[Indoor] begin residential session");
				ResidentialSession s;
				std::size_t        factions = 0, vendors = 0, withChest = 0;
				if (auto* data = RE::TESDataHandler::GetSingleton()) {
					s.built = true;
					for (const auto* f : data->GetFormArray<RE::TESFaction>()) {
						if (!f) continue;
						++factions;
						if (!f->IsVendor()) continue;
						++vendors;
						if (const auto* chest = f->vendorData.merchantContainer) {
							++withChest;
							s.merchantContainers.insert(chest->GetFormID());
						}
					}
				}
				namespace RR = ResidentialRule;
				std::vector<std::string_view> names;
				for (const auto& list : { std::span<const std::string_view>(RR::kResidential), std::span<const std::string_view>(RR::kCivic),
						 std::span<const std::string_view>(RR::kDungeon), std::span<const std::string_view>(RR::kLineKeywords),
						 std::span<const std::string_view>(RR::kCraftKeywords) }) {
					names.insert(names.end(), list.begin(), list.end());
				}
				names.push_back(RR::kBedrollKeyword);
				std::size_t resolved = 0;
				std::string missing;
				for (const auto n : names) {
					if (RE::TESForm::LookupByEditorID<RE::BGSKeyword>(n)) {
						++resolved;
					} else {
						missing += std::format("{}{}", missing.empty() ? "" : ",", n);
					}
				}
				logger::info("[Indoor] residential session: factions {}, vendor factions {}, of them naming a readable merchant container {} ({} distinct "
							 "containers; the table: 665 / 601 / 503); the rule's keywords resolved by editor id {} of {} (missing: {}); game {}; po3 Tweaks {}",
					factions, vendors, withChest, s.merchantContainers.size(), resolved, names.size(), missing.empty() ? "none" : missing,
					REL::Module::get().version().string("."), GetModuleHandleW(L"po3_Tweaks.dll") ? "loaded" : "not loaded");
				return s;
			}();
			return session;
		}

		ResidentialRule::Kind KindOf(RE::FormType a_type)
		{
			using K = ResidentialRule::Kind;
			switch (a_type) {
			case RE::FormType::Static: return K::kStatic;
			case RE::FormType::MovableStatic: return K::kMovableStatic;
			case RE::FormType::Activator: return K::kActivator;
			case RE::FormType::TalkingActivator: return K::kTalkingActivator;
			case RE::FormType::Container: return K::kContainer;
			case RE::FormType::Furniture: return K::kFurniture;
			case RE::FormType::Door: return K::kDoor;
			case RE::FormType::Light: return K::kLight;
			default: return K::kOther;
			}
		}

		// The editor ids of a location's keywords (a keyword without one as its form id); false when the array cannot be read.
		bool LocationKeywords(const RE::BGSLocation* a_loc, std::vector<std::string>& a_out)
		{
			a_out.clear();
			if (!a_loc) return true;
			if (!a_loc->keywords) return a_loc->numKeywords == 0;
			bool readable = true;
			for (std::uint32_t i = 0; i < a_loc->numKeywords; ++i) {
				if (const auto* k = a_loc->keywords[i]) {
					const char* e = k->GetFormEditorID();
					a_out.emplace_back(e && *e ? std::string(e) : Hex(k->GetFormID()));
				} else {
					readable = false;
				}
			}
			return readable;
		}

		// Which references count (draft 4): every reference the cell holds, enabled or not; deleted ones and ones created at run
		// time (0xFF...) do not. Copied under the cell's lock, read after (as ScanReferences). The ini exception list is not read.
		// a_rows: the dump's residential records (the probe), or null (the interior gate).
		ResidentialRead ReadSignals(RE::TESObjectCELL* a_cell, IndoorDump::Residential* a_rows)
		{
			namespace RR = ResidentialRule;
			const auto&     session = Session();
			ResidentialRead read;
			auto&           s = read.signals;
			auto            unread = [&read](const char* a_signal) {
				if (read.unread.empty()) read.unread = a_signal;
			};
			const auto* loc = a_cell->GetLocation();
			const bool  ownRead = LocationKeywords(loc, s.own);
			const bool  parentRead = LocationKeywords(loc ? loc->parentLoc : nullptr, s.parent);
			if (!ownRead || !parentRead) unread("location");
			if (!session.built) unread("vendors");
			if (a_rows) {
				a_rows->own = s.own;
				a_rows->parent = s.parent;
			}
			std::vector<RE::NiPointer<RE::TESObjectREFR>> held;
			held.reserve(4096);
			a_cell->ForEachReference([&held](RE::TESObjectREFR* a_ref) {
				held.emplace_back(a_ref);
				return RE::BSContainer::ForEachResult::kContinue;
			});
			std::map<std::string, int> kits;
			auto& [counted, deleted, created, disabled, noBase, vendorActors, byParent, bySave, byNone, routesDiffer] = read.counts;
			for (const auto& ptr : held) {
				RE::TESObjectREFR* ref = ptr.get();
				if (!ref) continue;
				if (ref->IsDeleted()) {
					++deleted;
					continue;
				}
				if (ref->IsDynamicForm()) {   // 0xFF......: dropped items, summons, torches
					++created;
					continue;
				}
				++counted;
				// flag bit 0x800: CommonLib's IsDisabled() and IsInitiallyDisabled() read the same bit, the state at this moment
				const int  off = (ref->GetFormFlags() & RE::TESObjectREFR::RecordFlags::kInitiallyDisabled) != 0 ? 1 : 0;
				auto*      base = ref->GetBaseObject();
				const auto id = ref->GetFormID(), baseId = base ? base->GetFormID() : 0u;
				auto       row = [&](std::string a_signal) {
					if (a_rows) a_rows->refs.push_back({ id, baseId, std::move(a_signal), off });
				};
				disabled += off;
				if (session.merchantContainers.contains(id)) {
					++s.merchantContainers;
					row("merchant");
				}
				if (auto* teleport = ref->extraList.GetByType<RE::ExtraTeleport>()) {
					// The target door's cell: its parent cell, else its save parent cell (whether an unloaded target door has a
					// parent cell is not known; both are logged).
					const auto  linked = teleport->teleportData ? teleport->teleportData->linkedDoor.get() : RE::NiPointer<RE::TESObjectREFR>{};
					auto*       viaParent = linked ? linked->GetParentCell() : nullptr;
					auto*       viaSave = linked ? linked->GetSaveParentCell() : nullptr;
					auto*       target = viaParent ? viaParent : viaSave;
					const char* cls = !target ? "unresolved" : target == a_cell ? "same" : target->IsInteriorCell() ? "interior" : "exterior";
					(viaParent ? byParent : viaSave ? bySave : byNone)++;
					routesDiffer += viaParent && viaSave && viaParent != viaSave;
					(!target ? s.doorsUnresolved : target == a_cell ? s.doorsSame : target->IsInteriorCell() ? s.doorsInterior : s.doorsExterior)++;
					if (a_rows) {
						a_rows->doors.push_back({ id, cls, target ? target->GetFormID() : 0u, target && target->cellState == RE::TESObjectCELL::CellState::kAttached ? 1 : 0,
							viaParent ? "parent" : viaSave ? "save" : "none" });
					}
				}
				if (auto* actor = ref->As<RE::Actor>()) {   // placed actors: counted for the merchant line only (the rule reads no NPCs)
					if (const auto* npc = actor->GetActorBase()) {
						for (const auto& f : npc->factions) {
							if (f.faction && f.faction->IsVendor() && f.faction->vendorData.merchantContainer) {
								++vendorActors;
								row("vendor");
								break;
							}
						}
					}
					continue;
				}
				if (!base) {
					++noBase;
					unread("base");
					continue;
				}
				RR::Base b;
				b.kind = KindOf(base->GetFormType());
				const auto* model = base->As<RE::TESModel>();
				b.model = model && model->GetModel() ? model->GetModel() : "";
				if (const auto* furniture = base->As<RE::TESFurniture>()) {
					b.bench = static_cast<int>(furniture->workBenchData.benchType.underlying());
					if (furniture->keywords) {
						for (std::uint32_t i = 0; i < furniture->numKeywords; ++i) {
							const char* e = furniture->keywords[i] ? furniture->keywords[i]->GetFormEditorID() : nullptr;
							if (e && *e) b.keywords.emplace_back(e);   // the keyword's own BSFixedString: lives as long as the keyword
						}
					}
				}
				const unsigned tags = RR::TagsOf(b);
				const std::pair<unsigned, std::pair<int*, const char*>> signals[] = { { RR::kBed, { &s.beds, "bed" } }, { RR::kBedroll, { &s.bedrolls, "bedroll" } },
					{ RR::kCraft, { &s.crafting, "craft" } }, { RR::kFire, { &s.fire, "fire" } }, { RR::kCoffin, { &s.coffins, "coffin" } },
					{ RR::kLightRef, { &s.lights, "light" } } };
				for (const auto& [bit, target] : signals) {
					if (!(tags & bit)) continue;
					++*target.first;
					row(target.second);
				}
				if (tags & RR::kStaticRef) {
					if (const auto key = RR::KitKey(b.model); !key.empty()) {
						++kits[key];
						row(RR::KitSignal(key));   // one row per reference, so the offline compare can name missing and extra ones
					}
				}
			}
			const std::vector<std::pair<std::string, int>> kitList(kits.begin(), kits.end());
			if (a_rows) {
				for (const auto& [key, n] : kitList) a_rows->kits.push_back({ n, key });
			}
			s.kits = RR::RankKits(kitList);
			read.kitKeys = kits.size();
			return read;
		}

		void ReadResidential(RE::TESObjectCELL* a_cell, IndoorDump::Dump& a_dump)
		{
			logger::info("[Indoor] begin residential");
			namespace RR = ResidentialRule;
			auto& out = a_dump.residential;
			out = {};
			out.present = true;
			const auto  read = ReadSignals(a_cell, &out);
			const auto& s = read.signals;
			const auto& [counted, deleted, created, disabled, noBase, vendorActors, byParent, bySave, byNone, routesDiffer] = read.counts;
			const auto d = RR::Decide(s);   // as in step 0, an unread signal included (named at the end of the line)
			const auto& k = s.kits;
			auto list = [](const std::vector<std::string>& a_v) {
				std::string t;
				for (const auto& x : a_v) t += (t.empty() ? "" : ",") + x;
				return t.empty() ? std::string("-") : t;
			};
			out.values = { { "scope", RR::ScopeText(d.scope) }, { "lights", std::to_string(s.lights) }, { "beds", std::to_string(s.beds) },
				{ "bedrolls", std::to_string(s.bedrolls) }, { "crafting", std::to_string(s.crafting) }, { "fire", std::to_string(s.fire) },
				{ "coffins", std::to_string(s.coffins) }, { "merchantContainers", std::to_string(s.merchantContainers) },
				{ "vendorActors", std::to_string(vendorActors) }, { "doorsExterior", std::to_string(s.doorsExterior) },
				{ "doorsInterior", std::to_string(s.doorsInterior) }, { "doorsSame", std::to_string(s.doorsSame) },
				{ "doorsUnresolved", std::to_string(s.doorsUnresolved) }, { "fog", d.fog ? "1" : "0" }, { "line", d.line },
				{ "counted", std::to_string(counted) }, { "disabled", std::to_string(disabled) }, { "deleted", std::to_string(deleted) },
				{ "created", std::to_string(created) } };
			logger::info("[Indoor] residential {} {}: scope {}; lights {}, beds {}, bedrolls {}, crafting {}, fire sources {}, coffins and urns {}; merchant: "
						 "containers {}, vendor actors {}; load doors exterior {} interior {} same {} unresolved {} (target cell by parent cell {}, by save parent "
						 "{}, none {}; the two differ {}); kits {} (cave first {}, mine first {}, Nordic first {}, Imperial first {}, Riften first {}, cave in the "
						 "top three {}); own keywords {}; parent {}; decided: fog {} by line {} (exception list not read); references counted {} (disabled now "
						 "{}), deleted {} and created at run time {} left out, no base {}{}",
				Hex(a_cell->GetFormID()), CellTag(a_cell), RR::ScopeText(d.scope), s.lights, s.beds, s.bedrolls, s.crafting, s.fire, s.coffins, s.merchantContainers,
				vendorActors, s.doorsExterior, s.doorsInterior, s.doorsSame, s.doorsUnresolved, byParent, bySave, byNone, routesDiffer, read.kitKeys, k.caveFirst,
				k.mineFirst, k.nordicFirst, k.imperialFirst, k.riftenFirst, k.caveTop3, list(s.own), list(s.parent), d.fog ? "on" : "off", d.line, counted, disabled,
				deleted, created, noBase, read.unread.empty() ? std::string{} : "; unread signal: " + read.unread);
		}

		// ---- navmesh ----

		IndoorNav::Snapshot ReadNavmeshes(RE::TESObjectCELL* a_cell, std::size_t& a_obstacles)
		{
			logger::info("[Indoor] begin navmesh");
			IndoorNav::Snapshot snap;
			a_obstacles = 0;
			const auto* arr = a_cell->GetRuntimeData().navMeshes;
			if (!arr) return snap;
			for (const auto& ptr : arr->navMeshes) {
				const RE::NavMesh* nm = ptr.get();
				if (!nm) continue;
				IndoorNav::Mesh m;
				m.formId = nm->GetFormID();
				// No lock is known for these arrays (the thread that changes them is not known): a change during the copy is
				// only detected, by the triangles array's buffer and size before and after (code review 2026-11-28).
				const auto* triData = nm->triangles.data();
				const auto  triSize = nm->triangles.size();
				m.verts.reserve(nm->vertices.size());
				for (const auto& v : nm->vertices) m.verts.push_back({ v.location.x, v.location.y, v.location.z });
				m.tris.reserve(nm->triangles.size());
				for (const auto& t : nm->triangles) {
					IndoorNav::Tri out;
					for (int k = 0; k < 3; ++k) {
						out.v[k] = t.vertices[k];
						out.adj[k] = t.triangles[k];
					}
					out.flags = t.triangleFlags.underlying();
					m.tris.push_back(out);
				}
				for (const auto& e : nm->extraEdgeInfo) {
					// EDGE_EXTRA_INFO_TYPE is a plain number (0 - 3), not bits: compared by value (Neon plan review 2026-11-27)
					m.edges.push_back({ static_cast<std::uint32_t>(e.type.underlying()), e.portal.otherMeshID, e.portal.triangle, e.portal.edgeIndex });
				}
				for (const auto& d : nm->doorPortals) m.doorTris.push_back(d.owningTriangleIndex);
				for (const auto& d : nm->closedDoors) m.closedTris.push_back(d.triangleIndex);
				const auto obstacles = nm->obstacles.size();
				a_obstacles += obstacles;
				if (obstacles > 0) logger::info("[Indoor] navmesh {}: {} obstacles (triangles they change may be in the copy)", Hex(m.formId), obstacles);
				if (nm->triangles.data() != triData || nm->triangles.size() != triSize) {
					logger::warn("[Indoor] navmesh {}: triangles changed during read ({} before, {} after, buffer {})", Hex(m.formId), triSize, nm->triangles.size(),
						nm->triangles.data() != triData ? "moved" : "same");
				}
				snap.meshes.push_back(std::move(m));
			}
			return snap;
		}

		void LogNavmeshes(const IndoorNav::Snapshot& a_snap, const IndoorNav::Graph& a_g, double a_readMs, std::size_t a_obstacles)
		{
			float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
			for (const auto& m : a_snap.meshes) {
				std::size_t deleted = 0, overlap = 0, linked = 0, byType[4] = {};
				for (const auto& t : m.tris) {
					deleted += (t.flags & IndoorNav::kDeleted) != 0;
					overlap += (t.flags & IndoorNav::kOverlapping) != 0;
					for (int e = 0; e < 3; ++e) linked += (t.flags & (IndoorNav::kEdgeLink0 << e)) != 0;
				}
				for (const auto& e : m.edges) {
					if (e.type < 4) ++byType[e.type];
				}
				for (const auto& v : m.verts) {
					lo[0] = std::min(lo[0], v.x), lo[1] = std::min(lo[1], v.y), lo[2] = std::min(lo[2], v.z);
					hi[0] = std::max(hi[0], v.x), hi[1] = std::max(hi[1], v.y), hi[2] = std::max(hi[2], v.z);
				}
				logger::info("[Indoor] navmesh {}: {} vertices, {} triangles ({} deleted, {} overlapping), {} edge links; extra edge info {} (portal {}, ledge up {}, "
							 "ledge down {}, enable-disable portal {}), door portals {}, closed doors {}",
					Hex(m.formId), m.verts.size(), m.tris.size(), deleted, overlap, linked, m.edges.size(), byType[0], byType[1], byType[2], byType[3], m.doorTris.size(),
					m.closedTris.size());
			}
			const auto& s = a_g.stats;
			logger::info("[Indoor] navmeshes {}: read {:.2f} ms, obstacles {}, bounds ({:.0f}, {:.0f}, {:.0f})..({:.0f}, {:.0f}, {:.0f}); adjacency: plain {} (valid {}, "
						 "sharing the edge's vertices {}), link {} (index in edge info {}, in triangles {}; joined {}, corners matching {}, to other cells {}, ledges {}), "
						 "slots equal to 0x00FF {}, one-way {}, bad vertex {}, non-finite corner {}",
				a_snap.meshes.size(), a_readMs, a_obstacles, hi[0] < lo[0] ? 0.0f : lo[0], hi[0] < lo[0] ? 0.0f : lo[1], hi[0] < lo[0] ? 0.0f : lo[2],
				hi[0] < lo[0] ? 0.0f : hi[0], hi[0] < lo[0] ? 0.0f : hi[1], hi[0] < lo[0] ? 0.0f : hi[2], s.plainEdges, s.plainValid, s.plainShared, s.linkEdges, s.linkInEdgeInfo,
				s.linkInTris, s.linkJoined, s.linkShared, s.linkOutside, s.ledges, s.slot00FF, s.oneWay, s.badVertex, s.nonFinite);
		}

		void LogSurface(const IndoorNav::Summary& a_s)
		{
			auto sides = [](const char* a_name, const IndoorNav::SideCounts& c) {
				return std::format("{}: open {} no-floor {} not-adjacent {} step {} door {}, connected steps median {:.1f} p90 {:.1f} p99 {:.1f} max {:.1f}", a_name, c.open,
					c.noFloor, c.notAdjacent, c.step, c.door, IndoorNav::Percentile(c.connectedSteps, 0.5f), IndoorNav::Percentile(c.connectedSteps, 0.9f),
					IndoorNav::Percentile(c.connectedSteps, 0.99f), IndoorNav::Percentile(c.connectedSteps, 1.0f));
			};
			logger::info("[Indoor] surface {:.0f}: {}x{} texels, start node {}; any {}, levels 1/2/3+ {}/{}/{}; flood {} texels (nodes {}, doors {}, seams {}, conflicts {}); "
						 "band {} (only band {}, only flood {}, differ {}); widening +{} / +{}",
				a_s.texel, a_s.n, a_s.n, a_s.start, a_s.texelsAny, a_s.levels[0], a_s.levels[1], a_s.levels[2], a_s.floodTexels, a_s.reachedNodes, a_s.reachedDoors,
				a_s.seamsCrossed, a_s.floodConflicts, a_s.bandTexels, a_s.onlyBand, a_s.onlyFlood, a_s.bothDiffer, a_s.widen1, a_s.widen2);
			logger::info("[Indoor] sides {:.0f}: {}; {}; {}", a_s.texel, sides("1-hop", a_s.sides1), sides("2-hop", a_s.sides2), sides("walk", a_s.sidesWalk));
		}

		// ---- collision rays ----

		struct Ray
		{
			bool  hit{ false };
			float fraction{ 1.0f };
			int   layer{ -1 };
		};

		Ray Cast(RE::bhkWorld* a_world, const RE::NiPoint3& a_from, const RE::NiPoint3& a_to, RE::COL_LAYER a_layer, bool a_shapeFilter = false)
		{
			const float     s = RE::bhkWorld::GetWorldScale();
			RE::bhkPickData pick{};
			pick.rayInput.from = RE::hkVector4{ a_from.x * s, a_from.y * s, a_from.z * s, 0.0f };
			pick.rayInput.to = RE::hkVector4{ a_to.x * s, a_to.y * s, a_to.z * s, 0.0f };
			pick.rayInput.filterInfo.SetCollisionLayer(a_layer);   // system group 0: no group is taken from the engine's counter
			pick.rayInput.enableShapeCollectionFilter = a_shapeFilter;   // false (the default) except for the comparison rays
			// As SpellAimMarker's CastRay (Tracker.cpp:150-176, hits confirmed outdoors): from / to only, the world's read lock held
			// by the caller. pickFailed is checked too (Neon review 2026-11-27).
			a_world->PickObject(pick);
			Ray r;
			if (!pick.pickFailed && pick.rayOutput.rootCollidable && pick.rayOutput.hitFraction >= 0.0f && pick.rayOutput.hitFraction < 1.0f) {
				r.hit = true;
				r.fraction = pick.rayOutput.hitFraction;
				r.layer = static_cast<int>(pick.rayOutput.rootCollidable->GetCollisionLayer());
			}
			return r;
		}

		void CastProbes(RE::TESObjectCELL* a_cell, const IndoorNav::Analysis& a_a, std::vector<IndoorDump::Probe>& a_out)
		{
			logger::info("[Indoor] begin rays");
			auto* world = a_cell->GetbhkWorld();
			if (!world) {
				logger::info("[Indoor] rays: not measured: the cell has no physics world");
				return;
			}
			const auto  start = std::chrono::steady_clock::now();
			const auto& grid = a_a.grid;
			auto        cx = [&grid](std::size_t t) { return grid.cx(static_cast<int>(t % static_cast<std::size_t>(grid.n))); };
			auto        cy = [&grid](std::size_t t) { return grid.cy(static_cast<int>(t / static_cast<std::size_t>(grid.n))); };
			std::map<int, int> layers;
			RE::BSReadLockGuard lock{ world->worldLock };
			// navmesh height against collision height; the samples are spread in two dimensions, and so is every n-th of them
			const auto  heights = IndoorNav::SpreadSample(a_a.flood, kHeightRays);
			std::size_t filterRays = 0, filterDiffer = 0, filterHit = 0, filterFraction = 0, filterLayer = 0;
			for (std::size_t k = 0; k < heights.size(); ++k) {
				const auto  t = heights[k];
				const float x = cx(t), y = cy(t), z = a_a.flood.z[t];
				// the character-controller rays on every n-th sample, spread over the whole floor (Neon review 2026-11-27)
				const bool both = IndoorNav::InSubset(k, heights.size(), kCharRays);
				for (int pass = 0; pass < (both ? 2 : 1); ++pass) {
					const auto         layer = pass == 0 ? RE::COL_LAYER::kLOS : RE::COL_LAYER::kCharController;
					const RE::NiPoint3 from{ x, y, z + kRayUp }, to{ x, y, z - kRayDown };
					const auto         r = Cast(world, from, to, layer);
					const float        hitZ = z + kRayUp - r.fraction * (kRayUp + kRayDown);
					a_out.push_back({ pass == 0 ? 'H' : 'G', x, y, z, r.hit ? 1 : 0, r.hit ? hitZ : 0.0f, r.layer });
					if (pass == 0 && r.hit) ++layers[r.layer];
					// Whether enableShapeCollectionFilter changes hits is not known (PLAN: code review record, step 0): the same kLOS ray with it on, logged only.
					if (pass == 0 && both && filterRays < kFilterRays) {
						const auto f = Cast(world, from, to, layer, true);
						const bool hitDiff = f.hit != r.hit;
						const bool fractionDiff = f.hit && r.hit && std::fabs(f.fraction - r.fraction) > kFilterFraction;
						const bool layerDiff = f.hit && r.hit && f.layer != r.layer;
						++filterRays;
						filterHit += hitDiff;
						filterFraction += fractionDiff;
						filterLayer += layerDiff;
						filterDiffer += hitDiff || fractionDiff || layerDiff;
					}
				}
			}
			// blind widening: a wall between the floor texel and the widened one? a floor under the widened one?
			const auto ring = IndoorNav::Widen(a_a.flood, grid.n, 1);
			for (const auto& [t, u] : IndoorNav::WidenSample(a_a.flood, ring, grid.n, kWidenRays)) {
				const float z = a_a.flood.z[u];
				const float tx = cx(t), ty = cy(t);
				const RE::NiPoint3 from{ cx(u), cy(u), z + kRayLevel }, to{ tx, ty, z + kRayLevel };
				const auto w = Cast(world, from, to, RE::COL_LAYER::kLOS);
				const float length = std::hypot(tx - from.x, ty - from.y);   // one texel, or a diagonal one
				a_out.push_back({ 'W', tx, ty, z + kRayLevel, w.hit ? 1 : 0, w.hit ? w.fraction * length : 0.0f, w.layer });
				const auto f = Cast(world, { tx, ty, z + kRayUp }, { tx, ty, z - kRayDown }, RE::COL_LAYER::kLOS);
				a_out.push_back({ 'F', tx, ty, z, f.hit ? 1 : 0, f.hit ? z + kRayUp - f.fraction * (kRayUp + kRayDown) : 0.0f, f.layer });
			}
			// sides the walk rule blocked: is there a wall between the two texel centres? (Neon plan review 2026-11-27: false walls
			// inside open rooms are measured, not assumed)
			// From the lower texel at its floor + kRayLevel, so a step's wall is met (WallRay); X for level pairs, Y for step pairs.
			const auto&       pairs = a_a.sum.sidesWalk.notAdjacentPairs;
			const std::size_t wallRays = std::min(pairs.size(), kWallRays);
			const float       maxStep = IndoorNav::Params{}.stepPerTexel * grid.texel;   // the step limit the analysis used
			std::size_t       stepPairs = 0;
			for (std::size_t k = 0; k < wallRays; ++k) {
				const auto [t, u] = pairs[k * pairs.size() / wallRays];
				const auto ray = IndoorNav::WallRay(grid, a_a.flood, t, u, kRayLevel, maxStep);
				const auto w = Cast(world, { ray.from.x, ray.from.y, ray.from.z }, { ray.to.x, ray.to.y, ray.to.z }, RE::COL_LAYER::kLOS);
				stepPairs += ray.stepPair;
				a_out.push_back({ ray.stepPair ? 'Y' : 'X', ray.to.x, ray.to.y, ray.to.z, w.hit ? 1 : 0, w.hit ? w.fraction * grid.texel : 0.0f, w.layer });
			}
			const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			std::string  layerText;
			for (const auto& [l, n] : layers) layerText += std::format("{}{}:{}", layerText.empty() ? "" : " ", l, n);
			logger::info("[Indoor] rays: {} in {:.2f} ms; down-ray hit layers (kLOS) {}; wall-test rays {} level pairs, {} step pairs", a_out.size(), ms,
				layerText.empty() ? "none" : layerText, wallRays - stepPairs, stepPairs);
			logger::info("[Indoor] rays with the shape collection filter on: {} of {} down rays (kLOS) differ: hit {}, fraction over {} {}, layer {}", filterDiffer, filterRays,
				filterHit, kFilterFraction, filterFraction, filterLayer);
		}

		// ---- rooms and lights ----

		int RoomIndex(const RE::BSPortalGraph* a_graph, const RE::BSMultiBoundRoom* a_room)
		{
			if (!a_graph || !a_room) return -1;
			for (std::size_t i = 0; i < a_graph->rooms.size(); ++i) {
				if (a_graph->rooms[i].get() == a_room) return static_cast<int>(i);
			}
			return -1;
		}

		// Which rooms hold each reached floor triangle's centroid (+16 z). Through BSMultiBoundRoom::QPointWithin (a virtual on
		// the room, as SpellAimMarker's Marker.cpp RoomAt), only for rooms hung in the scene.
		void TestRooms(RE::TESObjectCELL* a_cell, const IndoorNav::Graph& a_g, const std::vector<float>& a_dist, IndoorDump::Dump& a_dump)
		{
			logger::info("[Indoor] begin rooms");
			const auto* loaded = a_cell->GetRuntimeData().loadedData;
			auto*       graph = loaded ? loaded->portalGraph.get() : nullptr;
			auto*       ssn = RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0];
			const auto* ssnGraph = ssn ? ssn->GetRuntimeData().portalGraph : nullptr;
			if (!graph) {
				logger::info("[Indoor] rooms: no portal graph (scene node's graph {})", ssnGraph ? "set" : "null");
				return;
			}
			std::size_t inScene = 0, roomLights = 0;
			for (const auto& r : graph->rooms) {
				if (!r) continue;
				inScene += r->parent ? 1 : 0;
				roomLights += r->lights.size();
			}
			a_dump.rooms = static_cast<int>(graph->rooms.size());
			std::size_t reached = 0;
			for (const auto d : a_dist) reached += d < IndoorNav::kUnreached;
			if (reached * graph->rooms.size() > kRoomTestBudget) {
				a_dump.roomTestSkipped = true;   // the dump says so: not "in no room"
				logger::info("[Indoor] rooms {}: in the scene {}, lights listed by rooms {}; point tests not measured: {} triangles x {} rooms is over the budget",
					graph->rooms.size(), inScene, roomLights, reached, graph->rooms.size());
				return;
			}
			const auto  start = std::chrono::steady_clock::now();
			std::size_t none = 0, one = 0, several = 0;
			for (std::size_t n = 0; n < a_g.size(); ++n) {
				if (!(a_dist[n] < IndoorNav::kUnreached)) continue;
				const auto&        c = a_g.centroid[n];
				const RE::NiPoint3 p{ c.x, c.y, c.z + 16.0f };
				int                first = -1, count = 0;
				for (std::size_t i = 0; i < graph->rooms.size(); ++i) {
					auto* room = graph->rooms[i].get();
					if (room && room->parent && room->QPointWithin(p)) {
						if (first < 0) first = static_cast<int>(i);
						++count;
					}
				}
				(count == 0 ? none : count == 1 ? one : several)++;
				a_dump.triRoom.push_back({ static_cast<int>(n), first, count });
			}
			const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			logger::info("[Indoor] rooms {}: in the scene {}, lights listed by rooms {}, same graph as the scene node {}; reached floor triangles in no room {}, in one {}, "
						 "in several {} ({:.2f} ms)",
				graph->rooms.size(), inScene, roomLights, ssnGraph == graph, none, one, several, ms);
		}

		void ReadLights(RE::TESObjectCELL* a_cell, const IndoorNav::Graph& a_g, IndoorDump::Dump& a_dump)
		{
			logger::info("[Indoor] begin lights");
			auto* ssn = RE::BSShaderManager::State::GetSingleton().shadowSceneNode[0];
			if (!ssn) {
				logger::info("[Indoor] lights: not measured: no shadow scene node");
				return;
			}
			const auto* loaded = a_cell->GetRuntimeData().loadedData;
			const auto* graph = loaded ? loaded->portalGraph.get() : nullptr;
			auto*       player = RE::PlayerCharacter::GetSingleton();
			const auto  pp = player ? player->GetPosition() : RE::NiPoint3{};
			struct Seen
			{
				float           d2;
				IndoorDump::Light l;
				float           fade;
				float           floorGap;   // light z over the floor under it, NaN: no floor within 1024 under it
				bool            shadow;
			};
			std::vector<Seen>                     seen;
			std::unordered_set<const RE::BSPortal*> portals;
			std::size_t                           otherGraph = 0, noGraph = 0;
			auto add = [&](RE::BSLight* a_bs, bool a_shadow) {
				if (!a_bs) return;
				const RE::NiLight* ni = a_bs->light.get();
				if (!ni) return;
				const auto& d = ni->GetLightRuntimeData();
				const auto& t = ni->world.translate;
				Seen        s{};
				s.l.x = t.x, s.l.y = t.y, s.l.z = t.z, s.l.radius = d.radius.x;
				s.l.flags = (a_bs->pointLight ? IndoorDump::kLightPoint : 0) | (a_bs->ambientLight ? IndoorDump::kLightAmbient : 0) |
				            (a_bs->dynamic ? IndoorDump::kLightDynamic : 0) | (a_bs->portalStrict ? IndoorDump::kLightPortalStrict : 0);
				s.l.portals = static_cast<int>(a_bs->portals.size());
				// rooms and portals only from a light tied to this cell's graph: a light of another graph could hold pointers
				// into rooms already gone (Neon review 2026-11-27); such lights are counted and flagged, not read. A cell
				// without a graph has no "this graph" (code review 2026-11-28: null == null read them).
				if (graph && a_bs->portalGraph == graph) {
					for (const auto* room : a_bs->rooms) s.l.rooms.push_back(RoomIndex(graph, room));
					for (const auto* portal : a_bs->portals) {
						if (portal) portals.insert(portal);
					}
				} else if (a_bs->portalGraph) {
					++otherGraph;
					s.l.flags |= IndoorDump::kLightOtherGraph;
				} else {
					++noGraph;
					s.l.flags |= IndoorDump::kLightNoGraph;
				}
				s.fade = d.fade;
				s.shadow = a_shadow;
				const int under = IndoorNav::TriangleUnder(a_g, t.x, t.y, t.z, 0.0f, 1024.0f);
				float     z = 0.0f;
				s.floorGap = under >= 0 && IndoorNav::HeightAt(a_g, static_cast<std::size_t>(under), t.x, t.y, z) ? t.z - z : NAN;
				s.d2 = (t.x - pp.x) * (t.x - pp.x) + (t.y - pp.y) * (t.y - pp.y) + (t.z - pp.z) * (t.z - pp.z);
				seen.push_back(std::move(s));
			};
			const auto& rt = ssn->GetRuntimeData();
			for (const auto& e : rt.activeLights) add(e.get(), false);
			for (const auto& e : rt.activeShadowLights) add(e.get(), true);
			std::sort(seen.begin(), seen.end(), [](const Seen& a, const Seen& b) { return a.d2 < b.d2; });
			std::size_t noRoom = 0, strict = 0, noFloor = 0;
			for (const auto& s : seen) {
				noRoom += s.l.rooms.empty() && (s.l.flags & IndoorDump::kLightOtherGraph) == 0;   // rooms not read is not "no room" (as IndoorDumpReport)
				strict += (s.l.flags & IndoorDump::kLightPortalStrict) != 0;
				noFloor += std::isnan(s.floorGap);
			}
			logger::info("[Indoor] lights {}: no room {}, portal-strict {}, no floor within 1024 under {}, tied to another portal graph {} (rooms not read), with no "
						 "portal graph {}; portals reached through lights {}",
				seen.size(), noRoom, strict, noFloor, otherGraph, noGraph, portals.size());
			for (std::size_t i = 0; i < seen.size() && i < kLightsLogged; ++i) {
				const auto& s = seen[i];
				std::string rooms;
				for (const int r : s.l.rooms) rooms += std::format("{}{}", rooms.empty() ? "" : ",", r);
				logger::info("[Indoor] light {}: at ({:.0f}, {:.0f}, {:.0f}) {:.0f} away, radius {:.0f}, fade {:.2f}, flags {}{}, rooms [{}], portals {}, over the floor {:.0f}", i,
					s.l.x - pp.x, s.l.y - pp.y, s.l.z - pp.z, std::sqrt(s.d2), s.l.radius, s.fade, s.l.flags, s.shadow ? " shadow" : "", rooms, s.l.portals, s.floorGap);
			}
			for (const auto& s : seen) a_dump.lights.push_back(s.l);
			for (const auto* p : portals) a_dump.portals.push_back({ RoomIndex(graph, p->entranceRoom), RoomIndex(graph, p->exitRoom) });
		}

		// ---- light values, sky, Linear Lighting ----

		std::string ColorText(const RE::Color& a_c) { return std::format("{},{},{}", a_c.red, a_c.green, a_c.blue); }
		std::string NiColorText(const RE::NiColor& a_c) { return std::format("{:.3f},{:.3f},{:.3f}", a_c.red, a_c.green, a_c.blue); }

		std::string InteriorText(const RE::INTERIOR_DATA& a_d)
		{
			const auto& dal = a_d.directionalAmbientLightingColors.directional;
			return std::format("ambient {} directional {} fog near {} far {} near {:.0f} far {:.0f} power {:.2f} clamp {:.2f} clip {:.0f}; DALC x+ {} x- {} y+ {} y- {} z+ {} z- {}; "
							   "inherit bits {:03X}",
				ColorText(a_d.ambient), ColorText(a_d.directional), ColorText(a_d.fogColorNear), ColorText(a_d.fogColorFar), a_d.fogNear, a_d.fogFar, a_d.fogPower,
				a_d.fogClamp, a_d.clipDist, ColorText(dal.x.max), ColorText(dal.x.min), ColorText(dal.y.max), ColorText(dal.y.min), ColorText(dal.z.max), ColorText(dal.z.min),
				a_d.lightingTemplateInheritanceFlags.underlying());
		}

		void LogLightValues(RE::TESObjectCELL* a_cell)
		{
			logger::info("[Indoor] begin light values");
			if (const auto* d = a_cell->GetLighting()) logger::info("[Indoor] light record cell: {}", InteriorText(*d));
			if (const auto* t = a_cell->GetRuntimeData().lightingTemplate) logger::info("[Indoor] light record template {}: {}", Hex(t->GetFormID()), InteriorText(t->data));
			auto& state = RE::BSShaderManager::State::GetSingleton();
			auto* ssn = state.shadowSceneNode[0];
			if (!ssn) return;
			const auto& rt = ssn->GetRuntimeData();
			if (const auto* fog = rt.fogProperty.get()) {
				logger::info("[Indoor] light engine fog: near {:.0f} far {:.0f} power {:.3f} clamp {:.3f}, colour near {} far {}", fog->nearDistance, fog->farDistance, fog->power,
					fog->clamp, NiColorText(fog->nearColor), NiColorText(fog->farColor));
			} else {
				logger::info("[Indoor] light engine fog: no fog property");
			}
			if (rt.sunLight && rt.sunLight->light) {
				const auto& d = rt.sunLight->light->GetLightRuntimeData();
				logger::info("[Indoor] light engine sun light: diffuse {} ambient {} fade {:.2f}", NiColorText(d.diffuse), NiColorText(d.ambient), d.fade);
			}
			const auto& m = state.directionalAmbientTransform;
			logger::info("[Indoor] light engine directional ambient: rows ({:.3f} {:.3f} {:.3f}) ({:.3f} {:.3f} {:.3f}) ({:.3f} {:.3f} {:.3f}), translate ({:.3f} {:.3f} {:.3f}), "
						 "scale {:.3f}",
				m.rotate.entry[0][0], m.rotate.entry[0][1], m.rotate.entry[0][2], m.rotate.entry[1][0], m.rotate.entry[1][1], m.rotate.entry[1][2], m.rotate.entry[2][0],
				m.rotate.entry[2][1], m.rotate.entry[2][2], m.translate.x, m.translate.y, m.translate.z, m.scale);
		}

		void LogSky()
		{
			logger::info("[Indoor] begin sky");
			auto*        sky = RE::Sky::GetSingleton();
			auto*        tes = RE::TES::GetSingleton();
			auto*        player = RE::PlayerCharacter::GetSingleton();
			float        land = 0.0f;
			const bool   haveLand = tes && player && tes->GetLandHeight(player->GetPosition(), land);
			logger::info("[Indoor] sky: mode {}, weather {}; TES interior cell {}; GetLandHeight at the player {} ({:.0f}); worldspace {}", sky ? static_cast<int>(sky->mode.underlying()) : -1,
				sky && sky->currentWeather ? Hex(sky->currentWeather->GetFormID()) + " " + Name(sky->currentWeather) : std::string("none"),
				tes && tes->interiorCell ? Hex(tes->interiorCell->GetFormID()) : std::string("none"), haveLand, land,
				player && player->GetWorldspace() ? Hex(player->GetWorldspace()->GetFormID()) : std::string("none"));
		}

		// The DLL's file version from its own version resource (no version.lib): the VS_FIXEDFILEINFO after its signature.
		std::string ModuleVersion(const wchar_t* a_name)
		{
			const HMODULE mod = GetModuleHandleW(a_name);
			if (!mod) return "not loaded";
			const HRSRC res = FindResourceW(mod, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(16));   // VS_VERSION_INFO, RT_VERSION
			const HGLOBAL data = res ? LoadResource(mod, res) : nullptr;
			const auto*   bytes = data ? static_cast<const std::uint8_t*>(LockResource(data)) : nullptr;
			const DWORD   size = res ? SizeofResource(mod, res) : 0;
			if (!bytes) return "no version resource";
			for (DWORD i = 0; i + 52 <= size; i += 4) {
				std::uint32_t sig = 0;
				std::memcpy(&sig, bytes + i, 4);
				if (sig != 0xFEEF04BD) continue;
				std::uint32_t ms = 0, ls = 0;
				std::memcpy(&ms, bytes + i + 8, 4);
				std::memcpy(&ls, bytes + i + 12, 4);
				return std::format("{}.{}.{}.{}", ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF);
			}
			return "version not found";
		}

		std::string ReadSmallFile(const std::filesystem::path& a_path)
		{
			std::ifstream in{ a_path, std::ios::binary };
			if (!in) return {};
			std::ostringstream s;
			s << in.rdbuf();
			return s.str();
		}

		std::string JsonStringAfter(const std::string& a_text, std::string_view a_key)
		{
			const auto k = a_text.find("\"" + std::string(a_key) + "\"");
			if (k == std::string::npos) return "absent";
			const auto colon = a_text.find(':', k);
			const auto v = colon == std::string::npos ? colon : a_text.find_first_not_of(" \t\r\n", colon + 1);
			if (v == std::string::npos) return "present";
			if (a_text[v] != '"') {   // a number, true / false or null: up to the next comma or brace (Neon review 2026-11-27)
				const auto end = a_text.find_first_of(",}\r\n", v);
				return a_text.substr(v, end == std::string::npos ? std::string::npos : end - v);
			}
			const auto q2 = a_text.find('"', v + 1);
			return q2 == std::string::npos ? std::string("present") : a_text.substr(v + 1, q2 - v - 1);
		}

		void LogLinearLighting()
		{
			wchar_t     exe[MAX_PATH]{};
			const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
			const auto  dir = (n > 0 && n < MAX_PATH ? std::filesystem::path(exe).parent_path() : std::filesystem::current_path()) / L"Data" / L"SKSE" / L"Plugins" / L"CommunityShaders";
			const auto  user = ReadSmallFile(dir / L"SettingsUser.json");
			const auto  def = ReadSmallFile(dir / L"SettingsDefault.json");
			auto        has = [](const std::string& a_text) { return a_text.empty() ? "file not read" : a_text.find("\"enableLinearLighting\"") != std::string::npos ? "yes" : "no"; };
			logger::info("[Indoor] linear-lighting: auto colour space {} (ColorSpace ini {}); CommunityShaders.dll {}; key enableLinearLighting user {} default {}; "
						 "\"Post Processing Mode\" user '{}' default '{}'",
				WeatherFog::AutoColorSpace(), Settings::colorSpace, ModuleVersion(L"CommunityShaders.dll"), has(user), has(def), JsonStringAfter(user, "Post Processing Mode"),
				JsonStringAfter(def, "Post Processing Mode"));
		}

		// ---- the full capture ----

		std::filesystem::path DumpPath(RE::TESObjectCELL* a_cell)
		{
			auto dir = logger::log_directory();
			if (!dir) return {};
			*dir /= "GroundFogIndoor";
			std::error_code ec;
			std::filesystem::create_directories(*dir, ec);
			if (ec) logger::warn("[Indoor] cannot create {}: {}", PathText(*dir), ec.message());
			// the full form id last: the replaced characters can make two cells' names alike (code review 2026-11-28)
			const auto* file = a_cell->GetFile(0);
			std::string name = std::format("{}_{:06X}_{}_{:08X}", file ? std::string(file->GetFilename()) : std::string("unknown"), a_cell->GetLocalFormID(), Name(a_cell),
				a_cell->GetFormID());
			for (auto& c : name) {
				if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-' && c != '.') c = '_';
			}
			return *dir / (name + ".txt");
		}

		void FullCapture(RE::TESObjectCELL* a_cell)
		{
			const auto start = std::chrono::steady_clock::now();
			auto*      player = RE::PlayerCharacter::GetSingleton();
			const auto pp = player->GetPosition();
			// IndoorProbe 2: this probe culled this cell's mist on an earlier visit, so a new dump would record its own culling; the
			// first dump is kept only when it was written (I6: a failed first write was "kept" for good)
			const RE::FormID cellId = a_cell->GetFormID();
			const bool       wasHidden = g_mode == 2 && g_hiddenCells.contains(cellId);
			const bool       keepDump = wasHidden && g_firstDumpCells.contains(cellId);
			LogCell(a_cell);
			IndoorDump::Dump dump;
			dump.cell = CellTag(a_cell);
			dump.player = { pp.x, pp.y, pp.z };

			std::size_t obstacles = 0;
			const auto  navStart = std::chrono::steady_clock::now();
			dump.snap = ReadNavmeshes(a_cell, obstacles);
			const double navMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - navStart).count();
			logger::info("[Indoor] begin analysis");
			g_cell.graph = IndoorNav::Build(dump.snap);
			LogNavmeshes(dump.snap, g_cell.graph, navMs, obstacles);
			const auto anaStart = std::chrono::steady_clock::now();
			const auto a16 = IndoorNav::Analyse(g_cell.graph, dump.player, kField, 16.0f);
			const auto a32 = IndoorNav::Analyse(g_cell.graph, dump.player, kField, 32.0f);
			const double anaMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - anaStart).count();
			LogSurface(a16.sum);
			LogSurface(a32.sum);
			g_cell.dist = a16.dist;   // the same flood (the start does not depend on the texel size)
			CastProbes(a_cell, a16, dump.probes);
			TestRooms(a_cell, g_cell.graph, g_cell.dist, dump);
			ReadLights(a_cell, g_cell.graph, dump);
			std::vector<MistRef> mist;
			ScanReferences(a_cell, mist);
			ReadResidential(a_cell, dump);
			// IndoorProbe 2: the save test of plan B4 Way B. Hides the authored mist by culling each reference's root 3D only (never
			// Disable(), which the save keeps); reload a save made now with IndoorProbe 1 and read the "culled" value of the mist lines.
			if (g_mode == 2) {
				std::size_t hidden = 0;
				for (auto& m : mist) {
					if (m.root && !m.culled && !m.disabled) {
						m.root->SetAppCulled(true);
						++hidden;
					}
				}
				logger::info("[Indoor] save test: {} of {} authored mist roots culled (IndoorProbe 2; save, quit, set IndoorProbe 1, load: the mist lines "
							 "must read culled false and the mist must show)",
					hidden, mist.size());
				if (hidden > 0) g_hiddenCells.insert(a_cell->GetFormID());
			}
			for (const auto& m : mist) {
				const int state = (m.disabled ? IndoorDump::kMistDisabled : 0) | (m.loaded3D ? IndoorDump::kMistLoaded3D : 0) | (m.culled ? IndoorDump::kMistCulled : 0);
				dump.mist.push_back({ m.pos.x, m.pos.y, m.pos.z, m.angle.x, m.angle.y, m.angle.z, m.scale, m.bmin.x, m.bmin.y, m.bmin.z, m.bmax.x, m.bmax.y, m.bmax.z, state });
			}
			LogLightValues(a_cell);
			LogSky();
			LogLinearLighting();

			logger::info("[Indoor] begin dump");
			const auto path = DumpPath(a_cell);
			bool       written = false;
			if (!path.empty() && !keepDump) {
				std::ofstream out{ path, std::ios::trunc };
				if (out) {
					IndoorDump::Write(out, dump);
					out.close();   // flushes first: a failed last write is seen here, not lost in the destructor
					written = !out.fail();
				}
			}
			if (written && !wasHidden && g_hiddenCells.contains(cellId)) g_firstDumpCells.insert(cellId);   // this capture culled the mist after reading it
			if (wasHidden && !keepDump) {
				logger::warn("[Indoor] dump {}: the first dump of this cell (made before this probe culled its mist) was not written; this one is {} and may record "
							 "the probe's own culling (mist lines with culled true)",
					Hex(cellId), written ? "written" : "NOT written either");
			}
			const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			logger::info("[Indoor] full capture {}: {:.1f} ms (navmesh read {:.2f}, two analyses {:.1f}); dump {} {}", Hex(a_cell->GetFormID()), ms, navMs, anaMs,
				keepDump ? "kept as it was (the first one, made before this probe culled the cell's mist):" : written ? "written to" : "NOT written to",
				path.empty() ? std::string("(no log folder)") : PathText(path));
		}

		// Twice a second after the full capture: where the player stands on the kept graph (Neon / GPT plan review
		// 2026-11-27: the stairs and level changes the flood must follow). A line only when the status changes.
		void TrackPlayer()
		{
			auto* player = RE::PlayerCharacter::GetSingleton();
			if (!player || g_cell.graph.size() == 0) return;
			const auto p = player->GetPosition();
			const int  node = IndoorNav::TriangleUnder(g_cell.graph, p.x, p.y, p.z);
			// -1 no triangle; 0 on the first flood's surface; 1 on a triangle the first flood did not reach
			const int status = node < 0 ? -1 : g_cell.dist[static_cast<std::size_t>(node)] < IndoorNav::kUnreached ? 0 : 1;
			if (status == g_cell.lastStatus) return;
			g_cell.lastStatus = status;
			float z = 0.0f;
			if (node >= 0) IndoorNav::HeightAt(g_cell.graph, static_cast<std::size_t>(node), p.x, p.y, z);
			logger::info("[Indoor] track {}: player ({:.0f}, {:.0f}, {:.0f}) {}", Since(), p.x, p.y, p.z,
				status < 0 ? std::string("on no navmesh triangle within -128..+48") :
							 std::format("on node {} (z {:.0f}, path {:.0f}){}", node, z, g_cell.dist[static_cast<std::size_t>(node)],
								 status == 1 ? ": NOT on the surface flooded at the capture" : ""));
		}

		void SnapshotCounts(Track& a_t)
		{
			const auto& s = FogRenderer::GetStats();
			const auto& o = Hooks::Order();
			a_t.calls = s.calls, a_t.draws = s.draws, a_t.noWorld = s.skipNoWorld, a_t.notMain = s.skipNotMainTarget, a_t.otherCamera = s.skipOtherCamera;
			a_t.duplicates = s.duplicates, a_t.notReady = s.skipNotReady, a_t.effects = o.effectsCalls, a_t.water = o.waterCalls;
		}

		void FlushHooks(const char* a_why)
		{
			if (!g_cell.interior || g_cell.hooksDone) return;
			g_cell.hooksDone = true;
			const auto& s = FogRenderer::GetStats();
			const auto& o = Hooks::Order();
			logger::info("[Indoor] hooks {} ({}, {}): draw calls {}, drawn {}, interior/no-world skips {}, not the main target {}, other camera {}, same frame {}, not "
						 "ready {}; RenderEffects calls {}, RenderWaterEffects calls {}",
				Hex(g_cell.id), a_why, Since(), s.calls - g_cell.calls, s.draws - g_cell.draws, s.skipNoWorld - g_cell.noWorld,
				s.skipNotMainTarget - g_cell.notMain, s.skipOtherCamera - g_cell.otherCamera, s.duplicates - g_cell.duplicates, s.skipNotReady - g_cell.notReady,
				o.effectsCalls - g_cell.effects, o.waterCalls - g_cell.water);
		}

		struct LoadedSink final : RE::BSTEventSink<RE::TESCellFullyLoadedEvent>
		{
			RE::BSEventNotifyControl ProcessEvent(const RE::TESCellFullyLoadedEvent* a_event, RE::BSTEventSource<RE::TESCellFullyLoadedEvent>*) override
			{
				// interior cells only: an exterior cell's event must not replace the interior's (code review 2026-11-28)
				if (a_event && a_event->cell && a_event->cell->IsInteriorCell()) {
					const auto id = a_event->cell->GetFormID();
					const auto tick = g_tick.load();
					g_loaded = (static_cast<std::uint64_t>(id) << 32) | static_cast<std::uint32_t>(tick);
					logger::info("[Indoor] event: interior cell {} fully loaded at tick {}, {}", Hex(id), tick, ThreadText());
				}
				return RE::BSEventNotifyControl::kContinue;
			}
		};
		LoadedSink g_sink;
	}

	ResidentialRead ReadResidentialSignals(RE::TESObjectCELL* a_cell) { return ReadSignals(a_cell, nullptr); }

	bool ReadLocationKeywords(const RE::BGSLocation* a_loc, std::vector<std::string>& a_out) { return LocationKeywords(a_loc, a_out); }

	void Latch(int a_mode) { g_mode = a_mode; }
	bool Active() { return g_mode != 0; }

	void Register()
	{
		if (auto* source = RE::ScriptEventSourceHolder::GetSingleton()) {
			source->AddEventSink<RE::TESCellFullyLoadedEvent>(&g_sink);
			logger::info("[Indoor] IndoorProbe on: interior cells are measured (log lines [Indoor], dumps in GroundFogIndoor beside the log); nothing new is drawn");
		} else {
			logger::warn("[Indoor] IndoorProbe on, but the script event source is missing: no cell-loaded events; captures still run from the frame hook");
		}
	}

	void Reset()
	{
		// The message may come on another thread: Tick clears the per-cell state on the main thread. g_loaded is cleared here, at
		// the message, before the load's own cell event (cleared in Tick it could lose that event; second review I5).
		g_loaded = 0;
		g_resetPending = true;
	}

	void Tick()
	{
		++g_tick;
		// Everything below reads engine state the main thread changes, and g_cell (code review 2026-11-28).
		if (!OnMainThread()) {
			if (!g_offThreadLogged.exchange(true)) {
				logger::info("[Indoor] the frame hook ran off the main thread ({}): nothing is measured on such calls (logged once)", ThreadText());
			}
			return;
		}
		if (g_resetPending.exchange(false)) {   // a game load or a new game: the cell is measured again, even the same one
			FlushHooks("a game was loaded");
			g_cell = Track{};
			g_hiddenCells.clear();
			g_firstDumpCells.clear();
			g_renderCell = 0;
		}
		auto* player = RE::PlayerCharacter::GetSingleton();
		auto* cell = player ? player->GetParentCell() : nullptr;
		const RE::FormID id = cell ? cell->GetFormID() : 0;
		if (id != g_cell.id) {
			FlushHooks("left the cell");   // before the new cell's counts start (Neon plan review 2026-11-27)
			g_cell = Track{};
			g_cell.id = id;
			g_cell.interior = cell && cell->IsInteriorCell();
			g_cell.enterTick = g_tick;
			g_cell.enterTime = std::chrono::steady_clock::now();
			if (g_cell.interior) {
				SnapshotCounts(g_cell);
			} else {
				g_renderCell = 0;   // the draw hook is not called outdoors: re-entering the same interior logs its render line again (I4)
			}
		}
		if (!g_cell.interior) return;
		const auto  age = g_tick - g_cell.enterTick;
		std::string why;
		if (age == 0 || age == kSeq1Ticks) {
			if (auto* ready = ReadyCell(g_cell.id, why)) {
				LogCounts(ready, age == 0 ? 0 : 1);
			} else {
				logger::info("[Indoor] seq {} {}: not ready ({}), {}", age == 0 ? 0 : 1, Hex(g_cell.id), why, ThreadText());
			}
		}
		if (!g_cell.fullDone && age >= kSeq2Ticks && age <= kLastTry && (age - kSeq2Ticks) % kSeq1Ticks == 0) {
			const bool lastTry = age + kSeq1Ticks > kLastTry;
			auto*      ready = ReadyCell(g_cell.id, why);
			// The full capture also waits for the cell's references (retried each second); the last try captures anyway and says so.
			const bool refs = ready && ready->GetRuntimeData().loadedData->refsFullyLoaded;
			if (ready && (refs || lastTry)) {
				LogCounts(ready, 2, refs ? std::string_view{} : std::string_view{ "; refs not fully loaded: captured anyway at the last try" });
				g_cell.fullDone = true;
				FullCapture(ready);
			} else if (lastTry) {
				logger::info("[Indoor] seq 2 {}: not measured: {} (retried until {})", Hex(g_cell.id), why, Since());
				g_cell.fullDone = true;
			}
		}
		if (age == kHooksTicks) FlushHooks("600 ticks");
		if (g_cell.fullDone && age > kSeq2Ticks && age % kTrackEvery == 0) TrackPlayer();
	}

	void AtDrawIndoors(const char* a_stage, std::uint32_t a_rawTargetIndex, std::uint32_t a_cellId)
	{
		// once per cell, by the cell the draw hook itself sees: it can run before Tick has seen a new cell (code review 2026-11-28)
		if (g_renderCell.exchange(a_cellId) == a_cellId) return;
		logger::info("[Indoor] begin render");
		auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
		if (!renderer) return;
		const auto index = a_rawTargetIndex < RE::RENDER_TARGET::kTOTAL ? a_rawTargetIndex : static_cast<std::uint32_t>(RE::RENDER_TARGET::kMAIN);
		REX::W32::D3D11_TEXTURE2D_DESC td{}, dd{};
		if (auto* tex = renderer->GetRuntimeData().renderTargets[index].texture) tex->GetDesc(&td);
		if (auto* tex = renderer->GetDepthStencilData().depthStencils[RE::RENDER_TARGET_DEPTHSTENCIL::kMAIN].texture) tex->GetDesc(&dd);
		auto*          ctx = reinterpret_cast<ID3D11DeviceContext*>(renderer->GetRuntimeData().context);
		D3D11_VIEWPORT vp{};
		UINT           bound = 0;   // how many viewports are bound; the first is read (Neon review 2026-11-27)
		if (ctx) ctx->RSGetViewports(&bound, nullptr);
		UINT count = bound > 0 ? 1u : 0u;
		if (ctx && count) ctx->RSGetViewports(&count, &vp);
		const auto ratios = FogRenderer::ReadSceneRatios();
		logger::info("[Indoor] render {} at '{}' indoors: target index {} (raw {}, kMAIN {}) {}x{} format {}; main depth {}x{} format {} samples {}; viewport {}x{} at ({}, "
					 "{}) depth {}..{} ({} bound); dynamic resolution {:.4f} x {:.4f} (table found {}); water and first-person depth: not measured without drawing",
			Hex(a_cellId), a_stage, index, a_rawTargetIndex, static_cast<std::uint32_t>(RE::RENDER_TARGET::kMAIN), td.width, td.height, static_cast<int>(td.format), dd.width, dd.height,
			static_cast<int>(dd.format), dd.sampleDesc.count, vp.Width, vp.Height, vp.TopLeftX, vp.TopLeftY, vp.MinDepth, vp.MaxDepth, bound, ratios.width, ratios.height,
			ratios.tableFound);
	}
}
