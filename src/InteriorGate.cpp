#include "PCH.h"

#include "InteriorGate.h"

#include "EditorID.h"
#include "GateRule.h"
#include "IndoorField.h"
#include "IndoorProbe.h"
#include "Settings.h"

#include <Windows.h>
#include <mutex>

// The game side of the interior gate: gathers the inputs of GateRule::Decide (the cell's key and flags, its location chain, the
// residential signals through the step-0 reader) and logs the decision. Main thread only; reads the engine, changes nothing.
namespace InteriorGate
{
	namespace
	{
		namespace G = GateRule;

		bool                                    g_active{ false };
		std::atomic<bool>                       g_resetPending{ false };
		std::uint64_t                           g_tick{ 0 };
		unsigned                                g_generation{ 0 };   // the settings load g_config was copied from
		std::optional<Settings::InteriorConfig> g_config;            // empty until the first active Tick (nothing allocated at 0); its list
		                                                             // without the entries the loaded files refuse (CheckList)
		G::CellList                             g_rawCells;          // the list as Settings gave it, to see whether a reload changed it
		G::CellList                             g_registeredCells;   // the list Register checked and logged (kDataLoaded)
		std::atomic<bool>                       g_registered{ false };   // set at the end of Register: no Tick before it (the main menu runs
		                                                                 // frames before kDataLoaded, when every file reads as not loaded)
		G::Track                                g_track;             // only the current interior cell's state is kept (GateRule::Step)
		bool                                    g_wasOn{ false };    // true while the gate's last settled state was kOn (invalidates on any drop/pending/off)
		G::Kind                                 g_activeKind{ G::Kind::kDungeon };
		std::uint32_t                           g_activeCellId{ 0 };
		std::mutex                              g_stateLock;
		ActiveState                             g_publicState;

		void PublishState(bool a_on, std::uint32_t a_cellId, G::Kind a_kind)
		{
			const std::scoped_lock lock(g_stateLock);
			g_publicState.on = a_on;
			g_publicState.cellFormId = a_on ? a_cellId : 0u;
			g_publicState.kind = a_kind;
			g_publicState.entryGen = IndoorField::CurrentGen();
		}

		bool OnMainThread()
		{
			auto* main = RE::Main::GetSingleton();
			return main && main->threadID == GetCurrentThreadId();
		}

		// As the probe's ReadyCell (attached, not detached, loaded data) plus refsFullyLoaded. Every frame: no text built here.
		bool Ready(const RE::TESObjectCELL* a_cell)
		{
			if (a_cell->cellState != RE::TESObjectCELL::CellState::kAttached || a_cell->cellDetached) return false;
			const auto* loaded = a_cell->GetRuntimeData().loadedData;
			return loaded && loaded->refsFullyLoaded;
		}

		// Why Ready is false, for the pending line and the warning only.
		std::string WhyNotReady(const RE::TESObjectCELL* a_cell)
		{
			if (a_cell->cellState != RE::TESObjectCELL::CellState::kAttached || a_cell->cellDetached) {
				return std::format("cell state {} detached {}", static_cast<int>(a_cell->cellState.underlying()), a_cell->cellDetached);
			}
			return a_cell->GetRuntimeData().loadedData ? "references not fully loaded" : "no loaded data";
		}

		struct Identity
		{
			std::optional<G::CellKey> key;
			std::string               plugin;   // as the file names itself, for the log
			bool                      light{ false };
			std::string               editorId;
		};

		bool IsLight(const RE::TESFile* a_file) { return G::IsLightFile(a_file->IsLight(), a_file->GetCompileIndex()); }

		Identity IdentityOf(const RE::TESObjectCELL* a_cell)
		{
			Identity                 id;
			std::vector<G::FileInfo> files;
			if (const auto* array = a_cell->sourceFiles.array) {
				for (std::uint32_t i = 0; i < array->size(); ++i) {
					const auto* f = (*array)[i];
					if (!f) break;   // the defining file must be first; a gap ends the list
					files.push_back({ f->GetFilename(), IsLight(f), f->GetCompileIndex(), f->GetSmallFileCompileIndex() });
				}
			}
			id.key = G::KeyOf(a_cell->GetFormID(), files);
			if (id.key) {
				id.plugin = std::string(files.front().name);
				id.light = files.front().light;
			}
			id.editorId = EditorIDOf(a_cell);
			return id;
		}

		void Log(const RE::TESObjectCELL* a_cell, const Identity& a_id, const G::Result& a_r, std::string_view a_note = {})
		{
			const auto line = G::LogLine(a_id.plugin, a_id.key ? a_id.key->local : a_cell->GetFormID(), a_id.light, a_id.key.has_value(), a_id.editorId, a_r);
			logger::info("{}{}", line, a_note);
		}

		G::Location ReadLocation(const RE::BGSLocation* a_loc)
		{
			G::Location l;
			l.readable = IndoorProbe::ReadLocationKeywords(a_loc, l.keywords);
			return l;
		}

		G::Result Evaluate(RE::TESObjectCELL* a_cell, const Identity& a_id)
		{
			G::Input in;
			in.listed = a_id.key ? G::Lookup(g_config->cells, *a_id.key) : -1;
			in.cellKey = a_id.key;
			if (const auto* lt = a_cell->GetRuntimeData().lightingTemplate) {
				in.lgtmEditorId = EditorIDOf(lt);
			}
			in.residentialFog = g_config->residentialFog;
			const auto* own = a_cell->GetLocation();
			for (const auto* loc : G::Walk(own, [](const RE::BGSLocation* a_l) { return a_l->GetFormID(); }, [](const RE::BGSLocation* a_l) { return a_l->parentLoc; })) {
				in.chain.push_back(ReadLocation(loc));
			}
			in.directParent = ReadLocation(own ? own->parentLoc : nullptr);
			if (G::NeedsSignals(in)) {
				auto read = IndoorProbe::ReadResidentialSignals(a_cell);
				in.signals = std::move(read.signals);
				in.unread = std::move(read.unread);
			}
			return G::Decide(in);
		}

		// kDataLoaded and when the gate takes a list: entries over a light plugin's 12 bits are removed (returned list); entries
		// of a plugin not loaded, naming no cell, or naming a cell whose runtime key is another (a record injected into another
		// plugin's ids) are logged, one line each. a_log false: only the removal (the lines were logged for this list already).
		G::CellList CheckList(const G::CellList& a_cells, bool a_log)
		{
			auto* data = RE::TESDataHandler::GetSingleton();
			if (!data) return a_cells;
			auto fileOf = [data](const std::string& a_plugin) {
				const auto* file = data->LookupModByName(a_plugin);
				const bool  loaded = file && file->compileIndex != 0xFF;
				return std::pair{ loaded, loaded && IsLight(file) };
			};
			auto kept = G::KeepUsable(a_cells, fileOf);
			if (!a_log) return kept;
			std::size_t found = 0;
			for (const auto& [key, value] : a_cells) {
				const auto [loaded, light] = fileOf(key.plugin);
				const auto text = G::KeyText(key.plugin, key.local, light);
				const auto check = G::CheckAgainstFile(key.local, loaded, light);
				if (check == G::FileCheck::kNotLoaded) {
					logger::info("[Indoor] gate list: {} = {}: the plugin is not loaded (the entry does nothing)", text, value);
					continue;
				}
				if (check == G::FileCheck::kOverLight) {
					logger::warn("[Indoor] gate list: {} = {} refused and removed: {} is a light plugin, its local ids have at most 3 hex digits (FFF)", text, value,
						key.plugin);
					continue;
				}
				const auto* form = data->LookupForm(key.local, key.plugin);
				const auto* cell = form ? form->As<RE::TESObjectCELL>() : nullptr;
				if (!cell) {
					logger::warn("[Indoor] gate list: {} = {} names no cell{}", text, value,
						form ? std::format(" (form type {})", static_cast<int>(form->GetFormType())) :
							   std::format(" (no form; if a mod injects a cell into {}'s id range, that cell cannot be named in [InteriorCells])", key.plugin));
					continue;
				}
				const auto runtime = IdentityOf(cell);
				if (!runtime.key || *runtime.key != key) {
					// The key of an injected record is usually over 6 hex digits (over FFF for a light plugin) and moves with the load
					// order, so no key to list is offered.
					logger::warn("[Indoor] gate list: {} = {} names {:08X} {}, which {}: such a cell cannot be named in [InteriorCells] (the entry does nothing)", text,
						value, cell->GetFormID(), runtime.editorId.empty() ? "-" : runtime.editorId,
						runtime.key ? std::format("{} defines (a record injected into {}'s id range)", runtime.plugin, key.plugin) : std::string("was created at run time"));
					continue;
				}
				++found;
			}
			logger::info("[Indoor] gate list: {} entries, {} name a cell by its runtime key, {} kept", a_cells.size(), found, kept.size());
			return kept;
		}

		// True when a reload changed what the gate reads (GateRule::CompareConfig). The refused entries are removed from every
		// copy; the list's lines are logged unless this is the first take of the list Register logged.
		bool TakeConfig()
		{
			g_generation = Settings::Generation();
			auto       cfg = Settings::Interior();
			const bool had = g_config.has_value();
			const auto change = G::CompareConfig(cfg.cells, cfg.residentialFog, had, g_rawCells, had && g_config->residentialFog, g_registeredCells);
			if (had && !change.changed) return false;
			g_rawCells = cfg.cells;
			cfg.cells = change.listChanged ? CheckList(cfg.cells, change.logList) : std::move(g_config->cells);
			g_config = std::move(cfg);
			return change.changed;
		}
	}

	void Latch(bool a_enable)
	{
		g_active = a_enable;
		if (!a_enable && OnMainThread()) {
			IndoorField::RestoreCulledMistMainThread(true);
		}
	}
	bool Active() { return g_active; }

	void Register()
	{
		namespace RR = ResidentialRule;
		std::vector<std::string_view> names;
		for (const auto& list : { std::span<const std::string_view>(RR::kResidential), std::span<const std::string_view>(RR::kCivic),
				 std::span<const std::string_view>(RR::kDungeon), std::span<const std::string_view>(RR::kLineKeywords),
				 std::span<const std::string_view>(RR::kCraftKeywords) }) {
			names.insert(names.end(), list.begin(), list.end());
		}
		names.push_back(RR::kBedrollKeyword);
		for (const auto& k : G::kKindKeywords) {
			if (std::find(names.begin(), names.end(), k.keyword) == names.end()) names.push_back(k.keyword);
		}
		for (const auto& k : G::kLocSetKeywords) {
			if (std::find(names.begin(), names.end(), k.keyword) == names.end()) names.push_back(k.keyword);
		}
		std::size_t resolved = 0;
		for (const auto n : names) {
			if (RE::TESForm::LookupByEditorID<RE::BGSKeyword>(n)) {
				++resolved;
			} else {
				logger::warn("[Indoor] gate: keyword {} not found by editor id (a rule line or kind that reads it never matches)", n);
			}
		}
		logger::info("[Indoor] gate on ([Interior] Enable): indoor ground fog 1a active (decisions logged as [Indoor] gate lines); keywords "
					 "resolved {} of {}",
			resolved, names.size());
		g_registeredCells = Settings::Interior().cells;   // a copy: g_config belongs to the main thread's Tick (its first copy removes the refused entries again)
		CheckList(g_registeredCells, true);
		g_registered.store(true, std::memory_order_release);
	}

	void Reset()
	{
		g_resetPending = true;
		// Restore live 3D before same-cell reload potentially reuses root nodes (Claude review #9); main thread guarded.
		if (OnMainThread()) {
			IndoorField::RestoreCulledMistMainThread(true);
		}
	}

	void Tick()
	{
		if (!OnMainThread() || !g_registered.load(std::memory_order_acquire)) return;   // nothing before kDataLoaded's Register
		++g_tick;
		const bool  reset = g_resetPending.exchange(false);   // first thing: a load into the same cell is decided again
		if (reset) {
			IndoorField::RestoreCulledMistMainThread(true);
		}
		const bool  reload = (!g_config || Settings::Generation() != g_generation) && TakeConfig();
		auto*       player = RE::PlayerCharacter::GetSingleton();
		auto*       cell = player ? player->GetParentCell() : nullptr;
		const bool  interior = cell && cell->IsInteriorCell();
		const bool  ready = interior && Ready(cell);
		const auto  out = G::Step(g_track, { cell ? cell->GetFormID() : 0, interior, ready, reload, reset, g_tick });
		if (out.dropped) {
			IndoorField::RestoreCulledMistMainThread(true);
			IndoorField::Invalidate();
			g_wasOn = false;
			g_activeCellId = 0;
			PublishState(false, 0, G::Kind::kDungeon);
		}
		if (cell && (out.action != G::Action::kNothing || out.warn)) {
			const auto        identity = IdentityOf(cell);
			const std::string why = out.action == G::Action::kPending || out.warn ? WhyNotReady(cell) : std::string{};
			if (out.action == G::Action::kPending) {
				if (g_wasOn) {
					IndoorField::RestoreCulledMistMainThread(false);
					IndoorField::Invalidate();
					g_wasOn = false;
					g_activeCellId = 0;
					PublishState(false, 0, G::Kind::kDungeon);
				}
				Log(cell, identity, G::kPendingResult, std::format(" ({}; retried every {} ticks)", why, G::kRetryTicks));
			} else if (out.action != G::Action::kNothing) {
				const auto r = Evaluate(cell, identity);
				if (r.state == G::State::kOn) {
					g_wasOn = true;
					g_activeKind = r.kind;
					g_activeCellId = cell->GetFormID();
					PublishState(true, g_activeCellId, g_activeKind);
				} else if (g_wasOn) {
					IndoorField::RestoreCulledMistMainThread(false);
					IndoorField::Invalidate();
					g_wasOn = false;
					g_activeCellId = 0;
					PublishState(false, 0, G::Kind::kDungeon);
				}
				if (const auto note = G::Record(g_track, out.action, r, g_tick)) Log(cell, identity, r, *note);
			}
			if (out.warn) {
				logger::warn("[Indoor] gate {:08X}: still not ready after {} ticks ({}); no fog until it is, retried every {} ticks", cell->GetFormID(), G::kWarnTicks, why,
					G::kRetryTicks);
			}
		}
		if (!Settings::enable || !Settings::enableWind || !(Settings::interiorDensityScale > 0.0f) || !(Settings::opacity > 0.0f)) {
			IndoorField::RestoreCulledMistMainThread(false);
			return;
		}
		if (g_wasOn && cell && interior && ready) {
			const IndoorFieldMath::MistConfig mistCfg{
				Settings::interiorVanillaMist,
				Settings::interiorVanillaMistScope,
				Settings::interiorVanillaMistSuppression,
				Settings::interiorBaseFloorScale,
				Settings::interiorVanillaMistBoost
			};
			IndoorField::TickMainThread(cell, Settings::interiorWorldSize, Settings::simResolution, mistCfg, Settings::recenterDistance);
			PublishState(true, g_activeCellId, g_activeKind);
		}
	}

	ActiveState Current()
	{
		const std::scoped_lock lock(g_stateLock);
		return g_publicState;
	}
}
