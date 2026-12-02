#include "FogSight.h"

#include "CallScan.h"
#include "FogSightFingerprint.h"
#include "FogSightMath.h"
#include "RaymarchShaders.h"
#include "Settings.h"

#include <d3d11.h>

namespace FogSight
{
	namespace
	{
		using Clock = std::chrono::steady_clock;

		constexpr int         kCopyEvery = 10;         // frames between copies of the column maps
		constexpr int         kFirstTry = 2;           // frames after a copy before the first Map
		constexpr int         kGiveUp = 120;           // frames after which a copy is dropped unread
		constexpr double      kMaxAge = 2.0;           // seconds a snapshot may be used (a copy every ~12 frames: 1 s ran out under 14 fps; reviewer 2026-11-21)
		constexpr int         kMaxLines = 600;         // pair lines a run
		constexpr double      kPairEvery = 1.0;        // seconds between two lines of the same pair
		constexpr std::size_t kFuncDump = 0x4000;      // bytes of code written to a file (the probe only)
		constexpr int         kLightEntryPoint = 47;   // BGSEntryPoint::ENTRY_POINT::kModDetectionLight
		constexpr std::size_t kMaxSites = 4;           // HandleEntryPoint calls hooked inside the detection function (1.6.1170 has 2)

		double Now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

		// ---- the snapshot the detection threads read ----
		std::mutex                      g_snapLock;
		std::shared_ptr<const Snapshot> g_snap;

		std::shared_ptr<const Snapshot> Current()
		{
			std::scoped_lock lock(g_snapLock);
			return g_snap;
		}

		// ---- render thread: staging copies ----
		struct Pending
		{
			ID3D11Texture2D*           col{ nullptr };
			ID3D11Texture2D*           up{ nullptr };
			int                        res{ 0 };
			bool                       waiting{ false };
			int                        frames{ 0 };       // since the copy
			int                        sinceCopy{ kCopyEvery };
			Snapshot                   meta;              // what the copy was, set at the copy
			std::atomic<std::uint64_t> copies{ 0 }, read{ 0 }, dropped{ 0 };
		};
		Pending       g_pend;
		std::atomic<std::uint32_t> g_gen{ 0 };      // raised by Clear (any thread)
		std::uint32_t              g_pendGen{ 0 };  // the generation the waiting copy was made in (render thread)
		std::shared_ptr<Snapshot>  g_pendSnap;      // its buffers, kept between retries (3.5 MB at 384 x 384)
		// Render-thread buffer pool: reuses Snapshot vectors once neither g_snap nor any detection thread holds a copy
		// (use_count == 1 means only the pool owns it, so no other thread can acquire a reference).
		std::array<std::shared_ptr<Snapshot>, 3> g_snapPool;
		std::uint32_t g_worldspace{ 0 };   // of the last copy (render thread)

		std::shared_ptr<Snapshot> AcquireSnap(const Snapshot& a_meta)
		{
			std::shared_ptr<Snapshot> out;
			for (auto& slot : g_snapPool) {
				if (slot && slot.use_count() == 1) {
					std::atomic_thread_fence(std::memory_order_acquire);   // synchronize with the last detection-thread release
					out = slot;
					break;
				}
			}
			if (!out) {
				out = std::make_shared<Snapshot>();
				for (auto& slot : g_snapPool) {
					if (!slot) {
						slot = out;
						break;
					}
				}
			}
			// Copy all metadata via Snapshot copy while preserving the pooled vectors' heap capacity.
			std::vector<float> col = std::move(out->col);
			std::vector<float> up = std::move(out->up);
			*out = a_meta;
			out->col = std::move(col);
			out->up = std::move(up);
			const auto n = static_cast<std::size_t>(a_meta.res);
			out->col.resize(n * n * 4);
			out->up.resize(n * n * 2);
			return out;
		}

		void ReleaseStaging()
		{
			for (auto** t : { &g_pend.col, &g_pend.up }) {
				if (*t) {
					(*t)->Release();
					*t = nullptr;
				}
			}
			g_pend.res = 0;
			g_pend.waiting = false;
		}

		bool MakeStaging(ID3D11DeviceContext* a_ctx, ID3D11Texture2D* a_src, DXGI_FORMAT a_format, ID3D11Texture2D*& a_out, int& a_res)
		{
			D3D11_TEXTURE2D_DESC d{};
			a_src->GetDesc(&d);
			if (d.Format != a_format || d.Width != d.Height || d.Width < 2 || d.MipLevels != 1 || d.ArraySize != 1 || d.SampleDesc.Count != 1) {
				return false;
			}
			a_res = static_cast<int>(d.Width);
			d.Usage = D3D11_USAGE_STAGING;
			d.BindFlags = 0;
			d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
			d.MiscFlags = 0;
			ID3D11Device* device = nullptr;
			a_ctx->GetDevice(&device);
			const bool ok = device && SUCCEEDED(device->CreateTexture2D(&d, nullptr, &a_out));
			if (device) {
				device->Release();
			}
			return ok;
		}

		void ReadPending(ID3D11DeviceContext* a_ctx)
		{
			if (++g_pend.frames < kFirstTry) {
				return;
			}
			// the snapshot's buffers before the Map, so a failed allocation cannot leave the textures mapped (Neon 2026-11-21)
			if (!g_pendSnap) {
				g_pendSnap = AcquireSnap(g_pend.meta);
			}
			const auto& snap = g_pendSnap;
			const auto  n = static_cast<std::size_t>(snap->res);
			D3D11_MAPPED_SUBRESOURCE mc{}, mu{};
			HRESULT                  hr = a_ctx->Map(g_pend.col, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mc);
			if (SUCCEEDED(hr)) {
				hr = a_ctx->Map(g_pend.up, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mu);
				if (FAILED(hr)) {
					a_ctx->Unmap(g_pend.col, 0);
				}
			}
			if (FAILED(hr)) {
				if (hr == DXGI_ERROR_WAS_STILL_DRAWING && g_pend.frames < kGiveUp) {
					return;   // next frame
				}
				g_pend.waiting = false;
				g_pendSnap.reset();
				++g_pend.dropped;
				return;
			}
			for (std::size_t y = 0; y < n; ++y) {
				std::memcpy(snap->col.data() + y * n * 4, static_cast<const std::uint8_t*>(mc.pData) + y * mc.RowPitch, n * 4 * sizeof(float));
				std::memcpy(snap->up.data() + y * n * 2, static_cast<const std::uint8_t*>(mu.pData) + y * mu.RowPitch, n * 2 * sizeof(float));
			}
			a_ctx->Unmap(g_pend.col, 0);
			a_ctx->Unmap(g_pend.up, 0);
			g_pend.waiting = false;
			++g_pend.read;
			std::shared_ptr<const Snapshot> done = std::move(g_pendSnap);
			g_pendSnap.reset();
			std::scoped_lock lock(g_snapLock);
			if (g_pendGen == g_gen.load()) {   // not a copy from before a Clear
				g_snap = std::move(done);
			}
		}

		// ---- the hook: the engine's kModDetectionLight call inside the detection function (DESIGN-fog-sight.md, v2) ----
		struct Site
		{
			bool           installed{ false };
			std::string    why{ "FogSight and FogSightProbe were 0 when the game started (restart needed)" };
			std::uintptr_t detectRva{ 0 };
			std::size_t    sites{ 0 };
		};
		Site g_site;
		std::atomic<bool>          g_apply{ false }, g_probe{ false };   // FogSight, FogSightProbe as last published
		std::atomic<float>         g_strength{ 1.0f };
		std::atomic<std::uint32_t> g_liveWorldspace{ 0 };   // where the player is now (0 = indoors / unknown): a snapshot of another one is not used

		std::atomic<std::uint64_t> g_calls{ 0 }, g_lightCalls{ 0 }, g_playerPairs{ 0 }, g_fogPairs{ 0 }, g_noSnap{ 0 }, g_dimmed{ 0 };
		std::atomic<int>           g_lines{ 0 };
		std::mutex                 g_logLock;
		std::unordered_map<std::uint64_t, double> g_lastLine;   // pair -> time of its last line
		std::vector<std::uint32_t>                g_threads;    // distinct calling threads (first 8)
		std::atomic<bool>                         g_threadsFull{ false };
		std::uint32_t                             g_mainThread{ 0 };

		std::uintptr_t Rva(std::uintptr_t a_address) { return a_address - REL::Module::get().base(); }

		// The actor's height in game units as the engine last cached it (AIProcess high data, written by Actor::GetHeight:
		// bounds x reference scale x NPC and race height). Only read: Actor::GetHeight also writes the cache, and this runs
		// on the detection threads (no node is read off the main thread either). Not cached (no high process, or never
		// asked): reference scale x NPC and race height x a human's 128, from the records; a creature whose own size is in
		// its skeleton then counts as a human, as in 0.4.0. a_cached says which.
		// The read is guarded: nothing proves the process data cannot be released or replaced while a detection thread
		// reads it (Codex 2026-11-22). A fault gives 0, which falls back to the records.
		float ReadCachedHeight(const RE::Actor* a_actor) noexcept
		{
			__try {
				const auto* const p = a_actor->GetActorRuntimeData().currentProcess;
				return p && p->high ? p->high->cachedActorHeight : 0.0f;
			} __except (EXCEPTION_EXECUTE_HANDLER) {
				return 0.0f;
			}
		}

		float ActorHeight(const RE::Actor* a_actor, bool* a_cached)
		{
			const float h = ReadCachedHeight(a_actor);
			*a_cached = ValidHeight(h) == h;
			return *a_cached ? h : a_actor->GetBaseHeight() * kHumanHeight;
		}

		// After the engine's own kModDetectionLight call: the fog between the two dims the light (FogSight 1), and the
		// probe logs the pairs that include the player. a_before = the light the engine handed to the perks.
		void AfterLight(RE::Actor* a_target, RE::Actor* a_observer, float* a_light, float a_before)
		{
			++g_lightCalls;
			const bool  apply = g_apply.load(std::memory_order_relaxed), probe = g_probe.load(std::memory_order_relaxed);
			const float strength = g_strength.load(std::memory_order_relaxed);
			const float light = *a_light;
			if ((!apply && !probe) || !a_target || !a_observer || !std::isfinite(light)) {
				return;
			}
			if (!probe && (!(light > 0.0f) || !(strength > 0.0f))) {
				return;   // nothing the fog could dim: no positions, no snapshot, no line
			}
			auto* const player = RE::PlayerCharacter::GetSingleton();
			const bool  withPlayer = player && (a_observer == player || a_target == player);
			if (!apply && !withPlayer) {
				return;   // log only, and not a pair the log keeps
			}
			const auto   ps = a_observer->GetPosition(), pt = a_target->GetPosition();
			bool         obsCached = false, tgtCached = false;
			const float  obsHeight = ActorHeight(a_observer, &obsCached), tgtHeight = ActorHeight(a_target, &tgtCached);
			const auto   obsAt = HeightsFor(obsHeight), tgtAt = HeightsFor(tgtHeight);
			const bool   sneaking = a_target->AsActorState()->IsSneaking();
			const float  from[3]{ ps.x, ps.y, ps.z + obsAt.eye }, to[3]{ pt.x, pt.y, pt.z + (sneaking ? tgtAt.sneak : tgtAt.body) };
			float        T = 1.0f;
			double       age = -1.0;
			const auto   snap = Current();
			const double now = Now();
			if (snap && now - snap->time <= kMaxAge && snap->worldspace == g_liveWorldspace.load(std::memory_order_relaxed)) {
				T = SightTransmittance(*snap, from, to);
				age = now - snap->time;
			} else {
				++g_noSnap;
			}
			const float dimmed = DimLight(light, T, strength);
			if (apply && dimmed < light) {
				*a_light = dimmed;
				++g_dimmed;
			}
			if (!probe) {
				return;
			}
			if (!withPlayer) {
				return;   // pairs without the player leave here without a lock
			}
			++g_playerPairs;
			if (T < 0.999f) {
				++g_fogPairs;
			}
			const std::uint32_t thread = ::GetCurrentThreadId();
			if (!g_threadsFull.load(std::memory_order_relaxed) && g_lines.load() < kMaxLines) {
				std::scoped_lock lock(g_logLock);
				if (std::find(g_threads.begin(), g_threads.end(), thread) == g_threads.end()) {
					g_threads.push_back(thread);
				}
				if (g_threads.size() >= 8) {
					g_threadsFull = true;
				}
			}
			if (g_lines.load() >= kMaxLines) {
				return;
			}
			const std::uint64_t key = (static_cast<std::uint64_t>(a_observer->GetFormID()) << 32) | a_target->GetFormID();
			{
				std::scoped_lock lock(g_logLock);
				if (g_lines.load() >= kMaxLines) {
					return;
				}
				auto& last = g_lastLine[key];
				if (now - last < kPairEvery) {
					return;
				}
				last = now;
				++g_lines;
			}
			const float dist = std::sqrt((to[0] - from[0]) * (to[0] - from[0]) + (to[1] - from[1]) * (to[1] - from[1]) + (to[2] - from[2]) * (to[2] - from[2]));
			logger::info("[FogSight] {:08X} looks at {:08X}: light {:.2f} before the perks, {:.2f} after (engine integer {}), fog T {:.4f} -> {:.2f} (integer {}){}; "
						 "distance {:.0f}, snapshot age {:.2f} s, thread {}{}; eye {:.0f} (height {:.0f}{}), target point {:.0f}{} (height {:.0f}{})",
				a_observer->GetFormID(), a_target->GetFormID(), a_before, light, EngineRound(light), T, dimmed, EngineRound(dimmed),
				apply ? ", applied" : ", not applied (log only)", dist, age, thread, thread == g_mainThread ? " (main)" : "",
				obsAt.eye, ValidHeight(obsHeight), obsCached ? "" : ", from the records", to[2] - pt.z, sneaking ? " crouched" : "",
				ValidHeight(tgtHeight), tgtCached ? "" : ", from the records");
		}

		// One thunk per hooked HandleEntryPoint call; each keeps the target it replaced. The four values are passed on as
		// they arrived (every call of it in the detection function passes at most four, all in registers: the dump), and
		// what the original returns is returned. Only entry point 47 is looked at.
		template <std::size_t I>
		struct EntrySite
		{
			static std::uintptr_t thunk(std::int32_t a_entryPoint, RE::Actor* a_owner, std::uintptr_t a_arg3, std::uintptr_t a_arg4)
			{
				++g_calls;
				float      before = 0.0f;
				const bool isLight = a_entryPoint == kLightEntryPoint && a_arg3 > 0x10000 && a_arg4 > 0x10000;
				if (isLight) {
					before = *reinterpret_cast<const float*>(a_arg4);   // the engine's own local, set just before the call
				}
				const auto result = func(a_entryPoint, a_owner, a_arg3, a_arg4);
				if (isLight) {
					// kModDetectionLight: the perk owner is the target, the third value the observer, the fourth the light
					AfterLight(a_owner, reinterpret_cast<RE::Actor*>(a_arg3), reinterpret_cast<float*>(a_arg4), before);
				}
				return result;
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};

		template <std::size_t... I>
		void InstallSites(const std::vector<std::uintptr_t>& a_sites, std::index_sequence<I...>)
		{
			((I < a_sites.size() ? (void)(EntrySite<I>::func = SKSE::GetTrampoline().write_call<5>(a_sites[I], EntrySite<I>::thunk)) : (void)0), ...);
		}

		// Writes a_size bytes of game code at a_address to a file beside the log (clipped to the code segment).
		void DumpCode(const char* a_file, std::uintptr_t a_address, std::size_t a_size)
		{
			const auto text = REL::Module::get().segment(REL::Segment::textx);
			if (a_address < text.address() || a_address >= text.address() + text.size()) {
				return;
			}
			a_size = std::min(a_size, static_cast<std::size_t>(text.address() + text.size() - a_address));
			auto dir = logger::log_directory();
			if (!dir) {
				return;
			}
			const auto    path = *dir / a_file;
			std::ofstream out(path, std::ios::binary | std::ios::trunc);
			if (!out) {
				logger::warn("[FogSight] could not write {}", PathText(path));
				return;
			}
			out.write(reinterpret_cast<const char*>(a_address), static_cast<std::streamsize>(a_size));
			logger::info("[FogSight] wrote {} bytes of code at RVA {:X} to {}", a_size, Rva(a_address), PathText(path));
		}

		// The detection function: on AE its own id; on SE/VR the target of the call po3's plugins hook (function 41659 + 0x526),
		// as long as no plugin has rewritten that call. 0 = not found.
		std::uintptr_t FindDetectionFunction()
		{
			const auto     text = REL::Module::get().segment(REL::Segment::textx);
			const auto     inText = [&](std::uintptr_t a) { return a >= text.address() && a < text.address() + text.size(); };
			std::uintptr_t fromSite = 0;
			const auto     site = REL::RelocationID(41659, 42742).address() + REL::Relocate(0x526, 0x67B);
			if (inText(site) && inText(site + 4) && *reinterpret_cast<const std::uint8_t*>(site) == 0xE8) {
				std::int32_t rel = 0;
				std::memcpy(&rel, reinterpret_cast<const void*>(site + 1), sizeof(rel));
				const auto target = site + 5 + static_cast<std::intptr_t>(rel);
				if (inText(target)) {
					fromSite = target;
				}
			}
#if !defined(EXCLUSIVE_SKYRIM_VR)
			if (REL::Module::IsAE()) {
				const auto byId = REL::ID(37774).address();   // read from the 1.6.1170 dump: the function that call reaches
				if (fromSite && fromSite != byId) {
					logger::warn("[FogSight] the detection function by id is RVA {:X}, the outer call reaches RVA {:X}; using the id", Rva(byId), Rva(fromSite));
				}
				return byId;
			}
#endif
			return fromSite;
		}
	}

	void Install()
	{
		if (!Settings::fogSight && !Settings::fogSightProbe) {
			return;
		}
#if defined(EXCLUSIVE_SKYRIM_VR)
		logger::warn("[FogSight] experimental VR opt-in: attempting detection hook (guarded by FogSightFingerprint)");
#endif
		g_mainThread = ::GetCurrentThreadId();
		const auto detect = FindDetectionFunction();
		if (!detect) {
			g_site.why = "the detection function was not found (another plugin rewrote the call that leads to it)";
			logger::error("[FogSight] {}; fog sight stays off", g_site.why);
			return;
		}
		g_site.detectRva = Rva(detect);
		DWORD64     imageBase = 0;
		const auto* entry = ::RtlLookupFunctionEntry(static_cast<DWORD64>(detect), &imageBase, nullptr);
		if (!entry || imageBase + entry->BeginAddress != detect || entry->EndAddress <= entry->BeginAddress) {
			g_site.why = "the detection function's address is not the start of a function";
			logger::error("[FogSight] RVA {:X}: {}; fog sight stays off", g_site.detectRva, g_site.why);
			return;
		}
		const std::size_t size = entry->EndAddress - entry->BeginAddress;
		if (Settings::fogSightProbe) {
			DumpCode("GroundFog_detect_callee.bin", detect, std::max(size, kFuncDump));
#if !defined(EXCLUSIVE_SKYRIM_VR)
			if (REL::Module::IsAE()) {
				DumpCode("GroundFog_detect_formula.bin", REL::ID(26365).address(), kFuncDump);   // the function the light goes into (callee +0x5B9)
			}
#endif
		}
		// every direct call to BGSEntryPoint::HandleEntryPoint inside the function; which entry point each one is for is
		// read at run time from the call itself (a byte pattern before the call could match another call: Codex and Neon).
		// The bytes before each call only gate the install (FogSightFingerprint.h); they do not find the calls.
		const auto                          handle = REL::RelocationID(23073, 23526).address();
		const std::span<const std::uint8_t> code{ reinterpret_cast<const std::uint8_t*>(detect), size };
		const auto                          hits = CallScan::FindCallsTo(code, detect, handle);
		if (hits.empty() || hits.size() > kMaxSites) {
			g_site.why = std::format("{} calls to HandleEntryPoint in the detection function (1 to {} expected; another plugin may have rewritten them)", hits.size(), kMaxSites);
			logger::error("[FogSight] {}; fog sight stays off", g_site.why);
			return;
		}
		std::vector<std::uintptr_t> sites;
		std::vector<std::size_t>    offsets;
		std::string                 where;
		for (const auto& h : hits) {
			sites.push_back(detect + h.offset);
			offsets.push_back(h.offset);
			where += std::format("{}+{:X}", where.empty() ? "" : ", ", h.offset);
		}
		const auto runtime = REL::Module::get().version().string(".");
		const auto shapes = FogSightFingerprint::Check(code, offsets);
		if (shapes.firstUnknown) {
			// 48 bytes before the call, the call and 16 bytes after it: enough to add the shape from a tester's log
			const std::size_t at = *shapes.firstUnknown, from = at - std::min<std::size_t>(at, 48), to = std::min(size, at + 5 + 16);
			std::string       bytes;
			for (std::size_t i = from; i < to; ++i) {
				bytes += std::format("{}{:02X}", bytes.empty() ? "" : " ", code[i]);
			}
			g_site.why = std::format("runtime {}: the HandleEntryPoint call at +{:X} in the detection function at RVA {:X} ({} bytes; calls {}) does not match a shape "
									 "verified on 1.6.1170; bytes +{:X} to +{:X}: {}",
				runtime, at, g_site.detectRva, size, where, from, to - 1, bytes);
			logger::error("[FogSight] {}; fog sight stays off", g_site.why);
			return;
		}
		if (!shapes.hasEntryPoint47) {
			g_site.why = std::format("runtime {}: no HandleEntryPoint call in the detection function at RVA {:X} ({} bytes; calls {}) matches the light call's shape verified on 1.6.1170 "
									 "(another plugin may have rewritten it)",
				runtime, g_site.detectRva, size, where);
			logger::error("[FogSight] {}; fog sight stays off", g_site.why);
			return;
		}
		InstallSites(sites, std::make_index_sequence<kMaxSites>{});
		g_site.sites = sites.size();
		g_apply = Settings::fogSight != 0;
		g_probe = Settings::fogSightProbe != 0;
		g_strength = Settings::fogSightStrength;
		g_site.installed = true;
		g_site.why = "installed";
		logger::info("[FogSight] hooked {} perk entry point call(s) in the detection function at RVA {:X} ({} bytes): {}; FogSight {}, strength {:.2f}, probe {}",
			sites.size(), g_site.detectRva, size, where, Settings::fogSight, Settings::fogSightStrength, Settings::fogSightProbe);
	}

	void UpdateSnapshot(ID3D11DeviceContext* a_ctx, ID3D11Texture2D* a_columns, ID3D11Texture2D* a_upper, float a_originX, float a_originY, float a_extent,
		float a_sigma, float a_steepness, std::uint32_t a_worldspace)
	{
		// g_site.installed, not the settings: the ini is read again in play, the hook is not (Codex 2026-11-21)
		if (!g_site.installed || !a_ctx || !a_columns || !a_upper) {
			return;
		}
		// this frame's settings for the detection threads
		const bool apply = Settings::fogSight != 0, probe = Settings::fogSightProbe != 0;
		g_apply.store(apply, std::memory_order_relaxed);
		g_probe.store(probe, std::memory_order_relaxed);
		g_strength.store(Settings::fogSightStrength, std::memory_order_relaxed);
		if (!apply && !probe) {
			Clear();   // both switched off in play: no copies, no snapshot
			return;
		}
		g_liveWorldspace.store(a_worldspace, std::memory_order_relaxed);
		if (a_worldspace != g_worldspace) {
			Clear();   // the same coordinates are another place in another worldspace
			g_worldspace = a_worldspace;
			g_liveWorldspace.store(a_worldspace, std::memory_order_relaxed);   // Clear set it to 0
		}
		if (g_pendGen != g_gen.load()) {   // a Clear since the copy: it is not read
			g_pend.waiting = false;
			g_pendSnap.reset();
			g_pend.sinceCopy = kCopyEvery;
			g_pendGen = g_gen.load();
		}
		++g_pend.sinceCopy;   // counted while a copy waits too, so the next one follows without a second wait
		if (g_pend.waiting) {
			ReadPending(a_ctx);
			return;
		}
		if (g_pend.sinceCopy < kCopyEvery) {
			return;
		}
		D3D11_TEXTURE2D_DESC d{}, du{};
		a_columns->GetDesc(&d);
		a_upper->GetDesc(&du);
		if (g_pend.res != static_cast<int>(d.Width) || g_pend.res != static_cast<int>(du.Width)) {
			ReleaseStaging();
			int resCol = 0, resUp = 0;
			if (!MakeStaging(a_ctx, a_columns, DXGI_FORMAT_R32G32B32A32_FLOAT, g_pend.col, resCol) ||
				!MakeStaging(a_ctx, a_upper, DXGI_FORMAT_R32G32_FLOAT, g_pend.up, resUp) || resCol != resUp) {
				ReleaseStaging();
				g_pend.sinceCopy = -3600;   // try again much later, without a line every frame
				logger::warn("[FogSight] the column maps cannot be copied (format or size not as expected): no fog on the lines");
				return;
			}
			g_pend.res = resCol;
		}
		a_ctx->CopyResource(g_pend.col, a_columns);
		a_ctx->CopyResource(g_pend.up, a_upper);
		g_pend.meta = Snapshot{};
		g_pend.meta.originX = a_originX;
		g_pend.meta.originY = a_originY;
		g_pend.meta.extent = a_extent;
		g_pend.meta.res = g_pend.res;
		g_pend.meta.sigma = a_sigma;
		g_pend.meta.steepness = a_steepness;
		g_pend.meta.bodyProfile = Settings::bodyProfile;

		g_pend.meta.upperSteepness = RaymarchShaders::kUpperSteepnessCpp;
		g_pend.meta.worldspace = a_worldspace;
		g_pend.meta.time = Now();
		g_pend.waiting = true;
		g_pendGen = g_gen.load();
		g_pend.frames = 0;
		g_pend.sinceCopy = 0;
		++g_pend.copies;
	}

	void Clear()
	{
		if (!g_site.installed) {
			return;
		}
		// any thread (the render thread indoors, the SKSE message thread at a load): the generation goes up, so a copy
		// still waiting is not published (Codex 2026-11-21) and the render thread drops it at its next call
		g_gen.fetch_add(1);
		g_liveWorldspace.store(0, std::memory_order_relaxed);
		std::scoped_lock lock(g_snapLock);
		g_snap.reset();
	}

	std::string Status()
	{
		if (!g_site.installed) {
			return (Settings::fogSight || Settings::fogSightProbe) ? "not hooked: " + g_site.why : std::string("off ([Gameplay] FogSight 0, [Debug] FogSightProbe 0)");
		}
		std::string threads;
		{
			std::scoped_lock lock(g_logLock);
			for (const auto t : g_threads) {
				threads += (threads.empty() ? "" : ", ") + std::to_string(t) + (t == g_mainThread ? " (main)" : "");
			}
		}
		const char* note = g_calls.load() > 200 && g_lightCalls.load() == 0
		                       ? "NO CALL FOR THE LIGHT WAS SEEN: its call site may belong to another plugin, fog sight does nothing; " : "";
		return std::format("{}{} call site(s) in the detection function at RVA {:X}; FogSight {} (strength {:.2f}); {} entry point calls, {} for the light, {} dimmed, "
						   "{} without a fresh snapshot; probe: {} with the player, {} of those with fog on the line, {} lines; snapshot copies {} read {} dropped {}; "
						   "threads seen by the probe: {}",
			note, g_site.sites, g_site.detectRva, Settings::fogSight, Settings::fogSightStrength, g_calls.load(), g_lightCalls.load(), g_dimmed.load(), g_noSnap.load(),
			g_playerPairs.load(), g_fogPairs.load(), g_lines.load(), g_pend.copies.load(), g_pend.read.load(), g_pend.dropped.load(), threads.empty() ? "none yet" : threads);
	}
}
