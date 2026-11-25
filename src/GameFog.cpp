#include "PCH.h"

#include "GameFog.h"

#include "WeatherFog.h"

#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace GameFog
{
	namespace
	{
		std::unordered_map<RE::FormID, RE::TESWeather::FogData> g_original;   // main thread only
		std::unordered_map<RE::FormID, RE::TESWeather::FogData> g_written;    // what Apply last wrote
		bool                                                    g_collected{ false };
		std::atomic<float>                                      g_applied{ 1.0f };
		std::atomic<float>                                      g_requested{ 1.0f };
		std::atomic<bool>                                       g_pending{ false };   // a request RunPending has not applied yet
		std::atomic<bool>                                       g_warnedThread{ false };
		std::atomic<bool>                                       g_loggedThread{ false };
		std::mutex                                              g_scaledLock;
		std::unordered_set<RE::FormID>                          g_scaled;   // weathers holding our scaled values
	}

	void Apply(float a_scale)
	{
		if (!(a_scale > 0.0f) || !std::isfinite(a_scale)) {
			logger::warn("game fog: scale {} is not a positive number; left as it is", a_scale);
			return;
		}
		auto* data = RE::TESDataHandler::GetSingleton();
		if (!data) {
			logger::warn("game fog: no data handler yet; scale {} not applied", a_scale);
			return;
		}
		auto& weathers = data->GetFormArray<RE::TESWeather>();
		if (!g_collected) {
			g_original.reserve(weathers.size());
			for (auto* weather : weathers) {
				if (weather) {
					g_original.emplace(weather->GetFormID(), weather->fogData);
				}
			}
			g_collected = true;
		}
		std::unordered_set<RE::FormID> scaled;
		std::size_t changed = 0;
		std::size_t skipped = 0;
		for (auto* weather : weathers) {
			if (!weather) {
				continue;
			}
			const auto it = g_original.find(weather->GetFormID());
			if (it == g_original.end()) {
				continue;   // created after the first Apply: left alone
			}
			// Someone else (e.g. Community Shaders' weather editor) changed the record after our last write: theirs wins.
			if (const auto w = g_written.find(weather->GetFormID());
				w != g_written.end() && std::memcmp(&w->second, &weather->fogData, sizeof(RE::TESWeather::FogData)) != 0) {
				++skipped;
				continue;
			}
			auto fog = it->second;
			fog.dayNear *= a_scale;
			fog.dayFar *= a_scale;
			fog.nightNear *= a_scale;
			fog.nightFar *= a_scale;
			weather->fogData = fog;
			g_written[weather->GetFormID()] = fog;
			scaled.insert(weather->GetFormID());
			++changed;
		}
		{
			const std::scoped_lock lock(g_scaledLock);
			g_scaled = std::move(scaled);
		}
		g_applied = a_scale;
		logger::info("game fog: near/far distances of {} weathers set to {:.2f} x their record values ({} left alone: changed by another mod)",
			changed, a_scale, skipped);
	}

	void RequestApply(float a_scale)
	{
		// Applied by RunPending on the main thread. Until 2026-11-23 this queued an SKSE task, which the game may run
		// off the main thread (measured in another plugin: 409 of 415 task bodies), while the sky reads the records.
		g_requested = a_scale;
		g_pending = true;   // always: comparing with g_applied here could miss a request made while Apply runs (Neon review)
	}

	void RunPending()
	{
		if (!g_pending.load()) {
			return;
		}
		if (g_requested.load() == g_applied.load()) {
			g_pending = false;   // nothing to write (the usual case: GameFogScale 1 at game start)
			return;
		}
		// The engine's own main-thread id (RE::Main::threadID), not the thread kDataLoaded arrived on: that message
		// can come from the game's loading thread (GPT review 2026-11-23).
		const auto  here = ::GetCurrentThreadId();
		const auto* game = RE::Main::GetSingleton();
		const auto  main = game ? game->threadID : 0u;
		if (main != 0 && here != main) {
			if (!g_warnedThread.exchange(true)) {
				logger::warn("game fog: a render hook ran on thread {}, not the game's main thread {}; GameFogScale is not "
							 "applied from that call (it is applied from the next call on the main thread)", here, main);
			}
			return;
		}
		g_pending = false;   // a request that arrives while Apply runs sets it again
		const float want = g_requested.load();
		if (want != g_applied.load()) {
			Apply(want);
			// The weather table divides the records by our scale (WeatherFog::Build, on an SKSE task): a build that read
			// them while Apply was writing mixed old and new, so it is built again now (reviewer 2026-11-23).
			WeatherFog::RequestBuild();
			if (g_applied.load() == want && !g_loggedThread.exchange(true)) {
				logger::info("game fog: applied on thread {} (the game's main thread is {})", here, main);
			}
		}
	}

	float ScaleFor(const RE::TESWeather* a_weather)
	{
		if (!a_weather) {
			return 1.0f;
		}
		const std::scoped_lock lock(g_scaledLock);
		return g_scaled.contains(a_weather->GetFormID()) ? g_applied.load() : 1.0f;
	}
}
