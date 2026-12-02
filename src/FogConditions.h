#pragma once

// Realistic fog conditions from what the game knows (no temperature or humidity in Skyrim): time of day, sky
// clarity, wind and season, after the meteorology of radiation and steam fog. Pure functions, tested offline.
//   Radiation fog: forms on clear, calm nights as the ground cools; thickest shortly after sunrise; gone 2-4 h after
//   sunrise; winds above about 2.5 m/s (5 kn) prevent or clear it; clouds keep the heat in; most common in autumn
//   and winter (long nights). UK Met Office "What is fog?", US NWS fog guide, NWS Binghamton valley fog.
//   Steam fog (sea smoke, hot springs): cold air over much warmer water, 5-40 C colder (Saunders 1964, QJRMS);
//   light winds favour it. Water warms and cools later than the air (large heat capacity), so open water steams in
//   late autumn and early winter and hardly in spring, when the air is already warmer than the water.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace FogConditions
{
	struct Params
	{
		float nightLevel{ 1.2f };       // radiation fog multiplier through the night
		float morningPeak{ 1.6f };      // just after sunrise (about 06:30)
		float afternoonLevel{ 0.35f };  // burnt off (11:00 - 16:00)
		float clarityPleasant{ 1.0f };  // how much the time curve applies under each sky
		float clarityCloudy{ 0.5f };
		float clarityRainy{ 0.25f };
		float claritySnow{ 0.4f };
		float windLow{ 0.3f };          // Sky::windSpeed where wind starts to clear the fog ...
		float windHigh{ 0.8f };         // ... and where it clears the most
		float windSuppress{ 0.7f };     // share cleared at windHigh
		std::array<float, 12> season{ 1.25f, 1.2f, 1.05f, 1.0f, 0.9f, 0.8f, 0.75f, 0.8f, 1.0f, 1.15f, 1.25f, 1.3f };   // Morning Star .. Evening Star
		// Air cold proxy (no survival mod): by month, plus this much more at night (fades in 19-22 h, out 05-08 h).
		// The night is added to the month, so a summer night stays far below a winter one (until 2026-11-14 it was
		// max(month, 0.6), which gave full steam on clear nights from Midyear to Frostfall and less in winter).
		// 0.13 has no literature source: it is the ambient cold Survival Mode Improved reported on one clear night in
		// Last Seed at Riverwood (in game 2026-11-14), so there the path without the survival mod gives the same air.
		std::array<float, 12> airCold{ 0.6f, 0.6f, 0.3f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.3f, 0.6f, 0.6f };
		float nightCold{ 0.13f };
		// How cold open water is by month, on the air scale; it lags the air by one to two months.
		std::array<float, 12> waterCold{ 0.35f, 0.45f, 0.5f, 0.45f, 0.3f, 0.15f, 0.05f, 0.0f, 0.05f, 0.15f, 0.25f, 0.3f };
		float steamSpan{ 0.4f };   // air colder than the water by this much = full steam
		// By day the weakest radiation fog evaporates first: this much (times 1 - global) is subtracted from each
		// spot's multiplier, so fog stays over water and marsh at midday and is gone from dry ground.
		float evaporation{ 0.2f };
		// Share of calendar days that get radiation fog (0..1; 1 = every day, as before). Deterministic per in-game
		// calendar day and blended smoothly across 13:00-15:00 so fog never pops at midnight or during morning mist.
		float randomDayChance{ 1.0f };
	};

	struct Sky
	{
		float hour{ 12.0f };       // 0..24
		int   month{ 0 };          // 0 = Morning Star (January) .. 11 = Evening Star
		int   year{ 201 };         // in-game year (e.g. 4E 201)
		int   day{ 17 };           // 1..31 day of month
		bool  hasCalendarDate{ false };   // true when year/month/day came from RE::Calendar
		float windSpeed{ 0.0f };   // Sky::windSpeed
		bool  pleasant{ false };
		bool  cloudy{ false };
		bool  rainy{ false };
		bool  snow{ false };
		// Ambient cold from a survival mod, 0 (warm) .. 1 (blizzard-cold); below 0 = none, use the proxy below.
		// Survival Mode Improved: SMI_CurrentAmbientTemp / 450 (its blizzard level, NeedCold.h WEATHER_TEMPS).
		float survivalCold{ -1.0f };
	};

	struct Result
	{
		float global{ 1.0f };   // radiation-fog multiplier: time (by clarity) x wind x season x dayGate
		float wind{ 1.0f };     // the wind part alone (also thins steam fog)
		float cold{ 0.0f };     // 0..1, steam over open water: how much colder the air is than the water
		float air{ 0.0f };      // 0..1, the air's cold (survival mod or proxy)
		float evaporation{ 0.0f };   // subtracted from the radiation multiplier (0 when global >= 1)
		float time{ 1.0f };     // the time part after clarity
		float dayGate{ 1.0f };  // 0..1 from RandomDayChance (1 when chance >= 1)
	};

	inline float Smoothstep(float a_e0, float a_e1, float a_x)
	{
		if (!(a_e1 > a_e0)) {
			return a_x >= a_e1 ? 1.0f : 0.0f;
		}
		const float t = std::clamp((a_x - a_e0) / (a_e1 - a_e0), 0.0f, 1.0f);
		return t * t * (3.0f - 2.0f * t);
	}

	// Piecewise linear over the day: night -> peak after sunrise -> burnt off by late morning -> rising at dusk.
	inline float TimeCurve(float a_hour, const Params& a_p)
	{
		float h = std::fmod(a_hour, 24.0f);
		if (h < 0.0f) h += 24.0f;
		const float mid = 0.5f * (a_p.afternoonLevel + a_p.nightLevel);
		const std::array<float, 9> hours{ 0.0f, 4.5f, 6.5f, 9.0f, 11.0f, 16.0f, 19.0f, 21.5f, 24.0f };
		const std::array<float, 9> level{ a_p.nightLevel, a_p.nightLevel * 1.1f, a_p.morningPeak, 0.5f * (a_p.morningPeak + a_p.afternoonLevel),
			a_p.afternoonLevel, a_p.afternoonLevel, mid, a_p.nightLevel, a_p.nightLevel };
		for (std::size_t i = 1; i < hours.size(); ++i) {
			if (h <= hours[i]) {
				const float t = (h - hours[i - 1]) / (hours[i] - hours[i - 1]);
				return level[i - 1] + (level[i] - level[i - 1]) * t;
			}
		}
		return a_p.nightLevel;
	}

	inline float Clarity(const Sky& a_s, const Params& a_p)
	{
		if (a_s.snow) return a_p.claritySnow;
		if (a_s.rainy) return a_p.clarityRainy;
		if (a_s.cloudy) return a_p.clarityCloudy;
		if (a_s.pleasant) return a_p.clarityPleasant;
		return a_p.clarityCloudy;
	}

	// Consecutive day ordinal on Skyrim's fixed 365-day calendar (no leap years: Calendar::DAYS_IN_MONTH).
	inline std::int64_t DayOrdinal(int a_year, int a_month, int a_day)
	{
		constexpr std::array<int, 12> kMonthOffset{ 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 };
		const int m = ((a_month % 12) + 12) % 12;
		const int d = std::max(a_day, 1) - 1;
		return static_cast<std::int64_t>(a_year) * 365 + kMonthOffset[static_cast<std::size_t>(m)] + d;
	}

	// Deterministic uniform [0, 1) hash of a day ordinal (SplitMix64 finalizer).
	inline float DayHash01(std::int64_t a_ordinal)
	{
		std::uint64_t x = static_cast<std::uint64_t>(a_ordinal) + 0x9E3779B97F4A7C15ULL;
		x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
		x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
		x ^= (x >> 31);
		return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
	}

	// Radiation-fog gate for RandomDayChance: transitions smoothly between the previous night/morning's day (d - 1)
	// and the upcoming evening/morning's day (d) across midday 13:00-15:00 using GetHour(), avoiding any midnight pop
	// or phase mismatch with GameDaysPassed's fractional part (Codex review 2026-12-02).
	inline float DayGate(int a_year, int a_month, int a_day, float a_hour, float a_chance)
	{
		const float chance = std::clamp(std::isfinite(a_chance) ? a_chance : 1.0f, 0.0f, 1.0f);
		if (chance >= 1.0f) return 1.0f;
		if (chance <= 0.0f) return 0.0f;
		float h = std::isfinite(a_hour) ? std::fmod(a_hour, 24.0f) : 12.0f;
		if (h < 0.0f) h += 24.0f;
		const std::int64_t ord = DayOrdinal(a_year, a_month, a_day);
		const float        prev = DayHash01(ord - 1) < chance ? 1.0f : 0.0f;
		const float        cur = DayHash01(ord) < chance ? 1.0f : 0.0f;
		const float        t = Smoothstep(13.0f, 15.0f, h);
		return prev + (cur - prev) * t;
	}

	inline Result Compute(const Sky& a_s, const Params& a_p)
	{
		Result r;
		const float clarity = std::clamp(Clarity(a_s, a_p), 0.0f, 1.0f);
		r.time = 1.0f + (TimeCurve(a_s.hour, a_p) - 1.0f) * clarity;
		r.wind = 1.0f - std::clamp(a_p.windSuppress, 0.0f, 1.0f) * Smoothstep(a_p.windLow, a_p.windHigh, std::isfinite(a_s.windSpeed) ? a_s.windSpeed : 0.0f);
		const int   m = ((a_s.month % 12) + 12) % 12;
		const float season = a_p.season[static_cast<std::size_t>(m)];
		const float chance = std::clamp(std::isfinite(a_p.randomDayChance) ? a_p.randomDayChance : 1.0f, 0.0f, 1.0f);
		r.dayGate = a_s.hasCalendarDate ? DayGate(a_s.year, a_s.month, a_s.day, a_s.hour, chance) : (chance <= 0.0f ? 0.0f : 1.0f);
		r.global = std::clamp(r.time * r.wind * season * r.dayGate, 0.0f, 4.0f);
		// Air cold: the survival mod's ambient cold when there is one, else snow weather or the month plus the night.
		// Night fades in and out over three hours each side, so the steam does not jump at a fixed hour. The night's
		// cooling is the ground and the air above it radiating to the sky, so it takes the sky's clarity like the time
		// curve (2026-11-23): the full NightCold under a clear sky, half of it under cloud. With it the wisps over
		// rivers and lakes belong to clear, still nights (steam fog: air well colder than the water).
		const float h = std::fmod(std::fmod(a_s.hour, 24.0f) + 24.0f, 24.0f);
		const float night = a_p.nightCold * clarity * std::max(1.0f - Smoothstep(5.0f, 8.0f, h), Smoothstep(19.0f, 22.0f, h));
		const std::size_t mi = static_cast<std::size_t>(m);
		r.air = a_s.survivalCold >= 0.0f ? std::clamp(a_s.survivalCold, 0.0f, 1.0f)
		                                  : std::clamp(std::max(a_s.snow ? 1.0f : 0.0f, a_p.airCold[mi] + night), 0.0f, 1.0f);
		// Steam needs air colder than the water, not cold air alone.
		r.cold = std::clamp((r.air - a_p.waterCold[mi]) / std::max(a_p.steamSpan, 0.01f), 0.0f, 1.0f);
		r.evaporation = std::max(a_p.evaporation, 0.0f) * std::max(1.0f - r.global, 0.0f);
		return r;
	}
}
