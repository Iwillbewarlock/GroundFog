#pragma once

// Deterministic indoor fog variation (cell + calendar day random factor, smooth 13:00-15:00 day transition,
// exterior weather/cold coupling weighted by dungeon exposure, and slow game-hour breathing).
// Pure header, no game or D3D types: tested directly in tools/offline/IndoorFieldCheck.cpp.

#include "FogConditions.h"
#include "GateRule.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace IndoorVariation
{
	inline constexpr float kMinDensityMul = 0.45f;
	inline constexpr float kMaxDensityMul = 1.65f;
	inline constexpr float kMinHeightMul = 0.75f;
	inline constexpr float kMaxHeightMul = 1.30f;
	inline constexpr float kTwoPi = 6.28318530717958647692f;

	struct Input
	{
		std::uint32_t  cellFormId{ 0 };
		GateRule::Kind kind{ GateRule::Kind::kDungeon };
		int            year{ 201 };
		int            month{ 0 };
		int            day{ 17 };
		float          hour{ 12.0f };
		bool           hasCalendarDate{ false };
		float          exteriorWeatherFactor{ 1.0f };   // outdoor WeatherFog multiplier (typically 0.4..1.5)
		float          airCold{ 0.0f };                 // 0..1 (survival cold or seasonal proxy)
		bool           rainy{ false };
		bool           snow{ false };
		bool           cloudy{ false };
		bool           pleasant{ false };
		float          randomVariation{ 0.35f };        // [Interior] RandomVariation (0..1; 0 = off)
		float          weatherCoupling{ 0.30f };        // [Interior] WeatherCoupling (0..1; 0 = off)
	};

	struct Result
	{
		float densityScale{ 1.0f };
		float heightScale{ 1.0f };
		float randomMul{ 1.0f };
		float weatherMul{ 1.0f };
		float breathMul{ 1.0f };
	};

	// How strongly each interior kind couples to outside moisture/cold (caves/mines/cellars most, sealed ruins/homes least).
	inline constexpr float ExposureForKind(GateRule::Kind a_kind)
	{
		switch (a_kind) {
		case GateRule::Kind::kCave:
		case GateRule::Kind::kIceCave:
		case GateRule::Kind::kMine:
		case GateRule::Kind::kFortCellar: return 1.00f;
		case GateRule::Kind::kCrypt:
		case GateRule::Kind::kHive:
		case GateRule::Kind::kDungeon: return 0.65f;
		case GateRule::Kind::kDwemer:
		case GateRule::Kind::kResidential: return 0.30f;
		default: return 0.65f;
		}
	}

	// Deterministic uniform [0, 1) hash over (cellFormId, dayOrdinal, salt) via SplitMix64.
	inline float CellDayHash01(std::uint32_t a_cellId, std::int64_t a_dayOrdinal, std::uint64_t a_salt)
	{
		std::uint64_t x = (static_cast<std::uint64_t>(a_cellId) << 32) ^
		                  (static_cast<std::uint64_t>(a_dayOrdinal) * 0x9E3779B97F4A7C15ULL) ^ a_salt;
		x += 0x9E3779B97F4A7C15ULL;
		x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
		x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
		x ^= (x >> 31);
		return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
	}

	// Smoothly blended [-1, +1] value for (cell, day) transitioning across 13:00-15:00 (matches FogConditions::DayGate,
	// preventing any midnight pop while staying deterministic across save/reload).
	inline float SmoothCellDaySigned(std::uint32_t a_cellId, int a_year, int a_month, int a_day, float a_hour, bool a_hasDate, std::uint64_t a_salt)
	{
		if (!a_hasDate) {
			return CellDayHash01(a_cellId, 0, a_salt) * 2.0f - 1.0f;
		}
		float h = std::isfinite(a_hour) ? std::fmod(a_hour, 24.0f) : 12.0f;
		if (h < 0.0f) h += 24.0f;
		const std::int64_t ord = FogConditions::DayOrdinal(a_year, a_month, a_day);
		const float        prev = CellDayHash01(a_cellId, ord - 1, a_salt) * 2.0f - 1.0f;
		const float        cur = CellDayHash01(a_cellId, ord, a_salt) * 2.0f - 1.0f;
		const float        t = FogConditions::Smoothstep(13.0f, 15.0f, h);
		return prev + (cur - prev) * t;
	}

	inline Result Compute(const Input& a_in)
	{
		Result r;
		const float rv = std::clamp(std::isfinite(a_in.randomVariation) ? a_in.randomVariation : 0.0f, 0.0f, 1.0f);
		const float wc = std::clamp(std::isfinite(a_in.weatherCoupling) ? a_in.weatherCoupling : 0.0f, 0.0f, 1.0f);

		// 1. Deterministic cell + calendar day random variation (density + subtle height)
		float randH = 1.0f;
		if (rv > 0.0f) {
			const float sd = SmoothCellDaySigned(a_in.cellFormId, a_in.year, a_in.month, a_in.day, a_in.hour, a_in.hasCalendarDate, 0xA1B2C3D4E5F60718ULL);
			const float sh = SmoothCellDaySigned(a_in.cellFormId, a_in.year, a_in.month, a_in.day, a_in.hour, a_in.hasCalendarDate, 0x5162738495A6B7C8ULL);
			r.randomMul = 1.0f + rv * sd;
			randH = 1.0f + (0.55f * rv) * sh;

			// Slow game-time breathing (6 in-game hour cycle, cell-seeded phase, deterministic across save/reload)
			const double totalHours = (a_in.hasCalendarDate ? static_cast<double>(FogConditions::DayOrdinal(a_in.year, a_in.month, a_in.day)) * 24.0 : 0.0) +
			                          static_cast<double>(std::isfinite(a_in.hour) ? a_in.hour : 12.0f);
			const float phase = CellDayHash01(a_in.cellFormId, 0, 0x243F6A8885A308D3ULL) * kTwoPi;
			const float cycle = static_cast<float>(std::fmod(totalHours / 6.0, 1.0)) * kTwoPi;
			r.breathMul = 1.0f + (0.10f * rv) * std::sin(cycle + phase);
		}

		// 2. Exterior weather & cold coupling weighted by interior kind exposure
		float weatherH = 1.0f;
		if (wc > 0.0f) {
			float moisture = 0.0f;   // -0.45 (dry pleasant) .. +0.75 (rain/snow/cold)
			if (a_in.rainy) moisture += 0.55f;
			else if (a_in.snow) moisture += 0.45f;
			else if (a_in.cloudy) moisture += 0.18f;
			else if (a_in.pleasant) moisture -= 0.30f;

			const float cold = std::clamp(std::isfinite(a_in.airCold) ? a_in.airCold : 0.0f, 0.0f, 1.0f);
			moisture += (cold - 0.35f) * 0.35f;

			const float wf = std::clamp(std::isfinite(a_in.exteriorWeatherFactor) ? a_in.exteriorWeatherFactor : 1.0f, 0.3f, 2.0f);
			moisture += (wf - 1.0f) * 0.35f;
			moisture = std::clamp(moisture, -0.55f, 0.75f);

			const float eff = wc * ExposureForKind(a_in.kind);
			r.weatherMul = 1.0f + eff * moisture;
			weatherH = 1.0f + (0.40f * eff) * moisture;
		}

		// 3. Combined clamp so random x weather x breath never stack into runaway fog or vanish completely
		r.densityScale = std::clamp(r.randomMul * r.weatherMul * r.breathMul, kMinDensityMul, kMaxDensityMul);
		r.heightScale = std::clamp(randH * weatherH, kMinHeightMul, kMaxHeightMul);
		return r;
	}
}
