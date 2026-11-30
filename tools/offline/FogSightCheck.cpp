// Offline check of src/FogSightMath.h (DESIGN-fog-sight.md): the fog's optical depth on a straight line, from a CPU
// copy of the column maps, against closed forms and a fine numeric sum. Limits were set before the first run:
// closed forms within 1e-4 relative, a sloped line within 1e-3, lines over the top / outside / over unknown ground
// exactly 0, a band three texels wide and a known / unknown border within 20 % of the fine sum (samples are 64 units
// apart). Called from FogShaderCheck's main.

#include "FogSightMath.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) {
			++g_fail;
		}
	}

	std::string F(double a_v)
	{
		char b[40];
		std::snprintf(b, sizeof(b), "%.6f", a_v);
		return b;
	}

	constexpr int   kRes = 128;
	constexpr float kExtent = 4096.0f;   // 32 units a texel
	constexpr float kSigma = 0.5f;

	// A flat field: ground 0 everywhere known, low layer H / W, tall layer upH / upW.
	FogSight::Snapshot Flat(float a_H, float a_W, float a_upH, float a_upW)
	{
		FogSight::Snapshot s;
		s.originX = s.originY = -0.5f * kExtent;
		s.extent = kExtent;
		s.res = kRes;
		s.sigma = kSigma;
		s.steepness = 3.0f;
		s.bodyProfile = 0;   // the cases below were written for the exponential cut (case 5 writes it out); 1 and 2 are set where tested
		s.upperSteepness = 1.0f;
		s.col.assign(static_cast<std::size_t>(kRes) * kRes * 4, 0.0f);
		s.up.assign(static_cast<std::size_t>(kRes) * kRes * 2, 0.0f);
		for (int i = 0; i < kRes * kRes; ++i) {
			s.col[i * 4 + 0] = a_H;
			s.col[i * 4 + 1] = a_W;
			s.col[i * 4 + 2] = 0.0f;
			s.col[i * 4 + 3] = 1.0f;
			s.up[i * 2 + 0] = a_upH;
			s.up[i * 2 + 1] = a_upW;
		}
		return s;
	}

	// The same integral by 20000 midpoint pieces of the density itself (no closed form over a piece).
	double FineTau(const FogSight::Snapshot& a_s, const float a_from[3], const float a_to[3])
	{
		constexpr int kN = 20000;
		const double  d[3]{ a_to[0] - a_from[0], a_to[1] - a_from[1], a_to[2] - a_from[2] };
		const double  len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
		double        tau = 0.0;
		for (int i = 0; i < kN; ++i) {
			const double t = (i + 0.5) / kN;
			float        col[4], up[2];
			const float  x = static_cast<float>(a_from[0] + d[0] * t), y = static_cast<float>(a_from[1] + d[1] * t);
			if (!FogSight::Sample(a_s, a_s.col, 4, x, y, col) || col[3] < 0.05f) continue;
			FogSight::Sample(a_s, a_s.up, 2, x, y, up);
			const float h = static_cast<float>(a_from[2] + d[2] * t) - col[2] / col[3];
			double      rho = 0.0;
			if (col[0] >= 1.0f && col[1] > 0.0f && h >= 0.0f && h < col[0]) rho += col[3] * col[1] / (col[0] / 70.0) * FogSight::ProfileDensity(h, col[0], a_s.steepness, a_s.bodyProfile);
			const float upH = up[0] / col[3];
			if (upH >= 1.0f && up[1] > 0.0f && h >= 0.0f && h < upH) rho += up[1] / (upH / 70.0) * FogSight::ProfileDensity(h, upH, a_s.upperSteepness, 0);
			tau += a_s.sigma * rho * (len / kN) / 70.0;
		}
		return tau;
	}

	double Rel(double a_x, double a_ref) { return std::fabs(a_x - a_ref) / std::max(std::fabs(a_ref), 1e-9); }
}

int RunFogSightChecks()
{
	{   // 1. level lines through a uniform low layer and a uniform tall layer: the closed form
		const auto   low = Flat(200.0f, 2.0f, 0.0f, 0.0f);
		const float  a[3]{ -1000.0f, 100.0f, 50.0f }, b[3]{ 1000.0f, 100.0f, 50.0f };
		const double wantLow = kSigma * 2.0 / (200.0 / 70.0) * FogSight::ProfileDensity(50.0f, 200.0f, 3.0f, 0) * 2000.0 / 70.0;
		const double gotLow = FogSight::SightTau(low, a, b);
		const auto   tall = Flat(0.0f, 0.0f, 400.0f, 1.0f);
		const float  c[3]{ -1000.0f, 100.0f, 100.0f }, e[3]{ 1000.0f, 100.0f, 100.0f };
		const double wantTall = kSigma * 1.0 / (400.0 / 70.0) * FogSight::ProfileDensity(100.0f, 400.0f, 1.0f, 0) * 2000.0 / 70.0;
		const double gotTall = FogSight::SightTau(tall, c, e);
		Check(Rel(gotLow, wantLow) < 1e-4 && Rel(gotTall, wantTall) < 1e-4 && wantLow > 0.1, "fog sight: level lines match the closed form",
			"low layer " + F(gotLow) + " (closed form " + F(wantLow) + "), tall layer " + F(gotTall) + " (" + F(wantTall) + "), T " +
				F(FogSight::SightTransmittance(low, a, b)));
	}
	{   // 2. no fog on the line: over the top, outside the square, unknown ground, an empty snapshot, a zero-length line
		const auto         s = Flat(200.0f, 2.0f, 0.0f, 0.0f);
		const float        a[3]{ -1000.0f, 0.0f, 250.0f }, b[3]{ 1000.0f, 0.0f, 250.0f };
		const float        c[3]{ 3000.0f, 3000.0f, 50.0f }, e[3]{ 5000.0f, 3000.0f, 50.0f };
		auto               unknown = s;
		for (int i = 0; i < kRes * kRes; ++i) unknown.col[i * 4 + 3] = 0.0f;
		const float        g[3]{ -1000.0f, 0.0f, 50.0f }, h[3]{ 1000.0f, 0.0f, 50.0f };
		FogSight::Snapshot empty;
		const float        over = FogSight::SightTau(s, a, b), out = FogSight::SightTau(s, c, e), unk = FogSight::SightTau(unknown, g, h),
						   none = FogSight::SightTau(empty, g, h), zero = FogSight::SightTau(s, g, g);
		Check(over == 0.0f && out == 0.0f && unk == 0.0f && none == 0.0f && zero == 0.0f && FogSight::SightTransmittance(empty, g, h) == 1.0f,
			"fog sight: no fog over the top, outside, over unknown ground, without a snapshot", "over the top " + F(over) + ", outside " + F(out) + ", unknown " +
																							   F(unk) + ", empty snapshot " + F(none) + ", zero length " + F(zero));
	}
	{   // 3. a sloped line from over the layer down into it, against the fine sum
		const auto   s = Flat(200.0f, 2.0f, 300.0f, 0.5f);
		const float  a[3]{ -600.0f, -200.0f, 380.0f }, b[3]{ 700.0f, 300.0f, 12.0f };
		const double got = FogSight::SightTau(s, a, b), want = FineTau(s, a, b);
		Check(Rel(got, want) < 1e-3 && want > 0.05, "fog sight: a sloped line matches a fine sum", "tau " + F(got) + ", fine sum " + F(want) + ", relative error " + F(Rel(got, want)));
		// BodyProfile 1 and 2 (2026-11-28): the same line against the fine sum of their own density, steepness 1.5; and the
		// line down to the ground counts the same W-share as profile 0 straight down (each holds W)
		std::string d;
		bool        ok = true;
		for (int shape = 1; shape <= 2; ++shape) {
			auto p = s;
			p.steepness = 1.5f;
			p.bodyProfile = shape;
			const double g = FogSight::SightTau(p, a, b), w = FineTau(p, a, b);
			ok = ok && Rel(g, w) < 1e-3 && w > 0.05;
			d += "profile " + std::to_string(shape) + ": tau " + F(g) + ", fine sum " + F(w) + "; ";
		}
		auto         v0 = Flat(200.0f, 2.0f, 0.0f, 0.0f), v1 = v0, v2 = v0;
		v0.steepness = v1.steepness = v2.steepness = 1.5f;
		v1.bodyProfile = 1;
		v2.bodyProfile = 2;
		const float  top[3]{ 10.0f, 20.0f, 400.0f }, down[3]{ 10.0f, 20.0f, 0.0f };
		const double t0 = FogSight::SightTau(v0, top, down), t1 = FogSight::SightTau(v1, top, down), t2 = FogSight::SightTau(v2, top, down);
		ok = ok && Rel(t1, t0) < 1e-4 && Rel(t2, t0) < 1e-4 && Rel(t0, kSigma * 2.0) < 1e-4;
		Check(ok, "fog sight: BodyProfile 1 and 2 follow their own profile and keep W", d + "straight down: " + F(t0) + " / " + F(t1) + " / " + F(t2) + " (sigma x W " + F(kSigma * 2.0) + ")");
		// Lines an actor's sightline mostly runs as (review of 52e5f0b), against the fine sum, 1e-3: level at 50 and a slight
		// slope, 110 to 108 over 1300 units, take LayerTau's near-level branch (the midpoint density: each 1300 / 21 = 62-unit
		// step climbs under 1e-3 x H = 0.2 units); an eye at 110 to a chest at 70 over 1319 units climbs 1.9 units a step and
		// takes the ProfileSpan branch (review 2 of 52e5f0b: it was called near-level here before). The branch each line takes
		// is checked from SightTau's own step (FogSightMath.h: ceil(length / kSampleSpacing) steps).
		std::string dl;
		bool        okl = true;
		const float l0[3]{ -1000.0f, 40.0f, 50.0f }, l1[3]{ 1000.0f, -30.0f, 50.0f }, s0[3]{ -600.0f, -100.0f, 110.0f }, s1[3]{ 700.0f, -100.0f, 108.0f };
		const float e0[3]{ -600.0f, -100.0f, 110.0f }, e1[3]{ 700.0f, 120.0f, 70.0f };
		auto        stepDz = [](const float* a_a, const float* a_b) {
            const float dx = a_b[0] - a_a[0], dy = a_b[1] - a_a[1], dz = a_b[2] - a_a[2];
            const int   n = std::clamp(static_cast<int>(std::ceil(std::sqrt(dx * dx + dy * dy + dz * dz) / FogSight::kSampleSpacing)), 1, FogSight::kMaxSamples);
            return std::fabs(dz) / n;
		};
		const float nearLimit = 1e-3f * 200.0f;
		const bool  branches = stepDz(l0, l1) <= nearLimit && stepDz(s0, s1) <= nearLimit && stepDz(e0, e1) > nearLimit;
		okl = okl && branches;
		for (int shape = 1; shape <= 2; ++shape) {
			auto p = Flat(200.0f, 2.0f, 0.0f, 0.0f);
			p.steepness = 1.5f;
			p.bodyProfile = shape;
			const double gl = FogSight::SightTau(p, l0, l1), wl = FineTau(p, l0, l1), gs = FogSight::SightTau(p, s0, s1), ws = FineTau(p, s0, s1),
						 ge = FogSight::SightTau(p, e0, e1), we = FineTau(p, e0, e1);
			okl = okl && Rel(gl, wl) < 1e-3 && wl > 0.05 && Rel(gs, ws) < 1e-3 && ws > 0.05 && Rel(ge, we) < 1e-3 && we > 0.05;
			dl += "profile " + std::to_string(shape) + ": level at 50 " + F(gl) + " (fine " + F(wl) + "), 110 -> 108 " + F(gs) + " (fine " + F(ws) + "), eye 110 -> chest 70 " +
			      F(ge) + " (fine " + F(we) + "); ";
		}
		dl += "climb a step: level 0, 110 -> 108 " + F(stepDz(s0, s1)) + ", 110 -> 70 " + F(stepDz(e0, e1)) + " (near-level under " + F(nearLimit) + ")";
		Check(okl, "fog sight: BodyProfile 1 and 2 on near-level lines (level at 50, 110 to 108) and a sloped sightline (eye 110 to chest 70)", dl);
	}

	{   // 4. a band of fog three texels wide across the line, and a known / unknown border: against the fine sum
		auto band = Flat(200.0f, 0.0f, 0.0f, 0.0f);
		for (int y = 0; y < kRes; ++y) {
			for (int x = 62; x < 65; ++x) band.col[(static_cast<std::size_t>(y) * kRes + x) * 4 + 1] = 3.0f;
		}
		const float  a[3]{ -900.0f, 40.0f, 60.0f }, b[3]{ 1100.0f, -70.0f, 40.0f };
		const double gotBand = FogSight::SightTau(band, a, b), wantBand = FineTau(band, a, b);
		auto         border = Flat(200.0f, 2.0f, 0.0f, 0.0f);
		for (int y = 0; y < kRes; ++y) {
			for (int x = 70; x < kRes; ++x) {
				auto* c = &border.col[(static_cast<std::size_t>(y) * kRes + x) * 4];
				c[2] = 0.0f;
				c[3] = 0.0f;
			}
		}
		const double gotBorder = FogSight::SightTau(border, a, b), wantBorder = FineTau(border, a, b);
		Check(Rel(gotBand, wantBand) < 0.2 && Rel(gotBorder, wantBorder) < 0.2 && wantBand > 0.01 && std::isfinite(gotBorder),
			"fog sight: a narrow band and a known / unknown border stay within 20 % of a fine sum",
			"band " + F(gotBand) + " (fine " + F(wantBand) + ", off " + F(Rel(gotBand, wantBand)) + "), border " + F(gotBorder) + " (fine " + F(wantBorder) + ", off " +
				F(Rel(gotBorder, wantBorder)) + ")");
	}
	{   // 5. the column contract with nothing at its neutral value (Codex 2026-11-21: ground 0 and known 1 everywhere hid a
		//    missing / col.w): known 0.5, ground 100 stored as 50, low H 200 W 2 (not multiplied), tall H 400 stored as 200,
		//    tall W stored as 0.5 (used as it is). A level line 50 over the ground; the profile written out here, not taken
		//    from the header: rho(h) H / W = a exp(-a h / H) / (1 - exp(-a)).
		auto s = Flat(200.0f, 2.0f, 200.0f, 0.5f);
		for (int i = 0; i < kRes * kRes; ++i) {
			s.col[i * 4 + 2] = 50.0f;
			s.col[i * 4 + 3] = 0.5f;
		}
		const float  a[3]{ -1000.0f, 100.0f, 150.0f }, b[3]{ 1000.0f, 100.0f, 150.0f };
		const double pdLow = 3.0 * std::exp(-3.0 * 50.0 / 200.0) / (1.0 - std::exp(-3.0));
		const double pdTall = 1.0 * std::exp(-1.0 * 50.0 / 400.0) / (1.0 - std::exp(-1.0));
		const double want = kSigma * (0.5 * 2.0 / (200.0 / 70.0) * pdLow + 0.5 / (400.0 / 70.0) * pdTall) * 2000.0 / 70.0;
		const double got = FogSight::SightTau(s, a, b);
		// and under the ground (z 90 < ground 100): nothing
		const float  c[3]{ -1000.0f, 100.0f, 90.0f }, e[3]{ 1000.0f, 100.0f, 90.0f };
		Check(Rel(got, want) < 1e-4 && FogSight::SightTau(s, c, e) == 0.0f, "fog sight: part-known columns, raised ground and the tall layer follow the column contract",
			"tau " + F(got) + " (written-out form " + F(want) + "), under the ground " + F(FogSight::SightTau(s, c, e)));
	}
	{   // 6. the bilinear read with four different texels: a point 1/4 of a texel right and 3/4 down from texel (10, 20)'s
		//    centre; expectation by hand
		auto s = Flat(0.0f, 0.0f, 0.0f, 0.0f);
		const auto set = [&](int a_x, int a_y, float a_v) { s.col[(static_cast<std::size_t>(a_y) * kRes + a_x) * 4 + 1] = a_v; };
		set(10, 20, 1.0f);
		set(11, 20, 5.0f);
		set(10, 21, 9.0f);
		set(11, 21, 21.0f);
		const float cell = kExtent / kRes;
		float       col[4]{};
		const bool  ok = FogSight::Sample(s, s.col, 4, s.originX + (10.5f + 0.25f) * cell, s.originY + (20.5f + 0.75f) * cell, col);
		const double want = (1.0 * 0.75 + 5.0 * 0.25) * 0.25 + (9.0 * 0.75 + 21.0 * 0.25) * 0.75;   // 9.5
		Check(ok && std::fabs(col[1] - want) < 1e-3, "fog sight: the bilinear read of four different texels", "read " + F(col[1]) + ", by hand " + F(want));
	}
	{   // 7. a line 12000 long of which 2000 lie over the square: the same fog as the 2000 alone (the samples go to the part
		//    inside; before the clip 96 samples over 12000 were 125 apart)
		const auto   s = Flat(200.0f, 2.0f, 0.0f, 0.0f);
		const float  a[3]{ -1000.0f, 100.0f, 50.0f }, b[3]{ 1000.0f, 100.0f, 50.0f };
		const float  c[3]{ 48.0f - 0.5f * kExtent, 100.0f, 50.0f }, e[3]{ 48.0f - 0.5f * kExtent - 10000.0f, 100.0f, 50.0f };   // 48 inside, then far out
		const double in2000 = FogSight::SightTau(s, a, b);
		const double want48 = in2000 * 48.0 / 2000.0;
		const double got48 = FogSight::SightTau(s, c, e);
		const float  nanLine[3]{ std::nanf(""), 0.0f, 50.0f };
		Check(Rel(got48, want48) < 1e-3 && FogSight::SightTau(s, nanLine, b) == 0.0f, "fog sight: only the part of a line over the square counts, a NaN end gives none",
			"48 units inside of a 10048 line: " + F(got48) + " (48 / 2000 of the level line " + F(want48) + "), NaN end " + F(FogSight::SightTau(s, nanLine, b)));
	}
	{   // 8. the rule: clear air and strength 0 change nothing, opaque fog at strength 1 gives 0, half is half, the light is
		//    never raised, and a light or T that is not a usable number is left alone
		const float nan = std::nanf(""), inf = std::numeric_limits<float>::infinity();
		const bool  ok = FogSight::DimLight(40.0f, 1.0f, 1.0f) == 40.0f && FogSight::DimLight(40.0f, 0.2f, 0.0f) == 40.0f &&
		                 FogSight::DimLight(40.0f, 0.0f, 1.0f) == 0.0f && std::fabs(FogSight::DimLight(40.0f, 0.5f, 1.0f) - 20.0f) < 1e-5f &&
		                 std::fabs(FogSight::DimLight(40.0f, 0.5f, 0.5f) - 30.0f) < 1e-5f && FogSight::DimLight(40.0f, 3.0f, 1.0f) == 40.0f &&
		                 FogSight::DimLight(40.0f, -1.0f, 2.0f) == 0.0f && FogSight::DimLight(0.0f, 0.1f, 1.0f) == 0.0f &&
		                 FogSight::DimLight(-5.0f, 0.1f, 1.0f) == -5.0f && std::isnan(FogSight::DimLight(nan, 0.1f, 1.0f)) &&
		                 FogSight::DimLight(40.0f, nan, 1.0f) == 40.0f && FogSight::DimLight(40.0f, 0.1f, nan) == 40.0f &&
		                 // an uneven point, by hand: 40 x (1 - 0.3 x 0.8) = 30.4 (Codex 2026-11-21: T 0.5 alone passed a curved rule too)
		                 std::fabs(FogSight::DimLight(40.0f, 0.2f, 0.3f) - 30.4f) < 1e-4f && std::fabs(FogSight::DimLight(40.0f, 0.9f, 1.0f) - 36.0f) < 1e-4f &&
		                 // T and the strength are each held to 0 - 1 on their own, a negative strength never brightens, and an
		                 // infinite value is treated as a NaN is (Neon 2026-11-21)
		                 std::fabs(FogSight::DimLight(40.0f, 0.25f, 0.8f) - 16.0f) < 1e-4f && std::fabs(FogSight::DimLight(40.0f, 0.5f, 2.0f) - 20.0f) < 1e-4f &&
		                 std::fabs(FogSight::DimLight(40.0f, -1.0f, 0.5f) - 20.0f) < 1e-4f && FogSight::DimLight(40.0f, 0.5f, -1.0f) == 40.0f &&
		                 FogSight::DimLight(40.0f, -inf, 1.0f) == 40.0f && FogSight::DimLight(40.0f, 0.5f, inf) == 40.0f && FogSight::DimLight(inf, 0.0f, 1.0f) == inf &&
		                 FogSight::DimLight(40.0f, 0.0f, -1.0f) == 40.0f &&   // a negative strength at T 0 must not double it (reviewer 2026-11-21)
		                 FogSight::EngineRound(2.49f) == 2 && FogSight::EngineRound(2.5f) == 3 && FogSight::EngineRound(0.0f) == 0 &&
		                 FogSight::EngineRound(39.99f) == 40;
		Check(ok, "fog sight: the light rule", "T 0.5, strength 1: " + F(FogSight::DimLight(40.0f, 0.5f, 1.0f)) + " of 40; T 0.5, strength 0.5: " +
		                                              F(FogSight::DimLight(40.0f, 0.5f, 0.5f)) + "; T 0: " + F(FogSight::DimLight(40.0f, 0.0f, 1.0f)));
	}
	{
		// sight heights: a 128-unit human keeps 0.4.0's 110 / 70 / 40 exactly; a giant-sized 384 is three times that; a
		// height out of range, NaN or infinite counts as the human; the share holds at the range's ends
		const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
		const auto  human = FogSight::HeightsFor(128.0f), giant = FogSight::HeightsFor(384.0f), skeever = FogSight::HeightsFor(56.0f);
		const auto  low = FogSight::HeightsFor(15.0f), high = FogSight::HeightsFor(2001.0f), bad = FogSight::HeightsFor(nan), big = FogSight::HeightsFor(inf);
		const auto  edge = FogSight::HeightsFor(16.0f);
		const bool  ok = human.eye == 110.0f && human.body == 70.0f && human.sneak == 40.0f &&
		                 std::fabs(giant.eye - 330.0f) < 1e-3f && std::fabs(giant.body - 210.0f) < 1e-3f && std::fabs(giant.sneak - 120.0f) < 1e-3f &&
		                 std::fabs(skeever.eye - 48.125f) < 1e-3f && skeever.sneak < skeever.body && skeever.body < skeever.eye &&
		                 low.eye == 110.0f && high.eye == 110.0f && bad.eye == 110.0f && big.body == 70.0f &&
		                 std::fabs(edge.eye - 13.75f) < 1e-4f && FogSight::ValidHeight(-5.0f) == 128.0f;
		Check(ok, "fog sight: eye and chest heights follow the actor's height",
			"human " + F(human.eye) + "/" + F(human.body) + "/" + F(human.sneak) + ", 384: " + F(giant.eye) + "/" + F(giant.body) + "/" + F(giant.sneak) +
				", 56: " + F(skeever.eye) + ", out of range: " + F(low.eye) + " " + F(high.eye) + " " + F(bad.eye));
	}
	return g_fail;
}
