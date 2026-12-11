#pragma once

// Colour of the fog from the light that reaches it. No game types, so the offline check can test it.
//
// Fog droplets scatter visible light without absorbing it and without favouring a wavelength (single-scattering
// albedo ~ 1, Angstrom exponent ~ 0: Hu & Stamnes 1993, J. Climate 6(4); Slingo 1989, J. Atmos. Sci. 46(10)), so a
// fog layer has no colour of its own: it shows the colour of what lights it. Two things light a ground layer:
// the sky (blue) and, where it reaches the layer, the direct sun (red near the horizon, white when high).
//
// Share of each: the direct beam's part of the irradiance on a horizontal surface under a clear sky, from the
// Bird & Hulstrom clear sky model (SERI/TR-642-761, 1981) run with its baseline atmosphere through pvlib 0.16.1
// (clearsky.bird; ozone 0.3 atm-cm, water 1.5 cm, aerosol optical depth 0.1, albedo 0.2), 2026-11-10:
//     sun elevation (deg)      2      5      10     20     30     45     60
//     direct / global          0.52   0.53   0.64   0.76   0.82   0.86   0.88
// Even a low sun gives about half of the light, where it reaches the ground. What keeps a dawn fog blue is that
// it does not reach it: trees, hills and the far shore hide a sun a few degrees up (photographers' accounts:
// fog in shade reads blue, fog in the first sun reads gold or pink). kSunClearsLow..High is that horizon, an
// assumption, not a measurement: no direct light on the layer below 1 degree, all of it from 8 degrees.
//
// The weights mix the two lights' chromaticities (colour at unit luminance), not their game intensities: the
// game's sunlight colour is far brighter than its ambient colour, so mixing intensities let the sun's hue win at
// any weight (a salmon fog at a clear dawn, in game 2026-11-10). Brightness is kept apart and is the caller's.

#include <algorithm>
#include <array>
#include <cmath>

namespace FogLight
{
	using Rgb = std::array<float, 3>;

	inline constexpr float kSunClearsLow = 1.0f;    // degrees: below this the layer gets no direct sun
	inline constexpr float kSunClearsHigh = 8.0f;   // degrees: from here on it gets all of it

	inline float Luminance(const Rgb& a_c) { return 0.2126f * a_c[0] + 0.7152f * a_c[1] + 0.0722f * a_c[2]; }

	// Rejects NaN / Inf / negative channels (e.g. weather or shader mods writing negative ambient G, which cancelled
	// luminance and blew up a_sky / ls into neon magenta). Caps absurdly huge finite inputs (> 64) while preserving
	// normal HDR values. Sets *a_bad = true if any channel was negative or non-finite so Colour can fall back to neutral chroma.
	inline Rgb Sanitize(const Rgb& a_c, bool* a_bad = nullptr)
	{
		auto clean = [&](float a_v) {
			if (!std::isfinite(a_v) || a_v < 0.0f) {
				if (a_bad) *a_bad = true;
				return 0.0f;
			}
			return std::min(a_v, 64.0f);
		};
		return { clean(a_c[0]), clean(a_c[1]), clean(a_c[2]) };
	}

	// Maximum luminance boost over the tinting light before chroma is smoothly pulled toward neutral grey, and
	// maximum single-channel chromaticity ratio (R/Y, G/Y, B/Y). Clear sky (~2.0) and sunset (~3.0) stay untouched;
	// dark saturated purple/blue ambient boosted by bright moon/sunlight (10x-20x) or pure blue (B/Y = 13.85) cannot
	// turn the fog neon magenta or electric blue. Luminance is preserved exactly because Lum(1,1,1) == Lum(c) == 1.
	inline constexpr float kMaxChromaGain = 3.0f;
	inline constexpr float kMaxChromaGainLinear = 5.5f;   // linear lighting (c^2.4) naturally yields ~3.4x on clear days/nights
	inline constexpr float kMaxChromaPeak = 3.5f;
	// Non-spectral purple/magenta guard (1.5.97 mild-purple report, 2026-12-09):
	// In natural sky (B > G > R) and sunlight/sunset (R > G > B), green lies between red and blue, so min(R, B) - G <= 0.
	// Only purple/magenta hues dip green below both R and B; pure magenta (3.5, 0, 3.5) has Y ~= 1 and peak = 3.5, so it
	// bypassed kMaxChromaPeak at low gain. Pull chroma toward neutral grey (exact luminance preserved) above kMaxMagentaDip.
	inline constexpr float kMaxMagentaDip = 0.35f;

	// Direct share of the horizontal irradiance at a sun elevation in degrees (the table above, linear between rows).
	inline float DirectShare(float a_elevationDeg)
	{
		constexpr std::array<float, 8> kElev{ 0.0f, 5.0f, 10.0f, 20.0f, 30.0f, 45.0f, 60.0f, 90.0f };
		constexpr std::array<float, 8> kShare{ 0.52f, 0.53f, 0.64f, 0.76f, 0.82f, 0.86f, 0.88f, 0.89f };
		const float e = std::clamp(a_elevationDeg, 0.0f, 90.0f);
		for (std::size_t i = 1; i < kElev.size(); ++i) {
			if (e <= kElev[i]) {
				const float t = (e - kElev[i - 1]) / (kElev[i] - kElev[i - 1]);
				return kShare[i - 1] + (kShare[i] - kShare[i - 1]) * t;
			}
		}
		return kShare.back();
	}

	// How much of the layer the direct sun reaches at a sun elevation in degrees: 0 below kSunClearsLow, 1 from
	// kSunClearsHigh, smooth between.
	inline float SunReach(float a_elevationDeg)
	{
		const float t = std::clamp((a_elevationDeg - kSunClearsLow) / (kSunClearsHigh - kSunClearsLow), 0.0f, 1.0f);
		return t * t * (3.0f - 2.0f * t);
	}

	// Direct sunlight transmission through sky weather flags (priority: rain > snow > cloudy > pleasant).
	// Null/missing weather preserves clear-sky behaviour (1.0); a weather with none of the four flags uses 0.5.
	inline float WeatherSunShare(bool a_rainy, bool a_snow, bool a_cloudy, bool a_pleasant, bool a_hasWeather = true)
	{
		if (!a_hasWeather) return 1.0f;
		if (a_rainy) return 0.0f;
		if (a_snow) return 0.10f;
		if (a_cloudy) return 0.30f;
		if (a_pleasant) return 1.0f;
		return 0.5f;
	}

	// Weight of the direct sun in the fog's colour: its share of the light, times how much of the layer the sun
	// reaches, times a_day (0 at night, when the "sun" light may be the moon), times the weather's direct-sun
	// transmission (0 in rain, 0.1 in snow, 0.3 under cloud, 1 clear), times the user's a_sunMix (1 = as is).
	inline float SunWeight(float a_elevationDeg, float a_day, float a_sunMix, float a_weatherShare = 1.0f)
	{
		const float reached = SunReach(a_elevationDeg);
		const float weather = std::clamp(std::isfinite(a_weatherShare) ? a_weatherShare : 1.0f, 0.0f, 1.0f);
		return std::clamp(DirectShare(a_elevationDeg) * reached * std::clamp(a_day, 0.0f, 1.0f) * weather * a_sunMix, 0.0f, 1.0f);
	}

	namespace detail
	{
		inline Rgb SafeChroma(const Rgb& a_src, float a_srcLum, bool a_bad, float a_targetLum, float a_maxGain, float& a_gain)
		{
			constexpr float kBlack = 1e-5f;
			if (a_bad || !(a_srcLum > kBlack)) {
				a_gain = 1.0f;
				return { 1.0f, 1.0f, 1.0f };
			}
			Rgb c{ a_src[0] / a_srcLum, a_src[1] / a_srcLum, a_src[2] / a_srcLum };
			a_gain = a_targetLum / a_srcLum;
			const float sGain = a_gain > a_maxGain ? (a_maxGain / a_gain) : 1.0f;
			const float peak = std::max({ c[0], c[1], c[2] });
			const float sPeak = peak > kMaxChromaPeak ? ((kMaxChromaPeak - 1.0f) / (peak - 1.0f)) : 1.0f;
			const float magentaDip = std::min(c[0], c[2]) - c[1];
			const float sMagenta = magentaDip > kMaxMagentaDip ? (kMaxMagentaDip / magentaDip) : 1.0f;
			const float s = std::clamp(std::min({ sGain, sPeak, sMagenta }), 0.0f, 1.0f);
			for (std::size_t i = 0; i < 3; ++i) c[i] = 1.0f + (c[i] - 1.0f) * s;
			return c;
		}
	}

	// Clamps chroma peak and non-spectral purple/magenta dip on an already-lit colour (e.g. indoor amb * tint)
	// while preserving its exact luminance. Invalid/negative inputs fall back to neutral grey at sanitized luminance.
	inline Rgb ClampChroma(const Rgb& a_color, bool a_bad = false, float a_maxGain = kMaxChromaGain)
	{
		bool        bad = a_bad;
		const Rgb   clean = Sanitize(a_color, &bad);
		const float lum = Luminance(clean);
		if (!std::isfinite(lum) || !(lum > 1e-5f)) {
			return clean;
		}
		float     dummyGain = 1.0f;
		const Rgb c = detail::SafeChroma(clean, lum, bad, lum, a_maxGain, dummyGain);
		return { lum * c[0], lum * c[1], lum * c[2] };
	}

	// The fog's colour: the sky's and the sun's chromaticities mixed by a_sunWeight, at luminance a_luminance.
	// A black or corrupted input light falls back to neutral grey chroma while preserving the requested a_sunWeight
	// (so rain/shade with a_sunWeight = 0 never resurrects sunlight hue when ambient is black; Codex review 2026-12-02).
	// Optional a_outGain receives the largest luminance boost (lum / sourceLum) applied to an active light (for logs).
	inline Rgb Colour(const Rgb& a_sky, const Rgb& a_sun, float a_sunWeight, float a_luminance, float* a_outGain = nullptr,
		float a_maxGain = kMaxChromaGain)
	{
		constexpr float kBlack = 1e-5f;
		bool            skyBad = false;
		bool            sunBad = false;
		const Rgb       skyS = Sanitize(a_sky, &skyBad);
		const Rgb       sunS = Sanitize(a_sun, &sunBad);
		const float     lum = std::isfinite(a_luminance) && a_luminance > 0.0f ? std::min(a_luminance, 64.0f) : 0.0f;
		const float     ls = Luminance(skyS);
		const float     lu = Luminance(sunS);
		float           w = std::clamp(std::isfinite(a_sunWeight) ? a_sunWeight : 0.0f, 0.0f, 1.0f);
		if (!sunBad && !(lu > kBlack)) w = 0.0f;
		const float maxGain = std::isfinite(a_maxGain) && a_maxGain > 0.0f ? a_maxGain : kMaxChromaGain;

		float     gainSky = 1.0f;
		float     gainSun = 1.0f;
		const Rgb skyC = detail::SafeChroma(skyS, ls, skyBad, lum, maxGain, gainSky);
		const Rgb sunC = detail::SafeChroma(sunS, lu, sunBad, lum, maxGain, gainSun);
		if (a_outGain) {
			*a_outGain = std::max(w < 1.0f ? gainSky : 1.0f, w > 0.0f ? gainSun : 1.0f);
		}
		Rgb out{};
		for (std::size_t c = 0; c < 3; ++c) {
			out[c] = lum * ((1.0f - w) * skyC[c] + w * sunC[c]);
		}
		return out;
	}

	// Optional chroma adjustments applied after Colour (order: FogColorMatch -> ColorSaturation, preserving luminance):
	//   a_match      (0..1): blends the fog's chromaticity toward the game's near distance-fog colour (kFogNear), when valid and non-black.
	//   a_saturation (0..1): scales chromaticity toward neutral grey (convex combination, so luminance, non-negativity and peak cap hold).
	// Defaults (match = 0, saturation = 1) return a_color bit-identically.
	inline Rgb ApplyColorOptions(const Rgb& a_color, const Rgb& a_fogNear, bool a_fogNearBad, float a_match, float a_saturation,
		float a_maxGain = kMaxChromaGain)
	{
		const float match = std::clamp(std::isfinite(a_match) ? a_match : 0.0f, 0.0f, 1.0f);
		const float sat = std::clamp(std::isfinite(a_saturation) ? a_saturation : 1.0f, 0.0f, 1.0f);
		if (match <= 0.0f && sat >= 1.0f) {
			return a_color;
		}
		constexpr float kBlack = 1e-5f;
		const float     lum = Luminance(a_color);
		if (!std::isfinite(lum) || !(lum > kBlack)) {
			return a_color;
		}
		Rgb chroma{ a_color[0] / lum, a_color[1] / lum, a_color[2] / lum };
		if (match > 0.0f && !a_fogNearBad) {
			bool        fnBad = false;
			const Rgb   fnS = Sanitize(a_fogNear, &fnBad);
			const float lf = Luminance(fnS);
			if (!fnBad && lf > kBlack) {
				const float maxGain = std::isfinite(a_maxGain) && a_maxGain > 0.0f ? a_maxGain : kMaxChromaGain;
				float       dummyGain = 1.0f;
				const Rgb   fnC = detail::SafeChroma(fnS, lf, false, lum, maxGain, dummyGain);
				for (std::size_t c = 0; c < 3; ++c) {
					chroma[c] = chroma[c] + (fnC[c] - chroma[c]) * match;
				}
			}
		}
		if (sat < 1.0f) {
			for (std::size_t c = 0; c < 3; ++c) {
				chroma[c] = 1.0f + (chroma[c] - 1.0f) * sat;
			}
		}
		return { lum * chroma[0], lum * chroma[1], lum * chroma[2] };
	}
}
