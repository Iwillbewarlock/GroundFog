#pragma once

// Fog sight (DESIGN-fog-sight.md): how much of a straight line between two points the near field's fog lets through,
// computed on the CPU from a copy of the column maps. A plain-layer approximation of what the march draws: both
// column layers by the shader's LayerTau (RaymarchShaders.h), without the fluff's billowing top, churn lift and wisps,
// without tunnels and without the far tier (so past 0.55 of the field radius, where the near W fades, it counts less
// fog than the screen shows). No game types here: the offline check (tools/offline/FogSightCheck.cpp) includes it.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace FogSight
{
	inline constexpr float kUnitsPerMetre = 70.0f;
	inline constexpr float kMinSteepness = 1e-3f;   // as the shader's
	inline constexpr float kSampleSpacing = 64.0f;  // world units between samples: two texels of the default grid
	inline constexpr int   kMaxSamples = 96;

	// The column maps as they were when copied (all set at the copy, not when the copy was read).
	struct Snapshot
	{
		float originX{ 0.0f }, originY{ 0.0f };   // world position of texel (0, 0)'s corner
		float extent{ 0.0f };                     // world size of the square
		int   res{ 0 };                           // texels a side
		float sigma{ 0.0f };                      // FogP.x: opacity x the weather factor, per metre
		float steepness{ 3.0f };                  // FogP.y: the low layer's profile
		int   bodyProfile{ 2 };                   // Body.x: the low layer's profile shape (ProfileSpan; Settings::bodyProfile's default)
		float upperSteepness{ 1.0f };             // the tall layer's
		std::uint32_t      worldspace{ 0 };       // form id where it was copied
		double             time{ 0.0 };           // seconds (steady clock) at the copy
		std::vector<float> col;                   // res x res x 4: H, W, ground x known, known
		std::vector<float> up;                    // res x res x 2: tall H x known, tall W x known
	};

	inline float OneMinusExp(float x) { return x < 1e-2f ? x * (1.0f - x * (0.5f - x / 6.0f)) : 1.0f - std::exp(-x); }

	// The shader's other two low-layer shapes (GROUNDFOG_PROFILE_CORE; BodyProfile 2 and 1).
	inline constexpr float kFarMinSteepness = 0.05f;
	inline float FarProfileNorm(float a) { return OneMinusExp(a) / a - std::exp(-a); }
	inline float RoxProfileCum(float x)
	{
		x = std::clamp(x, 0.0f, 1.0f);
		if (x < 0.2f) return x * (2.08855472f + x * x * (-1.46198830f + x * 0.730994152f));
		const float t = (x - 0.2f) * 1.25f;
		return 0.407184628f + t * (1.54920635f + t * (-0.449122807f + t * (-1.99832916f + t * (1.74770259f + t * (0.449122807f + t * (-1.04795322f + t * 0.342188805f))))));
	}
	inline float RoxProfileDensityX(float x)
	{
		if (x >= 1.0f) return 0.0f;
		if (x < 0.2f) return 2.08855472f + x * x * (-4.38596491f + x * 2.92397661f);
		const float t = (x - 0.2f) * 1.25f;   // held at 0 as the shader's (float dips to -8.3e-7 just under 1)
		return std::max(1.93650794f + t * (-1.12280702f + t * (-7.49373434f + t * (8.73851295f + t * (2.80701754f + t * (-7.85964912f + t * 2.99415205f))))), 0.0f);
	}

	inline float ProfileSpan(float ha, float hb, float H, float a, int a_shape)
	{
		if (a_shape == 1) return std::fabs(RoxProfileCum(hb / H) - RoxProfileCum(ha / H));
		if (a_shape == 2) {
			a = std::max(a, kFarMinSteepness);
			const float xa = std::clamp(ha / H, 0.0f, 1.0f), xb = std::clamp(hb / H, 0.0f, 1.0f);
			const float lo = std::min(xa, xb), d = std::fabs(xb - xa);
			return std::max(std::exp(-a * lo) * OneMinusExp(a * d) / a - std::exp(-a) * d, 0.0f) / FarProfileNorm(a);
		}
		a = std::max(a, kMinSteepness);
		const float xa = std::clamp(ha / H, 0.0f, 1.0f);
		const float xb = std::clamp(hb / H, 0.0f, 1.0f);
		return std::exp(-a * std::min(xa, xb)) * OneMinusExp(a * std::fabs(xb - xa)) / OneMinusExp(a);
	}

	inline float ProfileDensity(float h, float H, float a, int a_shape)
	{
		if (a_shape == 1) return RoxProfileDensityX(std::max(h / H, 0.0f));
		if (a_shape == 2) {
			a = std::max(a, kFarMinSteepness);
			const float x = std::max(h / H, 0.0f);
			return x < 1.0f ? (std::exp(-a * x) - std::exp(-a)) / FarProfileNorm(a) : 0.0f;
		}
		a = std::max(a, kMinSteepness);
		const float x = std::max(h / H, 0.0f);
		return x < 1.0f ? a * std::exp(-a * x) / OneMinusExp(a) : 0.0f;
	}

	// The shader's LayerTau: optical depth of one layer (height H, optical thickness W in metres of fog, profile a) over
	// a step a_len long whose heights over the ground go from a_ha to a_hb (a_h at its middle), a_sigma per metre.
	inline float LayerTau(float a_ha, float a_hb, float a_h, float a_H, float a_W, float a_k, float a_a, float a_len, float a_dz, float a_sigma, int a_shape)
	{
		if (a_H < 1.0f || a_W <= 0.0f || std::max(a_ha, a_hb) <= 0.0f || std::min(a_ha, a_hb) >= a_H) return 0.0f;
		if (std::fabs(a_dz) > 1e-3f * a_H) {
			return a_sigma * a_W * a_k * ProfileSpan(a_ha, a_hb, a_H, a_a, a_shape) * (a_len / std::fabs(a_dz));
		}
		if (a_h < 0.0f || a_h >= a_H) return 0.0f;
		const float rho = a_W / (a_H / kUnitsPerMetre) * ProfileDensity(a_h, a_H, a_a, a_shape);
		return a_sigma * a_k * rho * (a_len / kUnitsPerMetre);
	}

	// Bilinear read of a_ch channels at world (a_x, a_y), clamped at the edges as the shader's LinearClamp; false
	// outside the square.
	inline bool Sample(const Snapshot& a_s, const std::vector<float>& a_map, int a_ch, float a_x, float a_y, float* a_out)
	{
		if (a_s.res < 2 || !(a_s.extent > 0.0f)) return false;
		const float u = (a_x - a_s.originX) / a_s.extent, v = (a_y - a_s.originY) / a_s.extent;
		if (!(u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f)) return false;   // also false for NaN
		const float fx = std::clamp(u * a_s.res - 0.5f, 0.0f, static_cast<float>(a_s.res - 1));
		const float fy = std::clamp(v * a_s.res - 0.5f, 0.0f, static_cast<float>(a_s.res - 1));
		const int   x0 = std::min(static_cast<int>(fx), a_s.res - 2), y0 = std::min(static_cast<int>(fy), a_s.res - 2);
		const float tx = fx - x0, ty = fy - y0;
		const auto  at = [&](int a_px, int a_py, int a_c) { return a_map[(static_cast<std::size_t>(a_py) * a_s.res + a_px) * a_ch + a_c]; };
		for (int c = 0; c < a_ch; ++c) {
			a_out[c] = (at(x0, y0, c) * (1.0f - tx) + at(x0 + 1, y0, c) * tx) * (1.0f - ty) + (at(x0, y0 + 1, c) * (1.0f - tx) + at(x0 + 1, y0 + 1, c) * tx) * ty;
		}
		return true;
	}

	// Optical depth of the fog on the straight line a_from -> a_to (world units). O(length / kSampleSpacing), at most
	// kMaxSamples column reads.
	inline float SightTau(const Snapshot& a_s, const float a_from[3], const float a_to[3])
	{
		if (!(a_s.sigma > 0.0f)) return 0.0f;   // no fog at all (clear weather): nothing to add up
		if (a_s.res < 2 || !(a_s.extent > 0.0f) || a_s.col.size() != static_cast<std::size_t>(a_s.res) * a_s.res * 4 ||
			a_s.up.size() != static_cast<std::size_t>(a_s.res) * a_s.res * 2) {
			return 0.0f;
		}
		const float d[3]{ a_to[0] - a_from[0], a_to[1] - a_from[1], a_to[2] - a_from[2] };
		const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
		if (!(len > 1e-3f) || !std::isfinite(len)) return 0.0f;
		// the part of the line over the square (t0 - t1 of 0 - 1): the samples go there only, so a long line that leaves
		// the field keeps its spacing inside it (Neon 2026-11-21)
		float       t0 = 0.0f, t1 = 1.0f;
		const float lo[2]{ a_s.originX, a_s.originY };
		for (int k = 0; k < 2; ++k) {
			if (std::fabs(d[k]) > 1e-6f) {
				const float ta = (lo[k] - a_from[k]) / d[k], tb = (lo[k] + a_s.extent - a_from[k]) / d[k];
				t0 = std::max(t0, std::min(ta, tb));
				t1 = std::min(t1, std::max(ta, tb));
			} else if (!(a_from[k] >= lo[k] && a_from[k] <= lo[k] + a_s.extent)) {
				return 0.0f;
			}
		}
		if (!(t1 > t0)) return 0.0f;
		const float inLen = len * (t1 - t0);
		const int   n = std::clamp(static_cast<int>(std::ceil(inLen / kSampleSpacing)), 1, kMaxSamples);
		const float stepLen = inLen / n, dt = (t1 - t0) / n, dz = d[2] * dt;
		float       tau = 0.0f;
		for (int i = 0; i < n; ++i) {
			const float t = t0 + (i + 0.5f) * dt;
			float       col[4], up[2];
			if (!Sample(a_s, a_s.col, 4, a_from[0] + d[0] * t, a_from[1] + d[1] * t, col) || !(col[3] >= 0.05f)) continue;   // outside, ground unknown, NaN
			if (!Sample(a_s, a_s.up, 2, a_from[0] + d[0] * t, a_from[1] + d[1] * t, up)) continue;
			const float ground = col[2] / col[3];
			const float ha = a_from[2] + d[2] * (t0 + i * dt) - ground, hb = ha + dz, h = a_from[2] + d[2] * t - ground;
			tau += LayerTau(ha, hb, h, col[0], col[1], col[3], a_s.steepness, stepLen, dz, a_s.sigma, a_s.bodyProfile);

			tau += LayerTau(ha, hb, h, up[0] / col[3], up[1], 1.0f, a_s.upperSteepness, stepLen, dz, a_s.sigma, 0);   // the tall layer: the exponential
		}
		return std::isfinite(tau) ? tau : 0.0f;
	}

	// The rule (DESIGN-fog-sight.md, v2): the light an observer sees a target in, dimmed by the fog between them.
	// a_T = the fog's transmittance on the line (1 = clear), a_strength 0 - 1. Never raises the light; a light that is
	// not a positive finite number, or a T or strength that is not finite, leaves it as it is.
	inline float DimLight(float a_light, float a_T, float a_strength)
	{
		if (!(a_light > 0.0f) || !std::isfinite(a_light) || !std::isfinite(a_T) || !std::isfinite(a_strength)) return a_light;
		const float keep = 1.0f - std::clamp(a_strength, 0.0f, 1.0f) * (1.0f - std::clamp(a_T, 0.0f, 1.0f));
		return a_light * keep;
	}

	// The integer the engine makes of the light after the entry point (the detection function +0x3DD .. +0x407 on
	// 1.6.1170: truncate, one more when the fraction is at least a half; the 0.5 read from the game's .rdata).
	inline int EngineRound(float a_light) { return static_cast<int>(a_light) + ((a_light - std::trunc(a_light)) >= 0.5f ? 1 : 0); }

	inline float SightTransmittance(const Snapshot& a_s, const float a_from[3], const float a_to[3]) { return std::exp(-SightTau(a_s, a_from, a_to)); }

	// Where the line starts and ends over the actors' feet, from their height in game units. The fixed 110 / 70 / 40 of
	// 0.4.0 belong to a 128-unit human (a Nord's bounds), so they are shares of it now: a giant looks over low fog, a
	// skeever or a child is deeper in it (user 2026-11-22: the fog's height matters, not only its density). A height
	// that is not finite or lies outside [kMinActorHeight, kMaxActorHeight] counts as the human.
	inline constexpr float kHumanHeight = 128.0f;
	inline constexpr float kMinActorHeight = 16.0f;     // a skeever is 56
	inline constexpr float kMaxActorHeight = 2000.0f;   // well over a giant or a dragon
	struct SightHeights
	{
		float eye;     // the observer's eyes
		float body;    // the target's chest, standing
		float sneak;   // ... crouched
	};
	inline float ValidHeight(float a_height) { return std::isfinite(a_height) && a_height >= kMinActorHeight && a_height <= kMaxActorHeight ? a_height : kHumanHeight; }
	inline SightHeights HeightsFor(float a_height)
	{
		const float s = ValidHeight(a_height) / kHumanHeight;
		return { 110.0f * s, 70.0f * s, 40.0f * s };
	}
}
