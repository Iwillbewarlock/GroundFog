#pragma once

// Starting indoor fog presets per GateRule::Kind and style parameters (DESIGN-indoor-1a-draw.md sections 2.3 and 4.1).
// Header only, no game types. Tuning starting points for step 1a: kept separate from GateRule so the gate rule stays
// about classification while rendering and offline checks read numeric presets here.

#include "GateRule.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace IndoorPresets
{
	inline constexpr int   kDefaultStyle = 3;
	inline constexpr float kDarkAlphaFloor = 0.10f;        // dark-room extinction cap (keeps dark smoke <= 10%)
	inline constexpr float kDarkAmbThreshold = 0.15f;      // ambient luminance where darkAlphaCap reaches style opacityCap
	inline constexpr float kFloorFloorHeightShare = 0.35f; // Style 3 floor-lift only within lower 35% of layer height

	struct KindPreset
	{
		float                thickness;       // default layer thickness H (game units; 70 = ~1 m)
		float                densityScale;    // multiplier on base indoor extinction
		float                poolScale;       // multiplier on water / hollow pooling
		float                tintStrength;    // blend weight toward LGTM fog tint (or neutralTint fallback)
		std::array<float, 3> neutralTint;     // RGB fallback when ShadowSceneNode::fogProperty nearColor is 0,0,0
	};

	struct StylePreset
	{
		int   style;
		float floorDensityScale;   // multiplier on near-floor layer density
		float poolBoost;           // extra additive share from poolFactor (+120% -> 1.20)
		bool  hasUpperHaze;        // Style 2 optional room-wide upper haze layer
		float upperHazeHeight;     // upper haze thickness H (units; 0 when !hasUpperHaze)
		float upperHazeDensity;    // upper haze density share (0 when !hasUpperHaze)
		float floorFloorSrgb;      // minimum floor brightness in final sRGB (0..1; Style 3 <= 1.5/255)
		float opacityCap;          // maximum extinction alpha in bright rooms
		float localLightScale;     // multiplier on LocalGlowFog scatter
	};

	inline constexpr KindPreset kKindPresets[] = {
		// kCrypt
		{ 95.0f, 1.15f, 1.50f, 0.45f, { 0.86f, 0.90f, 0.96f } },
		// kIceCave
		{ 110.0f, 1.25f, 1.60f, 0.55f, { 0.82f, 0.93f, 1.00f } },
		// kHive
		{ 105.0f, 1.10f, 1.45f, 0.45f, { 0.82f, 0.94f, 0.90f } },
		// kDwemer
		{ 80.0f, 0.70f, 1.30f, 0.35f, { 0.96f, 0.92f, 0.84f } },
		// kMine
		{ 85.0f, 0.85f, 1.20f, 0.35f, { 0.95f, 0.90f, 0.82f } },
		// kCave
		{ 100.0f, 1.05f, 1.60f, 0.40f, { 0.88f, 0.93f, 0.95f } },
		// kFortCellar
		{ 75.0f, 0.85f, 1.35f, 0.35f, { 0.90f, 0.91f, 0.93f } },
		// kDungeon
		{ 90.0f, 0.95f, 1.40f, 0.40f, { 0.90f, 0.92f, 0.94f } },
		// kResidential
		{ 65.0f, 0.75f, 1.30f, 0.30f, { 0.92f, 0.92f, 0.92f } },
	};

	static_assert(std::size(kKindPresets) == static_cast<std::size_t>(GateRule::Kind::kCount),
		"kKindPresets must stay in lockstep with GateRule::Kind");

	inline constexpr const KindPreset& ForKind(GateRule::Kind a_kind)
	{
		switch (a_kind) {
		case GateRule::Kind::kCrypt: return kKindPresets[0];
		case GateRule::Kind::kIceCave: return kKindPresets[1];
		case GateRule::Kind::kHive: return kKindPresets[2];
		case GateRule::Kind::kDwemer: return kKindPresets[3];
		case GateRule::Kind::kMine: return kKindPresets[4];
		case GateRule::Kind::kCave: return kKindPresets[5];
		case GateRule::Kind::kFortCellar: return kKindPresets[6];
		case GateRule::Kind::kDungeon: return kKindPresets[7];
		case GateRule::Kind::kResidential: return kKindPresets[8];
		default: return kKindPresets[7];
		}
	}

	inline constexpr StylePreset kStyles[3] = {
		// Style 1: realistic cave (thin floor, strong pool, zero floor lift, high local light response)
		{ 1, 0.70f, 1.20f, false, 0.0f, 0.0f, 0.0f, 0.45f, 1.35f },
		// Style 2: atmospheric (optional room-wide upper haze and soft silhouette floor lift)
		{ 2, 1.00f, 0.40f, true, 380.0f, 0.25f, 5.0f / 255.0f, 0.65f, 1.00f },
		// Style 3: hybrid default (strengthened floor layer, no upper haze, floor lift <= 1.5/255 sRGB)
		{ 3, 1.00f, 1.10f, false, 0.0f, 0.0f, 1.5f / 255.0f, 0.55f, 1.20f },
	};

	inline constexpr const StylePreset& ForStyle(int a_style)
	{
		if (a_style == 1) return kStyles[0];
		if (a_style == 2) return kStyles[1];
		return kStyles[2];   // default Style 3 for 3 or any out-of-range value
	}

	// Shared with the CPU regression checks: a manual cap bounds an automatic floor even after StylizedMix.
	// If both settings are manual, the floor retains precedence, as in the original max(cap, floor) contract.
	inline float DarkAlphaCap(const StylePreset& a_style, float a_opacityCap, float a_darkFloor, float a_stylizedMix, float a_ambLum)
	{
		const float rawStyle = std::clamp(a_stylizedMix, 0.0f, 2.0f);
		const float sBase = std::clamp(rawStyle, 0.0f, 1.0f);
		const float sOver = std::max(rawStyle - 1.0f, 0.0f);
		float effDarkFloor = a_darkFloor >= 0.0f ? a_darkFloor : (a_style.style == 1 ? kDarkAlphaFloor : 0.26f);
		float effOpacityCap = a_opacityCap >= 0.0f
		                          ? (a_darkFloor >= 0.0f ? std::max(a_opacityCap, effDarkFloor) : a_opacityCap)
		                          : std::max(a_style.style == 1 ? a_style.opacityCap : std::max(a_style.opacityCap, 0.82f), effDarkFloor);
		if (rawStyle > 0.0f) {
			if (a_darkFloor < 0.0f) {
				effDarkFloor = std::lerp(effDarkFloor, 0.58f + 0.18f * sOver, sBase);
			}
			if (a_opacityCap < 0.0f) {
				effOpacityCap = std::max(std::lerp(effOpacityCap, 0.92f + 0.06f * sOver, sBase), effDarkFloor);
			}
		}
		if (a_opacityCap >= 0.0f && a_darkFloor < 0.0f) {
			effDarkFloor = std::min(effDarkFloor, effOpacityCap);
		}
		const float tDark = std::clamp(a_ambLum / kDarkAmbThreshold, 0.0f, 1.0f);
		return effDarkFloor + (effOpacityCap - effDarkFloor) * tDark;
	}
}
