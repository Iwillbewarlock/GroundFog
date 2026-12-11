#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

// Screen-space raymarch of the ground fog (idea from yomotsu ground-fog 2: a thin 2D field inflated in height,
// marched per pixel against the scene depth; code written fresh). Two pixel passes on a fullscreen triangle:
//   march     (reduced resolution): per pixel, walk the camera ray to the scene depth through the box the fog can
//             occupy, accumulate density from the column texture (H, W, ground), Beer-Lambert.
//   composite (full resolution): upsample with depth-aware weights and blend the fog onto the scene.
// Conventions (same as the game and DTD): Z up, game units, row vectors, row_major matrices, positions relative
// to PosAdjust, clip = mul(float4(worldPos - PosAdjust, 1), ViewProj).

namespace RaymarchShaders
{
	// Must match cbuffer RayCB.
	struct alignas(16) RayCB
	{
		float invViewProj[16];  // inverse of the (jittered) viewProj, row vectors
		float field[4];         // x, y = column texture origin, z = extent, w = 1 if columns valid
		float box[4];           // x = lowest ground z, y = highest fog top z, z = max march distance, w = steps
		float fog[4];           // x = opacity per metre, y = profile steepness a (low layer), z = frame mod 64, w = debug view
		float depth[4];         // x = proj _33, y = proj _43, z = full width, w = full height
		float lowRes[4];        // x = low width, y = low height, z = 1 / scale (full / low), w = ThinFogStart (units from the eye, 0 = off; CompositeM)
		float colorLow[4];      // rgb = the colour at the layer's ground, w = GrassCover (units from the eye, 0 = off; kCoverPS, CompositeM)
		float colorHigh[4];     // rgb = the colour at the layer's top, w = relief gain (CompositeOut; ini [Render] ReliefGain, 0 = off)
		float distFog[4];       // near, far, power, max
		float distColorNear[4];
		float distColorFar[4];
		float posAdjust[4];     // camera position (world)
		float heightFog[4];     // x = density per unit at the base (0 = off), y = 1 / falloff (units), z = base z, w = max distance
		float farFog[4];        // x = strength (0 = off; the radiation-fog conditions), y = ground z used without a land table (the ground under the player), z = base thickness, w = noise amount
		float farNoise[4];      // x, y = wind travel (units) as CSColumn Iter.zw, z = time (s) as Iter.y, w = a full-resolution pixel row's angle (radians; 0 = kFarPixel)
		float sunDir[4];        // xyz = unit direction toward the sun (world), w = glow strength (0 = off; day and sun height applied)
		float sunColor[4];      // rgb = sunlight colour (working space), w = anisotropy g
		float poolGrid[4];      // coarse grid (far pools): origin x, y (world), cell, size; t5
		float poolFar[4];       // x = pool density per metre x strength (0 = off), y = depth cap, z = highest lid z (world)
		float landGrid[4];      // land table (far layer): origin x, y (world), cell, size; t6
		float tune[4];          // tests (2026-11-16, all 0 = as before): x = OwnRayTaps, y = UpsampleKernel, z = FogBlurRadius, w = FogBlurTolerance
		float prevViewProj[16]; // kTemporalPS: last drawn frame's viewProj (the same matrix choice as invViewProj inverts)
		float prevPos[4];       // kTemporalPS: xyz = this PosAdjust - last frame's (to turn this frame's relative positions into last frame's), w = 1 if the history is usable
		float temporal[4];      // kTemporalPS (ini [Render] TemporalBlend etc.): x = weight of this frame (0 = off), y = distance tolerance, z = 1 clamp history to the neighbours
		float prevEye[4];       // kTemporalPS: xyz = last frame's eye relative to last frame's PosAdjust (from the inverse of prevViewProj)
		float tune2[4];         // tests (2026-11-16, all 0 = as before): x = NoisePattern (1 = golden-ratio phase), y = that phase (0 - 1), z = DepthPick (1 = checkerboard min/max), w = AutoBench bits (1 = no detail noise read, 2 = no early stop, 4 = no churn read)
		float sunShadow[4];     // SunShadow (2026-11-17): x = strength (0 = off: the brightness is the height fraction, as before), y = blend toward
		                        // the sunlit look (0 - 1: the sun's reach on the layer x day), z = lowest sun slant (sin of the elevation), w = 1 if SunCols (t12) is this frame's
		float shadowProj0[16];  // the game's sun shadow, cascade 0: absolute world position (row vector) -> shadow map uv and depth (raw lightTransform)
		float shadowProj1[16];  // cascade 1
		float shadowSplit[4];   // x, y = cascade 0 and 1 end distances (units from the eye), z, w = their slices in the shadow map array (t13)
		float shadowUse[4];     // x = 1 if the sun shadow map is valid this frame, y = depth bias, z = ShadowMatrixMode (diagnosis), w = SceneShadow (0 = off)
		float lightPos[16][4];  // LocalLights: xyz = the light relative to PosAdjust, w = radius (units)
		float lightCol[16][4];  // rgb = colour x fade x LOD dimmer (working space), w unused
		float lightInfo[4];     // x = lights in use (0 = off), y = strength x day dimming (ini [Render] LocalLightStrength), z = LocalLightReach, w = 1: glow from the half-resolution pass (LocalLightHalfRes)
		float misc[4];          // x = BankAmount (0 = off; the far tier's banks, as CSColumn's), y = tubes in use (TubeSetup), z = tube edge noise (0 = off; TubeCut), w = field time (s) for it
		float tubes[24][2][4];  // tunnel mode (WindField::TubeRows): per row start x, y, z, radius there; end x, y, z, radius there (world)
		float fluff[4];         // 3D volumetric shape (2026-11-20, roxorvic fog-v3): x = FluffAmount (0 = legacy), y = SkySelfShade (0 = off), z = depth ref (Thickness), w = EdgeTolerance (0 = legacy 0.15)
		float fluff2[4];        // bindings: x = 1 if NoiseVol (t14) bound, y = 1 if VelCols (t15) bound, z = 1 if FogField (t16) bound, w = the fog's highest top over its ground (LocalGlowFog's band)
		float fluff3[4];        // x, y = base wind (units/s), z = gust allowance (units/s): churn = |velocity - base| - allowance (0 below);
		                        // w = BankDensity (0 = the density W is not scaled by the banks, as before)
		// roxorvic fog-v3 port (2026-11-27, PLAN-roxorvic.md; all 0 = as before):
		float flow[4];          // x = FlowNoise (1 = the clumps move with the local air; needs NoiseCorr, t18), y = FlowNoiseSpeed,
		                        // z, w = the bound volume's clump and detail variance as sampled (NoiseVolume::Stats::var)
		float flow2[4];         // x = TopClumps, y, z = the bound volume's 10th and 90th percentile of the mix (Stats::q10 / q90),
		                        // w = BillowShade
		float body[4];          // x = BodyProfile (Settings::bodyProfile, 2 since 0.4.2, 0 = the 0.4.1 cut; ProfileSpan), y = 1: far fog from half-res pass (FarFogHalfRes), z = indoorMode (1 = indoor point-load/cap/mask), w = indoorDarkAlphaCap
		float indoor[4];        // indoor 1a (DESIGN-indoor-1a-draw.md section 4): x = floorFloor working-space (>0 Style 3 lower 35%, <0 Style 2 full layer, 0 Style 1), y = indoorRes (N), z = 1 if IndoorLightMask (t21) bound, w = indoorFade (0..1)
		float stereo[4];        // x = eyeX (left pixel of the scene area in the target: 0 on SE/AE and VR left eye, eye width on VR right eye), y = 1 if IndoorSideBits (t23) bound, z = indoor upper haze active (Style 2) OR outdoor ParticleScale (0 = 1.0), w = indoor wisp strength OR outdoor CoarseShare encoded as 2 + share (0 = exact 0.6/0.4)
		float cascade[4];       // cliff/ledge spillover curtain (2026-12-06): x = strength (0 = off / unbound), y = vertical fall noise speed (units/s), z = XY noise span (units), w = Z noise span (units)
		float detail[4];        // near-field fine detail & analytic curl warp (2026-12-07): x = FineDetail (0 = off), y = DomainWarp (0 = off), z = 1 if NoiseVol is 4-channel RGBA8, w = StylizedMix (0 = realistic, 1 = Zelda silk mist, up to 2 = strong)
		float handP[4];         // sub-texel 3D hand/forearm/blade parting (2026-12-07): x = HandParting strength (0 = off), y = active capsule count (0..8),
		                        // z = StylizedMaskStrength (0..1; 0 = off or t26 unbound), w = StylizedLutStrength (0..1; 0 = off or t27 unbound)
		float hands[8][2][4];   // kMaxHandSweeps x 2: [0] = start xyz + radius, [1] = end xyz + strength (0..1)
	};
	inline constexpr int kMaxTubes = 24;   // = Streaks::kMaxRows and MAX_TUBES in the shader
	inline constexpr int kMaxHandSweeps = 8;   // = HandParting::kMaxHandSweeps and MAX_HAND_SWEEPS in the shader
	static_assert(sizeof(RayCB) == 16 * (88 + 2 * kMaxTubes + 2 * kMaxHandSweeps));
	inline constexpr int kMaxLocalLights = 16;

	inline constexpr float kUpperSteepnessCpp = 1.0f;   // the HLSL kUpperSteepness (the tall layer's profile)

	inline constexpr const char* kCommon = R"(
cbuffer RayCB : register(b0)
{
	row_major float4x4 InvViewProj;
	float4 Field;
	float4 Box;
	float4 FogP;
	float4 DepthP;
	float4 LowRes;
	float4 ColorLow;
	float4 ColorHigh;
	float4 DistFog;
	float4 DistColorNear;
	float4 DistColorFar;
	float4 PosAdjust;
	float4 HeightP;
	float4 FarP;
	float4 FarN;
	float4 SunDir;     // xyz toward the sun, w = glow strength
	float4 SunColor;   // rgb sunlight, w = anisotropy g
	float4 PoolG;      // far pools: coarse grid origin x, y, cell, size
	float4 PoolF;      // far pools: x = density per metre (0 = off), y = depth cap, z = highest lid z
	float4 LandG;      // far layer: land table origin x, y, cell, size (cell 0 = none)
	float4 Tune;       // tests: x = OwnRayTaps (0 = off), y = UpsampleKernel (0 = the 3x3 window from floor, 1 = tent), z = FogBlurRadius (kBlurPS), w = FogBlurTolerance
	row_major float4x4 PrevViewProj;   // kTemporalPS: last drawn frame's viewProj
	float4 PrevPos;    // kTemporalPS: xyz = PosAdjust now - PosAdjust then, w = 1 if the history is usable
	float4 TemporalP;  // kTemporalPS: x = this frame's weight (0 = off), y = distance tolerance, z = 1 clamp history
	float4 PrevEye;    // kTemporalPS: xyz = last frame's eye relative to last frame's PosAdjust
	float4 Tune2;      // tests: x = NoisePattern (1 = IGN plus golden-ratio phase .y), z = DepthPick (1 = checkerboard min/max), w = AutoBench bits (1 = no detail noise read, 2 = no early stop, 4 = no churn read)
	float4 SunShadowP; // SunShadow: x = strength (0 = off), y = blend toward the sunlit look, z = lowest sun slant, w = 1 if SunCols is valid
	row_major float4x4 ShadowProj0;   // the game's sun shadow cascades: float4(absolute world, 1) x M = (uv, depth)
	row_major float4x4 ShadowProj1;
	float4 ShadowSplit; // x, y = cascade end distances, z, w = their slices in SunShadowMap
	float4 ShadowUse;   // x = 1 valid, y = depth bias, z = ShadowMatrixMode (bit 0: M x v instead of v x M; bit 1: relative to PosAdjust), w = SceneShadow
	float4 LightPos[16];   // LocalLights: xyz relative to PosAdjust, w = radius
	float4 LightCol[16];   // rgb colour x fade x dimmer
	float4 LightInfo;      // x = count (0 = off), y = strength x day dimming, z = reach (radius multiplier), w = 1: the composite takes the glow from GlowTex (the half-resolution pass kGlowPS)
	float4 Misc;           // x = BankAmount (0 = off), y = tubes in use (TubeSetup), z = tube edge noise (0 = off), w = time (s)
	float4 Tubes[48];      // MAX_TUBES x 2: start xyz + radius, end xyz + radius (world)
	float4 Fluff;          // x = FluffAmount (0 = off), y = SkySelfShade (0 = off), z = depth ref (Thickness), w = EdgeTolerance (0 = legacy 0.15)
	float4 Fluff2;         // x = NoiseVol bound, y = VelCols bound, z = FogField bound, w = highest fog top over the ground (units)
	float4 Fluff3;         // xy = base wind, z = gust allowance (churn), w = BankDensity
	float4 Flow;           // x = FlowNoise (0 = off), y = FlowNoiseSpeed, z, w = clump and detail variance (NoiseVolume::Stats)
	float4 Flow2;          // x = TopClumps (0 = off), y, z = the noise mix's 10th / 90th percentile, w = BillowShade (0 = off)
	float4 Body;           // x = BodyProfile (0 = the cut exponential of 0.4.1; 1 = roxorvic's soft top; 2 = the far tier's profile, the default), y = FarFogHalfRes, z = indoorMode, w = indoorDarkAlphaCap
	float4 IndoorP;        // indoor 1a: x = floorFloor (>0 lower 35%, <0 full layer), y = indoorRes, z = IndoorLightMask bound, w = indoorFade
	float4 Stereo;         // x = eyeX (target X offset of this eye's scene area; 0 on SE/AE and VR left eye), y = 1 if IndoorSideBits (t23) bound, z = indoor upper haze OR outdoor ParticleScale, w = indoor wisp strength OR outdoor CoarseShare (2+share)
	float4 CascadeP;       // cliff/ledge spillover curtain: x = strength (0 = off / unbound), y = fall noise speed (units/s), z = XY noise span, w = Z noise span
	float4 DetailP;        // near-field fine detail & analytic warp: x = FineDetail (0 = off), y = DomainWarp (0 = off), z = 1 if NoiseVol has RGBA8 fine channels, w = StylizedMix (0 = off, 1 = standard layered silk, up to 2 = strong)
	float4 HandP;          // x = hand parting strength (0 = off), y = active count (0..8), z = StylizedMaskStrength (t26; 0 = off), w = StylizedLutStrength (t27; 0 = off)
	float4 Hands[16];      // MAX_HAND_SWEEPS x 2: start xyz + radius, end xyz + strength
};

static const float kUnitsPerMetre = 70.0;

struct VSOut
{
	float4 pos : SV_POSITION;
	float2 uv  : TEXCOORD0;
};
)";

	inline constexpr const char* kVS = R"(
VSOut main(uint id : SV_VertexID)
{
	VSOut o;
	o.uv = float2((id << 1) & 2, id & 2);
	o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
	return o;
}
)";

	// The column profiles, shared by the march core and kSunColsCS (so the sun's depths see the body the march draws).
#define GROUNDFOG_PROFILE_CORE R"(
// Column profile (exponential decay with height, as an isothermal scale-height atmosphere): density
//   rho(h) = rho0 exp(-a h / H)  for 0 <= h <= H, zero outside,  rho0 = W a / (H (1 - exp(-a))),
// so the vertical integral is exactly W whatever the steepness a. Derivation:
//   integral of exp(-a h/H) dh from ha to hb = (H/a) (exp(-a ha/H) - exp(-a hb/H)),
// and over the whole column (0..H) that is (H/a)(1 - exp(-a)), hence rho0. The span between ha and hb per unit W is
//   (exp(-a ha/H) - exp(-a hb/H)) / (1 - exp(-a)),  ha, hb clamped to [0, H].
// a is held to >= kMinSteepness (a -> 0 is the even slab: span -> (hb - ha) / H). Both differences of exponentials are
// written as exp(-a lo) (1 - exp(-a d)) with a series for small a d, so a near 0 keeps its precision in float.
static const float kMinSteepness = 1e-3;

float OneMinusExp(float x)   // 1 - exp(-x), x >= 0
{
	return x < 1e-2 ? x * (1.0 - x * (0.5 - x / 6.0)) : 1.0 - exp(-x);
}

// The far tier's own profile (2026-11-23): the same exponential less its value at the top,
//   shape(x) = (exp(-a x) - exp(-a)) / N(a)  for 0 <= x < 1, zero outside,  N(a) = (1 - exp(-a)) / a - exp(-a),
// so the density reaches zero at the top instead of stepping down from exp(-a) of the ground's (22 % at a = 1.5):
// seen side-on over thousands of units that step drew the layer's top as a line. The column still holds exactly W.
// The near field used the cut profile up to 0.4.1 (BodyProfile 0, its top broken up by the billows, clumps and wisps of
// FluffLayerTau, which the far tier does not have); since 0.4.2 it takes this one too (BodyProfile 2, the author's
// choice after a blind judging on 2026-11-29). Span between xa and xb per unit W:
//   ((exp(-a lo) - exp(-a hi)) / a - exp(-a) (hi - lo)) / N(a).
// a is held to >= kFarMinSteepness: below it N is a difference of nearly equal floats (a -> 0 is the ramp 2 (1 - x)).
static const float kFarMinSteepness = 0.05;

float FarProfileNorm(float a)   // N(a)
{
	return OneMinusExp(a) / a - exp(-a);
}

float FarProfileSpan(float ha, float hb, float H, float a)
{
	a = max(a, kFarMinSteepness);
	const float xa = saturate(ha / H);
	const float xb = saturate(hb / H);
	const float lo = min(xa, xb);
	const float d = abs(xb - xa);
	return max(exp(-a * lo) * OneMinusExp(a * d) / a - exp(-a) * d, 0.0) / FarProfileNorm(a);
}

// As ProfileDensity: the far profile's density at height h relative to the mean W / H.
float FarProfileDensity(float h, float H, float a)
{
	a = max(a, kFarMinSteepness);
	const float x = max(h / H, 0.0);
	return x < 1.0 ? (exp(-a * x) - exp(-a)) / FarProfileNorm(a) : 0.0;
}

// BodyProfile 1 (2026-11-28 test): roxorvic's body (after roxorvic (Victor), skyrim-community-shaders fluid-field/fog-v3
// @05e031c, GroundFogCS.hlsl FogAt line 728, GPL-3.0, used with permission) without its clumps,
//   s(x) = (1 - smoothstep(0.2, 1, x)) lerp(1.5, 0.45, smoothstep(0, 1, x)),  x = h / H,
// divided by its integral Z = 3591 / 5000 (0.7182; his column holds Density x top x Z, this one W). Piecewise polynomial:
// x < 0.2 in x, above in t = (x - 0.2) / 0.8; the coefficients are the exact rationals / Z (session scratchpad
// fogbody/work/roxpoly.py). It does not use the steepness a. RoxProfileCum(x): the share of W under x (0 at 0, 1 at 1;
// float error under 3e-7).
float RoxProfileCum(float x)
{
	x = saturate(x);
	const float t = (x - 0.2) * 1.25;
	return x < 0.2 ? x * (2.08855472 + x * x * (-1.46198830 + x * 0.730994152))
	               : 0.407184628 + t * (1.54920635 + t * (-0.449122807 + t * (-1.99832916 + t * (1.74770259 + t * (0.449122807 + t * (-1.04795322 + t * 0.342188805))))));
}

// The polynomial reaches 0 at x = 1 with zero slope; in float it dips to -8.3e-7 just under 1 (x 0.99988; review 2 of
// 52e5f0b, ProfileBodyCheck 2 found the negative extinction): held at 0.
float RoxProfileDensityX(float x)   // relative to the mean W / H, x >= 0
{
	const float t = (x - 0.2) * 1.25;
	const float d = x < 0.2 ? 2.08855472 + x * x * (-4.38596491 + x * 2.92397661)
	                        : 1.93650794 + t * (-1.12280702 + t * (-7.49373434 + t * (8.73851295 + t * (2.80701754 + t * (-7.85964912 + t * 2.99415205)))));
	return x < 1.0 ? max(d, 0.0) : 0.0;
}

// a_shape = BodyProfile (the low layer only, BodyShape(); the tall layer, the far pools and PlacementRules pass 0, the
// exponential; no default, so a reader cannot drop it by accident: review of 52e5f0b): 0 the cut exponential (as before,
// bit for bit), 1 roxorvic's soft top, 2 the far tier's profile. Each holds exactly W over [0, H].
// One return each (early returns inside the branch drew fxc X4000).
float ProfileSpan(float ha, float hb, float H, float a, float a_shape)
{
	float span;
	[branch] if (a_shape > 1.5) {
		span = FarProfileSpan(ha, hb, H, a);
	} else {
		[branch] if (a_shape > 0.5) {
			span = abs(RoxProfileCum(hb / H) - RoxProfileCum(ha / H));
		} else {
			a = max(a, kMinSteepness);
			const float xa = saturate(ha / H);
			const float xb = saturate(hb / H);
			span = exp(-a * min(xa, xb)) * OneMinusExp(a * abs(xb - xa)) / OneMinusExp(a);
		}
	}
	return span;
}

// rho(h) H / W: the profile's density at height h relative to the mean W / H (the ground's at h <= 0, zero from H up).
float ProfileDensity(float h, float H, float a, float a_shape)
{
	float rho;
	[branch] if (a_shape > 1.5) {
		rho = FarProfileDensity(h, H, a);
	} else {
		[branch] if (a_shape > 0.5) {
			rho = RoxProfileDensityX(max(h / H, 0.0));
		} else {
			a = max(a, kMinSteepness);
			const float x = max(h / H, 0.0);
			rho = x < 1.0 ? a * exp(-a * x) / OneMinusExp(a) : 0.0;
		}
	}
	return rho;
}

)"

	// Shared by both passes: march one full-resolution pixel's ray to its scene depth.
// Shared by the march and the cached sun kernel; no RayCB dependency.
#define GROUNDFOG_STYLIZED_COLUMN R"(
void StylizedColParams(float a_H, float a_W, bool a_indoor, float a_mix, out float a_effH, out float a_effW)
{
	const float rawMix = clamp(a_mix, 0.0, 2.0);
	if (rawMix > 0.0) {
		const float sBase = saturate(rawMix);
		const float sOver = max(rawMix - 1.0, 0.0);
		const float hScale = a_indoor ? lerp(1.0, lerp(0.72, 0.60, sOver), sBase) : lerp(1.0, lerp(0.42, 0.34, sOver), sBase);
		const float wScale = a_indoor ? (lerp(1.0, 1.85, sBase) * (1.0 + 0.45 * sOver)) : (lerp(1.0, 2.35, sBase) * (1.0 + 0.55 * sOver));
		a_effH = max(a_H * hScale, min(a_H, 12.0));
		a_effW = a_W * wScale;
	} else {
		a_effH = a_H;
		a_effW = a_W;
	}
}
)"

#define GROUNDFOG_MARCH_CORE R"(
Texture2D<float>  SceneDepth : register(t0);
Texture2D<float4> Columns    : register(t1);   // H, W, ground z * known, known
Texture2D<float2> UpperCols  : register(t4);   // the tall layer (steam, pooled fog): H x known, W x known; unbound = none
Texture2D<float4> SunCols    : register(t12);  // SunShadow: optical depth toward the sun at 0, 1/3, 2/3, 1 of the cell's top (kSunColsCS)
Texture2DArray<float> SunShadowMap : register(t13);   // the game's sun shadow map array (depthStencils[kSHADOWMAPS]); read only while ShadowUse.x = 1
Texture3D<float4> NoiseVol   : register(t14);  // 32^3 R8G8 or 64^3 R8G8B8A8_UNORM: R = Clump (4 cells), G = Detail (8 cells), B/A = pre-warped fine wisps (16/12 cells); read when Fluff2.x > 0.5
Texture2D<float2> VelCols    : register(t15);  // wind velocity (units/s) for churn lift; read when Fluff2.y > 0.5
Texture2D<float2> FogField   : register(t16);  // simulated fog (x = rho, y = delta) for settled-depth self-shadow; read when Fluff2.z > 0.5
Texture2D<float2> NoiseCorr  : register(t18);  // FlowNoise: the bound volume's clump (R) and detail (G) correlation with itself shifted by
                                               // uv x one period (NoiseVolume::Stats::corr), texel (i, j) at shift (i, j) / size; read when Flow.x > 0.5
Texture2D<uint>   IndoorLightMask : register(t21);   // indoor 1a: N x N R16_UINT per-texel 16-light visibility mask (read when Body.z > 0.5 && IndoorP.z > 0.5)
Texture2D<float>  FlowGrad        : register(t22);   // precomputed 2D FlowGradient scalar (R16_FLOAT, CSFlowGrad; read when Fluff2.y > 1.5)
Texture2D<uint>   IndoorSideBits  : register(t23);   // indoor 1a: N x N R8_UINT 4-bit face block (0=E, 1=N, 2=W, 3=S; read when Body.z > 0.5 && Stereo.y > 0.5)
Texture2D<float2> CarryCols       : register(t24);   // indoor/outdoor cumulative origin - position displacement (world units)
Texture2D<float4> CascadeCols     : register(t25);   // conservative cliff/ledge spillover curtain: (topZ*m, botZ*m, m, phase); read when CascadeP.x > 0
Texture2D<float4> StylizedMaskTex : register(t26);   // GroundFogTextures/stylized_mask.png (RGBA8 seamless: ribbons, swirls, wisp tips, crevices); read when HandP.z > 0
Texture2D<float4> StylizedLutTex  : register(t27);   // GroundFogTextures/stylized_lut.png (256x96 sRGB, 3 bands: day, dungeon, dusk); read when HandP.w > 0
SamplerState      LinearClamp : register(s0);
SamplerComparisonState ShadowCmp : register(s1);      // less-equal comparison, linear
SamplerState      LinearWrap  : register(s2);  // wrapping linear sampler for NoiseVol
static const float kUpperSteepness = 1.0;      // gentler than the low layer: pooled fog and steam keep more density up high
static const float kIndoorZJump    = 24.0;     // matches IndoorFieldMath::kMaxStepUnits (guards against floorZ water jumps across open SideBits)

bool IsIndoor()
{
#ifdef GF_INDOOR
	return (GF_INDOOR != 0);
#else
	// IndoorP.x is a signed lighting lift. Offline tools use the existing Body.z flag.
	return Body.z > 0.5;
#endif
}
// These features are zeroed by FogRenderer for indoor draws. Leave the macro-less
// offline shaders untouched, including diagnostic combinations of constant-buffer fields.
#if defined(GF_INDOOR) && GF_INDOOR
#define GF_OUTDOOR_ONLY 0
#else
#define GF_OUTDOOR_ONLY 1
#endif
bool IndoorSideBitsOn() { return Stereo.y > 0.5; }
bool IndoorUpperOn() { return Stereo.z > 0.5; }
float IndoorWispStrength() { return clamp(Stereo.w, 0.0, 20.0); }
float OutdoorParticleScale() { return Stereo.z > 0.01 ? Stereo.z : 1.0; }
// The composite's depth test for one low-res upsampling tap (CompositeM and kNoMatchPS share it, so the light/full split
// and AutoBench's count stay identical). True if the tap is taken; a_rel = its relative depth gap, a_tol = the tolerance
// its weight (1 - a_rel / a_tol) fades over. Outdoors a_tol = a_edgeTol (as before). Indoors a tap farther than this
// pixel (fog or a lamp's glow behind a foreground silhouette) gets half the tolerance and none past 48 units: that one-way
// bleed drew bright halos around dark objects (2026-12-10). The !(<=) test also skips NaN.
bool UpsampleTapPass(float a_tapDist, float a_myDist, float a_edgeTol, out float a_rel, out float a_tol)
{
	a_rel = abs(a_tapDist - a_myDist) / max(a_myDist, 1.0);
	const bool indoorFgBleed = IsIndoor() && (a_tapDist > a_myDist);
	a_tol = indoorFgBleed ? (a_edgeTol * 0.5) : a_edgeTol;
	if (indoorFgBleed && (a_tapDist - a_myDist) > 48.0) return false;
	return a_rel <= a_tol;
}
)" R"(
int2 IndoorCoord(float2 a_cuv)
{
	const int n = max((int)IndoorP.y, 1);
	return clamp(int2(floor(a_cuv * (float)n)), int2(0, 0), int2(n - 1, n - 1));
}

bool IndoorAdjOpen(uint a_sbA, uint a_sbB, uint a_bitAB, uint a_bitBA)
{
	return (((a_sbA >> a_bitAB) & 1u) == 0u) && (((a_sbB >> a_bitBA) & 1u) == 0u);
}

struct IndoorTap
{
	int2   c0;
	int2   c1;
	int2   c2;
	int2   c3;
	float4 bw;       // bilinear weights for (c0, c1, c2, c3)
	float4 passW;    // bw * passMask (passing valid corners connected to ref and within kIndoorZJump)
	float  wFloor;   // sum of passW
	float  q;        // covered share wFloor / (wFloor + wInvalid); 0 when no valid floor
	float4 col;      // (Hbar, Wbar, Zbar * q, q): preserves H & ground while fading density smoothly at invalid edges
	bool   allOpen;  // true when all 4 corners are valid and pairwise open (fast linear SampleLevel for Vel/Carry)
};

// Wall- and height-aware 2x2 indoor column interpolation (revised candidate B'):
//   - Anchors at the actual owning texel IndoorCoord(a_cuv); on the 0.5-texel invalid border strip, anchors at the
//     highest-weight valid corner (fixed tie order 0..3).
//   - Connects valid neighbours only across open symmetric SideBits faces AND |zA - zB| <= kIndoorZJump; diagonal
//     corners require at least one valid orthogonal L-path with both hops open and height-continuous.
//   - Disjoint valid storeys / rooms across walls are excluded and renormalised out (zero ghost floor, zero wall leak);
//     invalid navmesh-edge corners fade density smoothly via q without flattening H or dragging ground Z.
IndoorTap SampleIndoorTap(float2 a_cuv)
{
	IndoorTap tap;
	tap.c0 = tap.c1 = tap.c2 = tap.c3 = int2(0, 0);
	tap.bw = float4(0.0, 0.0, 0.0, 0.0);
	tap.passW = float4(0.0, 0.0, 0.0, 0.0);
	tap.wFloor = 0.0;
	tap.q = 0.0;
	tap.col = float4(0.0, 0.0, 0.0, 0.0);
	tap.allOpen = false;

	const int  n = max((int)IndoorP.y, 1);
	const int2 ic = IndoorCoord(a_cuv);
	[branch] if (!IndoorSideBitsOn()) {
		const float4 v = Columns.Load(int3(ic, 0));
		tap.c0 = tap.c1 = tap.c2 = tap.c3 = ic;
		tap.bw = float4(1.0, 0.0, 0.0, 0.0);
		if (v.w >= 0.5) {
			tap.passW = float4(1.0, 0.0, 0.0, 0.0);
			tap.wFloor = 1.0;
			tap.q = 1.0;
			tap.col = v;
		}
	} else {
		const float2 p = a_cuv * (float)n - 0.5;
		const int2   b0 = int2(floor(p));
		const float2 f = saturate(p - float2(b0));
		const int    x0 = clamp(b0.x, 0, n - 1);
		const int    x1 = clamp(b0.x + 1, 0, n - 1);
		const int    y0 = clamp(b0.y, 0, n - 1);
		const int    y1 = clamp(b0.y + 1, 0, n - 1);
		tap.c0 = int2(x0, y0);
		tap.c1 = int2(x1, y0);
		tap.c2 = int2(x0, y1);
		tap.c3 = int2(x1, y1);
		tap.bw = float4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);

		const float4 v0 = Columns.Load(int3(tap.c0, 0));
		const float4 v1 = Columns.Load(int3(tap.c1, 0));
		const float4 v2 = Columns.Load(int3(tap.c2, 0));
		const float4 v3 = Columns.Load(int3(tap.c3, 0));
		const bool   ok0 = v0.w >= 0.5;
		const bool   ok1 = v1.w >= 0.5;
		const bool   ok2 = v2.w >= 0.5;
		const bool   ok3 = v3.w >= 0.5;
		const float4 ok4 = float4(ok0 ? 1.0 : 0.0, ok1 ? 1.0 : 0.0, ok2 ? 1.0 : 0.0, ok3 ? 1.0 : 0.0);
		[branch] if (dot(ok4, float4(1.0, 1.0, 1.0, 1.0)) > 0.5) {
			const int    ownIdx = (f.y >= 0.5 ? 2 : 0) + (f.x >= 0.5 ? 1 : 0);
			const float4 ownM = float4(ownIdx == 0 ? 1.0 : 0.0, ownIdx == 1 ? 1.0 : 0.0, ownIdx == 2 ? 1.0 : 0.0, ownIdx == 3 ? 1.0 : 0.0);
			float4       r = ownM * ok4;
			if (dot(r, float4(1.0, 1.0, 1.0, 1.0)) < 0.5) {
				const float4 vw = lerp(float4(-1.0, -1.0, -1.0, -1.0), tap.bw, ok4);
				const float  m = max(max(vw.x, vw.y), max(vw.z, vw.w));
				const float  r0 = vw.x >= m ? 1.0 : 0.0;
				const float  r1 = (r0 < 0.5 && vw.y >= m) ? 1.0 : 0.0;
				const float  r2 = (r0 + r1 < 0.5 && vw.z >= m) ? 1.0 : 0.0;
				const float  r3 = (r0 + r1 + r2 < 0.5) ? 1.0 : 0.0;
				r = float4(r0, r1, r2, r3);
			}

			const float z0 = ok0 ? (v0.z / v0.w) : 0.0;
			const float z1 = ok1 ? (v1.z / v1.w) : 0.0;
			const float z2 = ok2 ? (v2.z / v2.w) : 0.0;
			const float z3 = ok3 ? (v3.z / v3.w) : 0.0;

			const uint sb0 = IndoorSideBits.Load(int3(tap.c0, 0));
			const uint sb1 = IndoorSideBits.Load(int3(tap.c1, 0));
			const uint sb2 = IndoorSideBits.Load(int3(tap.c2, 0));
			const uint sb3 = IndoorSideBits.Load(int3(tap.c3, 0));
			const bool sameX = (x0 == x1);
			const bool sameY = (y0 == y1);

			const float e01 = (ok0 && ok1 && (sameX || (IndoorAdjOpen(sb0, sb1, 0u, 2u) && abs(z0 - z1) <= kIndoorZJump))) ? 1.0 : 0.0;
			const float e23 = (ok2 && ok3 && (sameX || (IndoorAdjOpen(sb2, sb3, 0u, 2u) && abs(z2 - z3) <= kIndoorZJump))) ? 1.0 : 0.0;
			const float e02 = (ok0 && ok2 && (sameY || (IndoorAdjOpen(sb0, sb2, 1u, 3u) && abs(z0 - z2) <= kIndoorZJump))) ? 1.0 : 0.0;
			const float e13 = (ok1 && ok3 && (sameY || (IndoorAdjOpen(sb1, sb3, 1u, 3u) && abs(z1 - z3) <= kIndoorZJump))) ? 1.0 : 0.0;
			const float d03 = saturate(e01 * e13 + e02 * e23);
			const float d12 = saturate(e01 * e02 + e13 * e23);
			const float4 passMask = r.x * float4(1.0, e01, e02, d03)
			                      + r.y * float4(e01, 1.0, d12, e13)
			                      + r.z * float4(e02, d12, 1.0, e23)
			                      + r.w * float4(d03, e13, e23, 1.0);

			const float4 pw = tap.bw * passMask;
			const float  wFloor = dot(pw, float4(1.0, 1.0, 1.0, 1.0));
			if (wFloor > 1e-6) {
				const float wInvalid = dot(tap.bw, 1.0 - ok4);
				const float q = wFloor / max(wFloor + wInvalid, 1e-6);
				const float invW = 1.0 / wFloor;
				const float Hbar = dot(pw, float4(v0.x, v1.x, v2.x, v3.x)) * invW;
				const float Wbar = dot(pw, float4(v0.y, v1.y, v2.y, v3.y)) * invW;
				const float Zbar = dot(pw, float4(z0, z1, z2, z3)) * invW;
				tap.passW = pw;
				tap.wFloor = wFloor;
				tap.q = q;
				tap.col = float4(Hbar, Wbar, Zbar * q, q);
				tap.allOpen = (e01 * e23 * e02 * e13 > 0.5) && ok0 && ok1 && ok2 && ok3;
			}
		}
	}
	return tap;
}

float2 SampleIndoorUpper(IndoorTap a_tap)
{
	float2 outU = float2(0.0, 0.0);
	if (a_tap.wFloor > 1e-6) {
		[branch] if (!IndoorSideBitsOn()) {
			outU = UpperCols.Load(int3(a_tap.c0, 0));
		} else {
			const float2 u0 = UpperCols.Load(int3(a_tap.c0, 0));
			const float2 u1 = UpperCols.Load(int3(a_tap.c1, 0));
			const float2 u2 = UpperCols.Load(int3(a_tap.c2, 0));
			const float2 u3 = UpperCols.Load(int3(a_tap.c3, 0));
			const float2 sum = a_tap.passW.x * u0 + a_tap.passW.y * u1 + a_tap.passW.z * u2 + a_tap.passW.w * u3;
			outU = (sum / a_tap.wFloor) * a_tap.q;
		}
	}
	return outU;
}

float4 SampleIndoorCascade(IndoorTap a_tap)
{
	float4 outC = float4(0.0, 0.0, 0.0, 0.0);
	if (a_tap.wFloor > 1e-6) {
		[branch] if (!IndoorSideBitsOn()) {
			outC = CascadeCols.Load(int3(a_tap.c0, 0));
		} else {
			const float4 c0 = CascadeCols.Load(int3(a_tap.c0, 0));
			const float4 c1 = CascadeCols.Load(int3(a_tap.c1, 0));
			const float4 c2 = CascadeCols.Load(int3(a_tap.c2, 0));
			const float4 c3 = CascadeCols.Load(int3(a_tap.c3, 0));
			const float4 sum = a_tap.passW.x * c0 + a_tap.passW.y * c1 + a_tap.passW.z * c2 + a_tap.passW.w * c3;
			outC = (sum / a_tap.wFloor) * a_tap.q;
		}
	}
	return outC;
}

float4 ReadColumns(float2 a_cuv)
{
	return IsIndoor() ? SampleIndoorTap(a_cuv).col : Columns.SampleLevel(LinearClamp, a_cuv, 0);
}
void ReadColumnsPair(float2 a_cuv, out float4 a_col, out float2 a_up, out IndoorTap a_tap)
{
	a_tap = (IndoorTap)0;
	if (IsIndoor()) {
		a_tap = SampleIndoorTap(a_cuv);
		a_col = a_tap.col;
		a_up = (a_col.w >= 1e-4 && IndoorUpperOn()) ? SampleIndoorUpper(a_tap) : float2(0.0, 0.0);
	} else {
		a_col = Columns.SampleLevel(LinearClamp, a_cuv, 0);
		a_up = UpperCols.SampleLevel(LinearClamp, a_cuv, 0);
	}
}

// 3D volumetric shape constants (after roxorvic's Community Shaders fluid-field/fog-v3, GroundFogCS.hlsl, GPL-3.0, used with permission).
static const float kFluffSpanXY    = 320.0;
static const float kFluffSpanZ     = 160.0;
static const float kFluffRise      = 12.0;
static const float kFluffBillow    = 0.45;
static const float kFluffLift      = 0.35;
static const float kFluffLiftSpd   = 60.0;
static const float kFluffClumping  = 0.7;
static const float kFluffWispReach = 1.0;
static const float kFluffWispDens  = 0.35;
static const float kFluffReachMax  = 1.0 + kFluffBillow + kFluffLift + kFluffWispReach;
// Indoor wispy-strand / dust-particle scale: tighter corridor-sized 3D tendrils with velocity-advected flow and churn lift
// so dense dungeon floor mist+dust visibly parts, swirls, and rises around footsteps without bloating the march box.
static const float kIndoorFluffSpanXY    = 110.0;
static const float kIndoorFluffSpanZ     = 52.0;
static const float kIndoorFluffRise      = 6.0;
static const float kIndoorFluffBillow    = 0.30;
static const float kIndoorFluffLift      = 0.25;
static const float kIndoorFluffLiftSpd   = 45.0;
static const float kIndoorFluffWispReach = 0.50;
static const float kIndoorFluffWispDens  = 0.38;
static const float kIndoorFluffReachMax  = 1.0 + kIndoorFluffBillow + kIndoorFluffLift + kIndoorFluffWispReach;
static const float kIndoorFlowPeriod     = 1.6;
static const float kIndoorFlowMax        = 1600.0;
static const float kStopTransmit   = 0.005;  // the march stops once this little of the scene behind is left (MarchPixel)

// Flow noise (FlowNoise 1; after roxorvic (Victor), skyrim-community-shaders fluid-field/fog-v3, GroundFogCS.hlsl
// FlowNoise and SHEAR, GPL-3.0, used with permission): seconds between restarts of each of the two phases, the fastest
// the flow carries the noise past the base drift (units/s), and the air's share at the layer's bottom and top (the
// ground drags the fog). His NOISE_MEAN and NOISE_DECORRELATION are not used: GroundFog's volume has mean 0.5 per
// channel, and its correlation depends on the shift's direction as much as its length (NoiseCorr, measured on the bound
// volume: NoiseVolume::Stats; GPT plan review 2026-11-27).
// The period is his 2 s scaled by the two noises' correlation lengths (his 25 units, GroundFog's value volume about 50):
)" R"(// while the two phases are the same pattern shifted by less than that, the cross-fade from one to the other moves the
// blend back as fast as the phases move forward, and the clumps do not travel (Codex review 2026-11-27 measured 36 / 44
// u/s for a wanted 20 / 60 at 2 s; numpy model, scratchpad flow_speed.py: at 2 s a 20 u/s flow showed as 5-15, at 4 s
// as 20, and 50-250 u/s right at both).
static const float  kFlowPeriod = 4.0;
static const float  kFlowMax    = 250.0;
static const float2 kFlowShear  = float2(0.5, 1.5);
static const float  kCorrTexels = 32.0;   // NoiseVolume::kCorrSize
static const float  kDetailScale = 2.3;   // FluffNoiseAt's detail read (NoiseVolume::kDetailScale)
static const float2 kFluffClumpFade  = float2(260.0, 680.0);   // march step lengths over which FluffNoise fades the clumps ...
static const float2 kFluffDetailFade = float2(160.0, 400.0);   // ... and the detail toward 0.5 (no far shimmer)
static const float2 kFluffFineFade   = float2(120.0, 320.0);   // ... and RGBA fine wisps (B/A) + analytic curl warp toward 0 (Nyquist-safe)

// The mix's correlation with itself shifted horizontally by a_shift (units), with the clump and detail reads faded as
// FluffNoiseAt fades them: each channel's correlation (NoiseCorr) weighed by its share of the mix's variance.
float FlowCorrelation(float2 a_shift, float a_clumpFade, float a_detailFade)
{
	const float2 centre = 0.5 / kCorrTexels;   // texel (i, j) holds the shift (i, j) / size: its centre at + 0.5
	const bool   detailOn = a_detailFade > 0.0 && !(fmod(Tune2.w, 2.0) > 0.5);   // AutoBench "detail noise off" holds the detail at 0.5
	const float  spanXY = kFluffSpanXY * OutdoorParticleScale();
	float        rc = 0.0;
	float        rd = 0.0;
	[branch] if (Fluff2.x > 1.5) {
		// NoiseOneFetch: both R (clump) and G (baked detail) share the same clump tile period, so 1 fetch reads both.
		if (a_clumpFade > 0.0 || detailOn) {
			const float2 corr = NoiseCorr.SampleLevel(LinearWrap, a_shift / spanXY + centre, 0).rg;
			if (a_clumpFade > 0.0) rc = corr.r;
			if (detailOn) rd = corr.g;
		}
	} else {
		[branch] if (a_clumpFade > 0.0) rc = NoiseCorr.SampleLevel(LinearWrap, a_shift / spanXY + centre, 0).r;
		[branch] if (detailOn) rd = NoiseCorr.SampleLevel(LinearWrap, a_shift * (kDetailScale / spanXY) + centre, 0).g;
	}
	const bool   customShare = Stereo.w > 1.5;
	const float  wC = customShare ? saturate(Stereo.w - 2.0) : 0.6;
	const float  wD = customShare ? (1.0 - wC) : 0.4;
	const float  vc = (customShare ? (wC * wC) : 0.36) * Flow.z * a_clumpFade * a_clumpFade;
	const float  vd = detailOn ? (customShare ? (wD * wD) : 0.16) * Flow.w * a_detailFade * a_detailFade : 0.0;
	return (vc * rc + vd * rd) / max(vc + vd, 1e-8);
}

// Zero-fetch analytic 3D wind-shear curl/roll warp in noise UV space (DomainWarp, DetailP.y).
// Uses 3 sin + cross-product 2nd-harmonic twist (half the SFU cost of 6 trig calls) and fades before far march steps.
float3 NearCurlWarp(float3 a_p, float a_stepLen, float a_pScale, float a_up)
{
	const float scaleF = max(a_pScale, 0.85);
	const float warpFade = 1.0 - smoothstep(140.0 * scaleF, 380.0 * scaleF, a_stepLen);
	if (!(warpFade > 0.0)) return float3(0.0, 0.0, 0.0);
	const float3 q = a_p * 6.2831853;
	const float  t = Misc.w * 0.22;
	const float3 s = sin(float3(q.y + q.z * 0.8 + t, q.z - q.x * 0.8 - t * 0.85, q.x + q.y + t * 0.6));
	const float3 w = float3(
		s.x + 0.38 * s.y * s.z,
		s.y - 0.38 * s.z * s.x,
		0.65 * (s.z + 0.32 * s.x * s.y));
	const float amp = 0.085 * min(DetailP.y, 2.0) * warpFade * lerp(0.55, 1.15, saturate(a_up));
	return w * amp;
}

// Zelda-style layered silk mist helpers (StylizedMix, DetailP.w; 0 = bit-exact realistic, 0..1 = full layered silk):
// C-infinity smooth layer-banded parallax shear (no floor discontinuities, bounded in time, smooth zero-velocity gain).
float3 StylizedLayerShear(float a_up, float a_layers, float2 a_dir, float a_spanXY, float a_styleMix)
{
	const float  u = saturate(a_up);
	const float  softStep = u + (0.42 / (6.2831853 * a_layers)) * sin(6.2831853 * a_layers * u);
	const float  dLen = length(a_dir);
	const float2 baseDir = float2(0.832, 0.555);
	const float  dirGain = smoothstep(0.0, 12.0, dLen);
	const float2 dirN = dLen > 1e-4 ? (a_dir / dLen) : baseDir;
	const float2 shearDir = baseDir * 36.0 + dirN * (48.0 * dirGain);
	const float2 perp = float2(-baseDir.y, baseDir.x);
	const float2 shiftXY = (shearDir + perp * (26.0 * sin(softStep * 6.2831853 + Misc.w * 0.30))) * (softStep - 0.5);
	return float3(shiftXY / max(a_spanXY, 1.0), 0.16 * softStep) * a_styleMix;
}

// Analytic box-filtered cos(2*pi*N*u + phi) with Gaussian side-lobe suppression clipped to body [0, a_top] in plain height a_H.
// Phase u = h / a_H is unclamped above H so billowing crests [H, top] continue oscillating instead of clamping to cos(phi) > 0.
// Integer N gives zero uniform-weight mean over [0, 1] for fixed phi (approximate with non-uniform BodyProfile; LocalGlowFog stays smooth).
float StylizedSheetWave(float a_ha, float a_hb, float a_H, float a_top, float a_noise, float3 a_world, float a_layers)
{
	const float invH = 1.0 / max(a_H, 1.0);
	const float topClamped = max(a_top, 1.0);
	if (max(a_ha, a_hb) < 0.0 || min(a_ha, a_hb) > topClamped) return 0.0;
	const float lo = max(min(a_ha, a_hb), 0.0);
	const float hi = min(max(a_ha, a_hb), topClamped);
	const float uA = lo * invH;
	const float uB = hi * invH;
	const float du = uB - uA;
	const float uMid = 0.5 * (uA + uB);
	const float theta = 6.2831853 * a_layers;
	const float phi = (a_noise - 0.5) * 1.65 + 0.35 * sin(Misc.w * 0.45 + (a_world.x + a_world.y) * 0.004);
	const float halfSpan = 0.5 * theta * du;
	const float sinc = halfSpan > 1e-3 ? (sin(halfSpan) / halfSpan) : 1.0;
	const float aa = sinc * exp(-0.45 * halfSpan * halfSpan);
	return cos(theta * uMid + phi) * aa;
}

// Single source of truth for StylizedMix (0..2) low-height compression and density concentration across march, TubeCut, SkySelfShade, and LocalGlowFog.
)" GROUNDFOG_STYLIZED_COLUMN R"(
void StylizedColParams(float a_H, float a_W, bool a_indoor, out float a_effH, out float a_effW)
{
	StylizedColParams(a_H, a_W, a_indoor, DetailP.w, a_effH, a_effW);
}

// The two-scale noise (clumps wC + fine detail wD; default 0.6 / 0.4) plus zero-extra-fetch RGBA fine wisps (B/A)
// packed into the same 64^3 3D volume read. Returns float2(baseRG, fineBA); fineBA is 0.5 when off or faded out.
float2 FluffNoiseAtEx(float3 a_p, float a_clumpFade, float a_detailFade, float a_fineFade)
{
	const bool  detailOn = a_detailFade > 0.0 && !(fmod(Tune2.w, 2.0) > 0.5);
	const bool  fineOn = DetailP.x > 0.0 && DetailP.z > 0.5 && a_fineFade > 0.0 && !(fmod(Tune2.w, 2.0) > 0.5);
	const bool  customShare = Stereo.w > 1.5;
	const float wC = customShare ? saturate(Stereo.w - 2.0) : 0.6;
	const float wD = customShare ? (1.0 - wC) : 0.4;
	[branch] if (Fluff2.x > 1.5) {
		if (a_clumpFade <= 0.0 && !detailOn && !fineOn) return float2(0.5, 0.5);
		const float4 n4 = NoiseVol.SampleLevel(LinearWrap, a_p, 0);
		const float  c = a_clumpFade > 0.0 ? lerp(0.5, n4.r, a_clumpFade) : 0.5;
		const float  d = detailOn ? lerp(0.5, n4.g, a_detailFade) : 0.5;
		const float  rawFine = saturate(0.5 + (0.58 * n4.b + 0.42 * n4.a - 0.5) * 1.38);
		const float  f = fineOn ? lerp(0.5, rawFine, a_fineFade) : 0.5;
		return float2(c * wC + d * wD, f);
	}
	float c = 0.5;
	[branch] if (a_clumpFade > 0.0) c = lerp(0.5, NoiseVol.SampleLevel(LinearWrap, a_p, 0).r, a_clumpFade);
	// AutoBench "detail noise off" (Tune2.w bit 1): what the second volume read costs
	float d = 0.5;
	[branch] if (detailOn) d = lerp(0.5, NoiseVol.SampleLevel(LinearWrap, a_p * kDetailScale + 0.13, 0).g, a_detailFade);
	return float2(c * wC + d * wD, 0.5);
}

float FluffNoiseAt(float3 a_p, float a_clumpFade, float a_detailFade)
{
	return FluffNoiseAtEx(a_p, a_clumpFade, a_detailFade, 0.0).x;
}

)" R"(
// Two-scale 3D tiling noise, drifting with the base wind (FarN.xy, its travel) and rising slowly. a_vel: the air velocity
// at the column (FluffVelocity); a_up: the height share in the plain column, h / H (the shear; not the noise top, which
// depends on this noise).
// FlowNoise 1: the clumps move at the air's velocity x shear x FlowNoiseSpeed (his NoiseFlow: "this many times as fast"),
// i.e. the base drift plus a flow rel = velocity x shear x speed - base wind (the base is not counted twice; Neon plan
// review 2026-11-27: speed applied after the subtraction ran the bottom against the wind above 2), rel capped at
// kFlowMax: in two phases half a period apart, each restarting every kFlowPeriod, cross-faded so no restart shows, the
// blend divided by its own spread (the phases are the pattern shifted by half the flow, with correlation rho from
// NoiseCorr) so the contrast stays the same through the fade. Clamped to 0 - 1 (FluffTop, FluffClumps assume it; the
// spread correction reaches 1.4 x and more where rho < 0).
// Where the air's velocity changes across a short distance (a wake, a blast), neighbouring samples are carried by
// different amounts and each phase shears the pattern into threads: the flow is scaled by min(1, 0.5 / (gradient x
// speed x period x top shear)), his flowGradient guard (GroundFogCS.hlsl CellFog; he computes it indoors only, his
// outdoor cells' velocity being smoother). Here outdoors too, and per axis as the central difference plus the second
// difference over one velocity texel each way: a numpy model (session scratchpad) of wake-like fields (60-200 u/s swings
// over 256-512 units) at the 4 s period put 2.7-3.6 x the plain noise's cross-gradient into the pattern without a guard,
// 1.6-2.2 x with a one-sided difference (the scale itself then jumps near the velocity peaks), 1.1-1.3 x with this.
// Four more VelCols reads per fluff sample while FlowNoise is on.
float FlowGradient(float2 a_cuv, float2 a_vel)
{
	if (!(Fluff2.y > 0.5)) return 0.0;   // no velocity field: the air is the base wind everywhere
	[branch] if (Fluff2.y > 1.5) return FlowGrad.SampleLevel(LinearClamp, a_cuv, 0);   // precomputed by CSFlowGrad (t22)
	float w, h;
	VelCols.GetDimensions(w, h);
	const float2 du = float2(1.0 / max(w, 1.0), 1.0 / max(h, 1.0));
	const float2 xp = VelCols.SampleLevel(LinearClamp, a_cuv + float2(du.x, 0.0), 0);
	const float2 xm = VelCols.SampleLevel(LinearClamp, a_cuv - float2(du.x, 0.0), 0);
	const float2 yp = VelCols.SampleLevel(LinearClamp, a_cuv + float2(0.0, du.y), 0);
	const float2 ym = VelCols.SampleLevel(LinearClamp, a_cuv - float2(0.0, du.y), 0);
	const float  dx = max(Field.z * du.x, 1.0), dy = max(Field.z * du.y, 1.0);   // one texel, units
	const float  gx = length(xp - xm) / (2.0 * dx) + length(xp + xm - 2.0 * a_vel) / dx;
	const float  gy = length(yp - ym) / (2.0 * dy) + length(yp + ym - 2.0 * a_vel) / dy;
	return 0.5 * (gx + gy);
}

float2 FluffNoiseEx(float3 a_world, float a_stepLen, float2 a_cuv, float2 a_vel, float a_up, float3 a_handWarp,
	out float2 a_carry, out bool a_haveCarry)
{
	a_carry = float2(0.0, 0.0);
	a_haveCarry = false;
	if (!(Fluff2.x > 0.5)) return float2(0.5, 0.5);
	const float clumpFade = 1.0 - smoothstep(kFluffClumpFade.x, kFluffClumpFade.y, a_stepLen);
	const float detailFade = 1.0 - smoothstep(kFluffDetailFade.x, kFluffDetailFade.y, a_stepLen);
	const float pScale = OutdoorParticleScale();
	const float fineScale = max(pScale, 0.85);
	const float fineFade = (DetailP.x > 0.0 && DetailP.z > 0.5 && a_stepLen > 1e-3)
		? (1.0 - smoothstep(kFluffFineFade.x * fineScale, kFluffFineFade.y * fineScale, a_stepLen)) : 0.0;
	if (clumpFade <= 0.0 && detailFade <= 0.0 && fineFade <= 0.0) return float2(0.5, 0.5);
	const float spanXY = kFluffSpanXY * pScale;
	const float spanZ  = kFluffSpanZ * pScale;
	float3      p = float3(a_world.xy - FarN.xy, a_world.z - Misc.w * kFluffRise) / float3(spanXY, spanXY, spanZ);
	[branch] if (DetailP.y > 0.0 && a_stepLen > 1e-3) {
		p += NearCurlWarp(p, a_stepLen, pScale, a_up);
	}
	[branch] if (DetailP.w > 0.0 && a_stepLen > 1e-3) {
		p += StylizedLayerShear(a_up, 3.0, Fluff3.xy + a_vel * 0.35, spanXY, clamp(DetailP.w, 0.0, 2.0));
	}
	if (HandP.x > 0.0) p -= a_handWarp;
	[branch] if (Flow.x > 1.5) {
		// Outdoor wind-relative 2-pass MacCormack Carry: single 3D noise fetch (cuts 2-phase noise cost in half,
		// preserves Flow.x == 0 bit-exact FNV-1a and Flow.x == 1 RunFlowNoiseChecks).
		a_carry = CarryCols.SampleLevel(LinearClamp, a_cuv, 0);
		a_haveCarry = true;
		// Share the raw texel, retaining each caller's original multiply/clamp order.
		float2 carry = a_carry * (lerp(0.65, 1.35, saturate(a_up)) * Flow.y);
		carry *= min(1.0, 260.0 / max(length(carry), 1e-3));
		return FluffNoiseAtEx(p + float3(carry / spanXY, 0.0), clumpFade, detailFade, fineFade);
	}
	[branch] if (Flow.x > 0.5) {
		float2      rel = a_vel * (lerp(kFlowShear.x, kFlowShear.y, saturate(a_up)) * Flow.y) - Fluff3.xy;
		rel *= min(1.0, kFlowMax / max(length(rel), 1e-3));
		rel *= min(1.0, 0.5 / max(FlowGradient(a_cuv, a_vel) * Flow.y * kFlowPeriod * kFlowShear.y, 1e-6));
		const float2 flow = rel * kFlowPeriod;
		const float  time = Misc.w / kFlowPeriod;
		const float  phaseA = frac(time), phaseB = frac(time + 0.5);
		const float2 nA = FluffNoiseAtEx(p - float3(flow * (phaseA / spanXY), 0.0), clumpFade, detailFade, fineFade);
		const float2 nB = FluffNoiseAtEx(p - float3(flow * (phaseB / spanXY), 0.0), clumpFade, detailFade, fineFade);
		const float  w = abs(phaseA * 2.0 - 1.0);
		const float  rho = FlowCorrelation(0.5 * flow, clumpFade, detailFade);
		const float  baseN = saturate(0.5 + (lerp(nA.x, nB.x, w) - 0.5) * rsqrt(max(w * w + (1.0 - w) * (1.0 - w) + 2.0 * w * (1.0 - w) * rho, 1e-3)));
		const float  rhoFine = lerp(1.0, 0.0, smoothstep(0.0, 0.08 * spanXY, length(flow)));
		const float  fineN = (fineFade > 0.0) ? saturate(0.5 + (lerp(nA.y, nB.y, w) - 0.5) * rsqrt(max(w * w + (1.0 - w) * (1.0 - w) + 2.0 * w * (1.0 - w) * rhoFine, 0.5))) : 0.5;
		return float2(baseN, fineN);
	}
	return FluffNoiseAtEx(p, clumpFade, detailFade, fineFade);
}

// Keep the original helper signature for point-density and offline callers.
float2 FluffNoiseEx(float3 a_world, float a_stepLen, float2 a_cuv, float2 a_vel, float a_up, float3 a_handWarp)
{
	float2 carry;
	bool haveCarry;
	return FluffNoiseEx(a_world, a_stepLen, a_cuv, a_vel, a_up, a_handWarp, carry, haveCarry);
}

float FluffNoise(float3 a_world, float a_stepLen, float2 a_cuv, float2 a_vel, float a_up)
{
	return FluffNoiseEx(a_world, a_stepLen, a_cuv, a_vel, a_up, float3(0.0, 0.0, 0.0)).x;
}

// Plain 3D fluff noise without FlowNoise (used by GlowSigmaAt so kGlowPS stays free of FlowGradient's 4-tap VelCols reads
// and NoiseCorr t18; bit-for-bit identical to FluffNoise whenever FlowNoise is 0).
float FluffNoisePlain(float3 a_world, float a_stepLen)
{
	if (!(Fluff2.x > 0.5)) return 0.5;
	const float clumpFade = 1.0 - smoothstep(kFluffClumpFade.x, kFluffClumpFade.y, a_stepLen);
	const float detailFade = 1.0 - smoothstep(kFluffDetailFade.x, kFluffDetailFade.y, a_stepLen);
	if (clumpFade <= 0.0 && detailFade <= 0.0) return 0.5;
	const float  pScale = OutdoorParticleScale();
	const float  spanXY = kFluffSpanXY * pScale;
	const float  spanZ  = kFluffSpanZ * pScale;
	const float3 p = float3(a_world.xy - FarN.xy, a_world.z - Misc.w * kFluffRise) / float3(spanXY, spanXY, spanZ);
	return FluffNoiseAt(p, clumpFade, detailFade);
}

// The air velocity at the column (units/s), one VelCols read for the churn and the flow noise; the base wind where it is
// not bound (or the AutoBench "churn read off" bit is set and the flow noise is off: then nothing reads it).
float2 FluffVelocity(float2 a_cuv)
{
	float2 v = Fluff3.xy;
	[branch] if (Fluff2.y > 0.5 && (!(Tune2.w > 3.5) || Flow.x > 0.5)) v = VelCols.SampleLevel(LinearClamp, a_cuv, 0);
	return v;
}

float2 FluffVelocityPlain(float2 a_cuv)
{
	float2 v = Fluff3.xy;
	[branch] if (Fluff2.y > 0.5 && !(Tune2.w > 3.5)) v = VelCols.SampleLevel(LinearClamp, a_cuv, 0);
	return v;
}

// The air stirred beyond the base wind and its normal gusts (units/s): the plain wind and gusts alone lifted the whole
// field's top (the absolute speed is 42-63 in ordinary weather against kFluffLiftSpd 60; reviewer 2026-11-21).
float FluffChurn(float2 a_vel)
{
	if (!(Fluff2.y > 0.5) || Tune2.w > 3.5) return 0.0;   // Tune2.w bit 4: AutoBench "churn read off"
	return max(length(a_vel - Fluff3.xy) - Fluff3.z, 0.0);
}
)" R"(
// The fluff column (shared by the march and FogSigmaAt so both see the same fog; reviewer and Codex 2026-11-21):
// - the body is the plain profile (ProfileDensity, steepness FogP.y) stretched over the billowing top, so it still
//   integrates to W exactly (the old body lerp(1.5, 0.45) x clumps integrated to about 0.72 W and ignored the
//   steepness), times FluffClumps, whose mean is 1 (NoiseVolume normalises each channel to a mean of 0.5);
// - wisps over the top, fading to nothing at FluffWispTop (capped at H x kFluffReachMax, the march box's reach: past it
//   they were cut off flat).
// TopClumps 1 (after roxorvic (Victor), skyrim-community-shaders fluid-field/fog-v3, GroundFogCS.hlsl 4w3 TOP_NOISE,
// GPL-3.0, used with permission): the noise is held to its own 10th to 90th percentile (Flow2.yz, NoiseVolume::Stats;
// his 0.3-0.65 are his noise's) and steepened between them (smoothstep) before the linear billow, so the top sits flat on
// clumps and dips between them instead of following the noise evenly. Its range is the linear top's 10th to 90th
// percentile (0.78 - 1.22 H at puff 1), and the fog summed over H to H x kFluffReachMax is about TopClumps 0's (e2), but
// the steepening lifts the noise between the window's middle ((q10 + q90) / 2) and q90 toward q90 and holds the tenth
// above q90 at it: more tops
// end between H and 1.22 H, none above. So in a narrow band just above the plain top (about 1.10 - 1.15 H) TopClumps 1
// still puts somewhat more fog than 0: 1.2 - 1.4 x per height, about 1.1 - 1.2 x on a level sightline with the eye at
// 1.10 - 1.20 H (review 2026-11-28, offline). A narrower window would cut that only by narrowing the top's range with
// it: left as is. Not his full +-BILLOW: his body fades to nothing over the top's upper 80 %
// (GroundFogCS.hlsl FogAt, TOP_SOFTNESS 0.8), this stretched profile keeps about 0.45 x the column's mean density (x the
// clumps, up to 1.7) up to the top, and the noise is read at each sample's own height, so the tenth of the samples his
// span puts at 1.45 H filled 1.1 - 1.45 H everywhere: 1.7 - 2.6 x the fog over the plain top (RaymarchCheck e2), a bright
// wash over the far trees and the sky wherever the eye was near the top (in game 2026-11-28, Riverwood).
// a_share (FluffSpreadShare): the faded noise's spread over the full mix's, which Flow2.yz are measured on; the window
// narrows round 0.5 with it, so a long march step's faded noise keeps the faded linear top's range (with the full window
// the steepening alone gave 1.27 - 1.29 x the fog over the plain top at 400-unit steps, 1.50 at 550, RaymarchCheck e2).
// The share of the full noise mix's spread left in FluffNoise's output for a step of length a_stepLen (its clump and detail
// fades, each channel weighed by its variance Flow.zw as FlowCorrelation does; the detail counted as faded out while
// AutoBench holds it at 0.5). 1 at short steps, 0 where both are faded out.
float FluffSpreadShare(float a_stepLen)
{
	const float cf = 1.0 - smoothstep(kFluffClumpFade.x, kFluffClumpFade.y, a_stepLen);
	const float df = fmod(Tune2.w, 2.0) > 0.5 ? 0.0 : 1.0 - smoothstep(kFluffDetailFade.x, kFluffDetailFade.y, a_stepLen);
	const float vc = 0.36 * Flow.z, vd = 0.16 * Flow.w;
	return sqrt((vc * cf * cf + vd * df * df) / max(vc + vd, 1e-8));
}

float FluffBillow(float a_noise, float a_stepLen)
{
	float billow = a_noise * 2.0 - 1.0;
	[branch] if (Flow2.x > 1.5) {
		// TopClumps 2 (2026-11-28 test, with a soft BodyProfile): his full +-BILLOW over the noise's 10th - 90th
		// percentile, the mapping before 36d6062 (no share: the window is the unfaded noise's)
		billow = smoothstep(Flow2.y, max(Flow2.z, Flow2.y + 1e-3), a_noise) * 2.0 - 1.0;
	} else {
		[branch] if (Flow2.x > 0.5) {
			const float share = FluffSpreadShare(a_stepLen);
			const float lo = 0.5 + (Flow2.y - 0.5) * share;
			const float hi = 0.5 + (Flow2.z - 0.5) * share;
			billow = lerp(lo, hi, smoothstep(lo, max(hi, lo + 1e-4), a_noise)) * 2.0 - 1.0;
		}
	}
	return billow;
}

float FluffTopFromBillow(float a_H, float a_ground, float a_billow, float a_puff, float a_churnF)
{
	return clamp(a_H * (1.0 + kFluffBillow * a_puff * a_billow + kFluffLift * a_churnF), 1.0, max(Box.y - a_ground, a_H));
}

float FluffClumps(float a_up, float a_noise)
{
	return 1.0 + kFluffClumping * a_up * (2.0 * a_noise - 1.0);   // 0.3 - 1.7 at the top, mean 1
}

float FluffWispTop(float a_top, float a_H)
{
	return max(min(a_top * (1.0 + kFluffWispReach), a_H * kFluffReachMax), a_top + 1.0);
}

// BodyProfile ([Render] BodyProfile, Body.x): the low layer's profile shape (ProfileSpan).
float BodyShape()
{
	return Body.x;
}

// Wisp density over the top, relative to the column's mean density W / H. BodyProfile 1 and 2 thin the body to nothing at
// its top, so there the wisps fade in from 0 over the first quarter of their band (review of 52e5f0b: they started at full
// strength over a body already at 0); profile 0's body is cut at the top and its wisps start at full strength, as before.
float FluffWisp(float a_h, float a_top, float a_wTop, float a_noise, float a_puff, float a_churnF)
{
	if (a_h < a_top || a_h >= a_wTop) return 0.0;
	float w = kFluffWispDens * (a_puff + a_churnF) * saturate(a_noise * 4.0 - 2.6) * (1.0 - smoothstep(a_top, a_wTop, a_h));
	[branch] if (BodyShape() > 0.5) w *= smoothstep(a_top, lerp(a_top, a_wTop, 0.25), a_h);
	return w;
}

)" R"(
// Indoor-only wispy-strand / dust-particle 3D noise and helpers (isolated from outdoor Fluff* so outdoor shaders stay bit-exact).
// Reuse the already-computed IndoorTap (4 SideBits loads + passW + allOpen) for VelCols & CarryCols with zero
// duplicate SideBits loads or connectivity math in the indoor raymarch / glow hot loops.
void IndoorSampleFlowFieldsFromTap(IndoorTap a_tap, float2 a_cuv, out float2 a_vel, out float2 a_carry)
{
	a_vel = Fluff3.xy;
	a_carry = float2(0.0, 0.0);
	[branch] if (!(Fluff2.y > 0.5) || Tune2.w > 3.5) return;
	const bool wantCarry = Flow.w > 0.5;
	[branch] if (a_tap.allOpen) {
		a_vel = VelCols.SampleLevel(LinearClamp, a_cuv, 0);
		if (wantCarry) a_carry = CarryCols.SampleLevel(LinearClamp, a_cuv, 0);
		return;
	}
	[branch] if (!IndoorSideBitsOn() || a_tap.wFloor <= 1e-6) {
		a_vel = VelCols.Load(int3(a_tap.c0, 0));
		if (wantCarry) a_carry = IndoorSideBitsOn() ? CarryCols.Load(int3(a_tap.c0, 0)) : CarryCols.SampleLevel(LinearClamp, a_cuv, 0);
		return;
	}
	const float  invW = rcp(a_tap.wFloor);
	const float4 pw = a_tap.passW;
	a_vel = (VelCols.Load(int3(a_tap.c0, 0)) * pw.x + VelCols.Load(int3(a_tap.c1, 0)) * pw.y +
	         VelCols.Load(int3(a_tap.c2, 0)) * pw.z + VelCols.Load(int3(a_tap.c3, 0)) * pw.w) * invW;
	if (wantCarry) {
		a_carry = (CarryCols.Load(int3(a_tap.c0, 0)) * pw.x + CarryCols.Load(int3(a_tap.c1, 0)) * pw.y +
		           CarryCols.Load(int3(a_tap.c2, 0)) * pw.z + CarryCols.Load(int3(a_tap.c3, 0)) * pw.w) * invW;
	}
}

float IndoorFlowGrad(float2 a_cuv, float2 a_vel)
{
	if (!(Fluff2.y > 0.5)) return 0.0;
	[branch] if (Fluff2.y > 1.5) return FlowGrad.Load(int3(IndoorCoord(a_cuv), 0));
	return FlowGradient(a_cuv, a_vel);
}

float2 IndoorFluffNoiseAtEx(float3 a_p, float a_clumpFade, float a_detailFade, bool a_detailOn, float a_coarseW, float a_fineFade)
{
	const bool fineOn = DetailP.x > 0.0 && DetailP.z > 0.5 && a_fineFade > 0.0 && !(fmod(Tune2.w, 2.0) > 0.5);
	[branch] if (Fluff2.x > 1.5) {
		const float4 n4 = NoiseVol.SampleLevel(LinearWrap, a_p, 0);
		const float  c = a_clumpFade > 0.0 ? lerp(0.5, n4.r, a_clumpFade) : 0.5;
		const float  d = a_detailOn ? lerp(0.5, n4.g, a_detailFade) : 0.5;
		const float  rawFine = saturate(0.5 + (0.58 * n4.b + 0.42 * n4.a - 0.5) * 1.38);
		const float  f = fineOn ? lerp(0.5, rawFine, a_fineFade) : 0.5;
		return float2(lerp(d, c, a_coarseW), f);
	}
	const float c = a_clumpFade > 0.0 ? lerp(0.5, NoiseVol.SampleLevel(LinearWrap, a_p, 0).r, a_clumpFade) : 0.5;
	const float d = a_detailOn ? lerp(0.5, NoiseVol.SampleLevel(LinearWrap, a_p * kDetailScale + 0.13, 0).g, a_detailFade) : 0.5;
	return float2(lerp(d, c, a_coarseW), 0.5);
}

float2 IndoorFluffNoiseFlowEx(float3 a_world, float a_stepLen, float2 a_cuv, float2 a_vel, float2 a_carry, float a_up, float3 a_handWarp)
{
	if (!(Fluff2.x > 0.5)) return float2(0.5, 0.5);
	const float clumpFade = 1.0 - smoothstep(kFluffClumpFade.x, kFluffClumpFade.y, a_stepLen);
	const float detailFade = 1.0 - smoothstep(kFluffDetailFade.x, kFluffDetailFade.y, a_stepLen);
	const bool  detailOn = detailFade > 0.0 && !(fmod(Tune2.w, 2.0) > 0.5);
	// Indoors reuses Flow.xyz for live-tunable [Interior] ParticleScale, FlowSpeed, CoarseShare (fallback defaults if zero).
	const float pScale = Flow.x > 0.05 ? clamp(Flow.x, 0.2, 20.0) : 1.8;
	const float fineScale = max(pScale * (kIndoorFluffSpanXY / kFluffSpanXY), 0.35);
	const float fineFade = (DetailP.x > 0.0 && DetailP.z > 0.5 && a_stepLen > 1e-3)
		? (1.0 - smoothstep(kFluffFineFade.x * fineScale, kFluffFineFade.y * fineScale, a_stepLen)) : 0.0;
	if (clumpFade <= 0.0 && !detailOn && fineFade <= 0.0) return float2(0.5, 0.5);
	const float fSpd = Flow.x > 0.05 ? clamp(Flow.y, 0.0, 20.0) : 2.0;
	const float coarseW = Flow.x > 0.05 ? saturate(Flow.z) : 0.62;
	const float spanXY = kIndoorFluffSpanXY * pScale;
	const float spanZ = kIndoorFluffSpanZ * pScale;
	float3      p = float3(a_world.xy - Misc.w * float2(3.5, 1.8), a_world.z - Misc.w * kIndoorFluffRise) /
	                float3(spanXY, spanXY, spanZ);
	[branch] if (DetailP.y > 0.0 && a_stepLen > 1e-3) {
		p += NearCurlWarp(p, a_stepLen, fineScale, a_up);
	}
	[branch] if (DetailP.w > 0.0 && a_stepLen > 1e-3) {
		p += StylizedLayerShear(a_up, 2.0, float2(3.5, 1.8) + a_vel * 0.35, spanXY, clamp(DetailP.w, 0.0, 2.0));
	}
	if (HandP.x > 0.0) p -= a_handWarp * 1.35;
	[branch] if (Fluff2.y > 0.5 && !(Tune2.w > 3.5) && Flow.w > 0.5 && fSpd > 1e-3) {
		float2 carry = a_carry * clamp(fSpd * 0.55, 0.0, 2.5);
		carry *= min(1.0, 260.0 / max(length(carry), 1e-3));
		const float churnZ = clamp(FluffChurn(a_vel) * 0.28 * min(fSpd, 6.0), 0.0, 120.0);
		// carry = origin - x: sampling x + carry transports noise features WITH the velocity.
		return IndoorFluffNoiseAtEx(p + float3(carry / spanXY, -churnZ / spanZ), clumpFade, detailFade, detailOn, coarseW, fineFade);
	}
	const float v2 = dot(a_vel, a_vel);
	[branch] if (Fluff2.y > 0.5 && v2 > 1.0 && fSpd > 1e-3) {
		const float shear = lerp(0.75, 1.45, saturate(a_up));
		float2      rel = a_vel * (shear * fSpd);
		rel *= min(1.0, kIndoorFlowMax / max(length(rel), 1e-3));
		rel *= clamp(6.5 / max(IndoorFlowGrad(a_cuv, a_vel) * kIndoorFlowPeriod * 1.45, 1e-6), 0.45, 1.0);
		const float  churnUp = clamp(FluffChurn(a_vel) * 0.45 * fSpd, 0.0, 240.0);
		const float3 flow3 = float3(rel * kIndoorFlowPeriod, churnUp * kIndoorFlowPeriod);
		const float3 stepUV = flow3 / float3(spanXY, spanXY, spanZ);
		const float  time = Misc.w / kIndoorFlowPeriod;
		const float  phaseA = frac(time);
		const float  phaseB = frac(time + 0.5);
		const float2 nA = IndoorFluffNoiseAtEx(p - stepUV * phaseA, clumpFade, detailFade, detailOn, coarseW, fineFade);
		const float2 nB = IndoorFluffNoiseAtEx(p - stepUV * phaseB, clumpFade, detailFade, detailOn, coarseW, fineFade);
		const float  w = abs(phaseA * 2.0 - 1.0);
		const float  rho = lerp(1.0, 0.35, smoothstep(0.0, 36.0 * pScale, length(flow3)));
		const float  baseN = saturate(0.5 + (lerp(nA.x, nB.x, w) - 0.5) * rsqrt(max(w * w + (1.0 - w) * (1.0 - w) + 2.0 * w * (1.0 - w) * rho, 0.25)));
		const float  rhoFine = lerp(1.0, 0.0, smoothstep(0.0, 0.08 * spanXY, length(flow3)));
		const float  fineN = (fineFade > 0.0) ? saturate(0.5 + (lerp(nA.y, nB.y, w) - 0.5) * rsqrt(max(w * w + (1.0 - w) * (1.0 - w) + 2.0 * w * (1.0 - w) * rhoFine, 0.5))) : 0.5;
		return float2(baseN, fineN);
	}
	return IndoorFluffNoiseAtEx(p, clumpFade, detailFade, detailOn, coarseW, fineFade);
}

float IndoorFluffNoiseFlow(float3 a_world, float a_stepLen, float2 a_cuv, float2 a_vel, float2 a_carry, float a_up)
{
	return IndoorFluffNoiseFlowEx(a_world, a_stepLen, a_cuv, a_vel, a_carry, a_up, float3(0.0, 0.0, 0.0)).x;
}

float IndoorFluffClumps(float a_up, float a_noise, float a_churnF)
{
	const float amp = clamp((0.72 + 0.24 * a_churnF) * IndoorWispStrength() * lerp(0.55, 1.0, a_up), 0.0, 0.98);
	return 1.0 + amp * (2.0 * a_noise - 1.0);
}

// Undisturbed-to-current fog multiplier (eq / rho >= 1) so self-shadowing over a thinned wake uses settled depth
// rather than lighting the wake up brighter than surrounding fog (roxorvic fog-v3 4c).
float SettledRatio(float2 a_cuv)
{
	if (!(Fluff2.z > 0.5)) return 1.0;
	const float2 ff = FogField.SampleLevel(LinearClamp, a_cuv, 0);
	const float  eq = max(ff.x - ff.y, 0.0);
	return clamp(eq / max(ff.x, 0.05), 1.0, 8.0);
}

// Interleaved gradient noise (Jimenez 2014): per-pixel start offset hides the banding of few steps. FogP.z is the
// frame number mod 64, so the pattern stays exact however long the game runs.
float Ign(float2 p) { return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715)))); }

// The march's start offset (0 - 1) for low-res position p. NoisePattern 0: IGN moved by 5.588238 per frame (frame mod 64),
// as before. NoisePattern 1 (2026-11-16 test): the same IGN pattern, its value shifted by a golden-ratio phase that the CPU
// steps by 0.618034 a frame (Tune2.y, kept exact over long sessions): each texel's offsets over consecutive frames spread
// evenly over 0 - 1 (a low-discrepancy sequence), which the temporal accumulation then averages.
float MarchJitter(float2 p)
{
	return Tune2.x > 0.5 ? frac(Ign(p) + Tune2.y) : Ign(p + 5.588238 * FogP.z);
}

// The full-res pixel whose ray the low-res texel at centre a_low marches. DepthPick 0: the pixel at its block's lower
// right (2 x 2 at scale 0.5), as before. DepthPick 1 (2026-11-16 test, Pesce 2016 "downsampled effects with depth-aware
// upsampling"): from the block's pixels [floor(t z), floor((t + 1) z)) the one with the smallest depth value where t.x + t.y
// is even and the largest where odd (nearest and farthest, or the other way round with a reversed depth buffer: either
// works), so every 2 x 2 texel group tends to hold both a leaf and what is behind it; the
// composite already picks taps by distance. The block can be 5 pixels wide where z is not a whole number. Ties (the sky,
// any block at one depth) keep the lower-right pixel, which the temporal pass's NearestMarchTexel assumes (Codex review).
// Target-space depth read from an eye-local pixel coordinate (Stereo.x = 0 on SE/AE and VR left eye; eye width on VR right eye).
float ReadSceneDepth(int2 px)
{
	return SceneDepth.Load(int3(px + int2((int)Stereo.x, 0), 0));
}

int2 MarchSourcePixel(float2 a_low)
{
	const int2 fixedPx = int2(min(a_low * LowRes.z, DepthP.zw - 1.0));
	if (!(Tune2.z > 0.5)) return fixedPx;
	const int2 t = int2(a_low);
	const int2 lo = min(int2(floor(float2(t) * LowRes.z)), int2(DepthP.zw) - 1);
	const int2 hi = max(min(int2(floor(float2(t + 1) * LowRes.z)), int2(DepthP.zw)) - 1, lo);
	const bool wantMin = ((t.x + t.y) & 1) == 0;
	int2  best = clamp(fixedPx, lo, hi);
	float bestD = ReadSceneDepth(best);
	[loop] for (int y = lo.y; y <= hi.y; ++y) {
		[loop] for (int x = lo.x; x <= hi.x; ++x) {
			const float d = ReadSceneDepth(int2(x, y));
			if (wantMin ? d < bestD : d > bestD) {
				bestD = d;
				best = int2(x, y);
			}
		}
	}
	return best;
}

// Camera position relative to PosAdjust: the eye is the point the projection sends to w = 0, i.e. clip (0, 0, 1, 0).
float3 EyeRel()
{
	const float4 e = mul(float4(0.0, 0.0, 1.0, 0.0), InvViewProj);
	return abs(e.w) > 1e-12 ? e.xyz / e.w : float3(0.0, 0.0, 0.0);
}

// Ray from the eye through pixel px: direction and distance to the scene surface (1e9 for an infinite far plane).
// px counts from the scene area's own corner (DepthP.zw is its size); Body.z is where that area starts in the
// target, so one eye of Skyrim VR's side-by-side target reads its own half of the depth buffer.
void PixelRay(int2 px, float3 eye, out float3 dir, out float sceneDist)
{
	const float  d = ReadSceneDepth(px);
	const float2 ndc = float2((px.x + 0.5) / DepthP.z * 2.0 - 1.0, 1.0 - (px.y + 0.5) / DepthP.w * 2.0);
	const float4 farH = mul(float4(ndc, d, 1.0), InvViewProj);
	if (farH.w > 1e-6) {
		const float3 seg = farH.xyz / farH.w - eye;
		sceneDist = length(seg);
		dir = seg / max(sceneDist, 1e-3);
	} else {   // depth at an infinite far plane: take the direction from a mid-depth point
		const float4 midH = mul(float4(ndc, 0.5, 1.0), InvViewProj);
		dir = normalize(midH.xyz / midH.w - eye);
		sceneDist = 1e9;
	}
}

float SceneDistance(int2 px)
{
	float3 dir;
	float  dist;
	PixelRay(px, EyeRel(), dir, dist);
	return dist;
}

)" GROUNDFOG_PROFILE_CORE R"(
// BillowShade's share of W over the billow for BodyProfile 1 and 2: the stretched profile's own share between the billow's
// foot (its own height a_hBillow, not under the plain top a_H) and its top a_billowTop; 0 where the foot is at or over the
// top. Profile 0 keeps its mean-density form in MarchPixel (its 0.4.1 output, bit for bit).
float BillowShadeSpan(float a_hBillow, float a_billowTop, float a_H, float a_a, float a_shape)
{
	const float hB = max(a_hBillow, a_H);
	return a_billowTop > hB ? ProfileSpan(hB, a_billowTop, a_billowTop, a_a, a_shape) : 0.0;
}

// Optical depth of a cliff/ledge spillover curtain (CascadeCols t25: pre-multiplied topZ*m, botZ*m, m, phase) over a
// ray step. Outdoors evaluates density at the jittered sample height a_world.z so E_J[dt * rho(ray(t))] matches the true
// integral along steep cliffs without frozen-column [a_za, a_zb] staircase slicing; indoors keeps vertical interval
// overlap for thin steps. Conserves optical mass across drop heights and scrolls 3D noise downward (-Z).
float CascadeLayerTau(float3 a_world, float4 a_cas, float a_za, float a_zb, float a_stepLen, float a_dz, out float a_bright)
{
	a_bright = 0.7;
	if (!(a_cas.z > 1e-4) || !(CascadeP.x > 0.0)) return 0.0;
	const float topZ = a_cas.x / a_cas.z;
	const float botZ = a_cas.y / a_cas.z;
	const float span = max(topZ - botZ, 12.0);
	float       ovFrac = 1.0;
	float       uH = 0.5;
	float       edgeFade = 1.0;
	if (!IsIndoor()) {
		if (a_world.z < botZ || a_world.z > topZ) return 0.0;
		uH = saturate((a_world.z - botZ) / span);
		edgeFade = smoothstep(0.0, 0.22, uH) * (1.0 - smoothstep(0.78, 1.0, uH));
	} else {
		float zMid = 0.5 * (a_za + a_zb);
		if (abs(a_dz) > 1e-3) {
			const float ovLo = max(min(a_za, a_zb), botZ);
			const float ovHi = min(max(a_za, a_zb), topZ);
			if (!(ovHi > ovLo)) return 0.0;
			ovFrac = saturate((ovHi - ovLo) / abs(a_dz));
			zMid = 0.5 * (ovLo + ovHi);
		} else {
			if (zMid < botZ || zMid > topZ) return 0.0;
		}
		uH = saturate((zMid - botZ) / span);
		edgeFade = lerp(0.55, 1.0, smoothstep(0.0, 0.16, uH)) * (1.0 - smoothstep(0.84, 1.0, uH));
	}
	float nMul = 1.0;
	[branch] if (Fluff2.x > 0.5) {
		const float3 nw = float3(a_world.xy / max(CascadeP.z, 16.0), (a_world.z + FarN.z * CascadeP.y) / max(CascadeP.w, 16.0));
		const float4 cn4 = NoiseVol.SampleLevel(LinearWrap, nw, 0);
		float        cMix = 0.65 * cn4.x + 0.35 * cn4.y;
		[branch] if (DetailP.x > 0.0 && DetailP.z > 0.5 && a_stepLen > 1e-3) {
			const float fineFade = 1.0 - smoothstep(kFluffFineFade.x, kFluffFineFade.y, a_stepLen);
			const float f = 0.58 * cn4.z + 0.42 * cn4.w;
			cMix = saturate(cMix + (f - 0.5) * 0.45 * min(DetailP.x, 2.0) * fineFade);
		}
		nMul = lerp(0.45, 1.65, cMix);
	}
	const float wEq = a_cas.z * (max(Fluff.z, 32.0) / kUnitsPerMetre) * min(CascadeP.x, 3.0);
	const float meanRho = wEq / max(span / kUnitsPerMetre, 0.5);
	a_bright = lerp(0.35, 1.0, uH);
	return FogP.x * meanRho * edgeFade * nMul * (a_stepLen * ovFrac / kUnitsPerMetre);
}

// Optical depth of one column layer (height H, optical thickness W, profile steepness a, shape a_shape: BodyShape() for
// the low layer, 0 for the tall one) over a step whose heights above the ground go from a_ha to a_hb; a_h is the step
// point's height (for nearly level steps). a_k scales W.
float LayerTau(float a_ha, float a_hb, float a_h, float a_H, float a_W, float a_k, float a_a, float a_stepLen, float a_dz, float a_shape)
{
	if (a_H < 1.0 || a_W <= 0.0 || max(a_ha, a_hb) <= 0.0 || min(a_ha, a_hb) >= a_H) return 0.0;
	if (abs(a_dz) > 1e-3 * a_H) {
		// metres along the ray per metre of height = stepLen / |dz|
		return FogP.x * a_W * a_k * ProfileSpan(a_ha, a_hb, a_H, a_a, a_shape) * (a_stepLen / abs(a_dz));
	}
	if (a_h < 0.0 || a_h >= a_H) return 0.0;
	const float rho = a_W / (a_H / kUnitsPerMetre) * ProfileDensity(a_h, a_H, a_a, a_shape);
	return FogP.x * a_k * rho * (a_stepLen / kUnitsPerMetre);
}

// Stylized brush mask (t26 StylizedMaskTex, HandP.z): one seamless RGBA tap. a_xy: the step's position, already moved with
// the base drift; a_drift (world units, carry or velocity) and the height a_h shear it so it neither repeats nor stretches
// straight up; a_span: the noise's XY span. Faded out over the step length (a_scale x 140..420 units) so far steps do not
// sparkle. Returns the envelope (0 = no effect; a_sm is then 0.5 everywhere, which is neutral).
float StylizedMaskTap(float2 a_xy, float2 a_drift, float a_h, float a_span, float a_scale, float a_stepLen, out float4 a_sm)
{
	a_sm = float4(0.5, 0.5, 0.5, 0.5);
	const float mEnv = saturate(HandP.z) * (1.0 - smoothstep(140.0 * a_scale, 420.0 * a_scale, a_stepLen));
	[branch] if (mEnv > 0.0) {
		const float2 uv = (a_xy + a_drift * 0.45 + float2(a_h * 0.35, -a_h * 0.25)) / (a_span * 1.45);
		a_sm = StylizedMaskTex.SampleLevel(LinearWrap, uv, 0);
	}
	return mEnv;
}
)" R"(
// 3D volumetric profile optical depth for a low-layer column (after roxorvic's FogAt; GPL-3.0, used with permission):
// the body over [0, top] (FluffTop: billowing with the noise, lifted where the air is stirred) is LayerTau's exact
// integral of the plain profile stretched to the top (a_plainTop, also what the tunnel cut is measured against) times
// FluffClumps at the step's height; the wisps over the top are returned apart (a_wisp; their own midpoint over the
// part of the step in their band). Returns the body. a_billowTop: the top without the churn lift (BillowShade).
float FluffLayerTau(float3 a_world, float2 a_cuv, IndoorTap a_tap, float a_ground, float a_ha, float a_hb, float a_h, float a_H, float a_W, float a_k,
	float a_stepLen, float a_dz, float3 a_handWarp, float a_handRim, out float a_top, out float a_wisp, out float a_plainTop, out float a_billowTop, out float a_detailRim)
{
	a_top = a_H;
	a_wisp = 0.0;
	a_plainTop = 0.0;
	a_billowTop = a_H;
	a_detailRim = 0.0;
	float body = 0.0;
	[branch] if (IsIndoor()) {
		if (a_H >= 1.0 && a_W > 0.0 && max(a_ha, a_hb) > 0.0 && min(a_ha, a_hb) < a_H * kIndoorFluffReachMax) {
			const float  rawMix = clamp(DetailP.w, 0.0, 2.0);
			const float  sBase = saturate(rawMix);
			const float  sOver = max(rawMix - 1.0, 0.0);
			float        effH, effW;
			StylizedColParams(a_H, a_W, true, effH, effW);
			float2 vel, carry;
			IndoorSampleFlowFieldsFromTap(a_tap, a_cuv, vel, carry);
			const float2 nf = IndoorFluffNoiseFlowEx(a_world, a_stepLen, a_cuv, vel, carry, saturate(a_h / effH), a_handWarp);
			const float  noise = nf.x;
			const float  fineN = nf.y;
			const float  churnF = saturate(FluffChurn(vel) / kIndoorFluffLiftSpd);
			const float  puff = saturate(effH / max(Fluff.z, 1.0));
			float        billow = FluffBillow(noise, a_stepLen);
			const bool   fineActive = DetailP.x > 0.0 && DetailP.z > 0.5 && a_stepLen > 1e-3;
			const float  pScaleIn = Flow.x > 0.05 ? clamp(Flow.x, 0.2, 20.0) : 1.8;
			const float  fineScaleIn = max(pScaleIn * (kIndoorFluffSpanXY / kFluffSpanXY), 0.35);
			const float  fineFadeIn = fineActive ? (1.0 - smoothstep(kFluffFineFade.x * fineScaleIn, kFluffFineFade.y * fineScaleIn, a_stepLen)) : 0.0;
			const float  fineEff = fineActive ? (min(DetailP.x, 2.0) * fineFadeIn) : 0.0;
			// yomotsu SwirlDetail: sharpen fine tendrils in disturbed swirl cores & hand-parted rims (fades cleanly to neutral with fineEff).
			const float  stir = fineEff > 0.0 ? saturate(churnF * 1.15 + a_handRim * 1.40) : 0.0;
			const float  sharpFine = fineEff > 0.0 ? lerp(fineN, smoothstep(0.18, 0.82, fineN), 0.75 * stir) : 0.5;
			float        fineDelta = fineEff > 0.0 ? ((sharpFine - 0.5) * 2.0) : 0.0;
			[branch] if (sBase > 0.0 && fineEff > 0.0) {
				fineDelta = lerp(fineDelta, sin(fineDelta * 1.5707963) * 0.72, 0.65 * sBase);
			}
			[branch] if (fineEff > 0.0) {
				billow = clamp(billow + 0.22 * fineEff * fineDelta, -1.35, 1.35);
			}
			const float  top = clamp(effH * (1.0 + kIndoorFluffBillow * puff * billow + kIndoorFluffLift * churnF), 1.0, max(Box.y - a_ground, effH));
			a_top = top;
			a_billowTop = top;
			if (sBase > 0.0) {
				const float tauOrig = LayerTau(a_ha, a_hb, a_h, top, effW, a_k, FogP.y, a_stepLen, a_dz, BodyShape());
				const float tauCap = LayerTau(a_ha, a_hb, a_h, top, effW, a_k, lerp(FogP.y, 0.35, sBase), a_stepLen, a_dz, 0.0);
				a_plainTop = lerp(tauOrig, tauCap, sBase);
			} else {
				a_plainTop = LayerTau(a_ha, a_hb, a_h, top, a_W, a_k, FogP.y, a_stepLen, a_dz, BodyShape());
			}
			const bool  sloped = abs(a_dz) > 1e-3 * top;
			const float hB = sloped ? clamp(0.5 * (a_ha + a_hb), 0.0, top) : a_h;
			const float upB = saturate(hB / top);
			body = a_plainTop * IndoorFluffClumps(upB, noise, churnF);
			[branch] if (fineEff > 0.0) {
				const float edgeBand = smoothstep(0.15, 0.85, upB);
				// PA_CreamPlume dual-zone sculpting (dense billow fold core + soft translucent outer veil, mean ~1.0; gated by fineEff).
				const float mixN = saturate(noise + fineDelta * 0.22 * fineEff);
				const float veil = smoothstep(0.05, 0.48, mixN);
				const float core = smoothstep(0.42, 0.82, mixN);
				const float dual = 0.32 * veil + 1.05 * core + 0.44;
				const float dualW = saturate(0.42 * fineEff) * (0.35 + 0.65 * edgeBand);
				body *= clamp((1.0 + fineEff * (0.85 * edgeBand + 0.28) * fineDelta) * lerp(1.0, dual, dualW), 0.10, 2.25);
				// CS-free analytic crevice darkening + silver-lined crest & hand-parted rim sheen (weighted by absorbed in MarchPixel).
				// Indoors (2026-12-10 edge glow): the positive crest/rim terms are cut to about a third (they burned the layer's top
				// and outer rim white over a dark room); the crevice darkening keeps its outdoor weight.
				a_detailRim = fineEff * (0.03 * max(fineDelta, 0.0) * upB - 0.07 * max(-fineDelta, 0.0) * (1.0 - 0.5 * upB)) + 0.06 * a_handRim;
			} else if (a_handRim > 0.0) {
				a_detailRim = 0.06 * a_handRim;
			}
			[branch] if (rawMix > 0.0 && a_stepLen > 1e-3) {
				const float sheetFade = 1.0 - smoothstep(160.0 * fineScaleIn, 480.0 * fineScaleIn, a_stepLen);
				const float coherence = 1.0 - 0.60 * saturate(churnF + a_handRim);
				const float sheetEnv = sBase * coherence * sheetFade;
				// No surfCap density boost indoors (2026-12-10): over a dark room it packed the layer's top into a bright band.
				[branch] if (sheetEnv > 1e-3) {
					const float cAvg = StylizedSheetWave(a_ha, a_hb, effH, top, noise, a_world, 2.0);
					const float silkBand = pow(saturate(0.5 + 0.5 * cAvg), 1.85 + 0.75 * sOver) * (2.05 + 0.45 * sOver) + (0.14 - 0.06 * sOver);
					const float ribbon = smoothstep(0.22, 0.78, saturate(noise * 0.68 + fineN * 0.32));
					body *= lerp(1.0, silkBand, saturate(sheetEnv * (1.0 + 0.25 * sOver)))
						* lerp(1.0, 0.28 + 1.48 * ribbon, saturate((0.55 * sBase + 0.28 * sOver) * sheetFade));
					a_detailRim += sheetEnv * ((0.08 + 0.03 * sOver) * max(cAvg, 0.0) * (0.35 + 0.65 * upB) - (0.20 + 0.06 * sOver) * max(-cAvg, 0.0) * (1.0 - 0.50 * upB));
				}
				a_detailRim += (0.05 * sBase + 0.03 * sOver) * smoothstep(0.45, 0.95, upB)
					- (0.16 * sBase + 0.08 * sOver) * (1.0 - smoothstep(0.0, 0.45, upB))
					+ (0.06 * sBase + 0.04 * sOver) * a_handRim;
			}
			float maskWisp = 1.0;
			[branch] if (HandP.z > 0.0 && a_stepLen > 1e-3) {
				float4      sm;
				const float mEnv = StylizedMaskTap(a_world.xy - Misc.w * float2(3.5, 1.8), carry, a_h, kIndoorFluffSpanXY * pScaleIn, fineScaleIn, a_stepLen, sm);
				body *= clamp(1.0 + mEnv * (lerp(sm.r, sm.g, 0.38) - 0.5) * 1.35, 0.25, 1.85);
				// Crevice shade only indoors: a positive rim term relit the layer's top and edge over a dark room (2026-12-10 edge glow).
				a_detailRim -= mEnv * max(0.5 - sm.a, 0.0) * 0.12;
				maskWisp = clamp(1.0 + mEnv * (sm.b - 0.5) * 1.25, 0.30, 1.80);
			}
			const float wTop = max(min(top * (1.0 + kIndoorFluffWispReach), effH * kIndoorFluffReachMax), top + 1.0);
			const float wLo = max(min(a_ha, a_hb), top);
			const float wHi = min(max(a_ha, a_hb), wTop);
			if (sloped ? (wHi > wLo) : (a_h >= top && a_h < wTop)) {
				const float hW = sloped ? 0.5 * (wLo + wHi) : a_h;
				const float meanSigma = FogP.x * a_k * (effW / (effH / kUnitsPerMetre));
				const float lenW = sloped ? a_stepLen * ((wHi - wLo) / abs(a_dz)) : a_stepLen;
				float       w = (kIndoorFluffWispDens * IndoorWispStrength()) * (puff + 1.2 * churnF) * saturate(noise * 4.0 - 2.5) * (1.0 - smoothstep(top, wTop, hW));
				[branch] if (BodyShape() > 0.5) w *= lerp(smoothstep(top, lerp(top, wTop, 0.25), hW), 1.0, sBase);
				[branch] if (fineEff > 0.0) {
					w *= clamp((1.0 + fineEff * 1.15 * fineDelta) * (1.0 + 0.45 * stir * saturate(fineEff)), 0.10, 2.65);
				}
				[branch] if (sBase > 0.0) {
					w *= lerp(1.0, 0.85 + 0.45 * smoothstep(0.25, 0.85, noise), sBase);
				}
				[branch] if (maskWisp != 1.0) w *= maskWisp;
				a_wisp = meanSigma * w * (lenW / kUnitsPerMetre);
			}
		}
		return body;
	}
	if (a_H >= 1.0 && a_W > 0.0 && max(a_ha, a_hb) > 0.0 && min(a_ha, a_hb) < a_H * kFluffReachMax) {
		const float  rawMix = clamp(DetailP.w, 0.0, 2.0);
		const float  sBase = saturate(rawMix);
		const float  sOver = max(rawMix - 1.0, 0.0);
		float        effH, effW;
		StylizedColParams(a_H, a_W, false, effH, effW);
		const float2 vel = FluffVelocity(a_cuv);
		float2 carrySample;
		bool haveCarry;
		const float2 nf = FluffNoiseEx(a_world, a_stepLen, a_cuv, vel, saturate(a_h / effH), a_handWarp, carrySample, haveCarry);
		const float  noise = nf.x;
		const float  fineN = nf.y;
		const float  churnF = saturate(FluffChurn(vel) / kFluffLiftSpd);
		const float  puff = saturate(effH / max(Fluff.z, 1.0));
		float        billow = FluffBillow(noise, a_stepLen);
		const bool   fineActive = DetailP.x > 0.0 && DetailP.z > 0.5 && a_stepLen > 1e-3;
		const float  fineScaleOut = max(OutdoorParticleScale(), 0.85);
		const float  fineFadeOut = fineActive ? (1.0 - smoothstep(kFluffFineFade.x * fineScaleOut, kFluffFineFade.y * fineScaleOut, a_stepLen)) : 0.0;
		const float  fineEff = fineActive ? (min(DetailP.x, 2.0) * fineFadeOut) : 0.0;
		const float  stir = fineEff > 0.0 ? saturate(churnF * 1.15 + a_handRim * 1.40) : 0.0;
		const float  sharpFine = fineEff > 0.0 ? lerp(fineN, smoothstep(0.18, 0.82, fineN), 0.75 * stir) : 0.5;
		float        fineDelta = fineEff > 0.0 ? ((sharpFine - 0.5) * 2.0) : 0.0;
		[branch] if (sBase > 0.0 && fineEff > 0.0) {
			fineDelta = lerp(fineDelta, sin(fineDelta * 1.5707963) * 0.72, 0.65 * sBase);
		}
		[branch] if (fineEff > 0.0) {
			billow = clamp(billow + 0.24 * fineEff * fineDelta, -1.35, 1.35);
		}
		const float  top = FluffTopFromBillow(effH, a_ground, billow, puff, churnF);
		a_top = top;
		a_billowTop = top;
		[branch] if (Flow2.w > 0.0 && Fluff.y > 0.0) {
			a_billowTop = min(FluffTopFromBillow(effH, a_ground, billow, puff, 0.0), top);
		}
		if (sBase > 0.0) {
			const float tauOrig = LayerTau(a_ha, a_hb, a_h, top, effW, a_k, FogP.y, a_stepLen, a_dz, BodyShape());
			const float tauCap = LayerTau(a_ha, a_hb, a_h, top, effW, a_k, lerp(FogP.y, 0.35, sBase), a_stepLen, a_dz, 0.0);
			a_plainTop = lerp(tauOrig, tauCap, sBase);
		} else {
			a_plainTop = LayerTau(a_ha, a_hb, a_h, top, a_W, a_k, FogP.y, a_stepLen, a_dz, BodyShape());
		}
		const bool  sloped = abs(a_dz) > 1e-3 * top;
		const float hB = sloped ? clamp(0.5 * (a_ha + a_hb), 0.0, top) : a_h;
		const float upB = saturate(hB / top);
		body = a_plainTop * FluffClumps(upB, noise);
		[branch] if (fineEff > 0.0) {
			const float edgeBand = smoothstep(0.18, 0.88, upB);
			const float mixN = saturate(noise + fineDelta * 0.22 * fineEff);
			const float veil = smoothstep(0.05, 0.48, mixN);
			const float core = smoothstep(0.42, 0.82, mixN);
			const float dual = 0.32 * veil + 1.05 * core + 0.44;
			const float dualW = saturate(0.45 * fineEff) * (0.35 + 0.65 * edgeBand);
			body *= clamp((1.0 + fineEff * (0.85 * edgeBand + 0.30) * fineDelta) * lerp(1.0, dual, dualW), 0.10, 2.25);
			a_detailRim = fineEff * (0.11 * max(fineDelta, 0.0) * upB - 0.08 * max(-fineDelta, 0.0) * (1.0 - 0.5 * upB)) + 0.14 * a_handRim;
		} else if (a_handRim > 0.0) {
			a_detailRim = 0.14 * a_handRim;
		}
		[branch] if (rawMix > 0.0 && a_stepLen > 1e-3) {
			const float sheetFade = 1.0 - smoothstep(160.0 * fineScaleOut, 480.0 * fineScaleOut, a_stepLen);
			const float coherence = 1.0 - 0.60 * saturate(churnF + a_handRim);
			const float sheetEnv = sBase * coherence * sheetFade;
			const float surfCap = smoothstep(0.58, 0.94, upB);
			body *= 1.0 + (0.40 * sBase + 0.28 * sOver) * surfCap;
			[branch] if (sheetEnv > 1e-3) {
				const float cAvg = StylizedSheetWave(a_ha, a_hb, effH, top, noise, a_world, 3.0);
				const float silkBand = pow(saturate(0.5 + 0.5 * cAvg), 1.85 + 0.75 * sOver) * (2.05 + 0.45 * sOver) + (0.14 - 0.06 * sOver);
				const float ribbon = smoothstep(0.22, 0.78, saturate(noise * 0.68 + fineN * 0.32));
				body *= lerp(1.0, silkBand, saturate(sheetEnv * (1.0 + 0.25 * sOver)))
					* lerp(1.0, 0.28 + 1.48 * ribbon, saturate((0.55 * sBase + 0.28 * sOver) * sheetFade));
				a_detailRim += sheetEnv * ((0.28 + 0.10 * sOver) * max(cAvg, 0.0) * (0.35 + 0.65 * upB) - (0.20 + 0.06 * sOver) * max(-cAvg, 0.0) * (1.0 - 0.50 * upB));
			}
			a_detailRim += (0.24 * sBase + 0.14 * sOver) * smoothstep(0.45, 0.95, upB)
				- (0.16 * sBase + 0.08 * sOver) * (1.0 - smoothstep(0.0, 0.45, upB))
				+ (0.20 * sBase + 0.12 * sOver) * a_handRim;
		}
		float maskWisp = 1.0;
		[branch] if (HandP.z > 0.0 && a_stepLen > 1e-3) {
			// Reuse FluffNoiseEx's raw carry sample; it may have returned before sampling.
			float2 mDrift = vel * 0.35;
			[branch] if (Flow.x > 1.5) {
				[branch] if (!haveCarry) carrySample = CarryCols.SampleLevel(LinearClamp, a_cuv, 0);
				mDrift = carrySample * Flow.y;
				mDrift *= min(1.0, 260.0 / max(length(mDrift), 1e-3));
			}
			float4      sm;
			const float mEnv = StylizedMaskTap(a_world.xy - FarN.xy, mDrift, a_h, kFluffSpanXY * OutdoorParticleScale(), OutdoorParticleScale(), a_stepLen, sm);
			body *= clamp(1.0 + mEnv * (lerp(sm.r, sm.g, 0.38) - 0.5) * 1.35, 0.25, 1.85);
			a_detailRim += mEnv * (sm.a - 0.5) * 0.14;
			maskWisp = clamp(1.0 + mEnv * (sm.b - 0.5) * 1.25, 0.30, 1.80);
		}
		const float wTop = FluffWispTop(top, effH);
		const float wLo = max(min(a_ha, a_hb), top);
		const float wHi = min(max(a_ha, a_hb), wTop);
		if (sloped ? (wHi > wLo) : (a_h >= top && a_h < wTop)) {
			const float hW = sloped ? 0.5 * (wLo + wHi) : a_h;
			const float meanSigma = FogP.x * a_k * (effW / (effH / kUnitsPerMetre));
			const float lenW = sloped ? a_stepLen * ((wHi - wLo) / abs(a_dz)) : a_stepLen;
			float       w = FluffWisp(hW, top, wTop, noise, puff, churnF);
			[branch] if (fineEff > 0.0) {
				w *= clamp((1.0 + fineEff * 1.15 * fineDelta) * (1.0 + 0.50 * stir * saturate(fineEff)), 0.10, 2.65);
			}
			[branch] if (sBase > 0.0) {
				w *= lerp(1.0, 0.85 + 0.45 * smoothstep(0.25, 0.85, noise), sBase);
			}
			[branch] if (maskWisp != 1.0) w *= maskWisp;
			a_wisp = meanSigma * w * (lenW / kUnitsPerMetre);
		}
	}
	return body;
}
)" R"(
// Sub-texel 3D player hand / forearm / blade mist parting & singularity-free toroidal curl wake (HandParting, 2026-12-07).
// Per-ray tight capsule culling (gHandMask) keeps ~85-95% of pixels at zero loop cost even in 1st-person;
// EvalHandSpan runs 2-point sub-step quadrature when a ray step > 16u crosses an active hand capsule without disturbing
// outer march step boundaries or noise fades (Codex 2026-12-07 design review #1 & #4).
#define MAX_HAND_SWEEPS 8
static uint  gHandMask = 0u;
static float gHandLo = 1e9;
static float gHandHi = 0.0;

void HandSetup(float3 a_origin, float3 a_dir, float a_tEnter, float a_tExit)
{
	gHandMask = 0u;
	gHandLo = 1e9;
	gHandHi = 0.0;
	[branch] if (!(HandP.x > 0.0) || !(HandP.y > 0.5)) return;
	const int n = min((int)HandP.y, MAX_HAND_SWEEPS);
	[loop] for (int i = 0; i < n; ++i) {
		const float4 r0 = Hands[i * 2];
		const float4 r1 = Hands[i * 2 + 1];
		const float3 ab = r1.xyz - r0.xyz;
		const float3 mid = 0.5 * (r0.xyz + r1.xyz);
		const float  R = 0.5 * length(ab) + max(r0.w, 1.0) * 2.28;
		const float3 oc = a_origin - mid;
		const float  b = dot(oc, a_dir);
		const float  c = dot(oc, oc) - R * R;
		const float  disc = b * b - c;
		if (disc > 0.0) {
			const float root = sqrt(disc);
			const float t0 = max(a_tEnter, -b - root);
			const float t1 = min(a_tExit, -b + root);
			if (t1 > t0) {
				gHandMask |= (1u << (uint)i);
				gHandLo = min(gHandLo, t0);
				gHandHi = max(gHandHi, t1);
			}
		}
	}
}

void EvalHandPoint(float3 a_world, out float a_cut, out float a_rim, out float3 a_warp)
{
	float  keep = 1.0;
	float  rim = 0.0;
	float3 warp = float3(0.0, 0.0, 0.0);
	const float strengthMul = min(HandP.x, 2.0);
	const int   n = min((int)HandP.y, MAX_HAND_SWEEPS);
	[loop] for (int i = 0; i < n; ++i) {
		if (((gHandMask >> (uint)i) & 1u) == 0u) continue;
		const float4 r0 = Hands[i * 2];
		const float4 r1 = Hands[i * 2 + 1];
		const float3 ab = r1.xyz - r0.xyz;
		const float  ab2 = dot(ab, ab);
		const float  h = ab2 > 1e-4 ? saturate(dot(a_world - r0.xyz, ab) / ab2) : 0.0;
		const float3 d = a_world - (r0.xyz + ab * h);
		const float  rad = max(r0.w, 1.0);
		const float3 s = d / rad;
		const float  u2 = dot(s, s);
		if (u2 >= 5.2) continue;
		const float str = r1.w * strengthMul;
		const float core = exp(-u2 * 1.65) * saturate(1.0 - u2 * 0.22);
		keep *= (1.0 - saturate(core * str * 0.96));
		const float du = sqrt(u2) - 1.15;
		rim = max(rim, exp(-du * du * 3.2) * str);
		// C^inf toroidal smoke-ring curl: vanishes smoothly at s=0 (zero axis singularity) and past u=2.28.
		const float  env = exp(-u2 * 0.85);
		const float3 segDir = ab2 > 1e-4 ? ab * rsqrt(ab2) : float3(0.0, 0.0, 0.0);
		warp += (s * env + segDir * ((0.55 * u2 - 0.85) * env)) * (0.14 * str);
	}
	a_cut = saturate(1.0 - keep);
	a_rim = saturate(rim);
	a_warp = warp;
}

// Clips ray step [a_ta, a_tb] (height span a_ha -> a_hb) to the height band [a_bandLo, a_bandHi], then intersects
// with the ray's hand-capsule envelope [gHandLo, gHandHi] and integrates EvalHandPoint with 3 quadrature samples across
// that tight overlap only (scaled by the layer-overlap share). Guarantees: (1) hands waving in clear air above floor fog
// never erase floor fog below (Codex #1), and (2) long march steps never miss a thin capsule (Codex #2).
void EvalHandBand(float3 a_origin, float3 a_dir, float a_ta, float a_tb, float a_ha, float a_hb, float a_bandLo, float a_bandHi,
	out float a_cut, out float a_rim, out float3 a_warp)
{
	a_cut = 0.0;
	a_rim = 0.0;
	a_warp = float3(0.0, 0.0, 0.0);
	float lA = a_ta, lB = a_tb;
	const float dh = a_hb - a_ha;
	if (abs(dh) > 1e-3) {
		const float f0 = saturate((a_bandLo - a_ha) / dh);
		const float f1 = saturate((a_bandHi - a_ha) / dh);
		lA = a_ta + min(f0, f1) * (a_tb - a_ta);
		lB = a_ta + max(f0, f1) * (a_tb - a_ta);
	} else if (a_ha < a_bandLo || a_ha > a_bandHi) {
		return;
	}
	const float layerLen = lB - lA;
	if (!(layerLen > 1e-3)) return;
	const float oLo = max(lA, gHandLo);
	const float oHi = min(lB, gHandHi);
	if (!(oHi > oLo)) return;
	const float oLen = oHi - oLo;
	const float share = saturate(oLen / layerLen);
	float  cSum = 0.0, rSum = 0.0;
	float3 wSum = float3(0.0, 0.0, 0.0);
	if (oLen > 12.0) {
		float  c0, r0, c1, r1, c2, r2;
		float3 w0, w1, w2;
		EvalHandPoint(a_origin + a_dir * (oLo + 0.17 * oLen), c0, r0, w0);
		EvalHandPoint(a_origin + a_dir * (oLo + 0.50 * oLen), c1, r1, w1);
		EvalHandPoint(a_origin + a_dir * (oLo + 0.83 * oLen), c2, r2, w2);
		cSum = (c0 + c1 + c2) * (1.0 / 3.0);
		rSum = (r0 + r1 + r2) * (1.0 / 3.0);
		wSum = (w0 + w1 + w2) * (1.0 / 3.0);
	} else {
		EvalHandPoint(a_origin + a_dir * (0.5 * (oLo + oHi)), cSum, rSum, wSum);
	}
	a_cut = cSum * share;
	a_rim = rSum * share;
	a_warp = wSum * share;
}

// Low-layer attenuation/rim shared by the march's separate density bands and point-sampled glow.
float HandLowKeep(float a_cut, float a_rim, float a_ha, float a_hb, float a_top)
{
	[branch] if (DetailP.w > 0.0) {
		const float rawM = clamp(DetailP.w, 0.0, 2.0);
		const float sBase = saturate(rawM);
		const float sOver = max(rawM - 1.0, 0.0);
		const float uLow = clamp(0.5 * (a_ha + a_hb), 0.0, max(a_top, 1.0)) / max(a_top, 1.0);
		const float floorResidual = 0.06 * sBase * (1.0 - smoothstep(0.0, 0.22, uLow));
		return (1.0 - a_cut * (1.0 - floorResidual)) * (1.0 + (lerp(0.35, 0.75, sBase) + 0.35 * sOver) * a_rim);
	}
	return (1.0 - a_cut) * (1.0 + 0.35 * a_rim);
}

// Tunnel mode ([Wind] ProjectileTunnel 1; DESIGN-projectile-trails.md design v4): projectile flights as round tubes
// (Tubes, up to MAX_TUBES rows from WindField::TubeRows) that the march cuts out of the low layer. Each ray is
// intersected with every tube once, analytically (a cylinder round the flight, its radius taken at the ray's closest
// approach, the ends flat), and the merged intervals along the ray are kept in gTube. Each march step then removes the
// low layer's optical depth over the part of the step inside a tube, with the step's own column sample and height
// span (LayerTau over the sub-interval), so the cut is the step's own share: nothing can be removed that the step did
// not count (Codex review of design v3), a tube thinner than a step is never skipped, and tubes at different heights
// over the same spot stay apart. Both layers are cut (the tall one too: pools, steam); SunShadow's sun depths and the
// brightness weights do not see the tubes.
#define MAX_TUBES 24
#define MAX_TUBE_HITS 8
static float4 gTube[MAX_TUBE_HITS];   // x, y = in, out along the ray; z = the largest radius in it; w = 1 if it starts at the eye
static int    gTubeN = 0;
static float3 gTubeO = 0.0;   // this ray's origin and direction (world), for the edge noise
static float3 gTubeD = 0.0;

// Keeps the interval [a_in, a_out] of a tube of radius up to a_r (sorted by entry, overlaps merged: the largest radius
// kept, and "starts at the eye" if either does; at most MAX_TUBE_HITS kept: the nearest).
void TubeAdd(float a_in, float a_out, float a_r)
{
	const float atEye = a_in < 0.0 ? 1.0 : 0.0;
	a_in = max(a_in, 0.0);
	if (!(a_out > a_in)) return;
	float4 hit = float4(a_in, a_out, a_r, atEye);
	int    k = 0;
	[loop] for (; k < gTubeN; ++k) {
		if (hit.x <= gTube[k].y && hit.y >= gTube[k].x) {   // overlaps: merge into k, then fold the following ones in
			gTube[k] = float4(min(hit.x, gTube[k].x), max(hit.y, gTube[k].y), max(hit.z, gTube[k].z), max(hit.w, gTube[k].w));
			[loop] while (k + 1 < gTubeN && gTube[k + 1].x <= gTube[k].y) {
				gTube[k].y = max(gTube[k].y, gTube[k + 1].y);
				gTube[k].z = max(gTube[k].z, gTube[k + 1].z);
				[loop] for (int m = k + 1; m + 1 < gTubeN; ++m) gTube[m] = gTube[m + 1];
				--gTubeN;
			}
			return;
		}
		if (hit.x < gTube[k].x) break;
	}
	if (k < MAX_TUBE_HITS) {
		[loop] for (int m = min(gTubeN, MAX_TUBE_HITS - 1); m > k; --m) gTube[m] = gTube[m - 1];
		gTube[k] = hit;
		gTubeN = min(gTubeN + 1, MAX_TUBE_HITS);
	}
}

// Each row is a truncated cone: radius r0 at its start to r1 at its end, linear along it (the tube closing from its
// older end), flat ends. The ray meets it where |the ray's offset from the axis| <= the radius at the axis point it is
// over: a quadratic in t, solved exactly (one radius per row or per piece dropped or dotted the open part when looking
// down a closing tube: Codex and reviewer 2026-11-20). With qa < 0 the ray is steeper than the cone's flank and the
// inside is outside the roots (two pieces); the flat ends clip it to the row.
void TubeSetup(float3 a_origin, float3 a_dir)
{
	gTubeN = 0;
	gTubeO = a_origin;
	gTubeD = a_dir;
#if GF_OUTDOOR_ONLY
	const int n = min((int)Misc.y, MAX_TUBES);
	[loop] for (int i = 0; i < n; ++i) {
		const float4 A = Tubes[i * 2];
		const float4 B = Tubes[i * 2 + 1];
		const float3 seg = B.xyz - A.xyz;
		const float  L = length(seg);
		const float3 w0 = a_origin - A.xyz;
		if (max(A.w, B.w) < 0.5) continue;
		if (L < 1.0) {   // a point: a ball
			const float r = max(A.w, B.w);
			const float qb = dot(w0, a_dir);
			const float disc = qb * qb - (dot(w0, w0) - r * r);
			if (disc > 0.0) TubeAdd(-qb - sqrt(disc), -qb + sqrt(disc), r);
			continue;
		}
		const float3 u = seg / L;
		const float  b = dot(a_dir, u);
		const float  e = dot(w0, u);
		float        lo = 0.0, hi = 0.0;   // t where the axis point is within the row
		if (abs(b) > 1e-6) {
			const float t0 = -e / b;
			const float t1 = (L - e) / b;
			lo = min(t0, t1);
			hi = max(t0, t1);
		} else if (e >= 0.0 && e <= L) {
			lo = -1e9;
			hi = 1e9;
		} else {
			continue;
		}
		const float  k = (B.w - A.w) / L;      // radius change per unit along the axis
		const float  rMax = max(A.w, B.w);
		const float  rho0 = A.w + k * e;       // radius over the origin's axis point; at t: rho0 + k b t
		const float3 p0 = w0 - u * e;          // offset from the axis at t = 0; at t: p0 + v t
		const float3 v = a_dir - u * b;
		const float  qa = dot(v, v) - k * k * b * b;
		const float  qb = dot(p0, v) - k * b * rho0;
		const float  qc = dot(p0, p0) - rho0 * rho0;
		if (abs(qa) < 1e-8) {                  // linear: 2 qb t + qc <= 0
			if (abs(qb) < 1e-8) {
				if (qc <= 0.0) TubeAdd(lo, hi, rMax);
			} else if (qb > 0.0) {
				TubeAdd(lo, min(hi, -qc / (2.0 * qb)), rMax);
			} else {
				TubeAdd(max(lo, -qc / (2.0 * qb)), hi, rMax);
			}
			continue;
		}
		const float disc = qb * qb - qa * qc;
		if (qa > 0.0) {
			if (disc > 0.0) TubeAdd(max(lo, (-qb - sqrt(disc)) / qa), min(hi, (-qb + sqrt(disc)) / qa), rMax);
		} else if (disc <= 0.0) {
			TubeAdd(lo, hi, rMax);
		} else {
			const float tA = (-qb + sqrt(disc)) / qa;   // qa < 0: the smaller root
			const float tB = (-qb - sqrt(disc)) / qa;
			TubeAdd(lo, min(hi, tA), rMax);
			TubeAdd(max(lo, tB), hi, rMax);
		}
	}
#endif
}

// Tube edge noise ([Wind] ProjectileTunnelNoise = Misc.z, 0 = off: the clean cut, unchanged). The tunnel's wall is ragged
// and a few wisps stay inside, as fog torn by something passing (the user's ask after the 2026-11-20 test, after
// roxorvic's fog-v3, whose whole fog carries a fine flow noise). A 3D value noise of the world point, two octaves
// (kTubeNoiseSpan and half of it), rising slowly (kTubeNoiseRise). Per part of the interval inside a tube: e = how deep
// the part is in it along the ray (0 at the wall, 1 in the middle), the cut's share there
//   s = saturate((e - A (1 - c) kTubeErode) / kTubeEdge) x (1 - A kTubeWisp x saturate(3 n2 - 2)),
// n, n2 the noise and its finer octave (0 - 1), c = n with its contrast doubled about 0.5 (the two-octave mean is narrow),
// A the amount: the wall eats in where the noise is low, a sparse wisp is left where n2 is high. The parts are about
// kTubePartLen long (kTubeMaxParts a sub-interval, evenly): 3 parts a sub-interval only dimmed the tube evenly (offline
// check 2026-11-20: spread 0.037 over 24 rays). e is measured against the smaller of the half interval and the tube's
// radius (looking down a tube, merged rows run thousands of units: against half of that the entrance stayed uncut for
// hundreds of units; reviewer 2026-11-20), and an interval that starts at the eye (the camera inside a tube) has no wall
// on its near side. A part longer than the lattice can resolve (a whole long step inside a tube, whose part boundaries
// move with the camera) reads the noise's mean instead, so it does not crawl. Along the ray, not across the tube (the intervals are merged, the tube is not known): looking
// straight down the axis only the ends are ragged.
static const float kTubeNoiseSpan = 16.0;   // units: the noise's coarse lattice (a 30-unit tube is about 4 across)
static const float kTubeNoiseRise = 18.0;   // units a second the pattern rises
static const float kTubeErode = 0.9;        // how far in (share of the half depth) the wall eats at amount 1
static const float kTubeEdge = 0.2;         // softness of the ragged wall (share of the half depth)
static const float kTubeWisp = 0.4;         // most of the cut a wisp keeps at amount 1
static const float kTubePartLen = 8.0;      // units: the noise is read about this often along the ray inside a tube
static const int   kTubeMaxParts = 8;       // reads a sub-interval (amount 0: one, as before)

)" R"(
float TubeHash(int3 c)
{
	uint h = asuint(c.x) * 0x8da6b343u ^ asuint(c.y) * 0xd8163841u ^ asuint(c.z) * 0xcb1ab31fu;
	h ^= h >> 16;
	h *= 0x7feb352du;
	h ^= h >> 15;
	h *= 0x846ca68bu;
	h ^= h >> 16;
	return h / 4294967295.0;
}

float TubeValueNoise(float3 p)
{
	const float3 i = floor(p);
	const float3 f = p - i;
	const float3 u = f * f * (3.0 - 2.0 * f);
	const int3   c = int3(i);
	const float  x00 = lerp(TubeHash(c), TubeHash(c + int3(1, 0, 0)), u.x);
	const float  x10 = lerp(TubeHash(c + int3(0, 1, 0)), TubeHash(c + int3(1, 1, 0)), u.x);
	const float  x01 = lerp(TubeHash(c + int3(0, 0, 1)), TubeHash(c + int3(1, 0, 1)), u.x);
	const float  x11 = lerp(TubeHash(c + int3(0, 1, 1)), TubeHash(c + int3(1, 1, 1)), u.x);
	return lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z);
}

// The cut's share (0 - 1) at world point a_p, a_e deep in its tube (0 at the wall, 1 in the middle), amount a_amt > 0,
// a_detail = how much of the pattern a part this long can show (1 = all, 0 = the mean).
float TubeEdgeShare(float3 a_p, float a_e, float a_amt, float a_detail)
{
	const float3 q = float3(a_p.xy, a_p.z - Misc.w * kTubeNoiseRise) / kTubeNoiseSpan;
	const float  n2 = lerp(0.5, TubeValueNoise(q * 2.0 + 17.3), a_detail);
	const float  n = lerp(0.5, (2.0 * TubeValueNoise(q) + n2) / 3.0, a_detail);
	const float  c = saturate(2.0 * n - 0.5);
	const float  wall = saturate((a_e - a_amt * (1.0 - c) * kTubeErode) / kTubeEdge);
	return wall * (1.0 - a_amt * kTubeWisp * saturate(3.0 * n2 - 2.0));
}

// One layer's optical depth over the part of the step [a_ta, a_tb] inside the tubes; the step's heights go from a_ha to
// a_hb linearly, the layer's column a_H, a_W, a_k, a_a, a_shape (the same LayerTau as the step's own tau, over each
// sub-interval; with the edge noise on, over parts of it about kTubePartLen long, each times its TubeEdgeShare).
float TubeCut(float a_tau, float a_ta, float a_tb, float a_ha, float a_hb, float a_H, float a_W, float a_k, float a_a, float a_stepLen, float a_shape)
{
	float cut = 0.0;
	const float amt = Misc.z;
	[branch] if (gTubeN > 0 && a_tau > 0.0 && a_tb > a_ta) {
	[loop] for (int i = 0; i < gTubeN; ++i) {
		const float u0 = max(a_ta, gTube[i].x);
		const float u1 = min(a_tb, gTube[i].y);
		if (u1 <= u0) continue;
		[branch] if (!(amt > 0.0)) {
			const float f0 = (u0 - a_ta) / (a_tb - a_ta);
			const float f1 = (u1 - a_ta) / (a_tb - a_ta);
			const float h0 = lerp(a_ha, a_hb, f0);
			const float h1 = lerp(a_ha, a_hb, f1);
			cut += LayerTau(h0, h1, 0.5 * (h0 + h1), a_H, a_W, a_k, a_a, a_stepLen * (f1 - f0), (a_hb - a_ha) * (f1 - f0), a_shape);
			continue;
		}
		const float wallDepth = max(min(0.5 * (gTube[i].y - gTube[i].x), gTube[i].z), 1.0);
		const int   parts = kTubeMaxParts;   // fixed: a count that grew with the length moved every read at once (bands; reviewer 2026-11-20)
		const float partLen = (u1 - u0) / parts;
		const float detail = 1.0 - saturate((partLen - kTubePartLen) / (2.0 * kTubePartLen));
		[loop] for (int j = 0; j < parts; ++j) {
			const float v0 = lerp(u0, u1, (float)j / parts);
			const float v1 = lerp(u0, u1, (float)(j + 1) / parts);
			const float tm = 0.5 * (v0 + v1);
			const float fromIn = gTube[i].w > 0.5 ? 1e9 : tm - gTube[i].x;   // starts at the eye: no near wall
			const float e = saturate(min(fromIn, gTube[i].y - tm) / wallDepth);
			const float share = TubeEdgeShare(gTubeO + gTubeD * tm, e, amt, detail);
			if (share <= 0.0) continue;
			const float f0 = (v0 - a_ta) / (a_tb - a_ta);
			const float f1 = (v1 - a_ta) / (a_tb - a_ta);
			const float h0 = lerp(a_ha, a_hb, f0);
			const float h1 = lerp(a_ha, a_hb, f1);
			cut += share * LayerTau(h0, h1, 0.5 * (h0 + h1), a_H, a_W, a_k, a_a, a_stepLen * (f1 - f0), (a_hb - a_ha) * (f1 - f0), a_shape);
		}
	}
	}
	return min(cut, a_tau);
}

// Share of the step [a_ta, a_tb] inside the tubes (the wisps over the fluff top, which the profile-based TubeCut does
// not reach: Codex 2026-11-21).
float TubeLenShare(float a_ta, float a_tb)
{
	float inside = 0.0;
	[loop] for (int i = 0; i < gTubeN; ++i) inside += max(min(a_tb, gTube[i].y) - max(a_ta, gTube[i].x), 0.0);
	return saturate(inside / max(a_tb - a_ta, 1e-3));
}

)" R"(
// CascadeLayerTau uses a sampled curtain density, not LayerTau's column profile. Remove only
// the tube share of its actual height-band overlap, keeping the sampled edge/noise multiplier.
float CascadeTubeCut(float a_tau, float a_ta, float a_tb, float a_za, float a_zb, float a_bot, float a_top)
{
	float cA = a_ta, cB = a_tb;
	const float dz = a_zb - a_za;
	if (abs(dz) > 1e-3) {
		const float f0 = saturate((a_bot - a_za) / dz);
		const float f1 = saturate((a_top - a_za) / dz);
		cA = lerp(a_ta, a_tb, min(f0, f1));
		cB = lerp(a_ta, a_tb, max(f0, f1));
	} else if (a_za < a_bot || a_za > a_top) {
		return 0.0;
	}
	if (!(cB > cA)) return 0.0;
	[branch] if (!(Misc.z > 0.0)) return a_tau * TubeLenShare(cA, cB);
	float inside = 0.0;
	[loop] for (int i = 0; i < gTubeN; ++i) {
		const float u0 = max(cA, gTube[i].x);
		const float u1 = min(cB, gTube[i].y);
		if (!(u1 > u0)) continue;
		const float wallDepth = max(min(0.5 * (gTube[i].y - gTube[i].x), gTube[i].z), 1.0);
		const float partLen = (u1 - u0) / kTubeMaxParts;
		const float detail = 1.0 - saturate((partLen - kTubePartLen) / (2.0 * kTubePartLen));
		[loop] for (int j = 0; j < kTubeMaxParts; ++j) {
			const float tm = u0 + (j + 0.5) * partLen;
			const float fromIn = gTube[i].w > 0.5 ? 1e9 : tm - gTube[i].x;
			const float e = saturate(min(fromIn, gTube[i].y - tm) / wallDepth);
			inside += partLen * TubeEdgeShare(gTubeO + gTubeD * tm, e, Misc.z, detail);
		}
	}
	return a_tau * saturate(inside / max(cB - cA, 1e-3));
}

// SunShadow (ini [Render] SunShadow = SunShadowP.x; 0 = off and every caller keeps its old expression, bit for bit):
// the direct sun reaching a fog point is exp(-strength x the optical depth between it and the sun). The march's
// brightness then carries that sunlit share instead of the height fraction (blended by SunShadowP.y, 0 at night and
// with the sun under the horizon line the layer sees, so those keep the old look), and the CPU sets ColorLow to the
// sky-lit (shaded) colour, ColorHigh to the sunlit one. Self-shadowing as in roxorvic's Community Shaders fog branch
// (skyrim-community-shaders fluid-field/fog-v3, GroundFogCS.hlsl: exp(-1.1 x fog above / max(sun z, 0.35)), GPL-3.0,
// used with permission); here the depth toward the sun is marched across the column grid once per texel (kSunColsCS,
// 2D slice model 2026-11-17: the local column alone was 0.11 off the true value at a 5 degree sun, 3 taps toward the sun 0.04).
// Representative height of a step for the light: the middle of its part inside [0, top] (a step's own middle can lie
// above a thin layer it crosses whole; Codex design review 2026-11-17).
float SunRepHeight(float ha, float hb, float top)
{
	return 0.5 * (clamp(min(ha, hb), 0.0, top) + clamp(max(ha, hb), 0.0, top));
}

// Optical depth toward the sun at height h over the field texel under cuv, from SunCols (0, 1/3, 2/3, 1 of the cell's
// top `top`, linear between; above the top it fades out over another third). 0 without SunCols.
float SunTauField(float2 cuv, float h, float top)
{
	if (!(SunShadowP.w > 0.5) || !(top >= 1.0)) return 0.0;
	const float4 s = SunCols.SampleLevel(LinearClamp, cuv, 0);
	const float  f = max(h, 0.0) / top * 3.0;
	if (f >= 3.0) return s.w * saturate(4.0 - f);
	const float u = frac(f);
	if (f < 1.0) return lerp(s.x, s.y, u);
	if (f < 2.0) return lerp(s.y, s.z, u);
	return lerp(s.z, s.w, u);
}

// The brightness a step adds: its height fraction blended toward its sunlit share.
float SunBright(float heightFrac, float tauSun)
{
	return lerp(heightFrac, exp(-SunShadowP.x * max(tauSun, 0.0)), SunShadowP.y);
}

float SunFieldBright(float heightFrac, float2 cuv, float ha, float hb, float top)
{
	return SunBright(heightFrac, SunTauField(cuv, SunRepHeight(ha, hb, top), top));
}

// The far tiers have no column grid: the fog straight above, along the sun's slant (the local column only).
float SunTauVertical(float tauAbove)
{
	return tauAbove / max(SunDir.z, SunShadowP.z);
}

)" R"(
// View depth (along the camera's forward axis) of a point `rel` (relative to PosAdjust): the game splits its shadow
// cascades by it (CS's height fog does the same; Codex design review 2026-11-17: by distance the edges of the screen
// switched cascade earlier than the game). The forward axis is the ray through the screen's centre.
float ViewDepth(float3 rel)
{
	const float3 eye = EyeRel();
	float3 fwd;
	float  d;
	PixelRay(int2(DepthP.zw * 0.5), eye, fwd, d);
	return dot(rel - eye, fwd);
}

// The game's sun shadow at a point `rel` (relative to PosAdjust) at view depth `depth`: 1 lit, 0 in shadow; 1 when
// the map is not valid this frame, past the second cascade or outside the map. Five comparison taps (centre x 4
// and the four neighbours), as roxorvic's SceneSunVisibility (skyrim-community-shaders fluid-field/fog-v3,
// GroundFogCS.hlsl, GPL-3.0, used with permission) and Community Shaders' height fog, which read the same map.
float SceneSunVisibility(float3 rel, float depth)
{
	if (!(ShadowUse.x > 0.5) || !(depth < ShadowSplit.y)) return 1.0;
	const bool   far = depth > ShadowSplit.x;
	// ShadowMatrixMode (diagnosis, in game 2026-11-17 the shadows came out shifted): bit 0 multiplies the other way round,
	// bit 1 leaves the position relative to PosAdjust; 0 is Community Shaders' convention
	const int    mode = (int)ShadowUse.z;
	const float4 wp = float4(rel + ((mode & 2) ? float3(0.0, 0.0, 0.0) : PosAdjust.xyz), 1.0);
	const float3 ls = (mode & 1) ? mul(far ? ShadowProj1 : ShadowProj0, wp).xyz : mul(wp, far ? ShadowProj1 : ShadowProj0).xyz;
	if (any(ls.xy < 0.0) || any(ls.xy > 1.0)) return 1.0;
	const float slice = far ? ShadowSplit.w : ShadowSplit.z;
	uint w, h, n;
	SunShadowMap.GetDimensions(w, h, n);
	const float2 texel = 1.0 / float2(max(w, 1u), max(h, 1u));
	const float  cmp = ls.z - ShadowUse.y;
	float s = 4.0 * SunShadowMap.SampleCmpLevelZero(ShadowCmp, float3(ls.xy, slice), cmp);
	s += SunShadowMap.SampleCmpLevelZero(ShadowCmp, float3(ls.xy + float2(texel.x, 0.0), slice), cmp);
	s += SunShadowMap.SampleCmpLevelZero(ShadowCmp, float3(ls.xy - float2(texel.x, 0.0), slice), cmp);
	s += SunShadowMap.SampleCmpLevelZero(ShadowCmp, float3(ls.xy + float2(0.0, texel.y), slice), cmp);
	s += SunShadowMap.SampleCmpLevelZero(ShadowCmp, float3(ls.xy - float2(0.0, texel.y), slice), cmp);
	return s / 8.0;
}

// LocalLights (ini [Render] LocalLights = LightInfo.x, 0 = off): the game's nearest point lights (torches, fires, spells)
// lighting the fog round them. Each light's falloff f(d) = 1 / (1 + k d^2 / R^2), R = radius x LightInfo.z, k =
// kHaloCore: a small bright core and a round halo fading smoothly outward, as a street lamp in fog (the user's photo,
// 2026-11-17; k 64 since 2026-11-17, a steeper inside than 8), faded out past R to nothing at 3 R. LocalGlowFog below
// integrates the light it scatters toward the eye from the fog along the pixel's ray.
static const float kHaloCore = 64.0;
static const float kSceneShadowKeep = 0.45;   // brightness a fully shadowed spot of fog keeps (sky light), SceneShadow 1

// The brightness factor scene shadows give fog lying at `rel` (1 when SceneShadow, the map or the sun's reach is off).
float SceneShadowFactor(float3 rel)
{
	float f = 1.0;   // one return (an early one drew fxc X4000)
	[branch] if (GF_OUTDOOR_ONLY && ShadowUse.w > 0.0 && ShadowUse.x > 0.5 && SunShadowP.y > 0.0) {
		const float vis = SceneSunVisibility(rel, ViewDepth(rel));
		f = lerp(1.0, lerp(kSceneShadowKeep, 1.0, vis), saturate(SunShadowP.y * ShadowUse.w));
	}
	return f;
}

// The low layer's fluff extinction per unit FogP.x at world point a_w (its column a_col at a_cuv, a_ground and a_h already
// read, a_baseSigma = its mean density col.w W / (H / 70)): the same column as FluffLayerTau, the stretched profile x clumps
// under the moving top, the wisps over it; 0 from H x kFluffReachMax up. FogSigmaAt reads with FlowNoise; GlowSigmaAt uses
// LowFluffSigmaPlain so kGlowPS stays free of FlowGradient's 4-tap VelCols reads and NoiseCorr t18 (bit-for-bit equal when
// FlowNoise is 0).
float IndoorLowFluffSigma(float3 a_w, float2 a_cuv, IndoorTap a_tap, float4 a_col, float a_ground, float a_h, float a_baseSigma)
{
	float fluffS = 0.0;
	if (a_h < a_col.x * kIndoorFluffReachMax) {
		float2 vel, carry;
		IndoorSampleFlowFieldsFromTap(a_tap, a_cuv, vel, carry);
		const float  noise = IndoorFluffNoiseFlow(a_w, 0.0, a_cuv, vel, carry, saturate(a_h / max(a_col.x, 1.0)));
		const float  churnF = saturate(FluffChurn(vel) / kIndoorFluffLiftSpd);
		const float  puff = saturate(a_col.x / max(Fluff.z, 1.0));
		const float  top = clamp(a_col.x * (1.0 + kIndoorFluffBillow * puff * FluffBillow(noise, 0.0) + kIndoorFluffLift * churnF), 1.0, max(Box.y - a_ground, a_col.x));
		const float  body = a_h < top ? a_col.w * a_col.y / (top / kUnitsPerMetre) * ProfileDensity(a_h, top, FogP.y, BodyShape()) * IndoorFluffClumps(saturate(a_h / top), noise, churnF) : 0.0;
		const float  wTop = max(min(top * (1.0 + kIndoorFluffWispReach), a_col.x * kIndoorFluffReachMax), top + 1.0);
		float        w = 0.0;
		if (a_h >= top && a_h < wTop) {
			w = (kIndoorFluffWispDens * IndoorWispStrength()) * (puff + 1.2 * churnF) * saturate(noise * 4.0 - 2.5) * (1.0 - smoothstep(top, wTop, a_h));
			[branch] if (BodyShape() > 0.5) w *= smoothstep(top, lerp(top, wTop, 0.25), a_h);
		}
		fluffS = body + a_baseSigma * w;
	}
	return fluffS;
}

float LowFluffSigma(float3 a_w, float2 a_cuv, IndoorTap a_tap, float4 a_col, float a_ground, float a_h, float a_baseSigma)
{
	[branch] if (IsIndoor()) return IndoorLowFluffSigma(a_w, a_cuv, a_tap, a_col, a_ground, a_h, a_baseSigma);
	float fluffS = 0.0;
	if (a_h < a_col.x * kFluffReachMax) {
		const float2 vel = FluffVelocity(a_cuv);
		const float noise = FluffNoise(a_w, 0.0, a_cuv, vel, saturate(a_h / a_col.x));
		const float churnF = saturate(FluffChurn(vel) / kFluffLiftSpd);
		const float puff = saturate(a_col.x / max(Fluff.z, 1.0));
		// a point: step 0's spread share, 1 in play; under AutoBench "detail noise off" the detail is held at 0.5 here too,
		// and the march narrows its window by the same share (review 2026-11-28: 1.0 gave the glow another top there)
		const float top = FluffTopFromBillow(a_col.x, a_ground, FluffBillow(noise, 0.0), puff, churnF);
		const float body = a_h < top ? a_col.w * a_col.y / (top / kUnitsPerMetre) * ProfileDensity(a_h, top, FogP.y, BodyShape()) * FluffClumps(saturate(a_h / top), noise) : 0.0;
		fluffS = body + a_baseSigma * FluffWisp(a_h, top, FluffWispTop(top, a_col.x), noise, puff, churnF);
	}
	return fluffS;
}

float LowFluffSigmaPlain(float3 a_w, float2 a_cuv, IndoorTap a_tap, float4 a_col, float a_ground, float a_h, float a_baseSigma)
{
	[branch] if (IsIndoor()) return IndoorLowFluffSigma(a_w, a_cuv, a_tap, a_col, a_ground, a_h, a_baseSigma);
	float fluffS = 0.0;
	if (a_h < a_col.x * kFluffReachMax) {
		const float2 vel = FluffVelocityPlain(a_cuv);
		const float noise = FluffNoisePlain(a_w, 0.0);
		const float churnF = saturate(FluffChurn(vel) / kFluffLiftSpd);
		const float puff = saturate(a_col.x / max(Fluff.z, 1.0));
		const float top = FluffTopFromBillow(a_col.x, a_ground, FluffBillow(noise, 0.0), puff, churnF);
		const float body = a_h < top ? a_col.w * a_col.y / (top / kUnitsPerMetre) * ProfileDensity(a_h, top, FogP.y, BodyShape()) * FluffClumps(saturate(a_h / top), noise) : 0.0;
		fluffS = body + a_baseSigma * FluffWisp(a_h, top, FluffWispTop(top, a_col.x), noise, puff, churnF);
	}
	return fluffS;
}

// Extinction of the field fog per metre at world point a_w (both column layers, as LayerTau reads a level step); 0 where
// the columns do not reach or the ground is unknown.
float FogSigmaAt(float3 a_w)
{
	const float2 cuv = (a_w.xy - Field.xy) / Field.z;
	if (Field.w < 0.5 || any(cuv < 0.0) || any(cuv > 1.0)) return 0.0;
	float4    col;
	float2    up;
	IndoorTap tap;
	ReadColumnsPair(cuv, col, up, tap);
	if (col.w < (IsIndoor() ? 1e-4 : 0.05)) return 0.0;
	const float  ground = col.z / col.w;
	const float  h = a_w.z - ground;
	if (h < -1.0) return 0.0;   // under the ground
	float s = 0.0;
	if (col.x >= 1.0 && col.y > 0.0) {
		float4 gCol = col;
		[branch] if (DetailP.w > 0.0 && Fluff.x > 0.0) {
			float eH, eW;
			StylizedColParams(col.x, col.y, IsIndoor(), eH, eW);
			gCol.x = lerp(col.x, eH, Fluff.x);
			gCol.y = lerp(col.y, eW, Fluff.x);
		}
		const float baseSigma = gCol.w * gCol.y / (gCol.x / kUnitsPerMetre);
		const float plainS = baseSigma * ProfileDensity(h, gCol.x, FogP.y, BodyShape());
		[branch] if (Fluff.x > 0.0) {
			s += lerp(plainS, LowFluffSigma(a_w, cuv, tap, gCol, ground, h, baseSigma), Fluff.x);
		} else {
			s += plainS;
		}
	}
	const float upH = up.x / col.w;
	if (upH >= 1.0 && up.y > 0.0) s += up.y / (upH / kUnitsPerMetre) * ProfileDensity(h, upH, kUpperSteepness, 0.0);
	return FogP.x * s;
}

// The glow's extinction at world point a_w: the plain profile of both layers (two column reads), without the fluff's 3D
// noise and churn reads (three more per sample): the glow is a smooth halo, and the fluff body keeps the plain profile's
// mean. AutoBench 2026-11-21: the glow cost 4.5 ms of a 6.4-7.1 ms fog draw, about 24 texture reads per light and pixel.
// With the fluff, over the plain top the full read (FogSigmaAt: billows, wisps); over the top kGlowBlendBand of the plain
// column it goes from the plain read to the full one (smoothstep), so the halo has no step at the top (review of 52e5f0b,
// Neon: the plain read ended at col.x where the full one does not, a jump of 0.43 x the mean extinction with profile 0
// and 0.41 with profile 2, ProfileBodyCheck 2). Only samples in that band pay for the full read as well; the full read is
// the low layer's (LowFluffSigma on the column already read), the tall layer's plain read is the same in both. Without a
// low layer (col.x < 1 or no W) or under the ground there is no blend and no fluff read (review 2 of 52e5f0b).
static const float kGlowBlendBand = 0.25;

float GlowSigmaFromCol(float3 a_w, float2 a_cuv, IndoorTap a_tap, float4 a_col, float2 a_up, bool handActive)
{
	float s = 0.0;
	if (a_col.w >= (IsIndoor() ? 1e-4 : 0.05)) {
		const float ground = a_col.z / a_col.w;
		const float h = a_w.z - ground;
		[branch] if (h >= -1.0) {
			float4 gCol = a_col;
			[branch] if (DetailP.w > 0.0 && Fluff.x > 0.0 && gCol.x >= 1.0 && gCol.y > 0.0) {
				float eH, eW;
				StylizedColParams(gCol.x, gCol.y, IsIndoor(), eH, eW);
				gCol.x = lerp(gCol.x, eH, Fluff.x);
				gCol.y = lerp(gCol.y, eW, Fluff.x);
			}
			[branch] if (IsIndoor()) {
				if (gCol.x >= 1.0 && gCol.y > 0.0 && h < gCol.x * kIndoorFluffReachMax) {
					const float baseSigma = gCol.w * gCol.y / (gCol.x / kUnitsPerMetre);
					const float band = smoothstep(gCol.x * (1.0 - kGlowBlendBand), gCol.x, h);
					const float full = Fluff.x > 0.0 ? lerp(0.45, 1.0, band) : 0.0;
					const float plainS = baseSigma * ProfileDensity(h, gCol.x, FogP.y, BodyShape());
					float       low = plainS;
					[branch] if (full > 0.0) {
						const float f = lerp(plainS, IndoorLowFluffSigma(a_w, a_cuv, a_tap, gCol, ground, h, baseSigma), Fluff.x);
						low = full >= 1.0 ? f : lerp(plainS, f, full);
					}
					s += low;
				}
			} else if (gCol.x >= 1.0 && gCol.y > 0.0 && h < gCol.x * kFluffReachMax) {
				const float baseSigma = gCol.w * gCol.y / (gCol.x / kUnitsPerMetre);
				// 0 under the band, 1 from the plain top up (smoothstep's own ends; col.x >= 1, so the band is not empty)
				const float full = Fluff.x > 0.0 ? smoothstep(gCol.x * (1.0 - kGlowBlendBand), gCol.x, h) : 0.0;
				const float plainS = baseSigma * ProfileDensity(h, gCol.x, FogP.y, BodyShape());
				float       low = plainS;
				// over the plain top the fluff still has fog (its billows, wisps): the low layer's plain fluff read
				// (without FlowNoise so kGlowPS stays light; bit-for-bit equal to FogSigmaAt when FlowNoise is 0);
				// under it, in the band, the blend
				[branch] if (full > 0.0) {
					const float f = lerp(plainS, LowFluffSigmaPlain(a_w, a_cuv, a_tap, gCol, ground, h, baseSigma), Fluff.x);
					low = full >= 1.0 ? f : lerp(plainS, f, full);
				}
				s += low;
			}
			const float upH = a_up.x / a_col.w;
			float upper = 0.0;
			if (upH >= 1.0 && a_up.y > 0.0) upper = a_up.y / (upH / kUnitsPerMetre) * ProfileDensity(h, upH, kUpperSteepness, 0.0);
			[branch] if (handActive) {
				float cut, rim;
				float3 warp;
				EvalHandPoint(a_w, cut, rim, warp);
				s *= HandLowKeep(cut, rim, h, h, gCol.x);
				upper *= 1.0 - cut * 0.90;
			}
			s += upper;
		}
	}
	return FogP.x * s;
}

float GlowSigmaAt(float3 a_w, bool handActive)
{
	const float2 cuv = (a_w.xy - Field.xy) / Field.z;
	float        s = 0.0;
	[branch] if (Field.w >= 0.5 && all(cuv >= 0.0) && all(cuv <= 1.0)) {
		float4    col;
		float2    up;
		IndoorTap tap;
		ReadColumnsPair(cuv, col, up, tap);
		s = GlowSigmaFromCol(a_w, cuv, tap, col, up, handActive);
	}
	return s;
}

// Offline profile probes sample density without a camera ray or hand-culling state.
float GlowSigmaAt(float3 a_w)
{
	return GlowSigmaAt(a_w, false);
}
)" R"(

// LocalLights in the fog that is there (in game 2026-11-20, the user's video and point: a spell held at the hand turned
// the whole fog its colour, as each light was weighted by the fog at its own height and its halo spread along the whole
// ray, wherever the fog on that ray was). Single scattering along the ray: G = integral of sigma(s) T(s) f(s) ds, f the
// halo's falloff (f = A / (a^2 + (s - tc)^2), A = R^2 / kHaloCore, a^2 = A + h^2, faded past R to 0 at 3 R),
// sigma the field fog's extinction where the ray is (FogSigmaAt; 0 inside a projectile tunnel, its edge noise's wisps
// included: a known limit), T the fog in front.
// With s = tc + a tan(theta), f ds = (A / a) d(theta): kGlowSamples midpoints in equal steps of theta over the part of
// the ray inside the fog's height band (the march box, Box.x to Box.y) read sigma where the halo's weight is, its core
// and its tails alike (one read at the nearest point missed a lamp's light on the fog under it and over-counted rays
// ending in dense fog: Codex review 2026-11-20; over the whole ray the samples crowded the core and missed a thin band
// near the ray's end: 19 % off a fine sum, offline check 2026-11-20). The band is narrowed per light to the ground and
// fog top read at the light and at the ray's point nearest it (a hillside's band runs thousands of units; reviewer
// 2026-11-20). T(s) = (1 - aF)^((s - tA) / span), the pixel's field fog spread evenly over the march's part of the ray
// (tA to the band's end or the march's reach Box.z; spread over the scene distance a sky pixel's fog hid nothing:
// reviewer 2026-11-20); uneven fog in front is not recovered. Lights wider than kGlowRefR give their glow over a wider
// region but no brighter (x kGlowRefR / R): the game's large fill lights would otherwise outshine torches by their radius
// (reviewer 2026-11-20); kLocalGlowGain was calibrated at R = kGlowRefR. A light over the fog lights the fog top under it; thin fog glows faintly; a ray far from every light gets
// nothing. Not scattering: the far layer, far pools and height fog. Added as light in CompositeOut.
// kLocalGlowGain: the old peak for a torch on the ground in the default fog at alpha 0.5 (offline check INFO line).
static const int   kGlowSamples = 4;
static const float kLocalGlowGain = 0.37;   // 0.2 gave 0.185 against the old 0.345 (2026-11-20)
static const float kLocalGlowCap = 16.0;   // most the glow's luminance over the pixel's alpha (a nearly clear pixel cannot become a lamp)

// 1 if the ray's point at a_t lies inside a projectile tunnel (gTube from this ray's TubeSetup), else 0.
float InTubeAt(float a_t)
{
	[loop] for (int i = 0; i < gTubeN; ++i) {
		if (a_t >= gTube[i].x && a_t <= gTube[i].y) return 1.0;
	}
	return 0.0;
}

static const float kGlowRefR = 300.0;   // units: lights up to this radius glow by their size, wider ones no brighter

float3 LocalGlowFog(float3 eye, float3 dir, float dist, float aF)
{
	// one return (early ones drew fxc X4000 in every composite)
	float3     sum = float3(0.0, 0.0, 0.0);
	const bool fogOnRay = aF > 1e-3 && Field.w >= 0.5 && LightInfo.y > 0.0;   // no field fog on the ray: no glow
	const int  n = fogOnRay ? min((int)LightInfo.x, 16) : 0;
	const float  end = min(dist, 1e6);
	const float3 origin = PosAdjust.xyz + eye;
	// the part of the ray inside the fog's height band (the march box)
	float tA = 0.0, tB = end;
	if (abs(dir.z) > 1e-6) {
		const float t0 = (Box.x - origin.z) / dir.z, t1 = (Box.y - origin.z) / dir.z;
		tA = max(tA, min(t0, t1));
		tB = min(tB, max(t0, t1));
	} else if (origin.z < Box.x || origin.z > Box.y) {
		tB = -1.0;
	}
	const int   lights = tB > tA ? n : 0;
	const float logClear = log(max(1.0 - aF, 1e-4));                 // ln T over the march's part of the ray
	const float span = max(min(tB, tA + Box.z) - tA, 1.0);
	bool tubesSet = false;
	bool handActive = false;
	[loop] for (int i = 0; i < lights; ++i) {
		const float  R = max(LightPos[i].w * LightInfo.z, 1.0);
		const float3 d = LightPos[i].xyz - eye;
		const float  tc = dot(d, dir);
		const float  h2 = max(dot(d, d) - tc * tc, 0.0);
		if (h2 >= 9.0 * R * R) continue;   // the fade is 0 from 3 R
		// narrow the band to the ground under the light (CPU, LightCol.w; -1e9 when unknown) up to the fog's highest top over
		// it (Fluff2.w), R more each way for slopes up to 1:1 within the halo's main reach (Codex 2026-11-21: on a hillside
		// fog above or below the light's own ground fell out): no texture read per pixel (two per light and pixel before)
		float tLo = tA, tHi = tB;
		if (LightCol[i].w > -1e8 && abs(dir.z) > 1e-6) {
			const float zLo = LightCol[i].w - R - 1.0, zHi = LightCol[i].w + Fluff2.w + R + 1.0;
			const float u0 = (zLo - origin.z) / dir.z, u1 = (zHi - origin.z) / dir.z;
			tLo = max(tLo, min(u0, u1));
			tHi = min(tHi, max(u0, u1));
			if (!(tHi > tLo)) continue;
		}
		[branch] if (!tubesSet) {   // tunnel mode: no fog, no glow inside the tubes (set once, when a light first reaches)
			tubesSet = true;
			gTubeN = 0;
			if (Misc.y > 0.5) TubeSetup(origin, dir);
			// Both full-res and kGlowPS initialize their own ray state; no dependency on MarchPixel.
			[branch] if (HandP.x > 0.0 && HandP.y > 0.5) {
				HandSetup(origin, dir, tA, tB);
				handActive = gHandMask != 0u;
			}
		}
		const float A = R * R / kHaloCore;
		const float aa = sqrt(A + h2);
		const float th0 = atan((tLo - tc) / aa);
		const float th1 = atan((tHi - tc) / aa);
		const float dth = (th1 - th0) / kGlowSamples;
		float       acc = 0.0;
		[loop] for (int j = 0; j < kGlowSamples; ++j) {
			const float  t = tc + aa * tan(th0 + (j + 0.5) * dth);
			const float3 sampleW = origin + dir * t;
			float        sigma = 0.0;
			bool sampleNearHand = false;
			[branch] if (handActive) sampleNearHand = t >= gHandLo && t <= gHandHi;
			[branch] if (IsIndoor()) {
				const float2 scuv = (sampleW.xy - Field.xy) / Field.z;
				if (all(scuv >= 0.0) && all(scuv <= 1.0)) {
					float rFade = 1.0;
					[branch] if (IndoorP.z > 0.5) {
						const float  texel = Field.z / max(IndoorP.y, 1.0);
						const float3 lxyz = PosAdjust.xyz + LightPos[i].xyz;
						const float  glowR = 3.0 * max(LightInfo.z, 0.25) * max(LightPos[i].w, 1.0);
						const float  dLen = length(sampleW.xy - lxyz.xy);
						const float  zDist = abs(sampleW.z - lxyz.z);
						const float  zFade = 1.0 - smoothstep(max(0.85 * R, 90.0), max(1.65 * R, 170.0), zDist);
						rFade = (1.0 - smoothstep(max(glowR - texel, 0.0), glowR, dLen)) * zFade;
					}
					[branch] if (rFade > 1e-4) {
						bool   maySee = true;
						float4 maskBits = float4(1.0, 1.0, 1.0, 1.0);
						[branch] if (IndoorP.z > 0.5) {
							const uint bit = (uint)i;
							const int  n = max((int)IndoorP.y, 1);
							if (!IndoorSideBitsOn()) {
								const uint m0 = IndoorLightMask.Load(int3(IndoorCoord(scuv), 0));
								const uint b0 = (m0 >> bit) & 1u;
								maySee = b0 != 0u;
								maskBits = float4(b0 != 0u ? 1.0 : 0.0, 0.0, 0.0, 0.0);
							} else {
								const float2 p = scuv * (float)n - 0.5;
								const int2   b0 = int2(floor(p));
								const int    x0 = clamp(b0.x, 0, n - 1);
								const int    x1 = clamp(b0.x + 1, 0, n - 1);
								const int    y0 = clamp(b0.y, 0, n - 1);
								const int    y1 = clamp(b0.y + 1, 0, n - 1);
								const uint   m0 = IndoorLightMask.Load(int3(x0, y0, 0));
								const uint   m1 = IndoorLightMask.Load(int3(x1, y0, 0));
								const uint   m2 = IndoorLightMask.Load(int3(x0, y1, 0));
								const uint   m3 = IndoorLightMask.Load(int3(x1, y1, 0));
								maySee = (((m0 | m1 | m2 | m3) >> bit) & 1u) != 0u;
								maskBits = float4(
									(((m0 >> bit) & 1u) != 0u) ? 1.0 : 0.0,
									(((m1 >> bit) & 1u) != 0u) ? 1.0 : 0.0,
									(((m2 >> bit) & 1u) != 0u) ? 1.0 : 0.0,
									(((m3 >> bit) & 1u) != 0u) ? 1.0 : 0.0);
							}
						}
						[branch] if (maySee) {
							const IndoorTap tap = SampleIndoorTap(scuv);
							if (tap.col.w >= 1e-4) {
								float vis = rFade;
								[branch] if (IndoorP.z > 0.5) {
									vis = (dot(tap.passW, maskBits) / max(tap.wFloor, 1e-6)) * rFade;
								}
								[branch] if (vis > 1e-4) {
									const float2 up = IndoorUpperOn() ? SampleIndoorUpper(tap) : float2(0.0, 0.0);
									sigma = vis * GlowSigmaFromCol(sampleW, scuv, tap, tap.col, up, sampleNearHand) * (1.0 - InTubeAt(t));
								}
							}
						}
					}
				}
			} else {
				sigma = GlowSigmaAt(sampleW, sampleNearHand) * (1.0 - InTubeAt(t));
			}
			acc += sigma * exp(logClear * saturate((t - tA) / span));
		}
		const float fade = 1.0 - smoothstep(R, 3.0 * R, sqrt(h2));
		sum += LightCol[i].rgb * (fade * min(1.0, kGlowRefR / R) * (A / aa) * dth * acc / kUnitsPerMetre);
	}
	return sum * LightInfo.y * kLocalGlowGain;
}
)" R"(
// Round 5 (grasscover/gates.md sections 9, 9a, 9b; HatchRepro "sink" only, the plugin never defines these): with
// GROUNDFOG_SINK 1 (row S, "sink") or 2 (row V, "drop") the march below is renamed MarchPixelPlain and MarchPixel becomes
// the wrapper after it. Row V moves the march's end point: its PixelRay call reads the lowered point while gDropOn is set.
#ifndef GROUNDFOG_SINK
#define GROUNDFOG_SINK 0
#endif
#ifndef GROUNDFOG_SINK_DIAG
#define GROUNDFOG_SINK_DIAG 0
#endif
#ifndef GROUNDFOG_SINK_W0
#define GROUNDFOG_SINK_W0 0
#endif
#ifndef GROUNDFOG_SINK_GSHIFT
#define GROUNDFOG_SINK_GSHIFT 0.0
#endif
#if GROUNDFOG_SINK
#define MarchPixel MarchPixelPlain
#endif
#if GROUNDFOG_SINK == 2
static bool   gDropOn = false;
static float3 gDropSeg = float3(0.0, 0.0, 0.0);   // the lowered end point from the eye
void SinkPixelRay(int2 px, float3 eye, out float3 dir, out float sceneDist)
{
	PixelRay(px, eye, dir, sceneDist);
	if (gDropOn) {
		sceneDist = length(gDropSeg);
		dir = gDropSeg / max(sceneDist, 1e-3);
	}
}
#define PixelRay SinkPixelRay
#endif

)" R"(
// Returns fog, brightness, mean fog distance, scene distance.
float4 MarchPixel(int2 px, float2 noisePos, int steps)
{
	const float3 eye = EyeRel();
	float3 dir;
	float  sceneDist;
	PixelRay(px, eye, dir, sceneDist);
	const float maxDist = min(sceneDist, Box.z);

	// Clip the ray to where the fog can be. First the box: horizontal = column texture square, vertical = [lowest
	// ground, highest top].
	const float3 boxMin = float3(Field.xy, Box.x) - PosAdjust.xyz - eye;
	const float3 boxMax = float3(Field.xy + Field.z, Box.y) - PosAdjust.xyz - eye;
	const float3 inv = 1.0 / (abs(dir) > 1e-6 ? dir : 1e-6);
	const float3 t0 = boxMin * inv;
	const float3 t1 = boxMax * inv;
	float tEnter = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
	float tExit = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), maxDist));
	// And to the round fade's outer circle (CSColumn: no fog from r = 0.95 of the half side = 0.475 x Field.z from the
	// field's centre), so the steps are spent where the fog is: from the centre the longest level stretch is 0.475 x
	// Field.z whatever the direction, where the square gave 0.5 to 0.707 x. A ray that misses the circle is not marched.
	// (The sampler's linear filter leaves a trace of the last texels inside the circle up to one texel beyond it: under
	// 0.1 % of the layer at 384 texels, cut here.) GROUNDFOG_NO_FADE_CLIP: the offline check's comparison only.
#ifndef GROUNDFOG_NO_FADE_CLIP
	{
		const float2 oc = PosAdjust.xy + eye.xy - (Field.xy + 0.5 * Field.z);   // the eye from the field's centre
		const float  R = 0.475 * Field.z;
		const float  qa = dot(dir.xy, dir.xy);
		const float  qc = dot(oc, oc) - R * R;
		if (qa > 1e-8) {
			const float qb = dot(oc, dir.xy);
			const float disc = qb * qb - qa * qc;
			if (!(disc > 0.0)) return float4(0.0, 0.0, 0.0, sceneDist);
			const float root = sqrt(disc);
			tEnter = max(tEnter, (-qb - root) / qa);
			tExit = min(tExit, (-qb + root) / qa);
		} else if (!(qc < 0.0)) {   // straight up or down outside the circle
			return float4(0.0, 0.0, 0.0, sceneDist);
		}
	}
#endif
	if (Field.w < 0.5 || tExit <= tEnter) {
		return float4(0.0, 0.0, 0.0, sceneDist);
	}

	// Each step reads the column once (at a jittered point) and integrates the height profile exactly over the
	// step's height span, so a thin layer is caught even when one step is longer than the layer is tall (the box
	// spans the whole terrain height range). Nearly level steps fall back to the midpoint rule.
	const float  flatStep = (tExit - tEnter) / steps;
	const float  jitter = MarchJitter(noisePos);
	const float  a = FogP.y;
	const float  shape = BodyShape();
	const float3 origin = PosAdjust.xyz + eye;
	const bool   fluffOn = Fluff.x > 0.0;
	const bool   skyShadeOn = GF_OUTDOOR_ONLY && Fluff.y > 0.0;
	const bool   cascadeOn = CascadeP.x > 0.0;
	float transmit = 1.0;
	float sumWeight = 0.0;
	float sumBright = 0.0;
	float sumDist = 0.0;
	TubeSetup(origin, dir);   // tunnel mode: this ray's intervals inside the tubes
	HandSetup(origin, dir, tEnter, tExit);   // sub-texel 3D hand/forearm/blade parting capsules
	[loop] for (int s = 0; s < steps; ++s) {
		float ta, tb;
		if (fluffOn) {
			// Near-weighted step spacing so 3D clumps & wisps near the player stay well below the noise lattice size.
			const float u0 = (float)s / steps;
			const float u1 = (float)(s + 1) / steps;
			ta = lerp(tEnter, tExit, lerp(u0, u0 * u0, 0.75));
			tb = lerp(tEnter, tExit, lerp(u1, u1 * u1, 0.75));
		} else {
			ta = tEnter + s * flatStep;
			tb = ta + flatStep;
		}
		const float  stepLen = tb - ta;
		const float  dz = dir.z * stepLen;
		const float  t = ta + jitter * stepLen;
		const float3 world = origin + dir * t;
		const float2 cuv = (world.xy - Field.xy) / Field.z;
		float4       col;
		float2       up;
		IndoorTap    tap;
		ReadColumnsPair(cuv, col, up, tap);
		float4 cas = float4(0.0, 0.0, 0.0, 0.0);
		[branch] if (cascadeOn) {
			cas = IsIndoor() ? SampleIndoorCascade(tap) : CascadeCols.SampleLevel(LinearClamp, cuv, 0);
		}
		const bool hasCol = col.w >= (IsIndoor() ? 1e-4 : 0.05);
		const bool hasCas = cascadeOn && cas.z > 1e-4;
		if (!hasCol && !hasCas) continue;
		const float ground = hasCol ? (col.z / col.w) : (cas.y / max(cas.z, 1e-5));
		const float ha = origin.z + dir.z * ta - ground;
		const float hb = ha + dz;
		const float h = world.z - ground;
		// Low layer and tall layer marched as two columns over the same ground, their optical depths added.
		const bool stepNearHand = (gHandMask != 0u && tb > gHandLo && ta < gHandHi);
		float  handCut = 0.0;
		float  handRim = 0.0;
		float3 handWarp = float3(0.0, 0.0, 0.0);
		[branch] if (stepNearHand && hasCol && col.x >= 1.0 && col.y > 0.0) {
			// Pre-warp/rim only: never use the conservative fluff reach to cut density.
			float warpTop = col.x, warpW = col.y;
			if (fluffOn) StylizedColParams(col.x, col.y, IsIndoor(), warpTop, warpW);
			EvalHandBand(origin, dir, ta, tb, ha, hb, 0.0, warpTop, handCut, handRim, handWarp);
		}
		float       lowTop = hasCol ? col.x : 1.0;
		float       billowTop = lowTop;   // BillowShade: the fluff top without the churn lift
		float       tauLow = 0.0;
		float       detailRim = 0.0;
		float       upH = 0.0;
		float       tauUp = 0.0;
		if (hasCol) {
			if (fluffOn) {
				float       wispT, bodyPlain;
				float       tauB = FluffLayerTau(world, cuv, tap, ground, ha, hb, h, col.x, col.y, col.w, stepLen, dz, handWarp, handRim, lowTop, wispT, bodyPlain, billowTop, detailRim);
				[branch] if (gTubeN > 0) {
					// the body cut by its own (stretched) profile, matching StylizedMix effH/effW/cap blend when active
					float tEffH, tEffW;
					StylizedColParams(col.x, col.y, IsIndoor(), tEffH, tEffW);
					const float tBase = saturate(DetailP.w);
					if (bodyPlain > 1e-6) {
						float cutB;
						if (tBase > 0.0) {
							const float cOrig = TubeCut(bodyPlain, ta, tb, ha, hb, lowTop, tEffW, col.w, a, stepLen, shape);
							const float cCap = TubeCut(bodyPlain, ta, tb, ha, hb, lowTop, tEffW, col.w, lerp(a, 0.35, tBase), stepLen, 0.0);
							cutB = lerp(cOrig, cCap, tBase);
						} else {
							cutB = TubeCut(bodyPlain, ta, tb, ha, hb, lowTop, col.y, col.w, a, stepLen, shape);
						}
						tauB *= 1.0 - saturate(cutB / bodyPlain);
					}
					// the share of the wisps' own part of the step (their height band as a span of t) inside the tubes
					const float wTopB = IsIndoor() ? max(min(lowTop * (1.0 + kIndoorFluffWispReach), tEffH * kIndoorFluffReachMax), lowTop + 1.0) : FluffWispTop(lowTop, tEffH);
					float       wa = ta, wb = tb;
					if (abs(hb - ha) > 1e-3) {
						const float f0 = saturate((lowTop - ha) / (hb - ha)), f1 = saturate((wTopB - ha) / (hb - ha));
						wa = ta + min(f0, f1) * (tb - ta);
						wb = ta + max(f0, f1) * (tb - ta);
					}
					wispT *= 1.0 - TubeLenShare(wa, max(wb, wa + 1e-3));
				}
				[branch] if (stepNearHand) {
					float cut, rim;
					float3 warp;
					if (tauB > 0.0) {
						EvalHandBand(origin, dir, ta, tb, ha, hb, 0.0, lowTop, cut, rim, warp);
						tauB *= HandLowKeep(cut, rim, ha, hb, lowTop);
					}
					if (wispT > 0.0) {
						float effH, effW;
						StylizedColParams(col.x, col.y, IsIndoor(), effH, effW);
						const float wTop = IsIndoor() ? max(min(lowTop * (1.0 + kIndoorFluffWispReach), effH * kIndoorFluffReachMax), lowTop + 1.0) : FluffWispTop(lowTop, effH);
						EvalHandBand(origin, dir, ta, tb, ha, hb, lowTop, wTop, cut, rim, warp);
						wispT *= HandLowKeep(cut, rim, ha, hb, lowTop);
					}
				}
				const float tauF = tauB + wispT;
				if (Fluff.x < 1.0) {
					float tauP = LayerTau(ha, hb, h, col.x, col.y, col.w, a, stepLen, dz, shape);
					tauP -= TubeCut(tauP, ta, tb, ha, hb, col.x, col.y, col.w, a, stepLen, shape);
					[branch] if (stepNearHand && tauP > 0.0) {
						float cut, rim;
						float3 warp;
						EvalHandBand(origin, dir, ta, tb, ha, hb, 0.0, col.x, cut, rim, warp);
						tauP *= HandLowKeep(cut, rim, ha, hb, col.x);
					}
					tauLow = lerp(tauP, tauF, Fluff.x);
				} else {
					tauLow = tauF;
				}
			} else {
				tauLow = LayerTau(ha, hb, h, col.x, col.y, col.w, a, stepLen, dz, shape);
				tauLow -= TubeCut(tauLow, ta, tb, ha, hb, col.x, col.y, col.w, a, stepLen, shape);
				[branch] if (stepNearHand && tauLow > 0.0) {
					// No fluff: the pre-warp evaluation already used exactly [0, col.x].
					tauLow *= HandLowKeep(handCut, handRim, ha, hb, col.x);
				}
				if (handRim > 0.0) detailRim = 0.14 * handRim;
			}
			upH = up.x / col.w;   // H was stored x known, as the ground
			tauUp = LayerTau(ha, hb, h, upH, up.y, 1.0, kUpperSteepness, stepLen, dz, 0.0);
			tauUp -= TubeCut(tauUp, ta, tb, ha, hb, upH, up.y, 1.0, kUpperSteepness, stepLen, 0.0);
			if (stepNearHand && tauUp > 0.0 && upH >= 1.0) {
				float uCut, uRim;
				float3 uWarp;
				EvalHandBand(origin, dir, ta, tb, ha, hb, 0.0, upH, uCut, uRim, uWarp);
				if (uCut > 0.0) tauUp *= (1.0 - uCut * 0.90);
			}
		}
		float brightCas = 0.7;
		float tauCas = 0.0;
		[branch] if (hasCas) {
			const float za = origin.z + dir.z * ta;
			tauCas = CascadeLayerTau(world, cas, za, za + dz, stepLen, dz, brightCas);
			const float cTop = cas.x / cas.z;
			const float cBot = cas.y / cas.z;
			[branch] if (gTubeN > 0 && tauCas > 0.0) {
				tauCas -= CascadeTubeCut(tauCas, ta, tb, za, za + dz, cBot, cTop);
			}
			if (stepNearHand && tauCas > 0.0) {
				float cCut, cRim;
				float3 cWarp;
				EvalHandBand(origin, dir, ta, tb, za, za + dz, cBot, cTop, cCut, cRim, cWarp);
				if (cCut > 0.0) tauCas *= (1.0 - cCut * 0.90);
			}
		}
		const float tau = tauLow + tauUp + tauCas;
		if (tau <= 0.0) continue;
		// Brightness = height fraction h / H in each layer (0 at the ground, 1 at its top); ColorLow and ColorHigh set the range.
		const float brightLow = clamp(0.5 * (ha + hb), 0.0, max(lowTop, 1.0)) / max(lowTop, 1.0);
		const float brightUp = clamp(0.5 * (ha + hb), 0.0, max(upH, 1.0)) / max(upH, 1.0);
		float       baseBright = (tauLow * brightLow + tauUp * brightUp + tauCas * brightCas) / tau;
		float       skyShade = 1.0;
		[branch] if (skyShadeOn && hasCol) {
			// Sky self-shadowing using undisturbed (settled) depth so wakes stay shaded like surrounding fog (roxorvic 4c).
			const float fluffStyle = (fluffOn && DetailP.w > 0.0) ? Fluff.x : 0.0;
			const float sBase = fluffStyle > 0.0 ? saturate(DetailP.w) : 0.0;
			float       skyColH = col.x;
			const float settled = SettledRatio(cuv);
			float       wSettled = col.y * settled;
			if (fluffStyle > 0.0) {
				float eH, eW;
				StylizedColParams(col.x, col.y, IsIndoor(), eH, eW);
				skyColH = lerp(col.x, eH, fluffStyle);
				wSettled = lerp(wSettled, eW * settled, fluffStyle);
			}
			const float hRep = SunRepHeight(ha, hb, max(skyColH, upH));
			float       tauAbove = 0.0;
			if (skyColH >= 1.0 && wSettled > 0.0) {
				float lowSpan = ProfileSpan(hRep, skyColH, skyColH, a, shape);
				if (sBase > 0.0) {
					const float capSpan = ProfileSpan(hRep, skyColH, skyColH, lerp(a, 0.35, sBase), 0.0);
					lowSpan = lerp(lowSpan, capSpan, sBase * fluffStyle);
				}
				tauAbove += FogP.x * col.w * wSettled * lowSpan;
			}
			if (upH >= 1.0 && up.y > 0.0) tauAbove += FogP.x * up.y * ProfileSpan(hRep, upH, upH, kUpperSteepness, 0.0);
			[branch] if (Flow2.w > 0.0 && Fluff.x > 0.0 && skyColH >= 1.0 && wSettled > 0.0) {
				const float hBillow = clamp(0.5 * (ha + hb), 0.0, lowTop);
				[branch] if (shape > 0.5) {
					tauAbove += Flow2.w * Fluff.x * FogP.x * col.w * wSettled * BillowShadeSpan(hBillow, billowTop, skyColH, a, shape);
				} else {
					tauAbove += Flow2.w * Fluff.x * FogP.x * col.w * wSettled * max(billowTop - max(hBillow, skyColH), 0.0) / skyColH;
				}
			}
			skyShade = exp(-Fluff.y * (sBase > 0.0 ? lerp(1.0, 0.45, sBase * fluffStyle) : 1.0) * tauAbove);
			baseBright = (tauLow + tauUp) > 0.0 ? ((tauLow + tauUp) * skyShade + tauCas * brightCas) / tau : brightCas;
		}
		if (detailRim != 0.0) {
			baseBright = clamp(baseBright + detailRim * (tauLow / tau), 0.0, IsIndoor() ? 1.0 : (DetailP.w > 0.0 ? 1.38 : 1.25));
		}
		const float stepTransmit = exp(-tau);
		const float absorbed = transmit * (1.0 - stepTransmit);
		sumWeight += absorbed;
		[branch] if (GF_OUTDOOR_ONLY && SunShadowP.x > 0.0 && hasCol) {
			const float sunB = SunFieldBright(baseBright, cuv, ha, hb, max(col.x, upH));
			sumBright += absorbed * sunB;   // with SkySelfShade, baseBright (the unlit share) is already the sky shade: not again
			                                  // (it was x lerp(0.6, 1, skyShade) as well: twice; reviewer 2026-11-21)
		} else {
			sumBright += absorbed * baseBright;   // brighter toward each layer's top (or sky-shaded depths)
		}
		sumDist += absorbed * t;
		transmit *= stepTransmit;
		// The rest of the ray is behind fog that already hides all but kStopTransmit of it: stop (2026-11-21; the march
		// model, at 2 %, put 0-8 % of the steps there in thin fog, up to 38 % in dense fog). AutoBench "early stop off" = Tune2.w bit 2.
		// The fog value stays a real transmittance (LocalGlowFog takes log(1 - fog), CoverTap and the sink multiply it on:
		// a remap to 1 squared it there, Codex 2026-11-21): the part not marched is taken to be as dense as the part
		// marched, the same even spread LocalGlowFog assumes, so the value only moves between 1 - kStopTransmit and 1.
		if (transmit < kStopTransmit && !(fmod(floor(Tune2.w * 0.5), 2.0) > 0.5)) {
			// what the part not marched absorbs is counted at the mean brightness so far and at the distance an even fog
			// of the marched part's density puts it (one mean free path past the stop, held inside the march), so the fog
			// distance does not jump nearer where a ray stops (the offline check: 7.5 % nearer without this)
			const float tLeft = pow(transmit, (tExit - tEnter) / max(tb - tEnter, 1e-3));
			const float rest = transmit - tLeft;
			const float freePath = (tb - tEnter) / max(-log(max(transmit, 1e-6)), 1.0);
			sumBright += rest * (sumBright / max(sumWeight, 1e-6));
			sumDist += rest * min(tb + freePath, tExit);
			sumWeight += rest;
			transmit = tLeft;
			break;
		}
	}
	float fog = 1.0 - transmit;
	if (IsIndoor()) {
		// Cap first, then multiply by 0.3s fade so dark rooms fade smoothly over the full 300 ms instead of saturating early (GPT review #5)
		fog = min(fog, saturate(Body.w)) * saturate(IndoorP.w);
	}
	float       bright = sumWeight > 1e-5 ? sumBright / sumWeight : 0.0;
	const float meanDist = sumWeight > 1e-5 ? sumDist / sumWeight : sceneDist;
	// Scene shadows ([Render] SceneShadow = ShadowUse.w, 0 = off; A1, 2026-11-21): trees, terrain and actors shading the
	// fog, read from the game's own sun shadow map once per pixel where the pixel's fog lies (its absorption-weighted
	// mean distance), not per step (24 x the taps). In full shadow the brightness keeps kSceneShadowKeep (the sky still
	// lights it: roxorvic's fog-v3 lets a shadow hide only part of the sky light, SHADOW_SKY), by the sun's reach on the
	// layer (SunShadowP.y: none at night).
	[branch] if (fog > 1e-3) bright *= SceneShadowFactor(eye + dir * meanDist);
	return float4(fog, bright, meanDist, sceneDist);
}
)" R"(
#if GROUNDFOG_SINK
#undef MarchPixel
#if GROUNDFOG_SINK == 2
#undef PixelRay
#endif
// Round 5 rows S and V (gates.md 9, 9a, 9b). Branches by the scene point's height h over the column ground: sky, unknown
// ground, h < 0, 0 <= h < kSinkEps (ground-like: the ray already ends on the ground) and h >= kSinkH1 keep the march as it
// is; for kSinkEps <= h < kSinkH1 the share is w = 1 - smoothstep(kSinkH0, kSinkH1, h).
// S (GROUNDFOG_SINK 1): the ray is continued from the scene point to the ground behind it (GrassCover's continuation, kCoverPS
// CoverMarch, copied here with a hit flag: the step where the height over the ground reaches 0, with the column ground known
// at every step end, inside the field); with a hit the march is combined once with the continuation as CoverTap does and
// blended by w (fog linear, brightness and fog distance alpha-weighted); without a hit the march stays.
// V (GROUNDFOG_SINK 2): the march's end point is the scene point lowered vertically by w h, the ray eye -> lowered point is
// marched once. Both keep the pixel's own scene distance (w) for the 15 % match.
// The helpers repeat CoverGround / CoverDescent under their own names (GROUNDFOG_COVER_CONST is not in every pass).
// GROUNDFOG_SINK_GSHIFT (rows S+e, S-e) shifts the column ground the sink reads; GROUNDFOG_SINK_W0 forces w to 0 (mutation).
static const float kSinkH0 = 56.0;          // units over the column ground: all of the share up to here (0.8 m) ...
static const float kSinkH1 = 84.0;          // ... none from here (1.2 m)
static const float kSinkEps = 4.0;          // ground-like below this (kCoverEps)
static const int   kSinkSteps = 8;          // as kCoverSteps
static const float kSinkMaxExtra = 4096.0;  // as kCoverMaxExtra
static const float kSinkGrad = 32.0;        // as kCoverGrad
static float4 gSinkInfo = float4(0.0, 0.0, 0.0, 0.0);   // diagnostics: x = 1 hit, 2 no hit, 3 dropped, 0 unchanged; y = w; z = h

// The column ground at world xy as the sink reads it; false outside the field square or where it is unknown.
bool SinkGround(float2 xy, out float a_ground)
{
	const float2 uv = (xy - Field.xy) / Field.z;
	a_ground = 0.0;
	if (any(uv < 0.0) || any(uv > 1.0)) return false;
	const float4 col = Columns.SampleLevel(LinearClamp, uv, 0);
	if (col.w < 0.05) return false;
	a_ground = col.z / col.w + GROUNDFOG_SINK_GSHIFT;
	return true;
}

float4 MarchPixel(int2 px, float2 noisePos, int steps)
{
	gSinkInfo = float4(0.0, 0.0, 0.0, 0.0);
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(px, eye, dir, dist);
	const float3 origin = PosAdjust.xyz + eye;
	const float3 p = origin + dir * dist;
	float ground = 0.0;
	float h = 0.0;
	float w = 0.0;
	if (dist < 1e8 && Field.w >= 0.5 && SinkGround(p.xy, ground)) {
		h = p.z - ground;
		gSinkInfo.z = h;
		if (h >= kSinkEps && h < kSinkH1) w = 1.0 - smoothstep(kSinkH0, kSinkH1, h);
	}
#if GROUNDFOG_SINK == 2
#if GROUNDFOG_SINK_W0
	w = 0.0;   // mutation check: nothing is lowered
#endif
	const bool drop = w > 0.0;
	gDropOn = drop;
	gDropSeg = dir * dist - float3(0.0, 0.0, w * h);
	float4 m = MarchPixelPlain(px, noisePos, steps);
	gDropOn = false;
	if (drop) {
		m.w = dist;
		gSinkInfo.xy = float2(3.0, w);
	}
	return m;
#else
	const float4 m = MarchPixelPlain(px, noisePos, steps);
	if (!(w > 0.0)) return m;
	gSinkInfo.y = w;
	gSinkInfo.x = 2.0;
	float gx, gy;
	if (!SinkGround(p.xy + float2(kSinkGrad, 0.0), gx)) gx = ground;
	if (!SinkGround(p.xy + float2(0.0, kSinkGrad), gy)) gy = ground;
	const float descent = dot(float2(gx - ground, gy - ground) / kSinkGrad, dir.xy) - dir.z;
	float len = min(kSinkMaxExtra, Box.z - dist);
	if (descent > 1e-4) len = min(len, 1.5 * h / descent + 64.0);
	if (!(len > 0.0)) return m;
	const float stepLen = len / kSinkSteps;
	const float jitter = MarchJitter(noisePos);
	const float a = FogP.y;
	const float shape = BodyShape();
	float transmit = 1.0;
	float sumBright = 0.0;
	float sumDist = 0.0;
	bool  hit = false;
	bool  known = true;
	float ha = h;
	float gPrev = ground;
	TubeSetup(origin, dir);   // tunnel mode: this ray's intervals inside the tubes
	[loop] for (int s = 0; s < kSinkSteps; ++s) {
		const float  ta = dist + s * stepLen;
		const float3 wb = origin + dir * (ta + stepLen);
		float        gb;
		if (SinkGround(wb.xy, gb)) {
			gPrev = gb;
		} else {
			known = false;
		}
		const float  hb = wb.z - gPrev;
		const float  t = ta + jitter * stepLen;
		const float2 cuv = (origin.xy + dir.xy * t - Field.xy) / Field.z;
		const float4 col = Columns.SampleLevel(LinearClamp, cuv, 0);
		if (col.w >= 0.05) {
			const float2 up = UpperCols.SampleLevel(LinearClamp, cuv, 0);
			const float  hm = lerp(ha, hb, jitter);
			const float  dzg = hb - ha;
			float        tauLow = LayerTau(ha, hb, hm, col.x, col.y, col.w, a, stepLen, dzg, shape);
			tauLow -= TubeCut(tauLow, ta, ta + stepLen, ha, hb, col.x, col.y, col.w, a, stepLen, shape);
			const float  upH = up.x / col.w;
			float        tauUp = LayerTau(ha, hb, hm, upH, up.y, 1.0, kUpperSteepness, stepLen, dzg, 0.0);
			tauUp -= TubeCut(tauUp, ta, ta + stepLen, ha, hb, upH, up.y, 1.0, kUpperSteepness, stepLen, 0.0);
			const float  tau = tauLow + tauUp;
			if (tau > 0.0) {
				const float brightLow = clamp(0.5 * (ha + hb), 0.0, max(col.x, 1.0)) / max(col.x, 1.0);
				const float brightUp = clamp(0.5 * (ha + hb), 0.0, max(upH, 1.0)) / max(upH, 1.0);
				const float stepTransmit = exp(-tau);
				const float absorbed = transmit * (1.0 - stepTransmit);
				[branch] if (GF_OUTDOOR_ONLY && SunShadowP.x > 0.0) sumBright += absorbed * SunFieldBright((tauLow * brightLow + tauUp * brightUp) / tau, cuv, ha, hb, max(col.x, upH));
				else sumBright += absorbed * (tauLow * brightLow + tauUp * brightUp) / tau;
				sumDist += absorbed * t;
				transmit *= stepTransmit;
			}
		}
		if (hb <= 0.0) {
			hit = known;
			break;
		}
		ha = hb;
	}
	if (!hit) return m;
	gSinkInfo.x = 1.0;
#if GROUNDFOG_SINK_W0
	w = 0.0;   // mutation check: the continuation runs, its share is 0
#endif
	// CoverTap's combination, once, with the original march; then the share w: out.x = lerp(m.x, g.x, w), out.yz =
	// lerp(m.x m.yz, g.x g.yz, w) / out.x (m.yz where out.x is 0), out.w = the own scene distance.
	const float  tm = 1.0 - m.x;
	const float  gxx = 1.0 - tm * transmit;
	const float2 gyz = gxx > 1e-6 ? (m.x * m.yz + tm * float2(sumBright, sumDist)) / gxx : m.yz;
	float4 o = m;
	o.x = m.x + w * (gxx - m.x);
	o.yz = o.x > 0.0 ? lerp(m.x * m.yz, gxx * gyz, w) / o.x : m.yz;
	return o;
#endif
}
#endif
)"

	inline constexpr const char* kMarchPS = GROUNDFOG_MARCH_CORE R"(
float4 main(VSOut i) : SV_TARGET
{
	// The low-res pixel stands for one full-res pixel of its block (MarchSourcePixel: the lower right unless DepthPick).
	const int2 px = MarchSourcePixel(i.pos.xy);
#if GROUNDFOG_SINK_DIAG
	const float4 m = MarchPixel(px, i.pos.xy, (int)Box.w);
	return float4(gSinkInfo.xyz, m.w);
#else
	return MarchPixel(px, i.pos.xy, (int)Box.w);
#endif
}
)";

	// GrassCover (ini [Render] GrassCover = ColorLow.w, units from the eye; 0 = off: the two passes below do not run and
	// CompositeM gives the old result bit for bit). Prototype 2026-11-15 (GroundFog-handoff/grasscover/gates.md). Thin low
	// plants standing in the layer take the fog along their own ray continued to the ground behind them (the amount the
	// ground there has, with no plant in front), by a share k that comes from how much of their neighbourhood is ground:
	// thin plants over visible ground are covered, the inside of a solid thing (rock, trunk, wall, body) has no ground
	// pixels and keeps its own fog except for a rim of kCoverBoxR pixels. Ground pixels beside plants take the same
	// to-ground amount, so the whole band tends to the plant-free fog. ThinFogStart (ThinShare) is separate.
#define GROUNDFOG_COVER_CONST R"(
// Prototype variants (HatchRepro "coverdef NAME=VALUE" compiles with these defined; the plugin never defines them).
#ifndef GROUNDFOG_COVER_BOX_R
#define GROUNDFOG_COVER_BOX_R 3
#endif
#ifndef GROUNDFOG_COVER_FRAC_FULL
#define GROUNDFOG_COVER_FRAC_FULL 0.25
#endif
#ifndef GROUNDFOG_COVER_FRAC_DEAD
#define GROUNDFOG_COVER_FRAC_DEAD 0.0
#endif
#ifndef GROUNDFOG_COVER_TWOSIDED
#define GROUNDFOG_COVER_TWOSIDED 0
#endif
#ifndef GROUNDFOG_COVER_NOISE_SCALE
#define GROUNDFOG_COVER_NOISE_SCALE 0
#endif
#ifndef GROUNDFOG_COVER_NOISE_AMP
#define GROUNDFOG_COVER_NOISE_AMP 0.0
#endif
#ifndef GROUNDFOG_COVER_MASK
#define GROUNDFOG_COVER_MASK 0
#endif
static const float kCoverEps = 4.0;          // a point less than this over the column ground is ground-like (99 % of the land under 20 degrees, eps_terrain.py)
static const float kCoverH0 = 1.25;          // the height gate in layer heights, as kThinH0 / kThinH1 / kThinHFloor
static const float kCoverH1 = 2.0;
static const float kCoverHFloor = 48.0;
static const int   kCoverBoxR = GROUNDFOG_COVER_BOX_R;          // ground fraction over (2 R + 1)^2 full-res pixels: a straight outline keeps all but R px
static const float kCoverFracFull = GROUNDFOG_COVER_FRAC_FULL;  // k of the fraction: saturate((frac - dead) / this)
static const float kCoverFracDead = GROUNDFOG_COVER_FRAC_DEAD;
static const int   kCoverSteps = 8;          // the continuation's steps
static const float kCoverMaxExtra = 4096.0;  // and its longest reach past the scene point (units)
static const float kCoverGrad = 32.0;        // baseline of the local ground plane (units; one column texel at the game's sizes)

// Ground z at world xy from the columns, a_fallback where the ground is unknown.
float CoverGround(float2 xy, float a_fallback)
{
	const float4 col = Columns.SampleLevel(LinearClamp, (xy - Field.xy) / Field.z, 0);
	return col.w >= 0.05 ? col.z / col.w : a_fallback;
}

// The column at world xy: ground z and the height gate's layer height (the low and the tall layer, as MarchPixel reads
// them, at least kCoverHFloor); false where the ground is unknown.
bool CoverColumn(float2 xy, out float a_ground, out float a_Hc)
{
	const float2 cuv = (xy - Field.xy) / Field.z;
	const float4 col = Columns.SampleLevel(LinearClamp, cuv, 0);
	a_ground = 0.0;
	a_Hc = kCoverHFloor;
	if (Field.w < 0.5 || col.w < 0.05) return false;
	const float2 up = UpperCols.SampleLevel(LinearClamp, cuv, 0);
	a_ground = col.z / col.w;
	a_Hc = max(max(col.x, up.x / col.w), kCoverHFloor);
	return true;
}

#if GROUNDFOG_COVER_NOISE_SCALE > 0
// Variant NOISE (round 2, R2-N): a static two-octave value noise of world xy (lattice GROUNDFOG_COVER_NOISE_SCALE units),
// 0 to 1, anchored to the ground point; no time term.
float CoverHash(int2 p)
{
	uint h = uint(p.x) * 0x8da6b343u ^ uint(p.y) * 0xd8163841u;
	h ^= h >> 13;
	h *= 0x2c1b3c6du;
	h ^= h >> 12;
	return h / 4294967295.0;
}
float CoverValueNoise(float2 p)
{
	const float2 i = floor(p);
	const float2 f = p - i;
	const float2 u = f * f * (3.0 - 2.0 * f);
	const int2   c = int2(i);
	return lerp(lerp(CoverHash(c), CoverHash(c + int2(1, 0)), u.x), lerp(CoverHash(c + int2(0, 1)), CoverHash(c + int2(1, 1)), u.x), u.y);
}
float CoverNoise(float2 xy)
{
	const float2 p = xy / GROUNDFOG_COVER_NOISE_SCALE;
	return (2.0 * CoverValueNoise(p) + CoverValueNoise(p * 2.0 + 19.7)) / 3.0;
}
#endif

// How fast a ray along dir comes down toward the local ground plane at xy: height over the ground lost per unit of ray.
float CoverDescent(float2 xy, float a_ground, float3 dir)
{
	const float gx = CoverGround(xy + float2(kCoverGrad, 0.0), a_ground);
	const float gy = CoverGround(xy + float2(0.0, kCoverGrad), a_ground);
	return dot(float2(gx - a_ground, gy - a_ground) / kCoverGrad, dir.xy) - dir.z;
}
)"

	// Low resolution, after the march (same pixel per texel): x = transmittance of the ray's continuation from its scene
	// point to the ground behind it (1 = none), y, z = the continuation's absorbed-weighted brightness and distance sums
	// (absorption counted from the scene point as if the march's transmittance there were 1; CompositeM scales them),
	// w = where the continuation ends (the scene distance when there is none). Continued: points from GrassCover out that
	// stand in the height gate above the ground-like band, inside the round fade.
	inline constexpr const char* kCoverPS = GROUNDFOG_MARCH_CORE GROUNDFOG_COVER_CONST R"(
float4 CoverMarch(int2 px, float2 noisePos)
{
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(px, eye, dir, dist);
	const float4 none = float4(1.0, 0.0, 0.0, dist);
	if (!(dist < 1e8) || dist < ColorLow.w) return none;
	const float3 origin = PosAdjust.xyz + eye;
	const float3 p = origin + dir * dist;
	float ground, Hc;
	if (!CoverColumn(p.xy, ground, Hc)) return none;
	const float h = p.z - ground;
	if (h < kCoverEps || h >= kCoverH1 * Hc) return none;                        // ground-like, or above the gate
	if (length((p.xy - Field.xy) / Field.z - 0.5) * 2.0 >= 0.95) return none;   // beyond the round fade: k is 0
	// Reach: until the ray is at or under the ground. On the local ground plane it gets there after h / descent; half as
	// far again and 64 units for curved ground, at most kCoverMaxExtra and inside the march's distance limit.
	const float descent = CoverDescent(p.xy, ground, dir);
	float len = min(kCoverMaxExtra, Box.z - dist);
	if (descent > 1e-4) len = min(len, 1.5 * h / descent + 64.0);
	if (!(len > 0.0)) return none;
	// Each step reads the ground at both ends, so the height over the ground is linear inside it (exact on a plane) and
	// LayerTau integrates the profile over that height span; the step that reaches the ground counts only its part above.
	const float stepLen = len / kCoverSteps;
	const float jitter = MarchJitter(noisePos);
	const float a = FogP.y;
	const float shape = BodyShape();
	float transmit = 1.0;
	float sumBright = 0.0;
	float sumDist = 0.0;
	float tEnd = dist + len;
	float ha = h;
	float gPrev = ground;
	TubeSetup(origin, dir);   // tunnel mode: this ray's intervals inside the tubes
	[loop] for (int s = 0; s < kCoverSteps; ++s) {
		const float  ta = dist + s * stepLen;
		const float3 wb = origin + dir * (ta + stepLen);
		gPrev = CoverGround(wb.xy, gPrev);
		const float  hb = wb.z - gPrev;
		const float  t = ta + jitter * stepLen;
		const float2 cuv = (origin.xy + dir.xy * t - Field.xy) / Field.z;
		const float4 col = Columns.SampleLevel(LinearClamp, cuv, 0);
		if (col.w >= 0.05) {
			const float2 up = UpperCols.SampleLevel(LinearClamp, cuv, 0);
			const float  hm = lerp(ha, hb, jitter);
			const float  dzg = hb - ha;
			float        tauLow = LayerTau(ha, hb, hm, col.x, col.y, col.w, a, stepLen, dzg, shape);
			tauLow -= TubeCut(tauLow, ta, ta + stepLen, ha, hb, col.x, col.y, col.w, a, stepLen, shape);
			const float  upH = up.x / col.w;
			float        tauUp = LayerTau(ha, hb, hm, upH, up.y, 1.0, kUpperSteepness, stepLen, dzg, 0.0);
			tauUp -= TubeCut(tauUp, ta, ta + stepLen, ha, hb, upH, up.y, 1.0, kUpperSteepness, stepLen, 0.0);
			const float  tau = tauLow + tauUp;
			if (tau > 0.0) {
				const float brightLow = clamp(0.5 * (ha + hb), 0.0, max(col.x, 1.0)) / max(col.x, 1.0);
				const float brightUp = clamp(0.5 * (ha + hb), 0.0, max(upH, 1.0)) / max(upH, 1.0);
				const float stepTransmit = exp(-tau);
				const float absorbed = transmit * (1.0 - stepTransmit);
				[branch] if (GF_OUTDOOR_ONLY && SunShadowP.x > 0.0) sumBright += absorbed * SunFieldBright((tauLow * brightLow + tauUp * brightUp) / tau, cuv, ha, hb, max(col.x, upH));
				else sumBright += absorbed * (tauLow * brightLow + tauUp * brightUp) / tau;
				sumDist += absorbed * t;
				transmit *= stepTransmit;
			}
		}
		if (hb <= 0.0) {
			tEnd = ta + stepLen * saturate(ha / max(ha - hb, 1e-6));
			break;
		}
		ha = hb;
	}
	// scene shadows on the continuation too, at its own absorption-weighted mean distance (Codex 2026-11-21: grass and low
	// things stayed bright in shade)
	[branch] if (1.0 - transmit > 1e-3) sumBright *= SceneShadowFactor(eye + dir * (sumDist / (1.0 - transmit)));
	return float4(transmit, sumBright, sumDist, tEnd);
}

float4 main(VSOut i) : SV_TARGET
{
	const int2 px = MarchSourcePixel(i.pos.xy);   // the pixel kMarchPS marched for this texel
	return CoverMarch(px, i.pos.xy);
}
)";

	// Full resolution, before the composite: 1 where the pixel's own point is ground-like (under kCoverEps over the
	// column ground), else 0 (sky, unknown ground, anything standing).
	inline constexpr const char* kCoverFlagPS = GROUNDFOG_MARCH_CORE GROUNDFOG_COVER_CONST R"(
float main(VSOut i) : SV_TARGET
{
	const int2 px = int2(i.pos.xy);
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(px, eye, dir, dist);
	if (!(dist < 1e8)) return 0.0;
	const float3 p = PosAdjust.xyz + eye + dir * dist;
	float ground, Hc;
	const bool known = CoverColumn(p.xy, ground, Hc);
	return known && p.z - ground < kCoverEps ? 1.0 : 0.0;
}
)";

	// Shared by the composite pass and the probe: upsample the low-res march for one full-res pixel, and its colour.
#define GROUNDFOG_COMPOSITE_M GROUNDFOG_COVER_CONST R"(
// CompositeSplit (2026-11-22): 0 = the one composite pass; 1 = its light pass (pixels with matching taps; the rest
// discarded, left unmarked in the stencil; no MarchPixel or LocalGlowFog compiled in); 2 = its full pass for the rest.
#ifndef GROUNDFOG_SPLIT_PASS
#define GROUNDFOG_SPLIT_PASS 0
#endif
#ifndef GROUNDFOG_FAR_HALF
#define GROUNDFOG_FAR_HALF 0
#endif
Texture2D<float4> MarchTex   : register(t2);   // fog, brightness, mean distance, scene distance
// LocalLightHalfRes (LightInfo.w; 2026-11-22): the lights' glow from kGlowPS, one value per march texel. CompositeM
// upsamples it with the weights it gives the fog taps and leaves it in gGlowUp for CompositeOut. AutoBench 2026-11-22:
// the glow cost 2.2 ms of a 4.25 ms fog draw, all of it in the composite, at full resolution.
Texture2D<float4> GlowTex    : register(t17);
// FarFogHalfRes (Body.y; 2026-11-30): far layer + far pools from kFarFogPS per march texel:
// FarTex = float4(aG * cG, aG) premultiplied; FarLitTex = aG * saturate(brightG) for SunShadow backlit glow.
Texture2D<float4> FarTex     : register(t19);
Texture2D<float>  FarLitTex  : register(t20);
static float3 gGlowUp = float3(0.0, 0.0, 0.0);
static float4 gFarUp = float4(0.0, 0.0, 0.0, 0.0);
static float  gFarLitUp = 0.0;
static bool   gSplitNoMatch = false;   // CompositeSplit's light pass: no tap matched (a discard inside CompositeM drew fxc "internal error: invalid access of unbound variable")
static float  gGlowOwn = 1.0;     // the share of the pixel's glow CompositeOut computes itself, as before: 1 until CompositeM found matching taps
static float  gFarOwn = 1.0;      // the share of far fog CompositeOut computes at full resolution (1 = disabled / no strict-match tap)
static const float kFarEdgeTol = 0.06;    // max 6 % relative depth tolerance for far-fog upsampling (plus exact SkyPixel class match)

// Thin low things at a distance lie inside the fog (user 2026-11-14: the fog should cover the far grass's movement;
// plan r12 step 2, the cover part of design B r09). From LowRes.w units out (ini [Render] ThinFogStart; 0 = off, and
// CompositeM then gives the old result bit for bit) a pixel whose opposite low-res taps both lie a little farther
// than itself (a grass blade, a twig, a bush top in front of the ground) takes a share k of the fog of the taps at the
// surface right behind it. Across the straight outline of a big thing (a trunk, a body) one tap of every pair lies on
// the thing, so it keeps its own fog; a convex corner passes one diagonal at most (k <= 0.5, low parts only). The
// march pass and the 15 % match stay as they were (plan gate 0: at opacity 0.43 the upsampling adds no flicker).
static const float kThinRel0 = 0.025;    // a pair counts as behind from 2.5 % farther than the pixel ...
static const float kThinRel1 = 0.06;     // ... and fully from 6 %
static const float kThinRelMax = 0.6;    // up to 60 % farther (fading out from 45 %): the sky, a far valley do not count
static const float kThinAgree = 0.15;    // the pair's two taps agree within this (relative), fully within half of it
static const float kThinHFloor = 48.0;   // the height gate takes the layer as at least this high (units)
static const float kThinH0 = 1.25;       // the pixel's point up to this many layer heights over the column's ground: all
static const float kThinH1 = 2.0;        // none from here

// How far a pair of taps at distances a_dA, a_dB counts as lying behind a pixel at a_dist (0 to 1); a_shift is taken off
// their relative distance first (the level pair's row correction); a_dP = the nearer tap.
float ThinPair(float a_dA, float a_dB, float a_dist, float a_shift, out float a_dP)
{
	a_dP = min(a_dA, a_dB);
	const float rel = a_dP / max(a_dist, 1.0) - 1.0 - a_shift;
	const float agree = abs(a_dA - a_dB) / max(a_dP, 1.0);
	return smoothstep(kThinRel0, kThinRel1, rel) * (1.0 - smoothstep(0.75 * kThinRelMax, kThinRelMax, rel)) *
	       (1.0 - smoothstep(0.5 * kThinAgree, kThinAgree, agree));
}

// k of full-res pixel `full` at scene distance myDist from the 3x3 taps around low-res texel `base`; a_dBehind = the
// distance of the surface behind it. Pairs: the level pair, the vertical pair and the two diagonals; two passing pairs
// give all of it (an isolated blade passes three). k rises from ThinFogStart to twice that, fades out with the field's
// round fade (r 0.85 to 0.95), and is only for points low over the column's ground (kThinH0, kThinH1 layer heights).
float ThinShare(int2 full, float myDist, int2 base, out float a_dBehind)
{
	a_dBehind = myDist;
	float k = 0.0;
	const float kD = smoothstep(LowRes.w, 2.0 * LowRes.w, myDist);
	if (kD > 0.0) {
		float d[9];   // the taps' scene distances, j = (y + 1) * 3 + (x + 1)
		[unroll] for (int j = 0; j < 9; ++j) d[j] = MarchTex.Load(int3(clamp(base + int2(j % 3 - 1, j / 3 - 1), int2(0, 0), int2(LowRes.xy) - 1), 0)).w;
		// The march samples texel c at full-res pixel floor((c + 0.5) z) (kMarchPS), so a tap row or column need not pass
		// through the pixel: the pixel lies between the middle taps' sample row (column) and the next one's, and at scale
		// 0.5 an even pixel row (column) lies 1 px from both. The level pair is taken in the nearer tap row, the vertical
		// pair in the nearer tap column, and when both are as near the pair must pass in both: else across a straight
		// outline one of them can lie wholly off the thing (HatchRepro grass, 2026-11-14: the body's left edge took
		// k 0.47 from a vertical pair in the column 1 px outside it). The diagonals straddle the pixel either way. The
		// level pair is corrected by the distance's rise over the rows between (gRow, relative per low-res row: on level
		// ground a higher row is farther); with both rows taken, a blade read into gRow cannot make either pass (it
		// did with one row: ground beside blades took up to 0.04).
		const float  gRow = (d[1] - d[7]) / (2.0 * max(myDist, 1.0));
		const float2 sM = floor(min((clamp(float2(base), 0.0, LowRes.xy - 1.0) + 0.5) * LowRes.z, DepthP.zw - 1.0));
		const float2 sN = floor(min((clamp(float2(base) + 1.0, 0.0, LowRes.xy - 1.0) + 0.5) * LowRes.z, DepthP.zw - 1.0));
		const float2 toM = float2(full) - sM;   // pixels to the middle taps' sample column, row
		const float2 toN = sN - float2(full);   // and to the next ones'
		float dLM, dLN, dVM, dVN, dD1, dD2;
		const float hLM = ThinPair(d[3], d[5], myDist, toM.y / LowRes.z * gRow, dLM);    // level, middle row (above)
		const float hLN = ThinPair(d[6], d[8], myDist, -toN.y / LowRes.z * gRow, dLN);   // level, next row (below)
		const float hVM = ThinPair(d[1], d[7], myDist, 0.0, dVM);                        // vertical, middle column
		const float hVN = ThinPair(d[2], d[8], myDist, 0.0, dVN);                        // vertical, next column (right)
		const float hD1 = ThinPair(d[0], d[8], myDist, 0.0, dD1);                        // the two diagonals
		const float hD2 = ThinPair(d[2], d[6], myDist, 0.0, dD2);
		const float hL = toM.y < toN.y ? hLM : (toN.y < toM.y ? hLN : min(hLM, hLN));
		const float dL = toM.y < toN.y ? dLM : (toN.y < toM.y ? dLN : min(dLM, dLN));
		const float hV = toM.x < toN.x ? hVM : (toN.x < toM.x ? hVN : min(hVM, hVN));
		const float dV = toM.x < toN.x ? dVM : (toN.x < toM.x ? dVN : min(dVM, dVN));
		// A diagonal counts only beside a level or vertical pair: alone it passes along the 45-degree outline of a big low
		// thing (a box, a rock, a roof edge), whose pixels took the ground's fog (review 2026-11-14; thinprobe).
		const float gD = saturate(hL + hV);
		const float sp = hL + hV + (hD1 + hD2) * gD;
		const float sd = hL * dL + hV * dV + (hD1 * dD1 + hD2 * dD2) * gD;
		k = saturate(0.5 * sp) * kD;
		if (k > 0.0) {
			a_dBehind = sd / sp;
			const float3 eye = EyeRel();
			float3 dir;
			float  dist;
			PixelRay(full, eye, dir, dist);
			const float3 world = PosAdjust.xyz + eye + dir * myDist;
			const float2 cuv = (world.xy - Field.xy) / Field.z;
			const float4 col = Columns.SampleLevel(LinearClamp, cuv, 0);
			if (Field.w > 0.5 && col.w >= 0.05) {
				const float2 up = UpperCols.SampleLevel(LinearClamp, cuv, 0);
				const float  Hc = max(max(col.x, up.x / col.w), kThinHFloor);   // the low and the tall layer, as MarchPixel reads them
				const float  hMe = world.z - col.z / col.w;
				const float  r = length(cuv - 0.5) * 2.0;   // CSColumn's r (WindShaders.h)
				k *= (1.0 - smoothstep(kThinH0 * Hc, kThinH1 * Hc, hMe)) * (1.0 - smoothstep(0.85, 0.95, r));
			} else {
				k = 0.0;
			}
		}
	}
	return k;
}
)" R"(
// GrassCover (see kCoverPS). Both read 0 while unbound, which counts as "no continuation" and "not ground".
Texture2D<float4> CoverTex   : register(t8);   // per low-res texel: continuation transmittance, brightness sum, distance sum, end distance
Texture2D<float>  GroundFlag : register(t9);   // per full-res pixel: 1 = ground-like

// The to-ground amount of a low-res texel from its march value mm and its continuation cv (fog, brightness, mean fog
// distance); a_end = where it ends. A texel without a continuation gives its march value and its scene distance.
float4 CoverTap(float4 mm, float4 cv, out float a_end)
{
	if (!(cv.w > 0.0) || !(cv.x < 1.0)) {
		a_end = mm.w;
		return mm;
	}
	a_end = cv.w;
	const float tm = 1.0 - mm.x;
	float4 g;
	g.x = 1.0 - tm * cv.x;
	g.yz = g.x > 1e-6 ? (mm.x * mm.yz + tm * cv.yz) / g.x : mm.yz;
	g.w = cv.w;
	return g;
}

// m for full-res pixel `full` with GrassCover on: m moves toward the to-ground amount G of the 3 x 3 taps by k. A
// ground-like pixel takes k = distance ramp x round fade (its own amount is already the plant-free one; this replaces the
// plant taps the plain upsampling mixes in). Any other pixel also needs the height gate and the ground fraction of its
// (2 kCoverBoxR + 1)^2 neighbourhood. The taps match within 15 % on where their continuation ends, against this pixel's
// own distance (ground-like) or where its own ray meets the local ground plane (others), weighted as CompositeM's loop.
float4 GrassCoverM(int2 full, float myDist, float2 lowPos, int2 base, float4 m)
{
	const float kD = smoothstep(ColorLow.w, 2.0 * ColorLow.w, myDist);
	if (!(kD > 0.0)) return m;
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(full, eye, dir, dist);
	const float3 p = PosAdjust.xyz + eye + dir * myDist;
	float ground, Hc;
	if (!CoverColumn(p.xy, ground, Hc)) return m;
	const float hMe = p.z - ground;
	float k = kD * (1.0 - smoothstep(0.85, 0.95, length((p.xy - Field.xy) / Field.z - 0.5) * 2.0));
	float tRef = myDist;
	const bool groundLike = hMe < kCoverEps;
	if (!groundLike) {
		k *= 1.0 - smoothstep(kCoverH0 * Hc, kCoverH1 * Hc, hMe);
		if (!(k > 0.0)) return m;
		const float descent = CoverDescent(p.xy, ground, dir);
		if (!(descent > 1e-4)) return m;   // its ray does not come down to the ground here
		tRef = myDist + hMe / descent;
		// Prototype: the box is summed here tap by tap; the plugin would blur the flags in two separable passes.
		float nG = 0.0;
		float nAll = 0.0;
		float4 side = 0.0;   // variant TWOSIDED: ground pixels left, right, above, below in the pixel's own row and column
		[loop] for (int by = -kCoverBoxR; by <= kCoverBoxR; ++by) {
			[loop] for (int bx = -kCoverBoxR; bx <= kCoverBoxR; ++bx) {
				const int2 q = full + int2(bx, by);
				if (any(q < 0) || any(q >= int2(DepthP.zw))) continue;
				const float fl = GroundFlag.Load(int3(q, 0));
				nG += fl;
				nAll += 1.0;
				if (by == 0) side.xy += fl * float2(bx < 0 ? 1.0 : 0.0, bx > 0 ? 1.0 : 0.0);
				if (bx == 0) side.zw += fl * float2(by < 0 ? 1.0 : 0.0, by > 0 ? 1.0 : 0.0);
			}
		}
#if GROUNDFOG_COVER_NOISE_SCALE > 0
		const float pattern = GROUNDFOG_COVER_NOISE_AMP * (CoverNoise(p.xy + dir.xy * (hMe / descent)) - 0.5);   // at its ground hit
#else
		const float pattern = 0.0;
#endif
		k *= saturate((nG / max(nAll, 1.0) - kCoverFracDead + pattern) / kCoverFracFull);
#if GROUNDFOG_COVER_TWOSIDED
		// a thin thing has ground on both sides along its row or its column; the outline of a solid thing on one side only
		k *= saturate(max(min(side.x, side.y), min(side.z, side.w)));
#endif
		if (!(k > 0.0)) return m;
	}
	float  sumFog = 0.0;
	float2 sumYZ = 0.0;
	float  wsum = 0.0;
	float  wfog = 0.0;
	bool   cont = false;   // a continued tap took part (else a ground-like pixel's G is m itself)
	[unroll] for (int j = 0; j < 9; ++j) {
		const int2   c = clamp(base + int2(j % 3 - 1, j / 3 - 1), int2(0, 0), int2(LowRes.xy) - 1);
		float        end;
		const float4 g = CoverTap(MarchTex.Load(int3(c, 0)), CoverTex.Load(int3(c, 0)), end);
		const float  rel = abs(end - tRef) / max(tRef, 1.0);
		if (!(rel <= 0.15)) continue;
		const float2 off = float2(c) - lowPos;
		const float  w = (1.0 - rel / 0.15) / (1.0 + dot(off, off));
		sumFog += g.x * w;
		sumYZ += g.yz * (w * g.x);
		wsum += w;
		wfog += w * g.x;
		cont = cont || end != MarchTex.Load(int3(c, 0)).w;
	}
	if (!(wsum > 1e-5) || (groundLike && !cont)) return m;
	const float  gx = sumFog / wsum;
	const float2 gyz = wfog > 1e-6 ? sumYZ / wfog : float2(0.0, tRef);
	const float  wo = (1.0 - k) * m.x;
	const float  wb = k * gx;
	float4 o = m;
	o.yz = wo + wb > 1e-6 ? (m.yz * wo + gyz * wb) / (wo + wb) : m.yz;
	o.x = m.x + k * (gx - m.x);
	o.w = m.w + k * (tRef - m.w);   // CompositeOut runs the far layer, far pools and height fog to here
	return o;
}

#if GROUNDFOG_COVER_MASK
// Round 3 (gates.md section 7; HatchRepro "mask" only, the plugin never defines it): k = the grass mask the harness
// uploads into GroundFlag (1 = grass) and nothing else: no distance ramp, round fade, height gate, ground fraction or
// ground-like class. A mask pixel's reference is its own ground hit on the local ground plane. MASK 1: the 3 x 3
// half-res taps as GrassCoverM; MASK 2: its own full-res to-ground amount (MarchFull, CoverFull: the march and the
// continuation run at full resolution), the single own tap under the same 15 % match.
Texture2D<float4> MarchFull : register(t10);
Texture2D<float4> CoverFull : register(t11);
float4 GrassCoverMask(int2 full, float myDist, float2 lowPos, int2 base, float4 m)
{
	if (!(GroundFlag.Load(int3(full, 0)) > 0.5)) return m;
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(full, eye, dir, dist);
	const float3 p = PosAdjust.xyz + eye + dir * myDist;
	float ground, Hc;
	if (!CoverColumn(p.xy, ground, Hc)) return m;
	const float descent = CoverDescent(p.xy, ground, dir);
	if (!(descent > 1e-4)) return m;
	const float tRef = myDist + (p.z - ground) / descent;
	float  sumFog = 0.0;
	float2 sumYZ = 0.0;
	float  wsum = 0.0;
	float  wfog = 0.0;
#if GROUNDFOG_COVER_MASK == 2
	{
		float        end;
		const float4 g = CoverTap(MarchFull.Load(int3(full, 0)), CoverFull.Load(int3(full, 0)), end);
		const float  rel = abs(end - tRef) / max(tRef, 1.0);
		if (rel <= 0.15) {
			const float w = 1.0 - rel / 0.15;
			sumFog = g.x * w;
			sumYZ = g.yz * (w * g.x);
			wsum = w;
			wfog = w * g.x;
		}
	}
#else
	[unroll] for (int j = 0; j < 9; ++j) {
		const int2   c = clamp(base + int2(j % 3 - 1, j / 3 - 1), int2(0, 0), int2(LowRes.xy) - 1);
		float        end;
		const float4 g = CoverTap(MarchTex.Load(int3(c, 0)), CoverTex.Load(int3(c, 0)), end);
		const float  rel = abs(end - tRef) / max(tRef, 1.0);
		if (!(rel <= 0.15)) continue;
		const float2 off = float2(c) - lowPos;
		const float  w = (1.0 - rel / 0.15) / (1.0 + dot(off, off));
		sumFog += g.x * w;
		sumYZ += g.yz * (w * g.x);
		wsum += w;
		wfog += w * g.x;
	}
#endif
	if (!(wsum > 1e-5)) return m;
	const float  gx = sumFog / wsum;
	const float2 gyz = wfog > 1e-6 ? sumYZ / wfog : float2(0.0, tRef);
	float4 o = m;   // GrassCoverM's blend at k = 1
	o.yz = gx > 1e-6 ? gyz : m.yz;
	o.x = m.x + (gx - m.x);
	o.w = m.w + (tRef - m.w);
	return o;
}
#endif
)" R"(
// Returns fog, brightness, mean fog distance, scene distance for full-res pixel `full`.
float4 CompositeM(int2 full, float2 noisePos)
{
	const float myDist = SceneDistance(full);

	// 3x3 low-res neighbours whose scene distance matches this pixel's (within 15%). Where none matches (a thin
	// foreground object the low-res samples missed, or ground near the horizon where distance changes fast per
	// pixel) this pixel marches its own ray at full resolution, so it ends at its own depth (Codex reviews
	// 2026-11-07). Brightness and distance are averaged weighted by fog amount, so clear neighbours do not pull the
	// colour; the !(<=) test also skips NaN.
	const float2 lowPos = (float2(full) + 0.5) / LowRes.z - 0.5;
	const int2   base = int2(floor(lowPos));
	// Thin low things (ThinShare): a share k takes the fog of the taps at the surface behind, weighted as the loop
	// below weights the taps at this pixel's own distance. Skipped whole while ThinFogStart is 0.
	const bool glowTex = LightInfo.x > 0.5 && LightInfo.w > 0.5;
	const bool farTex = GF_OUTDOOR_ONLY && Body.y > 0.5;
	// Match SkyPixel(full) exactly (raw depth clear value, not dist >= 1e8, so finite far planes never mix sky and land).
	const float myDepthRaw = ReadSceneDepth(full);
	const bool  mySky = DepthP.y < 0.0 ? myDepthRaw >= 1.0 - 1e-7 : myDepthRaw <= 1e-7;
	float3 sumG = 0.0;   // the glow of the taps at this pixel's distance
	float4 sumFar = 0.0;
	float  sumFarLit = 0.0;
	float  wsumFar = 0.0;
	float  k = 0.0;
	float  dBehind = myDist;
	float  sumB = 0.0;
	float2 yzB = 0.0;
	float  wB = 0.0;
	float  wfB = 0.0;
#if GROUNDFOG_SPLIT_PASS == 0   // CompositeSplit runs only when ThinFogStart is 0 (FogRenderer.cpp)
	if (GF_OUTDOOR_ONLY && LowRes.w > 0.0 && myDist < 1e8) {
		k = ThinShare(full, myDist, base, dBehind);
		if (k > 0.0) {
			[unroll] for (int jb = 0; jb < 9; ++jb) {
				const int2   c = clamp(base + int2(jb % 3 - 1, jb / 3 - 1), int2(0, 0), int2(LowRes.xy) - 1);
				const float4 mb = MarchTex.Load(int3(c, 0));
				const float  relB = abs(mb.w - dBehind) / max(dBehind, 1.0);
				if (!(relB <= 0.15)) continue;
				const float2 off = float2(c) - lowPos;
				const float  w = (1.0 - relB / 0.15) / (1.0 + dot(off, off));
				sumB += mb.x * w;
				yzB += mb.yz * (w * mb.x);
				wB += w;
				wfB += w * mb.x;
			}
			if (!(wB > 1e-5)) k = 0.0;   // nothing was marched at that distance: as before
		}
	}
#endif
	float  sumFog = 0.0;
	float2 sumYZ = 0.0;
	float  wsum = 0.0;
	float  wfog = 0.0;
	float  wsq = 0.0;
	// UpsampleKernel (Tune.y; 0 = as before): 1 centres the 3x3 window on the nearest texel and weighs the taps by a tent
	// that reaches 0 at 1.5 texels, so a tap enters and leaves the window at weight 0 as the pixel crosses a texel
	// border. The old window (from floor, weights 1 / (1 + d^2), never 0) changes by a 0.3-weight tap at every border:
	// a 4-pixel grid, flickering with the texels' frame-to-frame noise (ledger 2026-11-16, H-kernel).
	const bool  tent = Tune.y > 0.5;
	const int2  wbase = tent ? int2(floor(lowPos + 0.5)) : base;
	const float edgeTol = Fluff.w > 0.0 ? Fluff.w : 0.15;
	const float farTol = min(edgeTol, kFarEdgeTol);
	[unroll] for (int y = -1; y <= 1; ++y) {
		[unroll] for (int x = -1; x <= 1; ++x) {
			const int2   c = clamp(wbase + int2(x, y), int2(0, 0), int2(LowRes.xy) - 1);
			const float4 mm = MarchTex.Load(int3(c, 0));
			float        rel, effTol;
			if (!UpsampleTapPass(mm.w, myDist, edgeTol, rel, effTol)) continue;
			const float2 off = float2(c) - lowPos;
			const float2 tw = saturate(1.0 - abs(float2(wbase + int2(x, y)) - lowPos) / 1.5);
			const float  spatial = tent ? (tw.x * tw.y) : 1.0 / (1.0 + dot(off, off));
			const float  w = (1.0 - rel / effTol) * spatial;
			sumFog += mm.x * w;
			[branch] if (glowTex) sumG += GlowTex.Load(int3(c, 0)).rgb * w;   // by w, not by fog: the glow is light added, not a property of the fog amount
			[branch] if (farTex) {
				// FarLitTex encodes tapSky in its sign: sky texels store -(lit + 1.0) < 0, land texels store lit >= 0.
				const float rawLit = FarLitTex.Load(int3(c, 0));
				const bool  tapSky = rawLit < 0.0;
				if (tapSky == mySky && (mySky || rel <= farTol)) {
					const float wf = mySky ? spatial : (1.0 - rel / farTol) * spatial;
					if (wf > 0.0) {
						const float tapLit = tapSky ? max(-rawLit - 1.0, 0.0) : rawLit;
						sumFar += FarTex.Load(int3(c, 0)) * wf;
						sumFarLit += tapLit * wf;
						wsumFar += wf;
					}
				}
			}
			sumYZ += mm.yz * (w * mm.x);
			wsum += w;
			wfog += w * mm.x;
			wsq += w * w;
		}
	}
	float  ownGlow = 0.0;
	float4 m = float4(0.0, 0.0, myDist, myDist);
#if GROUNDFOG_SPLIT_PASS == 0
	// Unify the 3 mutually-exclusive MarchPixel call sites (OwnRayTaps, no-match fallback, DebugView 2/3) into 1
	// inline copy so FXC doesn't triple kCompositePS bytecode (~906 KB -> ~650 KB) or thrash GPU instruction cache.
	const bool debugFullMarch = (FogP.w > 1.5 && FogP.w < 3.5);
	float      ownShare = 0.0;
	bool       needMarch = debugFullMarch;
	int        marchSteps = (FogP.w > 2.5) ? (int)Box.w : 64;
	if (!debugFullMarch) {
		if (wsum > 1e-5) {
			if (Tune.x > 0.0 && k < 0.999) {
				const float nEff = wsum * wsum / max(wsq, 1e-12);
				ownShare = 1.0 - smoothstep(Tune.x - 1.0, Tune.x, nEff);
				if (ownShare > 0.0) {
					needMarch = true;
					marchSteps = (int)Box.w;
				}
			}
		} else if (k < 0.999) {
			needMarch = true;
			marchSteps = (int)Box.w;
		}
	}
	float4 ownMarch = float4(0.0, 0.0, myDist, myDist);
	[branch] if (needMarch) {
		ownMarch = MarchPixel(full, noisePos, marchSteps);
	}
#endif
	if (wsum > 1e-5) {
		m.x = sumFog / wsum;
		m.yz = wfog > 1e-6 ? sumYZ / wfog : float2(0.0, myDist);
		m.w = myDist;
#if GROUNDFOG_SPLIT_PASS == 0
		if (!debugFullMarch && ownShare > 0.0) {
			ownGlow = ownShare;   // the fog here is partly the pixel's own ray: so is its glow, by the same share (Neon, reviewer 2026-11-22)
			const float wu = (1.0 - ownShare) * m.x;   // brightness and fog distance weighted by fog amount, as in the loop
			const float wo = ownShare * ownMarch.x;
			m.yz = wu + wo > 1e-6 ? (m.yz * wu + ownMarch.yz * wo) / (wu + wo) : m.yz;
			m.x = lerp(m.x, ownMarch.x, ownShare);
		}
#endif
	} else if (k < 0.999) {
#if GROUNDFOG_SPLIT_PASS == 1
		gSplitNoMatch = true;   // CompositeSplit: main discards it, left unmarked in the stencil, so the full pass draws it
#elif GROUNDFOG_SPLIT_PASS == 0
		if (!debugFullMarch) m = ownMarch;
#else
		m = MarchPixel(full, noisePos, (int)Box.w);
#endif
	}
	gGlowOwn = wsum > 1e-5 ? ownGlow : 1.0;   // where the fog takes the pixel's own ray (no tap matched, or OwnRayTaps' share), so does the glow
	gGlowUp = wsum > 1e-5 ? sumG / wsum : float3(0.0, 0.0, 0.0);
	gFarOwn = (farTex && wsum > 1e-5 && wsumFar > 1e-5) ? ownGlow : 1.0;
	gFarUp = wsumFar > 1e-5 ? sumFar / wsumFar : float4(0.0, 0.0, 0.0, 0.0);
	gFarLitUp = wsumFar > 1e-5 ? sumFarLit / wsumFar : 0.0;
#if GROUNDFOG_SPLIT_PASS == 0
	if (k > 0.0) {
		const float4 b = float4(sumB / wB, wfB > 1e-6 ? yzB / wfB : float2(0.0, dBehind), dBehind);
		const float  wo = (1.0 - k) * m.x;   // brightness and fog distance weighted by fog amount, as in the loop
		const float  wb = k * b.x;
		m.yz = wo + wb > 1e-6 ? (m.yz * wo + b.yz * wb) / (wo + wb) : m.yz;
		m.x = lerp(m.x, b.x, k);
		m.w = lerp(myDist, dBehind, k);   // CompositeOut runs the far layer, far pools and height fog to here
	}
#endif
	// GrassCover (ColorLow.w; 0 = off, skipped whole); both split passes run with it off
#if GROUNDFOG_SPLIT_PASS != 0
#elif GROUNDFOG_COVER_MASK
	if (GF_OUTDOOR_ONLY && ColorLow.w > 0.0 && myDist < 1e8) m = GrassCoverMask(full, myDist, lowPos, base, m);
#else
	if (GF_OUTDOOR_ONLY && ColorLow.w > 0.0 && myDist < 1e8) m = GrassCoverM(full, myDist, lowPos, base, m);
#endif
	// ini DebugView (diagnosis only): every pixel marches its own ray at full resolution, no upsampling; 2 = 64 steps,
	// 3 = RaymarchSteps (Box.w). DebugView 0 minus 3 is the upsampling's share of a difference, 3 minus 2 the step
	// count's. Taken here at the end: as an early return at the top it drew fxc warning X4000 (review 2026-11-14).
#if GROUNDFOG_SPLIT_PASS == 0   // both split passes run with DebugView 0 only
	if (debugFullMarch) m = ownMarch;
#endif
	return m;
}
)"

// Shared by the composite pass, kFarFogPS, and kProbeCS: FogColour, far tier (FarLayerTau, FarPoolTau), height fog, SkyPixel.
#define GROUNDFOG_FAR_CORE R"(
#ifndef GROUNDFOG_FAR_HALF
#define GROUNDFOG_FAR_HALF 0
#endif
float3 FogColour(float4 m)
{
	float3 colour = lerp(ColorLow.rgb, ColorHigh.rgb, saturate(m.y));
	const float range = max(DistFog.y - DistFog.x, 1.0);
	const float f = min(DistFog.w, pow(saturate((m.z - DistFog.x) / range), DistFog.z));
	return lerp(colour, lerp(DistColorNear.rgb, DistColorFar.rgb, f), f);
}

#if !GROUNDFOG_FAR_HALF
// ---- far tier: the ground layer beyond the wind field; its patches and the share it takes over from the field ----
uint FarHash(uint2 p)
{
	uint h = p.x * 0x8da6b343u ^ p.y * 0xd8163841u;
	h ^= h >> 13; h *= 0x2c1b3c6du; h ^= h >> 12;
	return h;
}

// Same value noise as WindShaders.h ValueNoise, so the far patches continue the near ones.
float FarNoise(float2 p)
{
	const float2 i = floor(p);
	const float2 f = p - i;
	const float2 u = f * f * (3.0 - 2.0 * f);
	const uint2 c = uint2(int2(i));
	const float a = FarHash(c) / 4294967295.0;
	const float b = FarHash(c + uint2(1, 0)) / 4294967295.0;
	const float d = FarHash(c + uint2(0, 1)) / 4294967295.0;
	const float e = FarHash(c + uint2(1, 1)) / 4294967295.0;
	return lerp(lerp(a, b, u.x), lerp(d, e, u.x), u.y);
}

// Layer thickness H (units) at world xy: the same shape as CSColumn's (WindShaders.h LayerShape; the constants and
// the two octaves must stay identical there and here, so the far tier continues the near layer).
static const float kShapeFloor = 0.15;
static const float kShapeContrast = 1.8;
static const float kShapeLevel = 0.62;   // noise value that maps to mid-height: most of the layer is low, with mounds

// Banks over the far tier: WindShaders.h BankFactor with the far tier's travel and time (FarN.xy, FarN.z = CSColumn's
// Iter.zw, Iter.y); keep the two identical.
float FarBank(float2 worldXY)
{
	if (!(Misc.x > 0.0)) return 1.0;
	const float n = FarNoise((worldXY - FarN.xy) / 8000.0 + FarN.z * float2(0.0006, 0.0004));
	return 1.0 + Misc.x * (lerp(0.45, 1.3, n) - 1.0);
}

// Highest the far layer can stand over its ground: FarP.z, x the banks' top factor while they are on (Codex review
// 2026-11-17: the pieces above FarP.z were cut although the banks raised the layer there).
float FarTopMax()
{
	return Misc.x > 0.0 ? FarP.z * (1.0 + Misc.x * 0.3) : FarP.z;
}

float FarLayerH(float2 worldXY)
{
	if (!(FarP.w > 0.0)) return FarP.z;   // even layer: no noise to evaluate
	const float2 p = (worldXY - FarN.xy) / 900.0;
	const float  n = (2.0 * FarNoise(p + FarN.z * float2(0.004, 0.0015)) + FarNoise(p * 2.0 + 19.7 + FarN.z * float2(-0.005, 0.003))) / 3.0;
	const float  shape = lerp(kShapeFloor, 1.0, saturate((n - kShapeLevel) * kShapeContrast + 0.5));
	return FarP.z * lerp(1.0, shape, FarP.w);
}

// Share of the layer the far tier carries at world xy: 1 - the field's round fade (CSColumn), 1 with no field.
float FarWeight(float2 worldXY)
{
	if (Field.w < 0.5 || Field.z < 1.0) return 1.0;
	const float r = length((worldXY - Field.xy) / Field.z - 0.5) * 2.0;
	return smoothstep(0.55, 0.95, r);
}

// ---- far layer: the ground layer beyond the wind field, on ground heights read from the land table ----
// It used to lie on a ground plane estimated per pixel from depth neighbours. Its fog then depended on the surface's
// slope, so far meshes showed their facets, depth steps showed as grain and silhouettes as lines (reports 2026-11-10,
// -11, -13; DEBUG-LEDGER.md). Now nothing is guessed from the depth buffer: the ray is walked from the field's inner
// circle to its scene point and the layer is integrated over the ground under it, as the field's march does.
//   - While the land table knows the land (the cells the game has loaded) the ground is the table's, bilinear. The
//     table is as fine as the land itself (LandG.z = 128 units): the coarse pools' table (512) left the layer, which
//     is 60 to 130 units thick, lying off the real ground on rough land (TerrainFogRepro 2026-11-13: white patches up
//     mountain sides, a worse result than the old layer when looking down from a height).
//   - The table's second channel is the share of the layer the land carries there by its slope (1 on gentle land, 0
//     on steep), worked out on the CPU over a wide baseline: fog does not lie on a mountain side. It comes from the
//     table, not from the pixel's depth, so it does not show the mesh.
//   - Beyond the known land the ground runs from the last known height toward the scene point, as far as a gentle
//     slope reaches (kFarRise): land that goes on about level carries the layer on. A scene point the gentle slope
//     does not reach (a mountain side, a far valley, anything standing high) loses it with the gap (kFarOff0,
//     kFarOff1), the sky has none (CompositeOut).
//   - All of it thins out with distance along the ray (FarThinStart, kFarThin1).
//   - Without a table (not filled yet) the ground is the level FarP.y.
// What a pixel gets depends only on where its ray runs. Tried and dropped: a level sheet (lost the fog 80 m out on a
// 5-degree slope, tools/offline/far_haze_section.py); continuing with one plane fitted to the known land (left the
// land beyond 117 m clear on the Whiterun plain); a straight line to the scene point with no limit (fogged the sky
// and every far mountain).
// GPT review 2026-11-13, six findings: the continuation's start is closed in on by bisection so it does not jump by a
// whole piece between neighbouring pixels at the edge of the known land; a ray under the estimated ground counts as
// at the ground only kFarUnder deep, and a piece is split at the ground; the continued part has its own pieces across
// the field's fade ring; the fog's distance for the colour is where the fog is; the brightness takes only the part of
// a piece inside the layer. Still an approximation: the ground between two samples is taken as linear.
Texture2D<float2> LandR : register(t6);   // ground z, slope share; unknown ground -1e30; LandG.z = 0 when unbound
static const float kFarOff0 = 150.0;      // scene point this far off the continued ground: still all of it
static const float kFarOff1 = 900.0;      // and from here none
static const float kFarRise = 0.0875;     // the continued ground rises or falls by at most this (5 degrees)
static const float kFarRiseLayers = 2.0;  // and rises by at most this many layer thicknesses in all
static const float kFarThin0 = 5000.0;    // fog this far along the ray (71 m): still all of it; see FarThinStart
static const float kFarThin1 = 30000.0;   // and from here none (430 m)
static const float kFarPixel = 0.001;     // a pixel's angle when FarN.w does not give it (1080 rows over 59 degrees: 0.00095)
static const float kFarPatch = 900.0;     // the patches' size (FarLayerH)
static const float kFarPatchRows0 = 30.0; // a patch this many pixel rows tall along the ray: still all of its shape
static const float kFarPatchRows1 = 8.0;  // and from here none (a patch is about 60 pixels wide there: it reads as a stripe)
static const float kFarPatchMean = 0.41;  // mean of FarLayerH's shape (two-octave value noise through kShape*, 2M samples)
static const float kFarStep = 256.0;      // piece length over the known land (two land vertices)
static const int   kFarKnownSteps = 64;   // such pieces at most (16384 units: the table's diagonal past the field's inner circle)
static const int   kFarEdgeSearch = 6;    // bisections toward the edge of the known land (4 units)
static const int   kFarRingSteps = 3;     // pieces of the continued ground across the field's fade ring
static const int   kFarBeyondSteps = 3;   // and past it (the patches change along it)

// Where the thinning with distance starts: kFarThin0, or the end of the field's fade ring (0.475 x Field.z) when that
// is further. The field's own fog does not thin with distance, so the far layer and far pools must take over from it
// at full strength at the ring's end whatever the field's size (5000 lay past the ring of an 8192 field only: 3891;
// 12288 ends at 5837, 16384 at 7782). The distance is measured along the ray from the eye, the ring from the field's
// centre: for an eye off the centre, or looking down from above, the fog at the ring's end is that much further
// along the ray and has begun to thin (0.5 % 1000 units past the start, 2 % at 2000: the smoothstep starts flat).
float FarThinStart()
{
	return Field.w > 0.5 ? max(kFarThin0, 0.475 * Field.z) : kFarThin0;
}
)" R"(
// Distance along the ray (world origin e, unit dir) at which it leaves the circle of radius R around the field's
// centre; 0 when it starts outside. a_none = the ray never leaves it (straight up or down inside).
float FarCircleExit(float3 e, float3 dir, float R, out bool a_none)
{
	a_none = false;
	const float2 oc = e.xy - (Field.xy + 0.5 * Field.z);
	const float  c = dot(oc, oc) - R * R;
	if (!(c < 0.0)) return 0.0;
	const float a = dot(dir.xy, dir.xy);
	if (!(a > 1e-8)) {
		a_none = true;
		return 0.0;
	}
	const float b = dot(oc, dir.xy);
	return (-b + sqrt(max(b * b - a * c, 0.0))) / a;
}
)" R"(
// Ground and slope share of the land table at world xy (bilinear); false off the table or next to an unknown vertex.
bool FarGround(float2 xy, out float a_ground, out float a_share)
{
	a_ground = 0.0;
	a_share = 1.0;
	if (!(LandG.z > 0.0) || !(LandG.w >= 2.0)) return false;
	const float2 g = (xy - LandG.xy) / LandG.z;
	const float  last = LandG.w - 1.0;
	if (any(g < 0.0) || any(g > last)) return false;
	const int2   c = clamp(int2(floor(g)), 0, (int)LandG.w - 2);
	const float2 f = saturate(g - float2(c));
	const float2 v00 = LandR.Load(int3(c, 0));
	const float2 v10 = LandR.Load(int3(c + int2(1, 0), 0));
	const float2 v01 = LandR.Load(int3(c + int2(0, 1), 0));
	const float2 v11 = LandR.Load(int3(c + int2(1, 1), 0));
	if (!(min(min(v00.x, v10.x), min(v01.x, v11.x)) > -1e29)) return false;
	const float2 v = lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
	a_ground = v.x;
	a_share = saturate(v.y);
	return true;
}

)" R"(
// One piece of the far layer: the ray from ta to tb over ground ga and gb under its ends (linear between), thickness
// and share at its middle. Heights are signed: the part above the ground integrates the layer's profile, the part
// under it down to the thickest patch's depth (the estimate smooths over a hollow there) counts at the ground's
// density, deeper is not fog (the estimate is wrong there). `under` is that depth: the layer's thickness over the land
// table, 0 over the continued ground (see FarLayerTau).
// Centre of what an evenly dense piece of optical depth t absorbs, as a fraction of its length: 1/t - e^-t / (1 - e^-t),
// 1/2 for a thin piece, toward its front for an opaque one. The series below 0.05 avoids the loss of digits in
// 1 - e^-t (reviewer 2026-11-13).
float FarCentre(float t)
{
	return t < 0.05 ? 0.5 - t / 12.0 : 1.0 / t - exp(-t) / (1.0 - exp(-t));
}

// The far tier's own profile (FarProfileSpan, FarProfileDensity, kFarMinSteepness) is in GROUNDFOG_PROFILE_CORE.


// Where along a piece's fog-bearing part its fog lies: the far profile's centre of mass, as a fraction 0..1 of that
// part, for a piece whose height over the ground runs evenly from xa H to xb H (both within the layer). With
// k = a (xb - xa) and s the fraction, the density is E exp(-k s) - c (E = exp(-a xa), c = exp(-a)):
//   mass   = E (1 - exp(-k)) / k - c,
//   moment = E (1 - exp(-k) (1 + k)) / k^2 - c / 2,   centre = moment / mass  (0.5 for an even density, k = 0).
// Taken as even (0.5) the fog of a long descending piece sat too near the eye: the profile is densest at its low
// end, more so since it goes to zero at the top (offline check 2026-11-23: 0.025 alpha at 20000 units).
float FarProfileCentre(float xa, float xb, float a)
{
	a = max(a, kFarMinSteepness);
	const float k = a * (xb - xa);
	const float E = exp(-a * xa);
	const float c = exp(-a);
	const float ek = exp(-k);
	const float g0 = abs(k) < 0.05 ? 1.0 - k * (0.5 - k / 6.0) : (1.0 - ek) / k;
	const float g1 = abs(k) < 0.05 ? 0.5 - k * (1.0 / 3.0 - k / 8.0) : (1.0 - ek * (1.0 + k)) / (k * k);
	const float mass = E * g0 - c;
	return mass > 1e-6 ? saturate((E * g1 - 0.5 * c) / mass) : 0.5;
}

void FarPiece(float3 e, float3 dir, float ta, float tb, float ga, float gb, float keep, float under, inout float tau, inout float sumW, inout float sumB, inout float sumT)
{
	if (!(tb > ta) || !(keep > 0.0)) return;
	const float ha = e.z + dir.z * ta - ga;
	const float hb = e.z + dir.z * tb - gb;
	if (min(ha, hb) >= FarTopMax() || max(ha, hb) <= -under) return;   // most pieces of a ray that looks down end here
	const float2 xy = e.xy + dir.xy * (0.5 * (ta + tb));
	const float len = tb - ta;
	const float dh = abs(ha - hb);
	// The patches seen at a grazing angle far away are squeezed into rows a few pixels tall and many wide: they came
	// out as white stripes across far hills where the even layer is a smooth haze (TerrainFogRepro plains_n
	// 2026-11-13). So the patches are filtered by the ground one pixel row covers along the ray here: the fewer rows
	// a patch is tall, the nearer the layer is to its mean thickness.
	const float pixel = FarN.w > 0.0 ? FarN.w : kFarPixel;   // the CPU's value from the projection and the render height
	const float covered = 0.5 * (ta + tb) * pixel * len / max(dh, 1e-4 * len);
	const float even = smoothstep(kFarPatch / kFarPatchRows0, kFarPatch / kFarPatchRows1, covered);
	const float fb = FarBank(xy);
	const float H = lerp(FarLayerH(xy), FarP.z * lerp(1.0, kFarPatchMean, saturate(FarP.w)), even) * fb;
	if (H < 1.0) return;
	const float a = FogP.y;
	const float ca = clamp(ha, 0.0, H);
	const float cb = clamp(hb, 0.0, H);
	float t;
	float u1 = 0.0;   // the part of the piece that holds fog, as fractions of its length
	float u2 = 1.0;
	float cen = 0.5;  // where in that part the fog lies when it is thin (FarProfileCentre); 0.5 = even
	// Under the ground the density is the ground's, fading to none at `under` deep: a ramp, so that a piece lying
	// about level near that depth does not switch between all and nothing (GPT review 2026-11-13).
	const float rho0 = FarProfileDensity(0.0, H, a);
	if (dh > 1e-3 * H) {
		const float inLayer = H * FarProfileSpan(ca, cb, H, a);                                        // units of height x relative density
		float below = 0.0;
		if (under > 0.0) {
			const float ua = clamp(ha, -under, 0.0);
			const float ub = clamp(hb, -under, 0.0);
			below = abs((ua - ub) + (ua * ua - ub * ub) / (2.0 * under)) * rho0;
		}
		t = FogP.x * (inLayer + below) * (len / dh) / kUnitsPerMetre;
		u1 = saturate((ha - clamp(ha, -under, H)) / (ha - hb));
		u2 = saturate((ha - clamp(hb, -under, H)) / (ha - hb));
		if (below <= 0.0) cen = FarProfileCentre(ca / H, cb / H, a);   // with a part under the ground: left even
	} else {
		const float h = 0.5 * (ha + hb);
		// max(): the continued ground's calls pass a literal 0, which the compiler flagged here (X4008) though never divided by
		const float rho = h >= 0.0 ? FarProfileDensity(h, H, a) : (under > 0.0 ? rho0 * saturate(1.0 + h / max(under, 1e-3)) : 0.0);
		t = FogP.x * rho * (len / kUnitsPerMetre);
	}
	t *= keep * FarP.x * lerp(1.0, fb, Fluff3.w);   // the banks' density share (BankDensity), as CSColumn's W
	// What this piece shows: what it absorbed, by how far along the ray its fog lies (see FarLayerTau: thinner with
	// distance). Brightness and mean distance take the same weights, so a piece thinned to nothing does not colour
	// the rest (GPT review 2026-11-13).
	// Where the piece's fog is seen: the centre of what it absorbs (density taken as even over its fog-bearing part).
	// An opaque piece absorbs at its front; read at its middle, long pieces lost the layer too early and the result
	// changed with how the ray was cut into pieces (reviewer 2026-11-13).
	// The field's share (FarWeight) is read there too, not at the piece's middle: across the field's fade ring the
	// share changes within one piece, and read at the middle the far layer came out up to half again too strong just
	// inside the ring (reviewer 2026-11-13: 0.050 against 0.033). Twice, since the share changes how opaque the piece
	// is and with that where its centre lies.
	// FarCentre is for an even density (0.5 when thin, toward the front when opaque): scaled by where the profile
	// really puts the fog, 2 cen (1 for an even density).
	float tFog = lerp(ta, tb, lerp(u1, u2, saturate(FarCentre(t) * 2.0 * cen)));
	float share = FarWeight(e.xy + dir.xy * tFog);
	tFog = lerp(ta, tb, lerp(u1, u2, saturate(FarCentre(t * share) * 2.0 * cen)));
	share = FarWeight(e.xy + dir.xy * tFog);
	t *= share;
	if (!(t > 0.0)) return;
	const float shown = exp(-tau) * (1.0 - exp(-t)) * (1.0 - smoothstep(FarThinStart(), kFarThin1, tFog));
	sumW += shown;
	[branch] if (GF_OUTDOOR_ONLY && SunShadowP.x > 0.0) {
		// the whole layer above (not x the field's share: the field carries the rest of the same fog)
		const float above = FogP.x * H * FarProfileSpan(0.5 * (ca + cb), H, H, a) / kUnitsPerMetre * keep * FarP.x * lerp(1.0, fb, Fluff3.w);
		sumB += shown * SunBright(0.5 * (ca + cb) / H, SunTauVertical(above));
	} else {
		sumB += shown * (0.5 * (ca + cb) / H);
	}
	sumT += shown * tFog;
	tau += t;
}

// Optical depth of the far layer along the ray (eye relative to PosAdjust, unit dir) up to the scene point at `dist`.
// Returns tau; a_bright = absorption-weighted height fraction h/H for the colour, as the march; a_meanT = the
// absorption-weighted distance of the fog along the ray (for the distance colour, as FarPoolTau).
float FarLayerTau(float3 eye, float3 dir, float dist, out float a_bright, out float a_meanT)
{
	a_bright = 0.7;
	a_meanT = dist;
	if (!(FarP.x > 0.0) || !(FogP.x > 0.0) || !(dist < 1e8) || !(FarP.z >= 1.0)) return 0.0;
	const float3 e = PosAdjust.xyz + eye;
	float t0 = 0.0;
	float tRing = 0.0;
	if (Field.w > 0.5 && Field.z >= 1.0) {
		bool none;
		t0 = FarCircleExit(e, dir, 0.275 * Field.z, none);      // r = 0.55 of the half size: FarWeight is 0 inside
		if (none) return 0.0;
		tRing = FarCircleExit(e, dir, 0.475 * Field.z, none);   // r = 0.95: FarWeight is 1 from here
		if (none) tRing = dist;
	}
	if (!(dist > t0)) return 0.0;
	float tau = 0.0;
	float sumW = 0.0;
	float sumB = 0.0;
	float sumT = 0.0;
	// Known land.
	float tK = t0;
	float gK = FarP.y;
	float sK = 1.0;
	if (FarGround(e.xy + dir.xy * t0, gK, sK)) {
		// Pieces starting at or past kFarThin1 have 1 - smoothstep(FarThinStart(), kFarThin1, tFog) == 0, so shown == 0.
		[loop] for (int k = 0; k < kFarKnownSteps && tK < dist && tK < kFarThin1; ++k) {
			const float tN = min(tK + kFarStep, dist);
			float gN, sN;
			if (!FarGround(e.xy + dir.xy * tN, gN, sN)) {
				// The edge of the known land lies inside this piece: close in on it, so that the continuation starts
				// at (nearly) the same place for neighbouring pixels.
				float lo = tK;
				float hi = tN;
				float gLo = gK;
				float sLo = sK;
				for (int b = 0; b < kFarEdgeSearch; ++b) {
					const float mid = 0.5 * (lo + hi);
					float gM, sM;
					if (FarGround(e.xy + dir.xy * mid, gM, sM)) {
						lo = mid;
						gLo = gM;
						sLo = sM;
					} else {
						hi = mid;
					}
				}
				FarPiece(e, dir, tK, lo, gK, gLo, 0.5 * (sK + sLo), FarP.z, tau, sumW, sumB, sumT);
				tK = lo;
				gK = gLo;
				sK = sLo;
				break;
			}
			FarPiece(e, dir, tK, tN, gK, gN, 0.5 * (sK + sN), FarP.z, tau, sumW, sumB, sumT);
			tK = tN;
			gK = gN;
			sK = sN;
		}
	} else {
		gK = FarP.y;
		sK = 1.0;
	}
	// Beyond the known land. If tK >= kFarThin1 every piece ahead has shown == 0 (distance thinning is 0 from kFarThin1).
	if (tK < dist && tK < kFarThin1) {
		const float len = dist - tK;
		// Upward the continued ground is also held to kFarRiseLayers thicknesses in all: a scene point within the
		// 5-degree reach may be the top of a far tree or wall, not land, and that reach grows with distance (500 units
		// at 230 m), so far things were fogged to their tops (reviewer 2026-11-13). Fog lies in low ground: land that
		// rises further stands out of it.
		const float slope = clamp((e.z + dir.z * dist - gK) / len, -kFarRise, min(kFarRise, kFarRiseLayers * FarP.z / len));
		const float off = abs(e.z + dir.z * dist - (gK + slope * len));
		const float keep = 1.0 - smoothstep(kFarOff0, kFarOff1, off);
		if (keep > 0.0) {
			// The continued ground starts at the last known height. A scene point lower than the gentle slope reaches
			// (a far basin, a steady downhill) has the ground laid through itself instead, the one height known out
			// there, so the ray stays above it: from the last known height the ray ran under the ground for a long way,
			// which counted as fog filled basins with flat white and counted as nothing lost the layer on a downhill
			// (TerrainFogRepro plains_high, HatchRepro -10 degrees, 2026-11-13). A scene point higher than the slope
			// reaches (a wall, a mountain side) keeps the ground from the last known height and stands clear above it.
			const float g0 = min(gK, e.z + dir.z * dist - slope * len);
			// Height above the continued ground is linear in t: only the stretch within the layer's reach matters.
			const float hK = e.z + dir.z * tK - g0;
			const float rate = dir.z - slope;
			float ta = tK;
			float tb = dist;
			if (abs(rate) > 1e-6) {
				const float tTop = tK + (FarTopMax() - hK) / rate;
				const float tBot = tK - hK / rate;
				ta = max(ta, min(tTop, tBot));
				tb = min(tb, max(tTop, tBot));
			} else if (hK >= FarTopMax() || hK < 0.0) {
				ta = tb;
			}
			const float tr = clamp(tRing, ta, tb);
			int k;
			for (k = 0; k < kFarRingSteps; ++k) {
				const float pa = lerp(ta, tr, k / (float)kFarRingSteps);
				if (pa >= kFarThin1) break;
				const float pb = lerp(ta, tr, (k + 1) / (float)kFarRingSteps);
				FarPiece(e, dir, pa, pb, g0 + slope * (pa - tK), g0 + slope * (pb - tK), keep, 0.0, tau, sumW, sumB, sumT);
			}
			for (k = 0; k < kFarBeyondSteps; ++k) {
				const float pa = lerp(tr, tb, k / (float)kFarBeyondSteps);
				if (pa >= kFarThin1) break;
				const float pb = lerp(tr, tb, (k + 1) / (float)kFarBeyondSteps);
				FarPiece(e, dir, pa, pb, g0 + slope * (pa - tK), g0 + slope * (pb - tK), keep, 0.0, tau, sumW, sumB, sumT);
			}
		}
	}
	if (sumW > 1e-6) {
		a_bright = sumB / sumW;
		a_meanT = sumT / sumW;
	}
	// The far layer thins out with distance (user 2026-11-13: beside the game's own distance fog a ground layer that
	// stays opaque to the horizon looks foreign): each bit of fog shows by how far along the ray it lies, from all of
	// it at FarThinStart to none at kFarThin1. Near fog still hides far fog in full (the weights apply to what each
	// piece absorbed, not to its density: at a grazing angle a thinned density would still be opaque).
	return -log(max(1.0 - sumW, 1e-6));
}
)" R"(
// ---- far pools: the coarse grid's pooled fog beyond the wind field (CoarsePools) ----
// Its own medium in absolute heights: the coarse ground and pool depth sampled along the ray. It takes no ground plane
// from the depth buffer (GPT design review 2026-11-08: an absolute lid does not fit the far layer's fixed-thickness
// integral over that plane on slopes): the ray up to its scene point is open air, so every part of it under the lid
// is fog. Hands over from the field's pools with FarWeight, as the far layer.
Texture2D<float2> CoarseR : register(t5);   // ground z, pool depth; unknown ground -1e30; unbound = no far pools
static const int   kFarPoolMinSteps = 10;   // short windows: the field's fade still needs several shares
static const int   kFarPoolMaxSteps = 24;
static const float kFarPoolMinPiece = 512.0;   // one coarse cell

// Coarse ground (bilinear), the pool's lid and a fade over the grid's last two cells at world xy; false off the grid,
// next to an unknown cell or without a pool (bilinear depth < 1, as CSColumn's coarse block). The lid mixes only the
// pooled corners' lids (ground + depth, weights renormalised): the plain bilinear lid also mixed in the ground of a
// corner without a pool, so next to a cliff it rose toward the cliff top (reviewer 2026-11-08: dense fog 100 units
// above a 200-unit level lid). In a basin every pooled corner has the same lid, so it is unchanged there.
bool CoarsePoolAt(float2 xy, out float a_ground, out float a_lid, out float a_fade)
{
	a_ground = 0.0;
	a_lid = 0.0;
	a_fade = 0.0;
	const float2 g = (xy - PoolG.xy) / PoolG.z;
	const float  last = PoolG.w - 1.0;
	if (any(g < 0.0) || any(g > last)) return false;
	const int2   c = clamp(int2(floor(g)), 0, (int)PoolG.w - 2);
	const float2 f = saturate(g - float2(c));
	const float2 c00 = CoarseR.Load(int3(c, 0));
	const float2 c10 = CoarseR.Load(int3(c + int2(1, 0), 0));
	const float2 c01 = CoarseR.Load(int3(c + int2(0, 1), 0));
	const float2 c11 = CoarseR.Load(int3(c + int2(1, 1), 0));
	if (!(min(min(c00.x, c10.x), min(c01.x, c11.x)) > -1e29)) return false;
	const float4 w = float4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
	const float4 d = float4(c00.y, c10.y, c01.y, c11.y);
	if (!(dot(w, d) >= 1.0)) return false;
	const float4 wp = w * saturate(d);   // pooled corners only (depth >= 1 -> full weight)
	const float  sw = wp.x + wp.y + wp.z + wp.w;
	if (!(sw > 1e-6)) return false;
	a_ground = dot(w, float4(c00.x, c10.x, c01.x, c11.x));
	a_lid = dot(wp, float4(c00.x, c10.x, c01.x, c11.x) + d) / sw;
	a_fade = saturate(min(min(g.x, g.y), min(last - g.x, last - g.y)) / 2.0);
	return a_fade > 0.0;
}

// Optical depth of the far pools along the ray (eye relative to PosAdjust, unit dir) up to `dist`; a_bright as
// FarLayerTau, a_meanT the absorption-weighted distance of the fog along the ray (for the distance colour). The window
// runs from where the ray drops under the highest lid (PoolF.z), leaves the field's inner circle (FarWeight 0: the
// field's own pools) and enters the grid, to the scene point, the grid's edge or (rising) the highest lid; it is cut
// into pieces of about one coarse cell (kFarPoolMinSteps to kFarPoolMaxSteps). Per piece the ground, lid and share at its middle.
// Fog fills the air under the lid: above the coarse ground with the tall layer's profile (kUpperSteepness, height
// H = lid - ground held to PoolF.y), and below the coarse ground (a bilinear ground over a hollow floor sits above the
// real one; next to a cliff the ground rises above the lid) at the density at the ground, up to the lid. Heights are
// linear along a piece, so both parts integrate exactly. Like the far layer it thins out with distance (FarThinStart,
// kFarThin1; weights on what each piece absorbed): the returned optical depth is -log(1 - the weighted sum).
float FarPoolTau(float3 eye, float3 dir, float dist, out float a_bright, out float a_meanT)
{
	a_bright = 0.7;
	a_meanT = dist;
	if (!(PoolF.x > 0.0) || !(PoolF.y >= 1.0) || !(PoolG.z > 0.0) || !(PoolG.w >= 2.0)) return 0.0;
	const float3 e = PosAdjust.xyz + eye;
	const float2 inv = 1.0 / (abs(dir.xy) > 1e-6 ? dir.xy : 1e-6);
	const float2 ta = (PoolG.xy - e.xy) * inv;
	const float2 tb = (PoolG.xy + PoolG.z * (PoolG.w - 1.0) - e.xy) * inv;
	float t0 = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), 0.0);
	float t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), dist);
	if (e.z > PoolF.z) {
		if (!(dir.z < -1e-6)) return 0.0;
		t0 = max(t0, (PoolF.z - e.z) / dir.z);
	} else if (dir.z > 1e-6) {
		// Rising out of a pool: the window ends at the highest lid, so the pieces sit where the fog is (GPT review
		// 2026-11-08: a sky ray from inside a valley pool spread 10 pieces to the grid edge, 3.8x the optical depth).
		t1 = min(t1, (PoolF.z - e.z) / dir.z);
	}
	if (Field.w > 0.5 && Field.z >= 1.0) {
		const float2 oc = e.xy - (Field.xy + 0.5 * Field.z);
		const float  R = 0.275 * Field.z;   // r = 0.55 of the half size
		const float  c = dot(oc, oc) - R * R;
		if (c < 0.0) {
			const float a = dot(dir.xy, dir.xy);
			if (!(a > 1e-8)) return 0.0;   // straight down inside the field
			const float b = dot(oc, dir.xy);
			t0 = max(t0, (-b + sqrt(max(b * b - a * c, 0.0))) / a);
		}
	}
	if (!(t1 > t0)) return 0.0;
	// Pieces of about one coarse cell (reviewer 2026-11-08: 10 pieces over ~20000 units were 3-4 cells long, so narrow
	// pools came and went as the grid recentred and the hand-over shares no longer added up).
	const int   steps = clamp((int)ceil((t1 - t0) / kFarPoolMinPiece), kFarPoolMinSteps, kFarPoolMaxSteps);
	const float aUp = kUpperSteepness;
	const float rho0 = PoolF.x * ProfileDensity(0.0, 1.0, aUp, 0.0);   // per metre at the ground (W / (H / 70) = PoolF.x)
	float tau = 0.0;
	float sumW = 0.0;
	float sumB = 0.0;
	float sumT = 0.0;
	[loop] for (int k = 0; k < steps; ++k) {
		const float tA = lerp(t0, t1, k / (float)steps);
		if (tA >= kFarThin1) break;   // remaining pieces have tFog >= tA >= kFarThin1, so distance thinning gives shown == 0
		const float tB = lerp(t0, t1, (k + 1) / (float)steps);
		const float2 xy = e.xy + dir.xy * (0.5 * (tA + tB));
		float g, lid, fade;
		if (!CoarsePoolAt(xy, g, lid, fade)) continue;
		// Where the fine ground disagrees with the coarse one (a cliff between coarse samples) the field fades its own
		// pool (CSColumn agree) and this one has no fine ground to test: across the field's fade the look blends from
		// the field's shape to this one. Taking the field's factor here too was tried and left a step at the field's
		// square edge (offline check 2026-11-08), so the shares stay 1 - edge and edge.
		const float share = FarWeight(xy) * fade;
		const float H = min(lid - g, PoolF.y);       // profile part (when >= 1)
		const float floorTop = min(g, lid);           // top of the part below the coarse ground
		const float top = H >= 1.0 ? g + H : floorTop;
		const float zA = e.z + dir.z * tA;
		const float zB = e.z + dir.z * tB;
		if (share <= 0.0 || min(zA, zB) >= top) continue;
		const float len = tB - tA;
		const float dz = abs(zA - zB);
		float t = 0.0;
		float below;
		if (dz > 1e-3) {
			below = saturate((floorTop - min(zA, zB)) / dz);
			if (H >= 1.0) t = FogP.x * (H / kUnitsPerMetre) * PoolF.x * ProfileSpan(zA - g, zB - g, H, aUp, 0.0) * (len / dz);
		} else {
			const float z = 0.5 * (zA + zB);
			below = z < floorTop ? 1.0 : 0.0;
			if (H >= 1.0 && z >= g && z < g + H) t = FogP.x * PoolF.x * ProfileDensity(z - g, H, aUp, 0.0) * (len / kUnitsPerMetre);
		}
		t = (t + FogP.x * rho0 * below * (len / kUnitsPerMetre)) * share;
		const float zMid = 0.5 * (zA + zB);
		// Thinner with distance, as the far layer (FarPiece, FarLayerTau): what the piece absorbed shows by how far along
		// the ray its fog lies, the centre of what it absorbs over its part under the top (density taken as even there).
		float u1 = 0.0;
		float u2 = 1.0;
		if (dz > 1e-3) {
			const float uTop = saturate((top - zA) / (zB - zA));
			if (zB > zA) u2 = uTop;
			else u1 = uTop;
		}
		const float centre = FarCentre(t);
		const float tFog = lerp(tA, tB, lerp(u1, u2, centre));
		const float shown = exp(-tau) * (1.0 - exp(-t)) * (1.0 - smoothstep(FarThinStart(), kFarThin1, tFog));
		sumW += shown;
		[branch] if (GF_OUTDOOR_ONLY && SunShadowP.x > 0.0) {
			// profile part above zMid, plus the even part under the coarse ground up to its top (not x share, as the far layer)
			float above = H >= 1.0 ? FogP.x * (H / kUnitsPerMetre) * PoolF.x * ProfileSpan(clamp(zMid - g, 0.0, H), H, H, aUp, 0.0) : 0.0;
			above += FogP.x * rho0 * max(floorTop - zMid, 0.0) / kUnitsPerMetre;
			sumB += shown * SunBright(saturate((zMid - floorTop) / max(top - floorTop, 1.0)), SunTauVertical(above));
		} else {
			sumB += shown * saturate((zMid - floorTop) / max(top - floorTop, 1.0));
		}
		sumT += shown * tFog;
		tau += t;
	}
	if (sumW > 1e-6) {
		a_bright = sumB / sumW;
		a_meanT = sumT / sumW;
	}
	return -log(max(1.0 - sumW, 1e-6));   // within FarThinStart the same as tau
}
#endif

// Optical depth of the height fog along the ray from the eye to distance `dist`: density HeightP.x * exp(-h * k)
// with h the height above HeightP.z and k = HeightP.y. Closed form (h(t) = h0 + dir.z t):
//   tau = D * (exp(-h0 k) - exp(-hL k)) / (dir.z k),  or  D * L * exp(-hmid k) for a nearly level ray.
// Each exponent is clamped on its own, so a ray far below the base cannot overflow a product.
float HeightFogTau(float3 eye, float3 dir, float dist)
{
	if (!(HeightP.x > 0.0)) return 0.0;
	const float L = min(dist, HeightP.w);
	const float k = HeightP.y;
	const float h0 = PosAdjust.z + eye.z - HeightP.z;
	const float hL = h0 + dir.z * L;
	// tau = D * L * exp(-k min(h0, hL)) * (1 - exp(-x)) / x with x = k |hL - h0|: one exponent, never a difference
	// of two clamped ones (GPT review 2026-11-07: deep below the base both clamped to the same value and gave 0).
	const float x = k * abs(hL - h0);
	const float phi = x < 1e-3 ? 1.0 - 0.5 * x + x * x / 6.0 : (1.0 - exp(-x)) / x;
	const float tau = L * exp(clamp(-k * min(h0, hL), -80.0, 80.0)) * phi;
	return min(HeightP.x * tau, 1e30);   // finite; alpha saturates in CompositeOut, the colour uses the real value
}

// Colour of the height fog: the game's distance fog colour at the mean distance the light comes from (taken as
// for an even fog of the same optical depth over L).
float3 HeightFogColour(float tau, float L)
{
	float mean = 0.5 * L;
	if (tau > 1e-3) {
		const float t = exp(-tau);
		mean = L * saturate(1.0 / tau - t / max(1.0 - t, 1e-6));
	}
	const float range = max(DistFog.y - DistFog.x, 1.0);
	return lerp(DistColorNear.rgb, DistColorFar.rgb, saturate((mean - DistFog.x) / range));
}

// The sky (depth at the far plane) is not a scene point: the far layer's continued ground must not run up to it.
// DepthP.y < 0: depth grows with distance (far plane at 1); otherwise it is reversed (far plane at 0).
bool SkyPixel(int2 full)
{
	const float depthRaw = ReadSceneDepth(full);
	return DepthP.y < 0.0 ? depthRaw >= 1.0 - 1e-7 : depthRaw <= 1e-7;
}
)"

#define GROUNDFOG_COMPOSITE_OUT R"(
// Relief (ini [Render] ReliefGain = ColorHigh.w, 0 = off): CSColumn's height factor's departure s - 1 on the column grid
// (WindSim relief, x known). The march's brightness is the height fraction h / H, so a lowered top keeps the brightness of an
// undisturbed one; measured against the undisturbed top a trough is darker by about G (1 - s), G = 0.06 to 0.09 (design A
// r07; light from above). Unbound reads 0: no shading.
Texture2D<float> ReliefCols : register(t7);

// Indoor openness (ReliefCols, 0 = against a wall .. 1 = open floor) at world point a_wp. False where it has none of its
// own: outside the field, an invalid navmesh hole (tap.wFloor == 0) or a floor above a_wp (beyond kIndoorZJump).
bool SampleIndoorOpenAt(float3 a_wp, out float a_open)
{
	a_open = 1.0;
	const float2 rcuv = (a_wp.xy - Field.xy) / Field.z;
	if (!(all(rcuv >= 0.0) && all(rcuv <= 1.0))) return false;
	[branch] if (IndoorSideBitsOn()) {
		const IndoorTap tap = SampleIndoorTap(rcuv);
		if (!(tap.wFloor > 1e-6 && a_wp.z >= (tap.col.z / max(tap.col.w, 1e-6)) - kIndoorZJump)) return false;
		const float4 rv = saturate(float4(
			ReliefCols.Load(int3(tap.c0, 0)),
			ReliefCols.Load(int3(tap.c1, 0)),
			ReliefCols.Load(int3(tap.c2, 0)),
			ReliefCols.Load(int3(tap.c3, 0))));
		a_open = saturate(dot(tap.passW, rv) / tap.wFloor);
		return true;
	}
	const int2   ic = IndoorCoord(rcuv);
	const float4 c0 = Columns.Load(int3(ic, 0));
	if (!(c0.w >= 0.5 && a_wp.z >= (c0.z / c0.w) - kIndoorZJump)) return false;
	a_open = saturate(ReliefCols.Load(int3(ic, 0)));
	return true;
}

// The openness of the fog this pixel's ray holds: at its absorption-weighted distance a_m.z first; where that point has none
// (a hole or a step edge, often right beside a wall at open ~0.1), the mean of the valid points of a bracket along the ray
// (0.5 m.z and halfway on toward the surface, then 0.25 m.z and 3/4 of the way to the surface), and 1.0 only where all of
// those miss too. Snapping straight to 1.0 doubled the fog's brightness along wall-side holes (2026-12-10 edge glow).
float IndoorOpenAlongRay(float3 a_eye, float3 a_dir, float4 a_m)
{
	const float3 o = PosAdjust.xyz + a_eye;
	const float  mz = min(a_m.z, a_m.w);
	float        open;
	if (SampleIndoorOpenAt(o + a_dir * mz, open)) return open;
	const float tA = mz * 0.5;
	const float tB = lerp(mz, a_m.w, 0.5);
	float       oA, oB;
	const bool  vA = SampleIndoorOpenAt(o + a_dir * tA, oA);
	const bool  vB = SampleIndoorOpenAt(o + a_dir * tB, oB);
	if (vA || vB) return ((vA ? oA : 0.0) + (vB ? oB : 0.0)) / ((vA ? 1.0 : 0.0) + (vB ? 1.0 : 0.0));
	const float tC = mz * 0.25;
	const float tD = lerp(mz, a_m.w, 0.75);
	float       oC, oD;
	const bool  vC = SampleIndoorOpenAt(o + a_dir * tC, oC);
	const bool  vD = SampleIndoorOpenAt(o + a_dir * tD, oD);
	if (vC || vD) return ((vC ? oC : 0.0) + (vD ? oD : 0.0)) / ((vC ? 1.0 : 0.0) + (vD ? 1.0 : 0.0));
	return 1.0;
}
)" R"(

// Stylized tone ramp (t27 StylizedLutTex, HandP.w; 0 = off): 256 x 96 sRGB, three 32-row bands at V = 1/6 (outdoor day),
// 3/6 (indoor dungeon) and 5/6 (dusk / night), U = the fog's brightness. Indoors band 1; outdoors band 0 and band 2 by the
// sun's height, straight from one to the other (never through band 1). Only the hue is taken: the ramp colour is scaled to
// a_cF's luminance, so the fog keeps its brightness (and the indoor openness shade and lift after it act as before).
float3 StylizedLutTone(float3 a_cF, float a_bright)
{
	const float lutU = saturate(a_bright);
	float3      lutSrgb;
	if (IsIndoor()) {
		lutSrgb = StylizedLutTex.SampleLevel(LinearClamp, float2(lutU, 0.5), 0).rgb;
	} else {
		const float  dayF = saturate(SunDir.z * 3.0);
		const float3 lDay = StylizedLutTex.SampleLevel(LinearClamp, float2(lutU, 1.0 / 6.0), 0).rgb;
		const float3 lTwil = StylizedLutTex.SampleLevel(LinearClamp, float2(lutU, 5.0 / 6.0), 0).rgb;
		lutSrgb = lerp(lTwil, lDay, dayF);
	}
	const float3 lutLin = pow(max(lutSrgb, 0.0), 2.2);
	const float  cfLum = dot(a_cF, float3(0.2126, 0.7152, 0.0722));
	const float  lutLum = dot(lutLin, float3(0.2126, 0.7152, 0.0722));
	if (!(cfLum > 1e-5 && lutLum > 1e-4)) return a_cF;
	return lerp(a_cF, lutLin * (cfLum / lutLum), saturate(HandP.w));
}

// What the composite writes for m at pixel `full`; alpha 0 where it discards (the probe records the same value).
// Layered front to back: wind field fog, far ground layer, height fog: alpha = 1 - (1 - aF)(1 - aG)(1 - aH).
float4 CompositeOut(float4 m, int2 full)
{
	const float aF = IsIndoor() ? min(saturate(m.x), saturate(Body.w) * saturate(IndoorP.w)) : saturate(m.x);
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(full, eye, dir, dist);
	// ThinFogStart: a thin low thing takes the media behind it along its own ray, so the far layer, far pools and height
	// fog run to CompositeM's m.w (the surface behind it; dist for every other pixel, and always while the setting is 0).
#if GROUNDFOG_SPLIT_PASS == 0
	const float distB = (LowRes.w > 0.0 || ColorLow.w > 0.0) && m.w > dist && m.w < 1e8 ? m.w : dist;   // GrassCover likewise
#else
	const float distB = dist;
#endif
	float  aG = 0.0;
	float3 farPremul = float3(0.0, 0.0, 0.0);
	float  farLit = 0.0;
#if GF_OUTDOOR_ONLY
#if GROUNDFOG_FAR_HALF
	// Split A (FarFogHalfRes): far layer and far pools come from kFarFogPS; edge/unmatched pixels were discarded to Split B.
	aG = saturate(gFarUp.a);
	farPremul = gFarUp.rgb;
	farLit = gFarLitUp;
#else
	// Full-res far fog (always in Split B and when FarFogHalfRes is off; blended by gFarOwn in single-pass CompositePS / kProbeCS).
#if GROUNDFOG_SPLIT_PASS == 2
	const float farOwn = 1.0;
#else
	const float farOwn = Body.y > 0.5 && !(FogP.w > 1.5 && FogP.w < 3.5) ? gFarOwn : 1.0;
#endif
	[branch] if (farOwn <= 0.0) {
		aG = saturate(gFarUp.a);
		farPremul = gFarUp.rgb;
		farLit = gFarLitUp;
	} else {
		float brightG = 0.7;
		float meanL = dist;
		float tauL = 0.0;
		if (!SkyPixel(full)) tauL = FarLayerTau(eye, dir, distB, brightG, meanL);
		// Far pools share the far layer's place in the stack (both lie on the ground beyond the field): optical depths
		// add, brightness weighted by them.
		float brightP, meanP;
		const float tauP = FarPoolTau(eye, dir, distB, brightP, meanP);
		const float tauG = tauL + tauP;
		float meanG = meanL;   // where each one's fog lies along the ray (reviewer 2026-11-08, GPT 2026-11-13)
		if (tauP > 0.0) {
			brightG = (tauL * brightG + tauP * brightP) / tauG;
			meanG = (tauL * meanL + tauP * meanP) / tauG;
		}
		const float  aGFull = 1.0 - exp(-tauG);
		const float3 cGFull = FogColour(float4(aGFull, brightG, meanG, dist));
		const float3 premulFull = aGFull * cGFull;
		const float  litFull = aGFull * saturate(brightG);
		if (farOwn < 1.0) {
			aG = lerp(saturate(gFarUp.a), aGFull, farOwn);
			farPremul = lerp(gFarUp.rgb, premulFull, farOwn);
			farLit = lerp(gFarLitUp, litFull, farOwn);
		} else {
			aG = aGFull;
			farPremul = premulFull;
			farLit = litFull;
		}
	}
#endif
#endif
	const float tauH = GF_OUTDOOR_ONLY ? HeightFogTau(eye, dir, distB) : 0.0;
	const float aH = 1.0 - exp(-min(tauH, 50.0));
	const float a = 1.0 - (1.0 - aF) * (1.0 - aG) * (1.0 - aH);
	if (!(a >= 1e-3)) return float4(0.0, 0.0, 0.0, 0.0);
	if (FogP.w > 0.5 && FogP.w < 1.5) return float4(1.0, 0.0, 1.0, 0.5 * step(0.01, aF));   // debug: magenta where the field fog is
	float3 cF = FogColour(m);
	[branch] if (HandP.w > 0.0) cF = StylizedLutTone(cF, m.y);   // before the indoor openness shade and lift
	if (IsIndoor()) {
		// Invalid navmesh holes (tap.wFloor == 0) and cells whose floor lies above pm.z have no openness of their own (reading
		// ReliefCols == 0.0 there drew sharp 50% dark contour rings): IndoorOpenAlongRay brackets valid floor along the ray.
		float open = 1.0;
		if (Field.w > 0.5) open = IndoorOpenAlongRay(eye, dir, m);
		const float openShade = lerp(0.50, 1.0, open);
		cF *= openShade;
		if (IndoorP.x != 0.0) {
			// Style 3 (> 0): working-space floor lift only in lower 35% of layer height (<= 1.5/255 sRGB);
			// Style 2 (< 0): soft room-wide silhouette lift across the layer. Shaded by openness like cF, so the lift does not
			// raise the darkened fog along walls and holes back up (2026-12-10 edge glow; open 1.0 = as before).
			const float lift = (IndoorP.x > 0.0 ? (IndoorP.x * (1.0 - smoothstep(0.0, 0.35, saturate(m.y)))) : (-IndoorP.x)) * openShade;
			cF = max(cF, float3(lift, lift, lift));
		}
	}
	if (GF_OUTDOOR_ONLY && ColorHigh.w > 0.0 && Field.w > 0.5) {
		// read where this pixel's field fog lies along its ray (m.z, the absorption-weighted distance)
		const float3 pm = PosAdjust.xyz + eye + dir * m.z;
		cF *= clamp(1.0 + ColorHigh.w * ReliefCols.SampleLevel(LinearClamp, (pm.xy - Field.xy) / Field.z, 0), 0.7, 1.2);
	}
	const float3 cH = HeightFogColour(tauH, min(distB, HeightP.w));
	float3 colour = (aF * cF + (1.0 - aF) * farPremul + (1.0 - aF) * (1.0 - aG) * aH * cH) / a;
	// LocalLights: the light the fog near each light scatters toward the eye (LocalGlowFog), added as light: the blend
	// multiplies by a, so G / a adds G (if the main target is a float target: its format is logged with the scene target
	// index; on a UNORM target a small a would clip it; capped: a nearly clear pixel cannot turn into a lamp).
	[branch] if (LightInfo.x > 0.5) {
		// LocalLightHalfRes: the glow kGlowPS made per march texel, upsampled by CompositeM (gGlowUp); else here, per pixel
		// It is an approximation there: the glow of the texels' rays with the blurred, temporally blended fog amount, not
		// of this pixel's own. Kept exact (per pixel, here): pixels no tap matched (a thin thing in front: a tap's glow
		// is integrated to the far surface and would light it; Codex 2026-11-22), the share OwnRayTaps gives the pixel's
		// own ray, and DebugView 2 / 3 (their m is the pixel's own march). A pixel without field fog gets none, as LocalGlowFog itself decides.
		float3 G = float3(0.0, 0.0, 0.0);
		[branch] if (aF > 1e-3) {   // no field fog on the ray: no glow (LocalGlowFog's own first test)
			const float own = LightInfo.w > 0.5 && !(FogP.w > 1.5 && FogP.w < 3.5) ? gGlowOwn : 1.0;
			[branch] if (own < 1.0) G = gGlowUp * (1.0 - own);
#if GROUNDFOG_SPLIT_PASS != 1   // the light pass: own is 0 on every pixel it keeps (OwnRayTaps 0; the glow from the half-res pass, or no lights)
			[branch] if (own > 0.0) G += LocalGlowFog(eye, dir, distB, aF) * own;   // aF runs to distB (ThinFogStart, GrassCover)
#endif
		}
		const float  lum = dot(G, float3(0.2126, 0.7152, 0.0722));
		colour += G / a * min(1.0, kLocalGlowCap * a / max(lum, 1e-6));   // capped by luminance: the colour's ratios kept
	}
	// Backlit glow (photos 2026-11-08: fog toward a low sun glows far brighter than the land): Henyey-Greenstein
	// forward peak over the isotropic level, capped at 1.5 (Blender Cycles with g 0.6: multiple scattering flattens
	// the peak to about 1.6x the plain fog near the sun, 1.3x at 40 degrees), times the sunlight colour. Added once to the mixed colour of
	// all three media (the same as adding it to each, they share the light); alpha unchanged (GPT design review).
	if (GF_OUTDOOR_ONLY && SunDir.w > 0.0) {
		const float g = SunColor.w;
		const float c = dot(dir, SunDir.xyz);
		const float hg4pi = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5);
		[branch] if (GF_OUTDOOR_ONLY && SunShadowP.x > 0.0) {
			// SunShadow: only the sunlit share glows (the media's brightness, mixed as their colours; height fog taken as lit)
			const float lit = (aF * saturate(m.y) + (1.0 - aF) * farLit + (1.0 - aF) * (1.0 - aG) * aH) / a;
			colour += SunColor.rgb * SunDir.w * min(max(hg4pi - 1.0, 0.0), 1.5) * lerp(1.0, lit, SunShadowP.y);
		} else {
			colour += SunColor.rgb * SunDir.w * min(max(hg4pi - 1.0, 0.0), 1.5);
		}
	}
	return float4(colour, a);
}

// DebugView 4: the game's sun shadow at every scene surface as grey (white lit, black shadowed; sky white), magenta
// everywhere when the shadow map is not valid this frame (reviewer 2026-11-17: else it read as "all lit"). Its own
// function called before the fog: an early return inside CompositeOut drew fxc warning X4000 (2026-11-17).
float4 ShadowDebugOut(int2 full)
{
	if (!GF_OUTDOOR_ONLY || !(ShadowUse.x > 0.5)) return float4(1.0, 0.0, 1.0, 1.0);
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(full, eye, dir, dist);
	const float v = dist < 1e8 ? SceneSunVisibility(eye + dir * dist, ViewDepth(eye + dir * dist)) : 1.0;
	return float4(v, v, v, 1.0);
}
)"

#define GROUNDFOG_COMPOSITE_CORE GROUNDFOG_COMPOSITE_M GROUNDFOG_FAR_CORE GROUNDFOG_COMPOSITE_OUT

	// FarFogHalfRes (2026-11-30): far layer + far pools per march texel (MarchSourcePixel), preserving the exact sky gate
	// (FarLayerTau skips sky; FarPoolTau runs on sky too for upward rays out of valley pools).
	// MRT output: SV_TARGET0 = float4(aG * cG, aG) premultiplied; SV_TARGET1 = aG * saturate(brightG) for SunShadow backlit glow.
	inline constexpr const char* kFarFogPS = GROUNDFOG_MARCH_CORE GROUNDFOG_FAR_CORE R"(
struct FarOut
{
	float4 col : SV_TARGET0;
	float  lit : SV_TARGET1;
};
FarOut main(VSOut i)
{
	const int2   px = MarchSourcePixel(i.pos.xy);
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(px, eye, dir, dist);
	const bool sky = SkyPixel(px);
	float brightG = 0.7;
	float meanL = dist;
	float tauL = 0.0;
	if (!sky) tauL = FarLayerTau(eye, dir, dist, brightG, meanL);
	float brightP, meanP;
	const float tauP = FarPoolTau(eye, dir, dist, brightP, meanP);
	const float tauG = tauL + tauP;
	float meanG = meanL;
	if (tauP > 0.0) {
		brightG = (tauL * brightG + tauP * brightP) / tauG;
		meanG = (tauL * meanL + tauP * meanP) / tauG;
	}
	const float aG = 1.0 - exp(-tauG);
	FarOut o;
	float litVal = 0.0;
	if (aG > 1e-6) {
		const float3 cG = FogColour(float4(aG, brightG, meanG, dist));
		o.col = float4(aG * cG, aG);
		litVal = aG * saturate(brightG);
	} else {
		o.col = float4(0.0, 0.0, 0.0, 0.0);
	}
	// Encode SkyPixel(px) in the sign of lit (sky -> -(lit + 1.0) < 0, land -> lit >= 0) so CompositeM matches SkyPixel exactly.
	o.lit = sky ? -(litVal + 1.0) : litVal;
	return o;
}
)";

	// Blur of the low-res march (ini [Render] FogBlurRadius = Tune.z, FogBlurTolerance = Tune.w; 2026-11-16 bush flicker,
	// drawn only while the radius is above 0): each texel's fog amount is averaged with its neighbours (tent weights over
	// (2r+1)^2 texels), brightness and fog distance weighted by fog amount as CompositeM does. The march jitter differs
	// from texel to texel, so the average cancels most of it, and with it the frame-to-frame jumps of single texels.
	// Tolerance > 0 leaves out neighbours whose scene distance differs by more than that share (fading over it); 0 takes
	// them all (fog from behind thin plants may then spread onto them). .w keeps the texel's own scene distance, which
	// CompositeM's depth test reads.
	// The lights' glow at the march resolution ([Render] LocalLightHalfRes; 2026-11-22). Runs after the temporal blend and the
	// blur, on the texture the composite reads: per march texel the ray of the pixel the march itself used
	// (MarchSourcePixel), the fog amount and the scene distance as the composite will see them, LocalGlowFog as the composite
	// called it per full-resolution pixel before. rgb = the glow, a = 1. A texel without fog gives 0 (LocalGlowFog's own test).
	// AutoBench's count of the full-resolution pixels CompositeM finds no matching low-res tap for (they march their own
	// ray and compute their own glow there, the composite's costly path; Neon 2026-11-22 asked for their share before any
	// change to that path). The test is CompositeM's own: the same 3x3 window (UpsampleKernel), the same edge tolerance,
	// the same distance rule. Those pixels are kept (1), the rest discarded; an occlusion query counts what is kept, and the
	// renderer draws it with colour writes off. ThinFogStart's share k is not looked at (off by default).
	inline constexpr const char* kNoMatchPS = GROUNDFOG_MARCH_CORE R"(
Texture2D<float4> NoMatchMarch  : register(t2);    // the march the composite reads: w = the scene distance it marched to
Texture2D<float>  NoMatchFarLit : register(t20);   // FarFogHalfRes: sign encodes SkyPixel of each low-res tap
float4 main(VSOut i) : SV_TARGET
{
	const int2   full = int2(i.pos.xy) - int2((int)Stereo.x, 0);
	const float  myDist = SceneDistance(full);
	const float2 lowPos = (float2(full) + 0.5) / LowRes.z - 0.5;
	const bool   tent = Tune.y > 0.5;
	const int2   wbase = tent ? int2(floor(lowPos + 0.5)) : int2(floor(lowPos));
	const float  edgeTol = Fluff.w > 0.0 ? Fluff.w : 0.15;
	const bool   farTex = Body.y > 0.5;
	const float  farTol = min(edgeTol, 0.06);
	const float  myDepthRaw = ReadSceneDepth(full);
	const bool   mySky = DepthP.y < 0.0 ? myDepthRaw >= 1.0 - 1e-7 : myDepthRaw <= 1e-7;
	// CompositeM's weights and its threshold (including FarFogHalfRes strict sky/depth match when Body.y > 0.5)
	float wsum = 0.0;
	float wsumFar = 0.0;
	[unroll] for (int y = -1; y <= 1; ++y) {
		[unroll] for (int x = -1; x <= 1; ++x) {
			const int2  c = clamp(wbase + int2(x, y), int2(0, 0), int2(LowRes.xy) - 1);
			float       rel, effTol;
			if (!UpsampleTapPass(NoMatchMarch.Load(int3(c, 0)).w, myDist, edgeTol, rel, effTol)) continue;
			const float2 off = float2(c) - lowPos;
			const float2 tw = saturate(1.0 - abs(float2(wbase + int2(x, y)) - lowPos) / 1.5);
			const float  spatial = tent ? (tw.x * tw.y) : 1.0 / (1.0 + dot(off, off));
			wsum += (1.0 - rel / effTol) * spatial;
			if (farTex) {
				const bool tapSky = NoMatchFarLit.Load(int3(c, 0)) < 0.0;
				if (tapSky == mySky && (mySky || rel <= farTol)) {
					wsumFar += mySky ? spatial : (1.0 - rel / farTol) * spatial;
				}
			}
		}
	}
	if (wsum > 1e-5 && (!farTex || wsumFar > 1e-5)) discard;
	return float4(1.0, 1.0, 1.0, 1.0);
}
)";

	inline constexpr const char* kGlowPS = GROUNDFOG_MARCH_CORE R"(
Texture2D<float4> GlowIn : register(t2);   // fog, brightness, mean distance, scene distance (after the temporal blend and the blur)
float4 main(VSOut i) : SV_TARGET
{
	const float4 m = GlowIn.Load(int3(int2(i.pos.xy), 0));
	// 0.4.1: a texel without field fog gets no glow (LocalGlowFog's own fogOnRay test, aF > 1e-3): skip the ray and its
	// depth reads there. One return (early returns drew fxc X4000 in the composite).
	float3 glow = float3(0.0, 0.0, 0.0);
	[branch] if (saturate(m.x) > 1e-3) {
		const float3 eye = EyeRel();
		float3 dir;
		float  dist;
		PixelRay(MarchSourcePixel(i.pos.xy), eye, dir, dist);
		glow = LocalGlowFog(eye, dir, m.w, saturate(m.x));
	}
	return float4(glow, 1.0);
}
)";

	inline constexpr const char* kBlurPS = R"(
Texture2D<float4> MarchIn : register(t2);
float4 main(VSOut i) : SV_TARGET
{
	const int2   p = int2(i.pos.xy);
	const float4 c = MarchIn.Load(int3(p, 0));
	const int    r = (int)Tune.z;
	const float  tol = Tune.w;
	float  sumX = 0.0;
	float2 sumYZ = 0.0;
	float  wsum = 0.0;
	float  wf = 0.0;
	[unroll] for (int y = -2; y <= 2; ++y) {
		[unroll] for (int x = -2; x <= 2; ++x) {
			if (abs(x) > r || abs(y) > r) continue;
			const int2   q = clamp(p + int2(x, y), int2(0, 0), int2(LowRes.xy) - 1);
			const float4 n = MarchIn.Load(int3(q, 0));
			float w = (1.0 - abs(x) / (r + 1.0)) * (1.0 - abs(y) / (r + 1.0));
			if (tol > 0.0) w *= saturate(1.0 - abs(n.w - c.w) / max(c.w, 1.0) / tol);
			sumX += n.x * w;
			sumYZ += n.yz * (w * n.x);
			wsum += w;
			wf += w * n.x;
		}
	}
	float4 o = c;
	if (wsum > 1e-6) {
		o.x = sumX / wsum;
		o.yz = wf > 1e-6 ? sumYZ / wf : c.yz;
	}
	return o;
}
)";

	// Temporal accumulation of the low-res march (ini [Render] TemporalBlend = TemporalP.x, TemporalTolerance = .y,
	// TemporalClamp = .z; 2026-11-16 bush flicker, drawn only while the weight is above 0). Each texel's march ends at its
	// scene point; that point is projected with last frame's camera to find the texel that marched it then, and the
	// result is lerp(history, this frame, TemporalP.x): the march jitter and the field's frame-to-frame changes average
	// out over about 1 / TemporalP.x frames. The history is not used where the point fell off screen, where the history
	// texel's scene distance differs by more than TemporalP.y (relative: something moved in front, or a thin leaf gave way
	// to the background) or while PrevPos.w is 0 (first frame, a teleport, a size change). With TemporalP.z the history's
	// fog amount is first clamped to the range of this frame's 3x3 neighbours at a similar distance, so fog that really
	// changed (a trail, a blast) is not held back. .w stays this frame's scene distance (CompositeM's depth test).
	inline constexpr const char* kTemporalPS = GROUNDFOG_MARCH_CORE R"(
Texture2D<float4> MarchCur  : register(t2);
Texture2D<float4> MarchHist : register(t3);

// The low-res texel whose march pixel lies nearest to full-res position a_f along one axis: texel t marches the pixel
// floor((t + 0.5) z) (kMarchPS), centred at that + 0.5, for any RaymarchScale (Codex review 2026-11-16).
int NearestMarchTexel(float a_f, float a_z)
{
	const int t0 = (int)floor((a_f - 0.5) / a_z - 0.5);
	int   best = t0;
	float bestD = 1e30;
	[unroll] for (int k = -1; k <= 2; ++k) {
		const float d = abs(floor((t0 + k + 0.5) * a_z) + 0.5 - a_f);
		if (d < bestD) {
			bestD = d;
			best = t0 + k;
		}
	}
	return best;
}

float4 main(VSOut i) : SV_TARGET
{
	const int2   t = int2(i.pos.xy);
	const float4 c = MarchCur.Load(int3(t, 0));
	if (!(PrevPos.w > 0.5) || !(TemporalP.x > 0.0)) return c;
	const int2 px = MarchSourcePixel(i.pos.xy);   // the pixel kMarchPS marched for this texel
	float3       dir;
	float        dist;
	const float3 eye = EyeRel();
	PixelRay(px, eye, dir, dist);
	const float3 pPrev = eye + dir * min(dist, 1.0e6) + PrevPos.xyz;   // the scene point, relative to last frame's PosAdjust
	const float4 h = mul(float4(pPrev, 1.0), PrevViewProj);
	if (!(h.w > 1e-6)) return c;
	const float2 ndc = h.xy / h.w;
	const float2 f = float2((ndc.x * 0.5 + 0.5) * DepthP.z, (0.5 - ndc.y * 0.5) * DepthP.w);   // full-res position (pixel centres at k + 0.5)
	int2 q = int2(NearestMarchTexel(f.x, LowRes.z), NearestMarchTexel(f.y, LowRes.z));
	if (Tune2.z > 0.5) {
		// DepthPick: off screen means no history. The search starts at the texel whose block holds the point (last frame's
		// texels marched any pixel of their blocks, so the nearest fixed march pixel can belong to a neighbour; reviewer
		// 2026-11-16); at the screen edge that is the edge texel.
		if (any(f < 0.0) || any(f >= DepthP.zw)) return c;
		const float2 pf = floor(f);
		int2 tb = int2(floor(pf / LowRes.z));
		tb += int2(floor(float2(tb + 1) * LowRes.z) <= pf);
		tb -= int2(floor(float2(tb) * LowRes.z) > pf);
		q = clamp(tb, int2(0, 0), int2(LowRes.xy) - 1);
	} else if (any(q < 0) || any(q >= int2(LowRes.xy))) {
		return c;
	}
	// The history texel's scene distance was measured from last frame's eye: compare it with this point's distance from
	// there (the sky, 1e9 in both, matches the sky only) (Codex review 2026-11-16).
	const bool  sky = dist >= 1.0e8;
	const float expect = length(pPrev - PrevEye.xyz);
	float4 hs = MarchHist.Load(int3(q, 0));
	if (Tune2.z > 0.5) {
		// DepthPick: the block's texel may have marched the other surface of its block (nearest or farthest). Keep it when
		// its distance is within the tolerance; only otherwise take, of its 8 neighbours, the one whose distance matches
		// best (so smooth ground, where all nine pass, does not slide the history sideways; reviewer 2026-11-16). The
		// tolerance below still decides whether it is used; a NaN distance counts as no match.
		const int2 q0 = q;
		float bestErr = sky ? (hs.w >= 1.0e8 ? 0.0 : 1e30) : abs(hs.w - expect) / max(expect, 1.0);
		if (!(bestErr <= 1e30)) bestErr = 1e30;
		if (!(bestErr <= TemporalP.y)) [unroll] for (int y = -1; y <= 1; ++y) {
			[unroll] for (int x = -1; x <= 1; ++x) {
				if (x == 0 && y == 0) continue;
				const int2 qn = q0 + int2(x, y);
				if (any(qn < 0) || any(qn >= int2(LowRes.xy))) continue;
				const float4 hn = MarchHist.Load(int3(qn, 0));
				const float  err = sky ? (hn.w >= 1.0e8 ? 0.0 : 1e30) : abs(hn.w - expect) / max(expect, 1.0);
				if (err < bestErr) {
					bestErr = err;
					q = qn;
					hs = hn;
				}
			}
		}
	}
	if (sky ? !(hs.w >= 1.0e8) : !(abs(hs.w - expect) / max(expect, 1.0) <= TemporalP.y)) return c;
	// Both current and matched history have zero fog: lo <= 0 <= hi leaves hx = 0, blend = 0, and output = c verbatim.
	if (c.x == 0.0 && hs.x == 0.0) return c;
	float hx = hs.x;
	if (TemporalP.z > 0.5) {
		float lo = c.x;
		float hi = c.x;
		int   others = 0;
		[unroll] for (int y = -1; y <= 1; ++y) {
			[unroll] for (int x = -1; x <= 1; ++x) {
				if (x == 0 && y == 0) continue;
				const float4 n = MarchCur.Load(int3(clamp(t + int2(x, y), int2(0, 0), int2(LowRes.xy) - 1), 0));
				if (abs(n.w - c.w) / max(c.w, 1.0) <= TemporalP.y) {
					lo = min(lo, n.x);
					hi = max(hi, n.x);
					++others;
				}
			}
		}
		// With fewer than two neighbours at this distance (a thin leaf among background texels) the range would be this
		// frame's value alone and the clamp would throw the history away exactly where the flicker is: skip it there
		// (API review 2026-11-16).
		if (others >= 2) hx = clamp(hx, lo, hi);
	}
	const float a = TemporalP.x;
	float4      o;
	o.x = lerp(hx, c.x, a);
	if (IsIndoor()) {
		o.x = min(o.x, saturate(Body.w) * saturate(IndoorP.w));   // enforce indoor darkAlphaCap after temporal blend (GPT review #2)
	}
	// brightness and fog distance weighted by fog amount, as everywhere else; the history's by the fog it really held
	// (not the clamped amount), so an empty history adds no brightness or distance of its own (Codex review 2026-11-16)
	const float wh = (1.0 - a) * min(hx, hs.x);
	const float wc = a * c.x;
	o.yz = wh + wc > 1e-6 ? (hs.yz * wh + c.yz * wc) / (wh + wc) : c.yz;
	o.w = c.w;
	return o;
}
)";

#define GROUNDFOG_COMPOSITE_MAIN R"(
#if GROUNDFOG_SPLIT_PASS == 2
[earlydepthstencil]   // CompositeSplit's full pass writes no depth or stencil, so its stencil test may run before the shader
#endif
float4 main(VSOut i) : SV_TARGET
{
	const int2   px = int2(i.pos.xy) - int2((int)Stereo.x, 0);   // target pixel -> pixel of the scene area
	const float2 noisePos = float2(px) + 0.5;                  // eye-local noise so both VR eyes share the same pattern
#if GROUNDFOG_SPLIT_PASS == 0
	if (FogP.w > 3.5 && FogP.w < 4.5) return ShadowDebugOut(px);
#endif
#if GROUNDFOG_SPLIT_PASS == 1
	const float4 m = CompositeM(px, noisePos);
#if GROUNDFOG_FAR_HALF
	if (gSplitNoMatch || gFarOwn > 0.5) {
#else
	if (gSplitNoMatch) {
#endif
		discard;
		return float4(0.0, 0.0, 0.0, 0.0);   // discard alone may keep the lane running through CompositeOut (reviewer, Neon 2026-11-22)
	}
	const float4 o = CompositeOut(m, px);
	// the light pass marks every pixel it keeps: where the one pass discards (alpha 0 or NaN) it writes 0, which the blend
	// (SRC_ALPHA / INV_SRC_ALPHA, alpha ZERO / ONE) turns into the scene as it was; rgb 0, so no NaN reaches the blend
	return o.a > 0.0 ? o : float4(0.0, 0.0, 0.0, 0.0);
#else
	const float4 o = CompositeOut(CompositeM(px, noisePos), px);
	if (!(o.a > 0.0)) discard;
	return o;
#endif
}
)"

	inline constexpr const char* kCompositePS = GROUNDFOG_MARCH_CORE GROUNDFOG_COMPOSITE_CORE GROUNDFOG_COMPOSITE_MAIN;
	// CompositeSplit (2026-11-22): the light pass (with and without FarFogHalfRes) and the full pass
	inline constexpr const char* kCompositeSplitAPS = "\n#define GROUNDFOG_SPLIT_PASS 1\n" GROUNDFOG_MARCH_CORE GROUNDFOG_COMPOSITE_CORE GROUNDFOG_COMPOSITE_MAIN;
	inline constexpr const char* kCompositeSplitAFarPS = "\n#define GROUNDFOG_SPLIT_PASS 1\n#define GROUNDFOG_FAR_HALF 1\n" GROUNDFOG_MARCH_CORE GROUNDFOG_COMPOSITE_CORE GROUNDFOG_COMPOSITE_MAIN;
	inline constexpr const char* kCompositeSplitBPS = "\n#define GROUNDFOG_SPLIT_PASS 2\n" GROUNDFOG_MARCH_CORE GROUNDFOG_COMPOSITE_CORE GROUNDFOG_COMPOSITE_MAIN;

	// Probe (ini Probe=1): one thread group of kProbeCols x kProbeRows threads, one screen point each. Phase 0 runs
	// after the march and before the composite and records the ray, the scene point, the column there, a full-res
	// march, the composite result and the scene colour; phase 1 runs after the composite and records the scene
	// colour again, so the log can check the blend. Read back on the CPU a few frames later.
	inline constexpr int kProbeCols = 9;
	inline constexpr int kProbeRows = 7;
	inline constexpr int kProbeSlots = 9;   // float4 records per point
	inline constexpr int kProbeExtra = 2;   // float4 records after the points (eye, box)
	inline constexpr const char* kProbeCS = GROUNDFOG_MARCH_CORE GROUNDFOG_COMPOSITE_CORE R"(
Texture2D<float4>          SceneTex : register(t3);
RWStructuredBuffer<float4> ProbeOut : register(u0);
cbuffer ProbeCB : register(b1)
{
	float4 ProbeP;   // x = phase
};
static const uint kCols = 9;
static const uint kRows = 7;
static const uint kSlots = 9;

[numthreads(9, 7, 1)]
void main(uint3 t : SV_GroupThreadID)
{
	const uint i = t.y * kCols + t.x;
	const uint b = i * kSlots;
	const int2 px = int2((float2(t.xy) + 0.5) / float2(kCols, kRows) * DepthP.zw);
	const int3 tp = int3(px + int2((int)Stereo.x, 0), 0);   // the same pixel in the target (see ReadSceneDepth)
	if (ProbeP.x > 0.5) {
		ProbeOut[b + 7] = SceneTex.Load(tp);
		return;
	}
	const float3 eye = EyeRel();
	float3 dir;
	float  dist;
	PixelRay(px, eye, dir, dist);
	const float  d = ReadSceneDepth(px);
	const float3 world = PosAdjust.xyz + eye + dir * min(dist, 1e6);
	const float2 cuv = (world.xy - Field.xy) / Field.z;
	const bool   inField = all(cuv >= 0.0) && all(cuv <= 1.0) && dist < 1e6;
	const float4 col = inField ? ReadColumns(cuv) : float4(0.0, 0.0, 0.0, 0.0);
	const float4 c = CompositeM(px, float2(px) + 0.5);
	ProbeOut[b + 0] = float4(float2(px), d, dist);
	float brightP, meanP;
	ProbeOut[b + 1] = float4(dir, FarPoolTau(eye, dir, dist, brightP, meanP));   // w = far pools' optical depth
	ProbeOut[b + 2] = float4(world, col.w >= (IsIndoor() ? 1e-4 : 0.05) ? col.z / col.w : -1e9);
	ProbeOut[b + 3] = col;
	ProbeOut[b + 4] = MarchPixel(px, float2(px) + 0.5, (int)Box.w);
	ProbeOut[b + 5] = FogP.w > 3.5 && FogP.w < 4.5 ? ShadowDebugOut(px) : CompositeOut(c, px);   // as the composite draws it (Codex review 2026-11-17)
	ProbeOut[b + 6] = SceneTex.Load(tp);
	ProbeOut[b + 7] = float4(0.0, 0.0, 0.0, 0.0);
	{
		// x = 1 on the sky (the composite gives it no far layer), y = the far layer's optical depth as the composite has it.
		const bool sky = SkyPixel(px);
		float brightG, meanL;
		const float tauG = sky ? 0.0 : FarLayerTau(eye, dir, dist, brightG, meanL);
		ProbeOut[b + 8] = float4(sky ? 1.0 : 0.0, tauG, FarWeight(world.xy), HeightFogTau(eye, dir, dist));
	}
	if (i == 0) {
		ProbeOut[kCols * kRows * kSlots + 0] = float4(eye, Box.x);
		ProbeOut[kCols * kRows * kSlots + 1] = float4(Box.y, Box.z, Box.w, FogP.x);
	}
}
)";

	// SunShadow (ini [Render] SunShadow > 0): per field texel, the optical depth from its column toward the sun at four
	// heights (0, 1/3, 2/3, 1 of the texel's top, the taller of its two layers), marched across the column grid in
	// kSunTaps taps (denser near the texel) up to the highest fog top (SunColsCB Top.x, the march box's top) or Top.y units, whichever comes
	// first. Both layers of every texel the ray passes count, at their own ground. A sun under Sun.w (sin of the
	// elevation) is taken as at Sun.w. The density matches LayerTau's (per world unit FogP.x x W x k x profile / H);
	// ProfileDensity and OneMinusExp are the march's (GROUNDFOG_PROFILE_CORE; Origin.w = BodyProfile). Output R16G16B16A16F, read by
	// SunTauField. Bound at b1 (kCommon, which the compile prepends, declares RayCB at b0). Cost: texels x 4 x kSunTaps x 2
	// loads; at half the column grid's resolution (Origin.z = 2: SunShadow cost +0.17-0.21 ms in game at full resolution, gate
	// +0.15; 2026-11-17) 192^2 output texels, about 3.5 M.
	struct alignas(16) SunColsCB
	{
		float grid[4];   // x = texels per side, y = texel size (world units), z = profile steepness a (low layer), w = opacity per metre
		float sun[4];    // xyz = unit direction toward the sun, w = lowest sun slant
		float top[4];    // x = highest fog top (world z), y = longest path (units), z = undo the round fade, w = StylizedMix
		float origin[4]; // x = FluffAmount, y = unused; z = column texels per output texel (0 = 1),
		                 // w = BodyProfile (the low layer's profile shape, RayCB body[0])
	};
	static_assert(sizeof(SunColsCB) == 64);
	static_assert(alignof(SunColsCB) == 16);
	static_assert(offsetof(SunColsCB, grid) == 0 && offsetof(SunColsCB, sun) == 16 &&
	              offsetof(SunColsCB, top) == 32 && offsetof(SunColsCB, origin) == 48);

	inline constexpr const char* kSunColsCS = GROUNDFOG_PROFILE_CORE GROUNDFOG_STYLIZED_COLUMN R"(
cbuffer SunColsCB : register(b1)   // b1: the plugin prepends kCommon, whose RayCB holds b0
{
	float4 Grid;   // x = texels per side, y = texel size, z = steepness a, w = opacity per metre
	float4 Sun;    // xyz toward the sun, w = lowest slant
	float4 Top;    // x = highest fog top (world z), y = longest path, z = undo the round fade, w = StylizedMix
	float4 Origin;   // x = FluffAmount, y = unused, z = column texels per output texel (0 = 1), w = BodyProfile
};
Texture2D<float4>   Columns   : register(t0);   // H, W, ground z x known, known
Texture2D<float2>   UpperCols : register(t1);   // the tall layer: H x known, W x known; unbound = none
RWTexture2D<float4> OutSun    : register(u0);
static const float kUpperSteepness = 1.0;   // RaymarchShaders' kUpperSteepness
static const int   kSunTaps = 12;
static const int   kSunNearTaps = 8;        // of kSunTaps: over the near part of the path, the rest evenly over the far part
                                            // (8 taps with 2 far missed a quarter of the depth over rising ground; 2026-11-17)
static const float kSunRise = 3.0;          // the near part: until the path has risen this many times the texel's top (plus kSunRiseAdd units)
static const float kSunRiseAdd = 32.0;


// Optical depth per world unit at world height z over texel q (0 off the grid, where the column is unknown and under
// its ground: LayerTau has no fog there either; reviewer 2026-11-17). With Top.z = 1 the field's round fade (CSColumn:
// W x edge, edge = 1 - smoothstep(0.55, 0.95, r)) is undone, so the depth is the whole layer's, as the far tiers take it
// (the far layer carries the faded share; reviewer 2026-11-17: else a brighter ring at the fade).
float SunDensityAt(int2 q, float z)
{
	const int n = (int)Grid.x;
	if (any(q < 0) || any(q >= n)) return 0.0;
	const float4 col = Columns.Load(int3(q, 0));
	if (col.w < 0.05) return 0.0;
	const float h = z - col.z / col.w;
	if (h < 0.0) return 0.0;
	float fade = 1.0;
	if (Top.z > 0.5) {
		fade = 1.0 - smoothstep(0.55, 0.95, length((float2(q) + 0.5) / Grid.x - 0.5) * 2.0);
		if (!(fade > 0.0)) return 0.0;
	}
	float d = 0.0;
	if (col.x >= 1.0 && col.y > 0.0) {
		float low = col.y * col.w * ProfileDensity(h, col.x, Grid.z, Origin.w) / col.x;
		[branch] if (Top.w > 0.0 && Origin.x > 0.0) {
			float effH, effW;
			StylizedColParams(col.x, col.y, false, Top.w, effH, effW);
			const float sBase = saturate(Top.w);
			const float orig = ProfileDensity(h, effH, Grid.z, Origin.w);
			const float cap = ProfileDensity(h, effH, lerp(Grid.z, 0.35, sBase), 0.0);
			// Blend optical density as the march blends plain/fluff tau, including partial FluffAmount.
			low = lerp(low, col.w * effW * lerp(orig, cap, sBase) / effH, saturate(Origin.x));
		}
		d += low;
	}

	const float2 up = UpperCols.Load(int3(q, 0));
	const float  upH = up.x / col.w;
	if (upH >= 1.0 && up.y > 0.0) d += up.y * ProfileDensity(h, upH, kUpperSteepness, 0.0) / upH;
	return Grid.w * d / max(fade, 0.1);
}

// Ground height and top (the taller layer's H) at continuous column-texel coordinate pc (texel centres at i + 0.5),
// bilinear over the known texels around it; false where none of them is known. The half-resolution output texels sit
// between column centres, and the nearest column's ground started the ray at the wrong height on slopes (Codex review
// 2026-11-17).
bool SunColumnAt(float2 pc, out float a_ground, out float a_top)
{
	const int    n = (int)Grid.x;
	const float2 q = pc - 0.5;
	const int2   i0 = int2(floor(q));
	const float2 f = q - float2(i0);
	float        wSum = 0.0, gSum = 0.0, tSum = 0.0;
	[unroll] for (int k = 0; k < 4; ++k) {
		const int2   o = int2(k & 1, k >> 1);
		const int2   c = clamp(i0 + o, 0, n - 1);
		const float4 col = Columns.Load(int3(c, 0));
		const float  w = (o.x ? f.x : 1.0 - f.x) * (o.y ? f.y : 1.0 - f.y) * col.w;   // col.w = known
		if (col.w >= 0.05 && w > 0.0) {
			wSum += w;
			gSum += w * col.z / col.w;
			tSum += w * max(col.x, UpperCols.Load(int3(c, 0)).x / col.w);
		}
	}
	a_ground = wSum > 0.0 ? gSum / wSum : 0.0;
	a_top = wSum > 0.0 ? max(tSum / wSum, 1.0) : 1.0;
	return wSum > 1e-4;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const int   n = (int)Grid.x;
	const float scale = max(Origin.z, 1.0);
	const int   nOut = (int)ceil(n / scale);
	if ((int)id.x >= nOut || (int)id.y >= nOut) return;
	// the output texel's centre in column texels, by the real ratio n / nOut, so its uv (id + 0.5) / nOut is the same
	// point the march's SunTauField reads (an odd n made a fixed x 2 drift by up to a texel; Codex review 2026-11-17)
	const float2 pc = (float2(id.xy) + 0.5) * ((float)n / (float)nOut);
	float ground, top;
	if (!SunColumnAt(pc, ground, top) || !(Grid.y > 0.0)) {
		OutSun[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	float3 v = Sun.xyz;
	v.z = max(v.z, Sun.w);
	v = normalize(v);
	float4 o = float4(0.0, 0.0, 0.0, 0.0);
	[unroll] for (int k = 0; k < 4; ++k) {
		const float z0 = ground + top * (k / 3.0);
		// The path runs to the highest fog top (or Top.y). Its near part, until it has risen kSunRise x this texel's top,
		// gets kSunNearTaps taps at d = near u^2 (u at the midpoints of even pieces, weight 2 near u / n): dense near the
		// start, where the ray is low in the layer and a bank next to the texel shades it (even taps over a long low-sun
		// path stepped over a bank three texels wide), and a thin layer under a box top far above (a valley) is still
		// covered (reviewer 2026-11-17). The rest of the path, which matters where the ground rises toward the sun and
		// the ray stays in the fog (Codex review 2026-11-17), gets the other taps evenly.
		const float len = min(max(Top.x - z0, 0.0) / v.z, Top.y);
		const float nearLen = min(len, (kSunRise * top + kSunRiseAdd) / v.z);
		const int   nearTaps = nearLen < len ? kSunNearTaps : kSunTaps;
		float tau = 0.0;
		[loop] for (int s = 0; s < kSunTaps; ++s) {
			float d, w;
			if (s < nearTaps) {
				const float u = (s + 0.5) / nearTaps;
				d = nearLen * u * u;
				w = 2.0 * nearLen * u / nearTaps;
			} else {
				const float seg = (len - nearLen) / (kSunTaps - kSunNearTaps);
				d = nearLen + (s - nearTaps + 0.5) * seg;
				w = seg;
			}
			const float2 q = pc + v.xy * (d / Grid.y);
			tau += SunDensityAt(int2(floor(q)), z0 + v.z * d) * w;
		}
		o[k] = tau;
	}
	OutSun[id.xy] = o;
}
)";

	// The march and composite code without an entry point, for the offline check's own kernels (RaymarchCheck.cpp).
	inline constexpr const char* kCompositeCore = GROUNDFOG_MARCH_CORE GROUNDFOG_COMPOSITE_CORE;
#undef GROUNDFOG_COMPOSITE_CORE
#undef GROUNDFOG_MARCH_CORE
#undef GROUNDFOG_PROFILE_CORE
#undef GROUNDFOG_STYLIZED_COLUMN

}
