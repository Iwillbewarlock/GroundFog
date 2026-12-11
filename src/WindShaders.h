#pragma once

// Compute shaders for the shared wind + fog field (PLAN.md 16.6, REWRITE-PLAN.md). One 2D grid around the
// player: velocity (game units / s), fog amount, pressure, divergence, walls.
// Velocity: Stam "Stable Fluids" (1999) as laid out in GPU Gems 1 ch. 38 (Harris 2004), pressure solved from a
// zero guess every frame as there; walls handled in advection, divergence, Jacobi and gradient as in GPU Gems 3
// ch. 30 (Crane et al.).
// Fog: one scalar, the fog amount rho (1 = the undisturbed layer), carried by the air like Stam's smoke
// density and diluted by the continuity equation, D(rho)/Dt = -rho div(u), with div(u) the divergence source
// the projection is given. It is stored as its departure from the equilibrium pattern rho_eq (EqFog), see CSAdvectFog.
// Impacts and moving bodies are divergence sources shaped as a Ricker function (the Laplacian of a Gaussian), whose
// integral over the plane is zero; fire also removes fog (Evaporation).
// Per frame: shift (when the grid moves) -> walls -> curl -> forces -> advect velocity -> divergence ->
// pressure (Jacobi) -> subtract gradient -> advect fog. Projection is last, so fog and every reader use the
// same projected velocity.

namespace WindShaders
{
	inline constexpr int   kMaxDrags = 32;
	inline constexpr int   kMaxBlasts = 12;
	inline constexpr int   kMaxPushers = 16;   // projectile segments pushing the air (WindField FillStreaks)
	inline constexpr int   kMaxEddies = 16;    // alternating walk eddies shed behind actors (zelda-fog-defold MIT)
	inline constexpr int   kGroup = 8;
	// Upper bound of the fog amount (numerical safety against pile-up at inflow rings). The renderer's largest
	// optical thickness is derived from the same number (FogRenderer.cpp wMax). Must match kMaxFog in the shader.
	inline constexpr float kMaxFogCpp = 2.0f;
	// Column height response (CSColumn, LookP.z = SurfaceResponse; judge's plan r11 step 1a, design A r07): the low
	// layer's column height is baseH x s, s = (rho / rho_eq)^SurfaceResponse held to these bounds; W keeps its formula.
	// Must match kSurfaceMin / kSurfaceMax in the shader.
	inline constexpr float kSurfaceMinCpp = 0.15f;
	inline constexpr float kSurfaceMaxCpp = 1.6f;
	// Highest the low layer's top stands over the ground (units): Thickness, x kSurfaceMaxCpp while the height response
	// is on. FogRenderer's march box top and RaymarchCheck's crest check use this one expression.
	// Banks (ini [Render] BankAmount, 0 = off): the layer thicker and thinner over thousands of units, after roxorvic's
	// Community Shaders fog (skyrim-community-shaders fluid-field/fog-v3, GroundFogCS.hlsl Banks: 8000-unit noise, 0.45 to
	// 1.3 x; GPL-3.0, used with permission). kBankHigh bounds the march box.
	inline constexpr float kBankHighCpp = 1.3f;
	inline constexpr float kHollowCapCpp = 0.6f;     // most HollowGain can add to baseH (share of Thickness)
	inline constexpr float kFluffReachCpp = 2.8f;    // 1 + BILLOW (0.45) + LIFT (0.35) + WISP_REACH (1.0)
	inline float LowLayerTop(float a_thickness, float a_surfaceResponse, float a_bankAmount = 0.0f, float a_fluffAmount = 0.0f, float a_hollowGain = 0.0f)
	{
		const float bank = a_bankAmount > 0.0f ? 1.0f + a_bankAmount * (kBankHighCpp - 1.0f) : 1.0f;
		const float hollow = a_hollowGain > 0.0f ? 1.0f + kHollowCapCpp : 1.0f;
		// the fluff's whole reach whenever it is on: the march blends the densities by FluffAmount, not the heights, so
		// a partial amount still has wisps up to the full reach (Codex 2026-11-21: cut flat at 0.1)
		const float fluff = a_fluffAmount > 0.0f ? kFluffReachCpp : 1.0f;
		return a_thickness * (a_surfaceResponse > 0.0f ? kSurfaceMaxCpp : 1.0f) * bank * hollow * fluff;
	}

	// Must match cbuffer SimCB.
	struct alignas(16) SimCB
	{
		float grid[4];       // x, y = world position of texel (0,0) corner, z = cell size, w = resolution
		float time[4];       // x = dt, y = field time (s, stops while paused; the same clock as CSColumn's Iter.y), z, w = base wind travel (world units)
		float wind[4];       // xy = base wind (units/s), z = relax toward it (1/s), w = vorticity
		float gust[4];       // x = gust strength (units/s), y = gust wavelength (units), z = fog refill toward equilibrium (1/s), w = velocity dissipation (1/s)
		float shift[4];      // xy = texel shift (new = old[x + sx, y + sy]), z = the frame's field time (s, time.x x steps; WakeDose), w = height grid size
		float counts[4];     // x = drags, y = blasts, z = wall rise threshold (units per unit), w = wisp amount of the equilibrium pattern (0 = uniform)
		float heightGrid[4]; // x, y = height grid origin, z = height cell, w = 1 if heights are bound
		float drags[kMaxDrags][4];     // xy = position, zw = velocity
		float dragSize[kMaxDrags][4];  // x = 1 / radius^2 (the body's own radius), y = push per unit of speed (1/unit, 0 = off), z = distance the body really moved this frame (units, WakeDose), w = length of its straight run so far, this frame included (units)
		float dragParams[4];           // x = share of the push a walker already gets (0..1), y = follow rate (1/s, at the body's centre), z = WakeEvaporate / steps this frame (0 = no wake), w = speed where the running push starts (units/s)
		float blasts[kMaxBlasts][4];   // xy = position, z = 1 / radius^2, w = divergence source rate now (1/s)
		float blastKicks[kMaxBlasts][4]; // xy = acceleration along the hit direction now (units/s^2), z = evaporation rate now (1/s, a fire hit), w unused
		// Projectile air push (2026-11-21, after roxorvic's fog-v3 AirSources.cpp projectiles: GPL-3.0, used with permission):
		// each projectile's move this frame as a capsule. [0] = from x, y, to x, y (world); [1] = push velocity x, y (units/s),
		// 1 / radius^2, sideways shove (peak divergence, 1/s); [2] = x evaporation (1/s, a spell's heat or chill), y = exposure scale
		// of the velocity coupling (the frame's capsule held over the whole frame, scaled to the time the projectile really spends
		// at a spot), zw unused.
		float pushHead[4];             // x = pushers in use, y = follow rate (1/s: how fast the air in a capsule takes its push velocity), z = indoorMode (1 = indoor 4-bit SideBits), w = eddies in use (0..kMaxEddies)
		float pushers[kMaxPushers][3][4];
		// Alternating walk eddies (2026-12-01, inspired by paweljarosz/zelda-fog-defold MIT): xy = world pos, z = 1 / radius^2, w = signed tangential target speed (units/s)
		float eddies[kMaxEddies][4];
		// Downhill slope flow & cliff cascade (2026-12-06): x = SlopeFlow (0 = off), y = CliffCascade (0 = off), z = layer thickness (units), w = min drop per cell (units)
		float slopeP[4];
	};
	// The same rows in the same order as the shader's cbuffer SimCB below.
	static_assert(sizeof(SimCB) == 16 * (8 + 2 * kMaxDrags + 1 + 2 * kMaxBlasts + 1 + 3 * kMaxPushers + kMaxEddies));

	// Projectile grooves for CSColumn (b3; StreakTracker.h, DESIGN-projectile-trails.md design v2). Must match cbuffer
	// StreakCB and MAX_STREAKS (= Streaks::kMaxRows).
	inline constexpr int kMaxStreaks = 24;
	struct alignas(16) StreakCB
	{
		float head[4];                 // x = rows in use, y = groove depth (0..1: 1 = down to the projectile's height), z = 1: tunnel mode (the march cuts tubes; here only the heat), w unused
		float rows[kMaxStreaks][3][4]; // [0] = start x, y, z, field time passed; [1] = end x, y, z, time; [2] = 1 / radius^2, 1 / duration, heat (0..1), unused
	};
	static_assert(sizeof(StreakCB) == 16 * (1 + 3 * kMaxStreaks));

	inline constexpr const char* kSource = R"(
#define MAX_DRAGS 32
#define MAX_BLASTS 12
#define MAX_PUSHERS 16
#define MAX_EDDIES 16

static const float kMaxFog = 2.0;   // WindShaders::kMaxFogCpp
// Column height response (CSColumn): s = q^LookP.z held to kSurfaceMin..kSurfaceMax (WindShaders::kSurfaceMinCpp,
// kSurfaceMaxCpp), q = rho / rho_eq where rho_eq is over kSurfaceEqMin, faded out from kSurfaceFadeStart to
// kSurfaceFadeEnd units from the field centre (past 1500 a march step at a level ray is wider than a lane: design A r07).
static const float kSurfaceMin = 0.15;   // = kShapeFloor
static const float kSurfaceMax = 1.6;    // a runner's banks 1.12, an explosion's rim 1.63 (WindRules.h)
static const float kSurfaceEqMin = 0.05;
static const float kSurfaceFadeStart = 1500.0;
static const float kSurfaceFadeEnd = 2500.0;

cbuffer SimCB : register(b0)
{
	float4 Grid;
	float4 Time;
	float4 Wind;
	float4 Gust;
	float4 Shift;
	float4 Counts;
	float4 HeightGrid;
	float4 Drags[MAX_DRAGS];
	float4 DragSize[MAX_DRAGS];
	float4 DragParams;
	float4 Blasts[MAX_BLASTS];
	float4 BlastKicks[MAX_BLASTS];
	float4 PushHead;                   // x = pushers in use, y = follow rate (1/s), z = indoorMode, w = eddies in use
	float4 Pushers[MAX_PUSHERS * 3];   // per pusher: [0] from xy, to xy; [1] push velocity xy, 1 / radius^2, shove (1/s); [2] x = evaporation (1/s)
	float4 Eddies[MAX_EDDIES];         // alternating walk eddies: xy = world pos, z = 1 / radius^2, w = signed tangential target speed (units/s)
	float4 SlopeP;                     // x = SlopeFlow (0 = off), y = CliffCascade (0 = off), z = layer thickness (units), w = min drop per cell (units)
};

)" R"(
// Squared distance from a_world to pusher a_i's segment (a capsule: the ends round).
float2 PusherClosest(float2 a_world, int a_i)
{
	const float2 a = Pushers[a_i * 3].xy;
	const float2 ab = Pushers[a_i * 3].zw - a;
	const float  l2 = dot(ab, ab);
	const float  t = l2 > 1e-6 ? saturate(dot(a_world - a, ab) / l2) : 0.0;
	return a + ab * t;
}

float PusherDist2(float2 a_world, int a_i)
{
	const float2 off = a_world - PusherClosest(a_world, a_i);
	return dot(off, off);
}

)" R"(
// The parting source of pusher a_i at a_world (1/s): across the path (1 - 2 q) e^-q, q = (distance from the path's line)^2 / r^2,
// times along it 1 inside the segment and e^-(distance past an end)^2 / r^2 beyond it. Separable, so its integral over the
// plane is (integral across, 0) x (integral along): the parting moves fog and adds none (round caps added 2 % at their ends:
// offline check 2026-11-21).
float PusherSource(float2 a_world, int a_i)
{
	const float2 a = Pushers[a_i * 3].xy;
	const float2 ab = Pushers[a_i * 3].zw - a;
	const float  l2 = dot(ab, ab);
	if (!(l2 > 1.0)) return 0.0;
	const float  inv = Pushers[a_i * 3 + 1].z;
	if (!(Pushers[a_i * 3 + 1].w != 0.0)) return 0.0;
	const float  t = dot(a_world - a, ab) / l2;
	const float2 off = a_world - (a + ab * t);
	const float  q = dot(off, off) * inv;
	const float  past = max(max(-t, t - 1.0), 0.0) * sqrt(l2);
	const float  qp = past * past * inv;
	if (q > 9.0 || qp > 9.0) return 0.0;   // past 3 radii: nothing
	return Pushers[a_i * 3 + 1].w * (1.0 - 2.0 * q) * exp(-q - qp);
}

cbuffer PlaceCB : register(b2)
{
	float4 PlaceP;   // x = radiation-fog multiplier (FogConditions global), y = steam cold (0..1), z = wind factor, w = 1 if InPlace is valid
	float4 SteamP;   // x = evaporation (subtracted from the radiation multiplier), y = steam column height per unit of steam
	                 // (units; 0 = steam only thickens the layer, as before), z = steam density (W per metre of steam column),
	                 // w = pool density (W per metre of pooled fog; PoolDensity x radiation strength, 0 = no pools)
	float4 PlaceG;   // the placement texture's own grid: origin x, y, cell, size (cell 0 = the height grid's); it may lag
	                 // the height grid by a few frames while a newer build runs on the worker thread
	float4 LookP;    // x = wisp amount (0 = none): fine structure in the low layer's W; y = region value added to the
	                 // placement multiplier (RegionRules: the player's weather region); z = column height response
	                 // (SurfaceResponse, 0 = off: the height from the shape alone); w = BankAmount (0 = off)
	float4 CoarseG;  // coarse pool texture (InCoarse) grid: origin x, y, cell, size (cell 0 = none)
	float4 CoarseP;  // x = ground tolerance (units), y = depth limit (2 x PoolMaxDepth), z = HollowGain (0 = off; 64/192u 8-dir rings), w = SlopeAttenuation (0 = off; Flatness 0.15..0.35 + wall fade)
	float4 FluffP;   // x = BankDensity (0 = the banks scale the height only, as before; 1 = the density W too), yzw unused
};

cbuffer IterCB : register(b1)
{
	float4 Iter;   // CSShift: fill value (w = 1 copies the edge); CSColumn: x = base thickness, y = time, zw = wind travel
};

#define MAX_STREAKS 24
// Projectile grooves (CSColumn only; WindShaders::StreakCB, StreakTracker.h): straight segments a projectile flew
// along, each end with the field time it was passed.
cbuffer StreakCB : register(b3)
{
	float4 StreakHead;                 // x = rows in use, y = groove depth (0..1), z = 1: tunnel test mode
	float4 Streak[MAX_STREAKS * 3];    // per row: start (xyz, t), end (xyz, t), (1 / radius^2, 1 / duration, heat, -)
};

Texture2D<float2> InVel      : register(t0);
Texture2D<float2> InFog      : register(t1);   // x = fog amount rho, y = delta = rho - rho_eq (CSAdvectFog)
Texture2D<float>  InPressure : register(t2);
Texture2D<float>  InDiv      : register(t3);   // right-hand side of the pressure equation: divergence - source
Texture2D<float>  InWall     : register(t4);
Texture2D<float>  InCurl     : register(t5);
Texture2D<float>  InHeight   : register(t6);
Texture2D<float4> InAny      : register(t7);   // shift source (any format)
Texture2D<float2> InCoarse   : register(t9);   // coarse pools: ground z, pool depth (units) per coarse cell
Texture2D<float4> InPlace    : register(t8);   // per height cell: x radiation multiplier, y hot-spring steam, z open-water steam (PlacementRules); indoor: FloorMeta
Texture2D<uint>   InSideBits : register(t10);  // indoor 4-bit face block (R8_UINT): 0=E, 1=N, 2=W, 3=S (1 = blocked)
Texture2D<float2> InCarryHat : register(t11);  // indoor MacCormack forward carry scratch (RG16F, Pass A -> Pass B)

RWTexture2D<float2> OutVel   : register(u0);
RWTexture2D<float2> OutFog   : register(u1);
RWTexture2D<float>  OutScalar: register(u2);
RWTexture2D<float>  OutDiv   : register(u3);
RWTexture2D<float4> OutAny   : register(u4);
RWTexture2D<float2> OutUpper : register(u5);   // CSColumn: the tall layer (steam and pooled fog), H x known and W x known
RWTexture2D<float>  OutRelief: register(u6);   // CSColumn: the height factor's departure s - 1, x known (relief shading)

static const float kKnownLimit = -1.0e29;

uint Res() { return (uint)Grid.w; }
float2 ToUv(float2 texel) { return (texel + 0.5) / Grid.w; }
float2 ToWorld(float2 texel) { return Grid.xy + (texel + 0.5) * Grid.z; }

bool Inside(int2 p) { return all(p >= 0) && all(p < (int)Res()); }
float WallAt(int2 p) { return Inside(p) ? InWall[p] : 0.0; }
bool IndoorMode() { return PushHead.z > 0.5; }
bool SlopeFlowOn() { return !IndoorMode() && HeightGrid.w > 0.5 && SlopeP.x > 0.0; }
bool CascadeSimOn() { return SlopeP.y > 0.0 && (IndoorMode() || HeightGrid.w > 0.5); }

// 8-direction offsets shared by CSCascadeMap, CSCascadeStep, and CSAdvectFog (steepest-descent D8 graph).
static const int2 kDir8[8] = {
	int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1),
	int2(1, 1), int2(-1, 1), int2(-1, -1), int2(1, -1)
};
static const float kDir8Dist[8] = {
	1.0, 1.0, 1.0, 1.0,
	1.41421356, 1.41421356, 1.41421356, 1.41421356
};
static const float kKatabaticAccel = 90.0;     // units/s^2 peak density-weighted downhill buoyancy acceleration in CSForce
static const float kSlopeDriftSpeed = 42.0;    // units/s (~0.6 m/s) shallow-water downhill fog advection drift
static const float kCascadeHorizSpeed = 140.0; // units/s (~2.0 m/s) horizontal spillover transport speed across cliff bands
static const float kCascadeFallSpeed = 110.0;  // units/s (~1.6 m/s) vertical curtain descent speed
static const float kCrestGravitySpeed = 44.0;  // units/s (~0.63 m/s) calm-air downhill gravity drive at a cliff crest

// Central-difference terrain gradient (dz/dx, dz/dy) from cached _landCache (InAny, t7: x = ground, <= kKnownLimit if unknown).
// Wall or unknown neighbours fall back to one-sided differences or 0 so steep cliff jumps never pollute gentle hillside flow.
float2 OutdoorGroundGrad(int2 p)
{
	const float hc = InAny[p].x;
	if (!(hc > kKnownLimit)) return float2(0.0, 0.0);
	const int   n = (int)Res() - 1;
	const int2  pl = int2(max(p.x - 1, 0), p.y), pr = int2(min(p.x + 1, n), p.y);
	const int2  pb = int2(p.x, max(p.y - 1, 0)), pt = int2(p.x, min(p.y + 1, n));
	const float hl = InAny[pl].x, hr = InAny[pr].x, hb = InAny[pb].x, ht = InAny[pt].x;
	const bool  okL = p.x > 0 && hl > kKnownLimit && InWall[pl] < 0.5;
	const bool  okR = p.x < n && hr > kKnownLimit && InWall[pr] < 0.5;
	const bool  okB = p.y > 0 && hb > kKnownLimit && InWall[pb] < 0.5;
	const bool  okT = p.y < n && ht > kKnownLimit && InWall[pt] < 0.5;
	const float d = max(Grid.z, 1.0);
	const float gx = (okL && okR) ? (hr - hl) / (2.0 * d) : (okR ? (hr - hc) / d : (okL ? (hc - hl) / d : 0.0));
	const float gy = (okB && okT) ? (ht - hb) / (2.0 * d) : (okT ? (ht - hc) / d : (okB ? (hc - hb) / d : 0.0));
	return float2(gx, gy);
}

// Shallow-water downhill drift velocity (units/s) on non-wall outdoor slopes (used by CSAdvectFog & CSAdvectCarry).
float2 OutdoorSlopeDrift(int2 p)
{
	if (!SlopeFlowOn() || InWall[p] > 0.5) return float2(0.0, 0.0);
	const float2 g = OutdoorGroundGrad(p);
	const float  s = length(g);
	if (!(s > 0.04)) return float2(0.0, 0.0);
	const float  mag = smoothstep(0.05, 0.45, s) * SlopeP.x * kSlopeDriftSpeed;
	return (-g / s) * mag;
}

// Shared exact spillover & landing amounts so CSCascadeStep and CSAdvectFog stay mass-conservative to float precision.
float CrestSpillAmount(int2 p, int dir, float dropZ, float rho, float dt)
{
	if (!(rho > 1e-4) || dir >= 8 || !(SlopeP.y > 0.0)) return 0.0;
	const float2 dVec = float2(kDir8[dir]) / kDir8Dist[dir];
	const float  gravSpeed = kCrestGravitySpeed * SlopeP.y * saturate(dropZ / max(SlopeP.w, 8.0));
	const float  vDrive = max(dot(Wind.xy, dVec) + gravSpeed, 0.0);
	const float  frac = saturate(vDrive * dt / max(Grid.z, 1.0) * 0.45);
	return min(rho * frac, rho * 0.45);
}

float FootLandAmount(float mass, float botZ, float ground, float dt, float rhoFloor)
{
	if (!(mass > 1e-5)) return 0.0;
	const float headroom = max(kMaxFog - max(rhoFloor, 0.0), 0.0);
	if (!(headroom > 1e-6)) return 0.0;
	const float nearGround = 1.0 - smoothstep(12.0, 48.0, botZ - ground);
	const float frac = saturate(2.2 * dt) * nearGround;
	return min(min(mass * frac, mass), headroom);
}

// Face-block query from texel p toward dir (0=E, 1=N, 2=W, 3=S).
// Outdoor (!IndoorMode): identical to the legacy neighbour InWall[clamp(q)] > 0.5 test.
// Indoor (IndoorMode): checks grid bounds, symmetric 4-bit InSideBits[p], and neighbour InWall[q].
bool SideBlocked(int2 p, int dir)
{
	static const int2 kOff[4] = { int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1) };
	const int2 q = p + kOff[dir];
	if (IndoorMode()) {
		if (!Inside(q)) return true;
		if (((InSideBits[p] >> (uint)dir) & 1u) != 0u) return true;
		return InWall[q] > 0.5;
	}
	return InWall[clamp(q, 0, (int)Res() - 1)] > 0.5;
}

// Whether one step from texel a to adjacent (or diagonal) texel b crosses a blocked indoor face.
bool IndoorStepBlocked(int2 a, int2 b)
{
	const int dx = b.x - a.x;
	const int dy = b.y - a.y;
	if (dx == 0 && dy == 0) return false;
	if (abs(dx) > 1 || abs(dy) > 1) return true;
	const int dirX = dx > 0 ? 0 : 2;
	const int dirY = dy > 0 ? 1 : 3;
	if (dy == 0) return SideBlocked(a, dirX);
	if (dx == 0) return SideBlocked(a, dirY);
	// Diagonal step: allow only if at least one orthogonal two-step L-path around the corner is open.
	const bool pathXY = !SideBlocked(a, dirX) && !SideBlocked(int2(b.x, a.y), dirY);
	const bool pathYX = !SideBlocked(a, dirY) && !SideBlocked(int2(a.x, b.y), dirX);
	return !(pathXY || pathYX);
}

// Clamps velocity components pointing into blocked indoor faces to zero (no-penetration boundary).
float2 ClampIndoorVel(int2 p, float2 v)
{
	if (!IndoorMode()) return v;
	if (SideBlocked(p, 0)) v.x = min(v.x, 0.0);
	if (SideBlocked(p, 2)) v.x = max(v.x, 0.0);
	if (SideBlocked(p, 1)) v.y = min(v.y, 0.0);
	if (SideBlocked(p, 3)) v.y = max(v.y, 0.0);
	return v;
}

int2 WorldToTexel(float2 w)
{
	return clamp(int2(floor((w - Grid.xy) / Grid.z)), 0, (int)Res() - 1);
}

// Exact 2D SideBits visibility from indoor source point srcWorld to texel dst (matches IndoorFieldMath::LineVisible,
// including diagonal L-path corner checks, with no arbitrary 16-texel cutoff: callers reject outside support radius first).
bool IndoorSourceVisible(float2 srcWorld, int2 dst)
{
	if (!IndoorMode()) return true;
	int2 a = WorldToTexel(srcWorld);
	if (InWall[a] > 0.5) return false;
	if (a.x == dst.x && a.y == dst.y) return true;
	int       x = a.x, y = a.y;
	const int dx = dst.x - a.x, dy = dst.y - a.y;
	const int sx = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
	const int sy = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
	const int adx = abs(dx), ady = abs(dy);
	const int dirX = sx > 0 ? 0 : 2;
	const int dirY = sy > 0 ? 1 : 3;
	int       tMaxX = adx > 0 ? ady : 0x3fffffff;
	int       tMaxY = ady > 0 ? adx : 0x3fffffff;
	const int tDeltaX = 2 * ady;
	const int tDeltaY = 2 * adx;
	const int maxIter = min(adx + ady + 2, 192);
	[loop] for (int it = 0; it < maxIter && (x != dst.x || y != dst.y); ++it) {
		if (tMaxX < tMaxY) {
			if (SideBlocked(int2(x, y), dirX)) return false;
			x += sx;
			tMaxX += tDeltaX;
		} else if (tMaxY < tMaxX) {
			if (SideBlocked(int2(x, y), dirY)) return false;
			y += sy;
			tMaxY += tDeltaY;
		} else {
			const bool pathXY = !SideBlocked(int2(x, y), dirX) && !SideBlocked(int2(x + sx, y), dirY);
			const bool pathYX = !SideBlocked(int2(x, y), dirY) && !SideBlocked(int2(x, y + sy), dirX);
			if (!pathXY && !pathYX) return false;
			x += sx;
			y += sy;
			tMaxX += tDeltaX;
			tMaxY += tDeltaY;
		}
	}
	return x == dst.x && y == dst.y;
}

uint Hash(uint2 p)
{
	uint h = p.x * 0x8da6b343u ^ p.y * 0xd8163841u;
	h ^= h >> 13; h *= 0x2c1b3c6du; h ^= h >> 12;
	return h;
}

float ValueNoise(float2 p)
{
	const float2 i = floor(p);
	const float2 f = p - i;
	const float2 u = f * f * (3.0 - 2.0 * f);
	const uint2 c = uint2(int2(i));
	const float a = Hash(c) / 4294967295.0;
	const float b = Hash(c + uint2(1, 0)) / 4294967295.0;
	const float d = Hash(c + uint2(0, 1)) / 4294967295.0;
	const float e = Hash(c + uint2(1, 1)) / 4294967295.0;
	return lerp(lerp(a, b, u.x), lerp(d, e, u.x), u.y);
}

// Gust stream function: noise that travels with the wind. Its curl is divergence-free, so the pressure
// projection does not erase the gusts (Codex review 2026-11-06, finding 6).
float GustPsi(float2 world)
{
	const float2 p = (world - Time.zw) / max(Gust.y, 1.0);
	// two octaves, each half the amplitude of the one before (fBm gain 0.5): weights 2/3 and 1/3
	return (2.0 * ValueNoise(p) + ValueNoise(p * 2.1 + 17.0)) / 3.0 * Gust.x * Gust.y * 0.25;
}

// Equilibrium fog amount rho_eq: 1 on average, with banks and gaps inside the layer (photos 2026-11-08: not one
// smooth sheet). Two octaves of value noise, 6 m and 2 m at 70 units per metre (about three layer heights and one: banks wider than the layer is tall, with gaps a person fills), weights 2/3 and 1/3
// (fBm gain 0.5), riding the base wind (travel) and changing slowly in time. amount 0 = uniform.
float EqFog(float2 world, float2 travel, float time, float amount)
{
	const float2 q = world - travel;
	const float  n = (2.0 * ValueNoise(q / 420.0 + time * float2(0.003, 0.001)) + ValueNoise(q / 140.0 + time * float2(-0.004, 0.006))) / 3.0;
	return max(1.0 + amount * (2.0 * n - 1.0), 0.0);
}

// Height of the low layer relative to Thickness at q = world xy - base wind travel: the layer's top is not flat,
// it rises into mounds and sinks into hollows about 13 m across. Two octaves of value noise (fBm, lacunarity 2,
// gain 0.5: weights 2/3, 1/3), each drifting slowly its own way; finer structure is the fog amount's (EqFog). The noise sits around 0.5 (measured: mean
// 0.50, standard deviation 0.16); kShapeContrast stretches it about kShapeLevel and kShapeFloor is the lowest the top
// gets, so the layer never opens to the ground by its shape alone (holes come from the fog amount). With these values
// the mean height is 0.41 x Thickness (numpy, 2026-11-10): 51 units at Thickness 126, the mean the layer had before. RaymarchShaders.h FarLayerH is the same function: keep them
// identical, or the far tier will not continue the near layer.
static const float kShapeFloor = 0.15;
static const float kShapeContrast = 1.8;
static const float kShapeLevel = 0.62;   // noise value that maps to mid-height: most of the layer is low, with mounds

// Banks (LookP.w = BankAmount, 0 = off): one octave of value noise 8000 units across (much wider than the shape's
// 900), drifting slowly, scaling the layer between kBankLow and kBankHigh x, blended in by the amount. RaymarchShaders.h
// FarBank is the same function: keep them identical (the far tier continues the near layer).
static const float kBankSpan = 8000.0;
static const float kBankLow = 0.45;
static const float kBankHigh = 1.3;    // WindShaders::kBankHighCpp

float BankFactor(float2 q, float time, float amount)
{
	if (!(amount > 0.0)) return 1.0;
	const float n = ValueNoise(q / kBankSpan + time * float2(0.0006, 0.0004));
)" R"(	return 1.0 + amount * (lerp(kBankLow, kBankHigh, n) - 1.0);
}

float LayerShape(float2 q, float time)
{
	const float2 p = q / 900.0;
	const float  n = (2.0 * ValueNoise(p + time * float2(0.004, 0.0015)) + ValueNoise(p * 2.0 + 19.7 + time * float2(-0.005, 0.003))) / 3.0;
	return lerp(kShapeFloor, 1.0, saturate((n - kShapeLevel) * kShapeContrast + 0.5));
}

// Ricker function (Laplacian of a Gaussian, Marr & Hildreth 1980) of d with q = |d|^2 / R^2: positive inside
// r < R, negative outside. Over the plane, int (1 - q) e^-q 2 pi r dr = pi R^2 - pi R^2 = 0, so a source of this
// shape pushes air from the centre to its rim without adding or removing any. Along a straight line through the
// centre, int (1 - x^2/R^2) e^(-x^2/R^2) dx = sqrt(pi) R - sqrt(pi) R / 2 = sqrt(pi) R / 2.
float Ricker(float2 d, float invR2)
{
	const float q = dot(d, d) * invR2;
	return (1.0 - q) * exp(-q);
}

// ---- shift: new(x, y) = old(x + sx, y + sy); exposed texels get the fill value in OutAny's slot.
// Velocity and fog are both two-channel textures seen through these float4 views: the store keeps only the
// channels the format has, so the fill value's x, y land and its z, w are ignored (w only picks the mode).
[numthreads(8, 8, 1)]
void CSShift(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 src = int2(id.xy) + int2(Shift.xy);
	if (Iter.w > 0.5) {
		// velocity: copy the nearest edge value so new strips do not start with a jump (reviewer finding 2)
		OutAny[id.xy] = InAny[clamp(src, 0, (int)Res() - 1)];
		return;
	}
	OutAny[id.xy] = Inside(src) ? InAny[src] : Iter;   // Iter carries the fill value for this texture
}

// ---- walls from the height grid: a texel is a wall where the ground rises faster than the threshold
[numthreads(8, 8, 1)]
void CSWall(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	float wall = 0.0;
	if (HeightGrid.w > 0.5) {
		const float2 world = ToWorld(float2(id.xy));
		const float  size = Shift.w;
		const float2 g = (world - HeightGrid.xy) / HeightGrid.z;
		const int2   c = clamp(int2(floor(g)), 0, (int)size - 2);
		const float h00 = InHeight[c];
		const float h10 = InHeight[c + int2(1, 0)];
		const float h01 = InHeight[c + int2(0, 1)];
		const float h11 = InHeight[c + int2(1, 1)];
		if (h00 > kKnownLimit && h10 > kKnownLimit && h01 > kKnownLimit && h11 > kKnownLimit) {
			const float gx = 0.5 * ((h10 - h00) + (h11 - h01)) / HeightGrid.z;
			const float gy = 0.5 * ((h01 - h00) + (h11 - h10)) / HeightGrid.z;
			wall = smoothstep(Counts.z, Counts.z * 1.5, length(float2(gx, gy)));
		}
	}
	OutScalar[id.xy] = wall > 0.5 ? 1.0 : 0.0;
}

// ---- indoor land cache + wall initialisation (DESIGN-indoor-1a-draw.md section 3.3):
// Reads 1:1 IndoorFloorZ (InHeight, t6) and IndoorFloorMeta (InPlace, t8: R=valid, G=openness, B=poolFactor, A=mistScale/4.0),
// writes _landCache (OutAny, u4) in the same layout contract as CSLandCache and clears stale outdoor walls into _wall (OutScalar, u2).
[numthreads(8, 8, 1)]
void CSIndoorLand(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2   p = int2(id.xy);
	const float  fz = InHeight[p];
	const float4 meta = InPlace[p];
	const bool   valid = meta.x > 0.5 && fz > kKnownLimit;
	OutAny[p] = float4(valid ? fz : -2.0e30, meta.z, meta.y, meta.w * 4.0);
	OutScalar[p] = valid ? 0.0 : 1.0;
}

// ---- curl (scalar vorticity) of the velocity
[numthreads(8, 8, 1)]
void CSCurl(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (IndoorMode() && InWall[p] > 0.5) { OutScalar[p] = 0.0; return; }
	const int  n = (int)Res() - 1;
	const float l = IndoorMode() && SideBlocked(p, 2) ? 0.0 : InVel[int2(max(p.x - 1, 0), p.y)].y;
	const float r = IndoorMode() && SideBlocked(p, 0) ? 0.0 : InVel[int2(min(p.x + 1, n), p.y)].y;
	const float b = IndoorMode() && SideBlocked(p, 3) ? 0.0 : InVel[int2(p.x, max(p.y - 1, 0))].x;
	const float t = IndoorMode() && SideBlocked(p, 1) ? 0.0 : InVel[int2(p.x, min(p.y + 1, n))].x;
	OutScalar[p] = ((r - l) - (t - b)) / (2.0 * Grid.z);
}

// ---- forces: relax toward base wind + gusts, vorticity confinement, actor drag, blast push
[numthreads(8, 8, 1)]
void CSForce(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2  p = int2(id.xy);
	const float dt = Time.x;
	if (InWall[p] > 0.5) { OutVel[p] = 0.0; return; }

	float2 v = InVel[p];
	const float2 world = ToWorld(float2(p));
)" R"(
	// Base wind plus divergence-free gusts: curl of the stream function, by central differences.
	const float e = Grid.z;
	const float2 gustV = float2(GustPsi(world + float2(0, e)) - GustPsi(world - float2(0, e)),
	                            -(GustPsi(world + float2(e, 0)) - GustPsi(world - float2(e, 0)))) / (2.0 * e);
	const float2 target = Wind.xy + gustV;
	v += (target - v) * saturate(Wind.z * dt);

	// Density-weighted downhill katabatic buoyancy (2026-12-06): rho * non-linear smoothstep(slope) has non-zero curl,
	// so it survives incompressible pressure projection and drives real downhill gravity currents along hillsides.
	if (SlopeFlowOn()) {
		const float2 g = OutdoorGroundGrad(p);
		const float  s = length(g);
		if (s > 0.04) {
			const float buoy = saturate(InFog[p].x) * smoothstep(0.05, 0.42, s) * (1.0 - smoothstep(0.75, 1.25, s));
			v += (-g / s) * (buoy * SlopeP.x * kKatabaticAccel) * dt;
		}
	}

	// Vorticity confinement keeps small swirls alive after numerical smoothing.
	const int n = (int)Res() - 1;
	const float cp = abs(InCurl[p]);
	const float cl = IndoorMode() && SideBlocked(p, 2) ? cp : abs(InCurl[int2(max(p.x - 1, 0), p.y)]);
	const float cr = IndoorMode() && SideBlocked(p, 0) ? cp : abs(InCurl[int2(min(p.x + 1, n), p.y)]);
	const float cb = IndoorMode() && SideBlocked(p, 3) ? cp : abs(InCurl[int2(p.x, max(p.y - 1, 0))]);
	const float ct = IndoorMode() && SideBlocked(p, 1) ? cp : abs(InCurl[int2(p.x, min(p.y + 1, n))]);
	float2 grad = float2(cr - cl, ct - cb);
	grad /= length(grad) + 1e-5;
	v += Wind.w * InCurl[p] * float2(grad.y, -grad.x) * Grid.z * dt;

	// Actors pull the air along with them: the air at a body takes the body's speed at DragParams.y per second.
	// 1 - exp(-rate dt) is that pull over a step of any length (rate x dt, as it was, pulled 6 % harder at 30
	// frames a second than at 60 and 21 % harder at 15, and the wake differed with the frame rate).
	for (int i = 0; i < (int)Counts.x; ++i) {
		const float2 d = world - Drags[i].xy;
		const float  d2 = dot(d, d);
		const float  q = d2 * DragSize[i].x;
		if (IndoorMode()) {
			if (q > 9.0 || !IndoorSourceVisible(Drags[i].xy, p)) continue;
		}
		const float  w = exp(-q);
		float2       targetV = Drags[i].zw;
		// Indoor 1b lateral parting push: since divergence Source() is 0 indoors for sealed-room mass balance,
		// combine sideways parting into targetV (so drag does not fight the outward push) and let CSProject curl it into swirls.
		if (IndoorMode() && d2 > 1.0) {
			const float spd = length(Drags[i].zw);
			if (spd > 35.0) {
				const float2 fwd = Drags[i].zw / spd;
				const float2 sideV = d - fwd * dot(d, fwd);
				const float  side2 = dot(sideV, sideV);
				if (side2 > 1.0) {
					targetV += sideV * (rsqrt(side2) * min(spd * 1.15, 220.0) * min(sqrt(q) * 2.2, 1.0));
				}
			}
		}
		v = lerp(v, targetV, 1.0 - exp(-w * DragParams.y * dt));
	}

	// Projectile air push: the air in each capsule takes its push velocity at PushHead.y per second (a share of the
	// projectile's speed, capped on the CPU), as the actors' drag does (1 - exp(-rate dt): any step length).
	for (int j = 0; j < (int)PushHead.x; ++j) {
		const float2 closest = PusherClosest(world, j);
		const float2 off = world - closest;
		const float  off2 = dot(off, off);
		const float  q = off2 * Pushers[j * 3 + 1].z;
		if (q > 9.0) continue;   // past 3 radii: e^-9, nothing
		if (IndoorMode() && !IndoorSourceVisible(closest, p)) continue;
		const float eq = exp(-q);
		v = lerp(v, Pushers[j * 3 + 1].xy, 1.0 - exp(-eq * PushHead.y * Pushers[j * 3 + 2].y * dt));
		// Indoor 1b (Codex R2 #3): Source() is 0 indoors for sealed-room mass balance, so sideways shove (including
		// sustained frost spells whose velocity & evaporation are 0) imparts a bounded wall-blocked radial outward push.
		if (IndoorMode() && Pushers[j * 3 + 1].w > 0.0 && off2 > 1.0) {
			v += off * (rsqrt(off2) * sqrt(q) * eq * (Pushers[j * 3 + 1].w * 24.0) * dt);
		}
	}

	// Impacts carry momentum: an acceleration along the hit direction, spread as a Gaussian at the impact
	// (the force splat of GPU Gems 1 ch. 38). The radial push is the divergence source (Source below).
	for (int k = 0; k < (int)Counts.y; ++k) {
		const float2 d = world - Blasts[k].xy;
		const float  d2 = dot(d, d);
		const float  q = d2 * Blasts[k].z;
		if (IndoorMode()) {
			if (q > 9.0 || !IndoorSourceVisible(Blasts[k].xy, p)) continue;
		}
		const float eq = exp(-q);
		v += BlastKicks[k].xy * eq * dt;
		// Indoor 1b (Codex R2 #3): non-fire omnidirectional explosions (direction=0, evap=0) get a bounded wall-blocked
		// radial outward velocity gust here while keeping divergence Source() == 0 for sealed-room stability.
		if (IndoorMode() && Blasts[k].w > 0.0 && d2 > 1.0) {
			v += d * (rsqrt(d2) * sqrt(q) * eq * (Blasts[k].w * 28.0) * dt);
		}
	}

	// Alternating walk eddies (2026-12-01, inspired by paweljarosz/zelda-fog-defold MIT):
	// Relax ONLY the tangential component toward a bounded target (Eddies[m].w * profile) so growing radius never
	// amplifies peak speed and vorticity confinement cannot feed runaway velocity (Claude + Codex review 2026-12-01).
	const int eddyN = min((int)PushHead.w, MAX_EDDIES);
	for (int m = 0; m < eddyN; ++m) {
		const float2 d = world - Eddies[m].xy;
		const float  d2 = dot(d, d);
		const float  q = d2 * Eddies[m].z;
		if (q > 9.0 || d2 < 1.0) continue;   // outside 3 radii or at centre singularity: skip exp()
		if (IndoorMode() && !IndoorSourceVisible(Eddies[m].xy, p)) continue;
		const float  profile = IndoorMode() ? min(sqrt(q) * 1.65 * exp(-0.75 * q), 0.85) : (sqrt(q) * exp(-q));
		const float2 tdir = float2(-d.y, d.x) * rsqrt(d2);
		const float  vt = dot(v, tdir);
		// Scale coupling rate by |w|/130 (min spin) so fading or low-strength eddies vanish continuously without braking ambient wind (Codex + Claude 2026-12-01).
		const float  env = saturate(abs(Eddies[m].w) / 130.0);
		const float  eddyRate = IndoorMode() ? 7.5 : 2.5;
		const float  follow = (1.0 - exp(-eddyRate * exp(-q) * dt)) * env;
		v += tdir * ((Eddies[m].w * profile - vt) * follow);
	}

	OutVel[p] = ClampIndoorVel(p, v);
}

// Semi-Lagrangian back-trace that stops at the first wall on the way (Codex finding 1):
// walk the path in steps of half a cell and keep the last free point. In indoor mode also stops at any blocked SideBits face.
float2 TraceBackDt(float2 texel, float2 vel, float a_dt)
{
	float2 path = vel * a_dt / Grid.z;                  // in texels
	float  len = length(path);
	if (len > 16.0) {                                   // faster than 16 texels per step: shorten the trace
		path *= 16.0 / len;                             // so the wall checks stay half a texel apart
		len = 16.0;
	}
	const int steps = clamp((int)ceil(len * 2.0), 1, 32);
	float2 pos = texel;
	int2   curCell = int2(round(texel));
	for (int i = 1; i <= steps; ++i) {
		const float2 next = texel - path * (i / (float)steps);
		const int2   nxtCell = int2(round(next));
		if (IndoorMode()) {
			if (!Inside(nxtCell) || WallAt(nxtCell) > 0.5) break;
			if (any(nxtCell != curCell)) {
				if (IndoorStepBlocked(curCell, nxtCell)) break;
				curCell = nxtCell;
			}
		} else {
			if (WallAt(nxtCell) > 0.5) break;
		}
		pos = next;
	}
	return pos;
}

float2 TraceBack(float2 texel, float2 vel)
{
	return TraceBackDt(texel, vel, Time.x);
}

// Bilinear sample of the fog field that leaves wall texels out and renormalises (plan 16.6: no wall values in interpolation).
// In indoor mode, also excludes bilinear corners separated from baseCell by blocked SideBits faces (zero thin-wall bleed).
float2 SampleFogNoWall(float2 texel, float2 fallback)
{
	const float2 b = floor(texel);
	const float2 f = texel - b;
	const int2   baseCell = clamp(int2(round(texel)), 0, (int)Res() - 1);
	float2 sum = 0.0;
	float  wsum = 0.0;
	[unroll] for (int k = 0; k < 4; ++k) {
		const int2  c = int2(b) + int2(k & 1, k >> 1);
		const int2  cc = clamp(c, 0, (int)Res() - 1);
		const float w = ((k & 1) ? f.x : 1.0 - f.x) * ((k >> 1) ? f.y : 1.0 - f.y);
		if (InWall[cc] < 0.5 && (!IndoorMode() || !IndoorStepBlocked(baseCell, cc))) {
			sum += InFog[cc] * w;
			wsum += w;
		}
	}
	return wsum > 1e-4 ? sum / wsum : fallback;
}

float2 SampleVelNoWall(float2 texel, float2 fallback)
{
	const float2 b = floor(texel);
	const float2 f = texel - b;
	const int2   baseCell = clamp(int2(round(texel)), 0, (int)Res() - 1);
	float2 sum = 0.0;
	float  wsum = 0.0;
	[unroll] for (int k = 0; k < 4; ++k) {
		const int2  cc = clamp(int2(b) + int2(k & 1, k >> 1), 0, (int)Res() - 1);
		const float w = ((k & 1) ? f.x : 1.0 - f.x) * ((k >> 1) ? f.y : 1.0 - f.y);
		if (InWall[cc] < 0.5 && (!IndoorMode() || !IndoorStepBlocked(baseCell, cc))) {
			sum += InVel[cc] * w;
			wsum += w;
		}
	}
	return wsum > 1e-4 ? sum / wsum : fallback;
}

// ---- advect velocity by itself, with dt-independent dissipation v / (1 + k dt)
[numthreads(8, 8, 1)]
void CSAdvectVel(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (InWall[p] > 0.5) { OutVel[p] = 0.0; return; }
	const float2 from = TraceBack(float2(p), InVel[p]);
	const float2 v = SampleVelNoWall(from, InVel[p]);
	// Dissipate only the departure from the base wind, so steady wind reaches its full speed (reviewer).
	OutVel[p] = ClampIndoorVel(p, Wind.xy + (v - Wind.xy) / (1.0 + Gust.w * Time.x));
}

)" R"(
// Divergence source (1/s): where it is positive the air spreads out and the fog thins, where it is negative
// the air converges and the fog piles up.
//  - Impacts: a Ricker of the impact's radius at the rate the CPU gives for this frame (a pulse in time).
//  - Moving actors: a Ricker of the body's radius R, rate = z x speed. The fog amount lost on a straight path
//    through the centre is then z x speed x (sqrt(pi) R / 2) / speed = z sqrt(pi) R / 2, whatever the speed;
//    the CPU sets z per body (DragSize.y) so that this is the ActorPush setting (more for a wide body,
//    WindRules::SetDrag). The push comes in two parts: the share DragParams.x fades in from 0.18 to 0.36 x
//    DragParams.w (a walker's trace; about 40 to 79 at 220), the rest from DragParams.w to 1.5 x it (running), so a
//    walker never gets more than that share and nobody more than the whole.
float Source(float2 world)
{
	// Indoor 1b: skip Ricker divergence sources so wall-clipped kernels never break sealed-room mass balance (Codex review #2).
	// Velocity drag, eddies, blast kicks, WakeDose and Evaporation provide bounded, wall-blocked indoor reactions.
	if (IndoorMode()) return 0.0;
	float s = 0.0;
	for (int k = 0; k < (int)Counts.y; ++k) {
		s += Blasts[k].w * Ricker(world - Blasts[k].xy, Blasts[k].z);
	}
	const float run = max(DragParams.w, 1.0);
	for (int i = 0; i < (int)Counts.x; ++i) {
		const float speed = length(Drags[i].zw);
		const float gate = DragParams.x * smoothstep(0.18 * run, 0.36 * run, speed) + (1.0 - DragParams.x) * smoothstep(run, 1.5 * run, speed);
		s += DragSize[i].y * speed * gate * Ricker(world - Drags[i].xy, DragSize[i].x);
	}
	// Projectile capsules part the air to their sides (roxorvic: a parting trail): across the path the source is
	// (1 - 2 q) e^-q, q = d^2 / r^2, whose integral across the line is 0 (sqrt(pi) r - 2 sqrt(pi) r / 2), so the fog
	// opens along the path and banks up at its sides without any being added or removed.
	for (int j = 0; j < (int)PushHead.x; ++j) s += PusherSource(world, j);
	return s;
}

// Fog a fire boils off (1/s): a Gaussian on the impact's footprint, at the rate the CPU gives for this frame. It is
// a sink of the fog amount only (CSAdvectFog); the air is not asked to move for it, so nothing piles up on a rim.
float Evaporation(float2 world, int2 p)
{
	float s = 0.0;
	for (int k = 0; k < (int)Counts.y; ++k) {
		const float2 d = world - Blasts[k].xy;
		const float  q = dot(d, d) * Blasts[k].z;
		if (IndoorMode()) {
			if (q > 9.0 || !IndoorSourceVisible(Blasts[k].xy, p)) continue;
			// Non-fire blasts (evap=0, Blasts.w>0) still part indoor fog softly since divergence Source() is 0 indoors.
			const float rate = BlastKicks[k].z > 0.0 ? BlastKicks[k].z : (Blasts[k].w * 0.25);
			s += rate * exp(-q);
		} else {
			s += BlastKicks[k].z * exp(-q);
		}
	}
	for (int j = 0; j < (int)PushHead.x; ++j) {   // a spell's heat or chill thins the fog on its path (roxorvic SPELL_CUT)
		const float rate = (IndoorMode() && !(Pushers[j * 3 + 2].x > 0.0)) ? (Pushers[j * 3 + 1].w * 0.15) : Pushers[j * 3 + 2].x;
		if (!(rate > 0.0)) continue;
		const float2 closest = PusherClosest(world, j);
		const float2 off = world - closest;
		const float  q = dot(off, off) * Pushers[j * 3 + 1].z;
		if (q < 9.0 && (!IndoorMode() || IndoorSourceVisible(closest, p))) s += rate * exp(-q);
	}
	return s;
}

// Wake evaporation (ini [Wind] WakeEvaporate; DEBUG-LEDGER.md 2026-11-14 15:xx): the turbulent wake behind a moving body
// mixes the drier air over the layer down into it and droplets evaporate. Not a rate: each frame a body gives the fog
// behind it the dose of the path it moved through the air there, so a parcel of air on its path gets e x gate in all (the
// centre line; a Gaussian of the body's radius across), whatever the frame rate or the clamped field time, and nothing
// once the body is gone; air carried along with the body collects no more for it (DEBUG-LEDGER.md 2026-11-14 15:xx (2)).
//   dose = gate x exp(-c^2 / R^2) x (S(b) - S(b - L_rel)) for b <= run, S(b) = smoothstep(0.5 R, 2 R, b),
//   L_rel = max(0, L - (u_air . heading) x Shift.z),
// b = distance behind the body along its heading, c = across it, L = DragSize.z (the distance it moved this frame, real
// time), u_air = a_vel (this step's air velocity here), Shift.z = the frame's field time, run = DragSize.w (its straight
// run so far, over the ground; nothing behind where that run began). A parcel's b grows by L_rel a frame, so its doses add
// up to S(b now) - S(b at the start) <= 1 (WindRules::WakeDose is the same on the CPU).
// CSAdvectFog thins rho by exp(-DragParams.z x WakeDose) every step, DragParams.z = WakeEvaporate / steps, but the wake
// alone never takes it under kWakeFloor x rho_eq (paths crossed again and again; the push has no such floor).
static const float kWakeFloor = 0.15;   // WindRules::kWakeFloor
float WakeDose(float2 world, float2 a_vel, int2 p)
{
	float dose = 0.0;
	const float run = max(DragParams.w, 1.0);
	for (int i = 0; i < (int)Counts.x; ++i) {
		const float step = DragSize[i].z;
		const float speed = length(Drags[i].zw);
		if (!(step > 0.0) || speed < 1.0) continue;
		const float2 d = world - Drags[i].xy;
		const float  b = -dot(d, Drags[i].zw / speed);
		if (b > DragSize[i].w) continue;
		const float R = rsqrt(DragSize[i].x);
		const float gate = DragParams.x * smoothstep(0.18 * run, 0.36 * run, speed) + (1.0 - DragParams.x) * smoothstep(run, 1.5 * run, speed);
		const float c2 = max(dot(d, d) - b * b, 0.0);
		const float rel = max(step - dot(a_vel, Drags[i].zw / speed) * Shift.z, 0.0);
		const float sDiff = smoothstep(0.5 * R, 2.0 * R, b) - smoothstep(0.5 * R, 2.0 * R, b - rel);
		if (IndoorMode()) {
			if (c2 * DragSize[i].x > 9.0 || !(sDiff > 0.0) || !IndoorSourceVisible(Drags[i].xy, p)) continue;
		}
		dose += gate * exp(-c2 * DragSize[i].x) * sDiff;
	}
	return dose;
}

// Central-difference divergence of InVel at p; a wall or blocked indoor face contributes zero velocity.
float DivergenceAt(int2 p)
{
	const int  n = (int)Res() - 1;
	const int2 pl = int2(max(p.x - 1, 0), p.y), pr = int2(min(p.x + 1, n), p.y);
	const int2 pb = int2(p.x, max(p.y - 1, 0)), pt = int2(p.x, min(p.y + 1, n));
	const float l = SideBlocked(p, 2) ? 0.0 : InVel[pl].x;
	const float r = SideBlocked(p, 0) ? 0.0 : InVel[pr].x;
	const float b = SideBlocked(p, 3) ? 0.0 : InVel[pb].y;
	const float t = SideBlocked(p, 1) ? 0.0 : InVel[pt].y;
	return ((r - l) + (t - b)) / (2.0 * Grid.z);
}

// ---- right-hand side of the pressure equation: the divergence the projection has to remove, i.e. all of it
// except the wanted source (the projected velocity then has divergence = source, up to solver error)
[numthreads(8, 8, 1)]
void CSDivergence(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (IndoorMode() && InWall[p] > 0.5) { OutDiv[p] = 0.0; return; }
	const float src = InWall[p] > 0.5 ? 0.0 : Source(ToWorld(float2(p)));
	OutDiv[p] = DivergenceAt(p) - src;
}

// ---- one Jacobi iteration; a wall or blocked indoor face takes the centre pressure (no flow through the wall)
[numthreads(8, 8, 1)]
void CSPressure(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (IndoorMode() && InWall[p] > 0.5) { OutScalar[p] = 0.0; return; }
	const int  n = (int)Res() - 1;
	const float pc = InPressure[p];
	const int2 pl = int2(max(p.x - 1, 0), p.y), pr = int2(min(p.x + 1, n), p.y);
	const int2 pb = int2(p.x, max(p.y - 1, 0)), pt = int2(p.x, min(p.y + 1, n));
	const float l = SideBlocked(p, 2) ? pc : InPressure[pl];
	const float r = SideBlocked(p, 0) ? pc : InPressure[pr];
	const float b = SideBlocked(p, 3) ? pc : InPressure[pb];
	const float t = SideBlocked(p, 1) ? pc : InPressure[pt];
	OutScalar[p] = (l + r + b + t - InDiv[p] * Grid.z * Grid.z) * 0.25;
}

// ---- subtract the pressure gradient; walls get zero velocity
[numthreads(8, 8, 1)]
void CSSubtract(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (InWall[p] > 0.5) { OutVel[p] = 0.0; return; }
	const int  n = (int)Res() - 1;
	const float pc = InPressure[p];
	const int2 pl = int2(max(p.x - 1, 0), p.y), pr = int2(min(p.x + 1, n), p.y);
	const int2 pb = int2(p.x, max(p.y - 1, 0)), pt = int2(p.x, min(p.y + 1, n));
	const float l = SideBlocked(p, 2) ? pc : InPressure[pl];
	const float r = SideBlocked(p, 0) ? pc : InPressure[pr];
	const float b = SideBlocked(p, 3) ? pc : InPressure[pb];
	const float t = SideBlocked(p, 1) ? pc : InPressure[pt];
	OutVel[p] = ClampIndoorVel(p, InVel[p] - float2(r - l, t - b) / (2.0 * Grid.z));
}
)" R"(
// ---- carry the fog amount rho with the projected velocity u (InVel).
// rho obeys the continuity equation D(rho)/Dt = -rho div(u). It is stored as delta = rho - rho_eq, where
// rho_eq (EqFog) is a fixed pattern riding the base wind U: d(rho_eq)/dt + U . grad(rho_eq) = 0 (its slow change
// in time is left to the refill). Subtracting the two,
//     D(delta)/Dt = -(u - U) . grad(rho_eq) - rho div(u),
// so air moving with the base wind changes nothing (the pattern stays sharp: only delta goes through the
// semi-Lagrangian resampling), and air that departs from it drags the pattern along.
// div(u) is the prescribed source (Source): the projection is asked for exactly that divergence. Measuring it
// on the projected velocity instead was tried and dropped (offline checks 2026-11-10): what 20 Jacobi sweeps
// leave undone then shows up as fog, e.g. a walker's drag opened a 25 % hole and a cliff face emptied the fog
// in front of it. A fire's evaporation (Evaporation) is a second sink, with no air movement asked for it.
// The refill pulls rho back to rho_eq (implicit step, stable for any dt).
// Output: x = rho (what CSColumn reads), y = delta (the carried state).
//
// [Wind] FogSampling (WindSim::Create puts "#define FOG_SAMPLING 1" in front of this source; 0 or absent = bilinear,
// the code as it was). The bilinear resampling mixes in the neighbours across the flow whenever the flow is not along
// a grid axis, so a runner's trail, carried along itself by the air the runner drags, filled in on diagonal headings
// (mean q on the trail 0.35 along an axis, 0.66 at 45 degrees; DEBUG-LEDGER.md 2026-11-15). 1 reads delta with a
// Catmull-Rom 4 x 4 instead and holds the result to the range of the 4 nearest texels, so no new high or low appears.
// Only the thin side is sharpened: where the result is above the pattern (delta > 0: the banks beside a trail, the
// crests of gusts) it is not let above max(the bilinear value, 0), because the sharper read left the banks higher too (s 1.36
// against 1.19 beside a runner; ledger 2026-11-15). Any wall texel among the 16 -> the bilinear no-wall sample, as
// before. And only in air a body drags: the sharper value is blended in by how far the air's velocity is from the
// base wind, from kSharpFrom to kSharpFull units/s (the air behind a runner moves at 120 to 190). With the default
// gust settings gusts alone stay under kSharpFrom, so fog that only the wind and its gusts move is read exactly as
// before (measured at wind 57, GustMinimum 40: identical over 30 s); a large GustAmount with a strong wind, or the
// seconds after the wind changes, can pass it, and the sharper read then takes part there too. Limits: not conservative
// (neither is the bilinear one), and capping one side only loses a little fog on a trail (the offline tool compares
// the grid mean); 16 reads in place of 4 where the air is dragged.
#ifndef FOG_SAMPLING
#define FOG_SAMPLING 0
#endif
#if FOG_SAMPLING == 1
static const float kSharpFrom = 60.0;
static const float kSharpFull = 110.0;

float4 CatmullRom(float t)
{
	const float t2 = t * t, t3 = t2 * t;
	return float4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

float SampleDeltaCubic(float2 texel, float fallback, float2 vel)
{
	const float sharp = smoothstep(kSharpFrom, kSharpFull, length(vel - Wind.xy));
	if (sharp <= 0.0) return SampleFogNoWall(texel, float2(0.0, fallback)).y;
	const float2 b = floor(texel);
	const float2 f = texel - b;
	const float4 wx = CatmullRom(f.x), wy = CatmullRom(f.y);
	float sum = 0.0, bil = 0.0;
	float lo = 1.0e30, hi = -1.0e30;
	bool  wall = false;
	[unroll] for (int j = 0; j < 4; ++j) {
		[unroll] for (int i = 0; i < 4; ++i) {
			const int2 cc = clamp(int2(b) + int2(i - 1, j - 1), 0, (int)Res() - 1);
			if (InWall[cc] > 0.5) wall = true;
			const float d = InFog[cc].y;
			sum += d * wx[i] * wy[j];
			if ((i == 1 || i == 2) && (j == 1 || j == 2)) {   // the 4 texels the bilinear sample reads
				lo = min(lo, d);
				hi = max(hi, d);
				bil += d * (i == 1 ? 1.0 - f.x : f.x) * (j == 1 ? 1.0 - f.y : f.y);
			}
		}
	}
	if (wall) return SampleFogNoWall(texel, float2(0.0, fallback)).y;
	float v = clamp(sum, lo, hi);
	if (v > 0.0) v = min(v, max(bil, 0.0));
	return lerp(bil, v, sharp);
}
#endif

[numthreads(8, 8, 1)]
void CSAdvectFog(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2  p = int2(id.xy);
	const float dt = Time.x;
	if (InWall[p] > 0.5) { OutFog[p] = float2(1, 0); return; }
	const float2 vel = InVel[p];
	const float2 advVel = vel + OutdoorSlopeDrift(p);
	const float2 from = TraceBack(float2(p), advVel);
#if FOG_SAMPLING == 1
	float delta = IndoorMode() ? SampleFogNoWall(from, InFog[p]).y : SampleDeltaCubic(from, InFog[p].y, vel);
#else
	float delta = SampleFogNoWall(from, InFog[p]).y;
#endif

	const float2 world = ToWorld(float2(p));
	const float  eq = EqFog(world, Time.zw, Time.y, Counts.w);
	if (Counts.w > 0.0) {
		const float  e = Grid.z;
		const float2 grad = float2(EqFog(world + float2(e, 0), Time.zw, Time.y, Counts.w) - EqFog(world - float2(e, 0), Time.zw, Time.y, Counts.w),
		                           EqFog(world + float2(0, e), Time.zw, Time.y, Counts.w) - EqFog(world - float2(0, e), Time.zw, Time.y, Counts.w)) / (2.0 * e);
		delta -= dot(advVel - Wind.xy, grad) * dt;
	}
	float rho = clamp((eq + delta) * exp(-(Source(world) + Evaporation(world, p)) * dt), 0.0, kMaxFog);
	// Conservative cliff cascade coupling (2026-12-06): exact same formulas as CSCascadeStep on the pre-step snapshots.
	if (CascadeSimOn()) {
		const float2 cmap = InCoarse[p];
		const int    code = (int)round(cmap.x);
		const int    dir = code & 15;
		const int    role = code >> 4;
		if (role == 1) {
			rho -= CrestSpillAmount(p, dir, cmap.y, InFog[p].x, dt);
		} else if (role == 3) {
			const float4 cas = InPlace[p];
			const float  ground = InAny[p].x;
			if (cas.z > 1e-5 && ground > kKnownLimit) {
				const float botZ = cas.y / cas.z;
				rho += FootLandAmount(cas.z, botZ, ground, dt, InFog[p].x);
			}
		}
		rho = clamp(rho, 0.0, kMaxFog);
	}
	float rhoAfter = rho;
	if (DragParams.z > 0.0) {   // wake evaporation (WakeDose), held at the floor; off: rho as it was
		const float wakeFloor = kWakeFloor * eq;
		if (rho > wakeFloor) rhoAfter = max(rho * exp(-DragParams.z * WakeDose(world, vel, p)), wakeFloor);
	}
	delta = (rhoAfter - eq) / (1.0 + Gust.z * dt);
	OutFog[p] = float2(eq + delta, delta);
}

)" R"(
// Carry is a world-space reference-map offset (origin - current position), stored in RG16F.
// Bounds are reference positions, not offsets: clamping offsets would suppress uniform translation.
struct CarrySample
{
	float2 carry;
	float2 minMap;
	float2 maxMap;
};

CarrySample SampleCarryNoWall(Texture2D<float2> a_tex, float2 uvTexel, int2 refCell, float2 fallback)
{
	const float2 b = floor(uvTexel);
	const float2 f = uvTexel - b;
	CarrySample s;
	s.carry = 0.0;
	s.minMap = float2(1e30, 1e30);
	s.maxMap = float2(-1e30, -1e30);
	float wsum = 0.0;
	[unroll] for (int k = 0; k < 4; ++k) {
		const int2 c = clamp(int2(b) + int2(k & 1, k >> 1), 0, (int)Res() - 1);
		if (InWall[c] <= 0.5 && (!IndoorMode() || !IndoorStepBlocked(refCell, c))) {
			const float w = ((k & 1) ? f.x : 1.0 - f.x) * ((k >> 1) ? f.y : 1.0 - f.y);
			const float2 carry = a_tex[c];
			const float2 map = ToWorld(float2(c)) + carry;
			s.carry += carry * w;
			wsum += w;
			s.minMap = min(s.minMap, map);
			s.maxMap = max(s.maxMap, map);
		}
	}
	if (wsum > 1e-4) {
		s.carry /= wsum;
	} else {
		s.carry = fallback;
		s.minMap = s.maxMap = ToWorld(float2(refCell)) + fallback;
	}
	return s;
}

// Pass A of Selle 2008 MacCormack (wind-relative outdoors so steady base wind Wind.xy yields zero drift while
// perturbations/swirls ride downwind with Wind.xy; indoors Wind.xy == 0). Uses full frame dt (Shift.z) when running once/frame.
[numthreads(8, 8, 1)]
void CSAdvectCarryFwd(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (InWall[p] > 0.5) { OutVel[p] = float2(0.0, 0.0); return; }
	const float  dt = Shift.z > 1e-6 ? Shift.z : Time.x;
	const float2 windShift = IndoorMode() ? float2(0.0, 0.0) : Wind.xy * dt;
	const float2 vel = InVel[p] + OutdoorSlopeDrift(p);
	const float2 from = TraceBackDt(float2(p), vel, dt);
	const int2   fromCell = clamp(int2(round(from)), 0, (int)Res() - 1);
	const CarrySample fwd = SampleCarryNoWall(InFog, from, fromCell, InFog[p]);
	const float2 offset = (ToWorld(from) + fwd.carry + windShift) - ToWorld(float2(p));
	OutVel[p] = isfinite(offset.x) && isfinite(offset.y) ? offset : float2(0.0, 0.0);
}

// Pass B of Selle 2008 MacCormack: reverse advection of InCarryHat (t11) cancels bilinear diffusion on curls,
// clamped to the 4-corner wind-shifted reference-map bounding box of the forward sample, then softly settled.
[numthreads(8, 8, 1)]
void CSAdvectCarry(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	if (InWall[p] > 0.5) { OutVel[p] = float2(0.0, 0.0); return; }
	const float  dt = Shift.z > 1e-6 ? Shift.z : Time.x;
	const float2 windShift = IndoorMode() ? float2(0.0, 0.0) : Wind.xy * dt;
	const float2 vel = InVel[p] + OutdoorSlopeDrift(p);
	const float2 from = TraceBackDt(float2(p), vel, dt);
	const int2   fromCell = clamp(int2(round(from)), 0, (int)Res() - 1);
	const CarrySample fwd = SampleCarryNoWall(InFog, from, fromCell, InFog[p]);
	const float2 world = ToWorld(float2(p));
	const float2 mapHere = world + InFog[p];
	const float2 mapHat = world + InCarryHat[p];
	const float2 ahead = TraceBackDt(float2(p), -vel, dt);
	const int2   aheadCell = clamp(int2(round(ahead)), 0, (int)Res() - 1);
	const CarrySample rev = SampleCarryNoWall(InCarryHat, ahead, aheadCell, InCarryHat[p]);
	const float2 mapRev = ToWorld(ahead) + rev.carry - windShift;
	const float2 mapCorr = clamp(mapHat + 0.5 * (mapHere - mapRev), fwd.minMap + windShift, fwd.maxMap + windShift);
	const float  settle = IndoorMode() ? 0.35 : 0.55;
	float2 offset = (mapCorr - world) * exp(-settle * dt);
	const float  maxOff = IndoorMode() ? 160.0 : 260.0;
	offset *= min(1.0, maxOff / max(length(offset), 1e-6));
	OutVel[p] = isfinite(offset.x) && isfinite(offset.y) ? offset : float2(0.0, 0.0);
}

)" R"(
// Bilinear ground height from InHeight at world xy; false off the height grid or next to an unknown cell.
bool SampleHeight(float2 a_world, out float a_h)
{
	a_h = 0.0;
	if (!(HeightGrid.w > 0.5) || !(HeightGrid.z > 0.0) || !(Shift.w >= 2.0)) return false;
	const float  size = Shift.w;
	const float2 g = (a_world - HeightGrid.xy) / HeightGrid.z;
	if (any(g < 0.0) || any(g > size - 1.0)) return false;
	const int2   c = clamp(int2(floor(g)), 0, (int)size - 2);
	const float2 f = saturate(g - float2(c));
	const float  h00 = InHeight[c];
	const float  h10 = InHeight[c + int2(1, 0)];
	const float  h01 = InHeight[c + int2(0, 1)];
	const float  h11 = InHeight[c + int2(1, 1)];
	if (!(h00 > kKnownLimit && h10 > kKnownLimit && h01 > kKnownLimit && h11 > kKnownLimit)) return false;
	a_h = lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
	return true;
}

// Local hollowness (after roxorvic's fog-v3 FogInputsCS Settled, GPL-3.0, used with permission): how far this spot sits
// below the mean terrain height on two rings (64 and 192 units, 8 directions each).
float LocalHollow(float2 a_world, float a_ground)
{
	static const float2 kDirs[8] = {
		float2(1.0, 0.0), float2(0.70710678, 0.70710678), float2(0.0, 1.0), float2(-0.70710678, 0.70710678),
		float2(-1.0, 0.0), float2(-0.70710678, -0.70710678), float2(0.0, -1.0), float2(0.70710678, -0.70710678)
	};
	static const float kRings[2] = { 64.0, 192.0 };
	float sum = 0.0;
	float count = 0.0;
	[unroll] for (int r = 0; r < 2; ++r) {
		[unroll] for (int k = 0; k < 8; ++k) {
			float nh;
			if (SampleHeight(a_world + kDirs[k] * kRings[r], nh)) {
				sum += nh;
				count += 1.0;
			}
		}
	}
	return count > 0.0 ? max(sum / count - a_ground, 0.0) : 0.0;
}

// Local flatness (after roxorvic's fog-v3 FogInputsCS Flatness, GPL-3.0, used with permission): 1 on flat ground,
// kSlopeSource (0.35) on slopes over ~20 deg (smoothstep 0.15..0.35), plus a soft fade toward steep cliff walls.
static const float kSlopeSource = 0.35;
float2 LocalSlopeFade(float2 a_world, float a_ground)
{
	const float e = max(HeightGrid.z, 1.0);
	float hxp, hxm, hyp, hym;
	const bool kp = SampleHeight(a_world + float2(e, 0.0), hxp);
	const bool km = SampleHeight(a_world - float2(e, 0.0), hxm);
	const bool kn = SampleHeight(a_world + float2(0.0, e), hyp);
	const bool ks = SampleHeight(a_world - float2(0.0, e), hym);
	const float gx = (kp && km) ? (hxp - hxm) / (2.0 * e) : (kp ? (hxp - a_ground) / e : (km ? (a_ground - hxm) / e : 0.0));
	const float gy = (kn && ks) ? (hyp - hym) / (2.0 * e) : (kn ? (hyp - a_ground) / e : (ks ? (a_ground - hym) / e : 0.0));
	const float slope = length(float2(gx, gy));
	const float flat = lerp(1.0, kSlopeSource, smoothstep(0.15, 0.35, slope));
	const float wallFade = Counts.z > 0.0 ? 1.0 - smoothstep(0.55 * Counts.z, Counts.z, slope) : 1.0;
	return float2(flat, wallFade);
}
)" R"(
// ---- fog columns for the raymarch (yomotsu ground-fog 2 idea: a 2D field inflated in height).
// Per texel: x = column height H (units above ground), y = optical thickness W (metres of fog at unit
// density, seen from straight above), z = ground height (world z), w = 1 where the ground is known.
// Iter: x = base thickness (units), y = time (s), z, w = base wind travel (units).
// Precomputes static height-derived fields for CSColumn (ground, LocalHollow, LocalSlopeFade) into OutAny (R32G32B32A32_FLOAT).
// Re-run only when the height texture, grid placement or wallSlope changes; CSColumn reads InAny[p] (1 load instead of 84).
// Output: x = known ? ground : -2e30 (x > kKnownLimit recovers known; consumer restores ground = 0 when unknown), y = hollow, z = flat, w = wallFade.
[numthreads(8, 8, 1)]
void CSLandCache(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2   p = int2(id.xy);
	const float2 world = ToWorld(float2(p));
	float ground = 0.0;
	float known = 0.0;
	if (HeightGrid.w > 0.5) {
		const float  size = Shift.w;
		const float2 g = (world - HeightGrid.xy) / HeightGrid.z;
		const int2   c = clamp(int2(floor(g)), 0, (int)size - 2);
		const float2 f = saturate(g - float2(c));
		const float h00 = InHeight[c];
		const float h10 = InHeight[c + int2(1, 0)];
		const float h01 = InHeight[c + int2(0, 1)];
		const float h11 = InHeight[c + int2(1, 1)];
		if (h00 > kKnownLimit && h10 > kKnownLimit && h01 > kKnownLimit && h11 > kKnownLimit) {
			ground = lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
			known = 1.0;
		}
	}
	float  hollow = 0.0;
	float2 sf = float2(1.0, 1.0);
	if (known > 0.5) {
		hollow = LocalHollow(world, ground);
		sf = LocalSlopeFade(world, ground);
	}
	OutAny[p] = float4(known > 0.5 ? ground : -2.0e30, hollow, sf.x, sf.y);
}

[numthreads(8, 8, 1)]
void CSColumn(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2   p = int2(id.xy);
	const float2 world = ToWorld(float2(p));
	const float4 lc = InAny[p];
	const float  known = lc.x > kKnownLimit ? 1.0 : 0.0;
	const float  ground = known > 0.5 ? lc.x : 0.0;
	// Indoor branch (DESIGN-indoor-1a-draw.md section 3.3): point-loaded CSIndoorLand cache (floorZ, poolFactor, openness,
	// mistScale in [0, 4]), no outdoor bilinear placement / coarse pools / streaks; invalid or walled texels write zero.
	if (IndoorMode()) {
		const float k = known * (InWall[p] > 0.5 ? 0.0 : 1.0);
		if (k < 0.5) {
			OutAny[p] = float4(0.0, 0.0, 0.0, 0.0);
			OutUpper[p] = float2(0.0, 0.0);
			OutRelief[p] = 0.0;
			return;
		}
		const float2 fogS = InFog[p];
		const float  rho = fogS.x;
		const float  eq = max(fogS.x - fogS.y, 1e-4);
		const float  q = clamp(rho / eq, 0.0, 2.0);
		const float  surfS = LookP.z > 0.0 ? clamp(pow(max(q, 0.05), LookP.z), 0.25, 1.25) : 1.0;
		const float  shape = LayerShape(world - Iter.zw, Iter.y);
		const float  r = length(ToUv(float2(p)) - 0.5) * 2.0;
		const float  edge = 1.0 - smoothstep(0.80, 0.95, r);
		const float  baseH = max(Iter.x * lerp(0.85, 1.15, shape), 1.001);
		const float  H = max(baseH * surfS, 1.001);
		const float  poolFactor = lc.y;
		const float  openness = lc.z;
		const float  mistScale = lc.w;
		const float  indoorBankN = 0.65 * ValueNoise(world / 450.0 + Iter.y * float2(0.0012, 0.0008)) +
		                           0.35 * ValueNoise(world / 210.0 - Iter.y * float2(0.0007, 0.0011));
		const float  indoorBank = LookP.w > 0.0 ? (1.0 + saturate(LookP.w) * (lerp(0.65, 1.30, indoorBankN) - 1.0)) : 1.0;
		const float  W = (baseH / 70.0) * rho * edge * PlaceP.x * indoorBank * (1.0 + poolFactor * SteamP.w) * mistScale;
		float        upperH = 0.0;
		float        upperW = 0.0;
		if (SteamP.y > 0.0 && SteamP.z > 0.0) {
			upperH = SteamP.y;
			upperW = (upperH / 70.0) * SteamP.z * edge * openness * min(mistScale, 1.0);
		}
		OutAny[p] = float4(H, W, ground, 1.0);
		OutUpper[p] = float2(upperH, upperW);
		OutRelief[p] = openness;
		return;
	}
	// Fog amount from the wind field (CSAdvectFog): 1 = the undisturbed layer, banks and gaps included.
	const float2 fogS = InFog[p];   // x = rho, y = rho - rho_eq
	const float  rho = fogS.x;
	const float  shape = LayerShape(world - Iter.zw, Iter.y);
	// Round fade around the field centre (the player): full fog to 55% of the half size, none from 95%. A square
	// 8% edge showed as a straight wall about 29 m ahead in the Blender look render (2026-11-07).
	const float  r = length(ToUv(float2(p)) - 0.5) * 2.0;
	const float  edge = 1.0 - smoothstep(0.55, 0.95, r);
	const float  bank = BankFactor(world - Iter.zw, Iter.y, LookP.w);
	float        baseH = Iter.x * shape * bank;
	float        hollowDense = 1.0;
	if (CoarseP.z > 0.0 && known > 0.5) {
		const float hollow = lc.y;
		const float hollowAdd = min(hollow * CoarseP.z, Iter.x * 0.6 * bank);
		baseH += hollowAdd;
		hollowDense = 1.0 + min(hollow * CoarseP.z / max(Iter.x, 1.0), 0.8);
	}
	float slopeRad = 1.0;
	if (CoarseP.w > 0.0 && known > 0.5) {
		const float2 sf = lc.zw;   // x = flatness (0.35..1), y = wallFade (0..1)
		const float  amt = saturate(CoarseP.w);
		slopeRad = lerp(1.0, sf.x * sf.y, amt);
		baseH *= lerp(1.0, sf.x, amt * 0.5);
	}
	// Height response (LookP.z = SurfaceResponse k; judge's plan r11 step 1a, design A r07): where the air has thinned or
	// piled up the fog relative to its pattern, q = rho / rho_eq (rho_eq = x - y exactly, CSAdvectFog), the column is
	// that much lower or higher, s = q^k: a runner leaves a trough with banks, a hit a bowl. Radiation fog is a thin cold
	// layer whose depth, not its density, changes when it is pushed aside (the continuity equation of CSAdvectFog is the
	// shallow-water depth equation). Gusts move q too, so in wind the top undulates with nobody near (measured std(q)
	// 0.05 on flat ground, 0.15 beside a cliff; accepted by the user 2026-11-14). It fades with the round edge (the far
	// tier continues the undisturbed layer) and from 1500 to 2500 units from the field centre. k = 0: s = 1, as before.
	const float  eqv = fogS.x - fogS.y;
	const float  q = eqv > kSurfaceEqMin ? fogS.x / eqv : 1.0;
	const float  reach = 1.0 - smoothstep(kSurfaceFadeStart, kSurfaceFadeEnd, length(world - (Grid.xy + 0.5 * Grid.w * Grid.z)));
	const float  s = LookP.z > 0.0 ? lerp(1.0, clamp(pow(max(q, 1e-4), LookP.z), kSurfaceMin, kSurfaceMax), edge * reach) : 1.0;
	// The column's height comes from the shape (and the height response); the fog amount scales its optical
	// thickness (W is the column's mass, W = integral of density over height, so W is proportional to rho). W keeps
	// its formula with baseH whatever s: the march's profile is normalised (RaymarchShaders ProfileSpan), so a lower
	// top holds the same mass, denser. The march box is sized from the shape's maximum x kSurfaceMax while the
	// response is on (WindShaders::LowLayerTop). The round edge fades the density only, keeping the height, so
	// the far tier (RaymarchShaders FarLayer) can take over the same layer with weight 1 - edge at the same
	// place (GPT review 2026-11-07).
	// H is held to at least one unit (baseH where that is lower): the march's LayerTau skips a column under one unit,
	// and the lowest column with the response on is 0.15 x 0.15 x Thickness, under one unit at Thickness < 44.4, so
	// such columns and their mass would leave the screen (review r5 finding 5). With s = 1 (response off) this is
	// baseH exactly.
	const float  H = max(baseH * s, min(baseH, 1.001));   // a hair over LayerTau's H < 1 cut, so filtered reads stay above it
	// Where and when fog forms (PlacementRules x FogConditions): radiation fog x conditions, plus steam over hot
	// springs, plus steam over open water when the air is cold; steam thins with the wind like the rest.
	// Radiation fog evaporates from the weakest places first by day (SteamP.x subtracted; photos 2026-11-08: midday
	// fog stays only over water and marsh). Steam (hot springs, cold air over water) rises as its own taller column
	// broken into wisps by a finer noise drifting upward, instead of only thickening the low layer (Blender
	// placement render: a hot spring under a 0.17 m patch of the layer showed nothing).
	// (water and terrain + region) x conditions: the region value (LookP.y) is added to the placement multiplier,
	// 1 without a placement grid, and the sum is held at 0.
	float radiation = max(PlaceP.x * max(1.0 + LookP.y, 0.0) - SteamP.x, 0.0);
	float steam = 0.0;
	float poolDepth = 0.0;
	if (PlaceP.w > 0.5 && HeightGrid.w > 0.5) {
		const bool   own = PlaceG.z > 0.0;
		const float  size = own ? PlaceG.w : Shift.w;
		const float2 g = (world - (own ? PlaceG.xy : HeightGrid.xy)) / (own ? PlaceG.z : HeightGrid.z);
		const int2   c = clamp(int2(floor(g)), 0, (int)size - 2);
		const float2 f = saturate(g - float2(c));
		float4 p = lerp(lerp(InPlace[c], InPlace[c + int2(1, 0)], f.x), lerp(InPlace[c + int2(0, 1)], InPlace[c + int2(1, 1)], f.x), f.y);
		// Outside the texture's own footprint (it lags the field while a newer build runs) the clamped edge would copy
		// a hot spring or a pool onto new ground: keep only the radiation multiplier there (GPT review 2026-11-08).
		if (any(g < 0.0) || any(g > size - 1.0)) p.yzw = 0.0;
		radiation = max(PlaceP.x * max(p.x + LookP.y, 0.0) - SteamP.x, 0.0);
		steam = max((p.y + p.z * PlaceP.y) * PlaceP.z, 0.0);
		poolDepth = max(p.w, 0.0);
	}
	// The fine structure (banks and gaps) is part of rho (EqFog), so it moves with the air. Banks scale baseH, and with
	// BankDensity (FluffP.x, 0 = off: as before) the density too (W x bank), so thin regions open up instead of keeping
	// an even ground opacity; hollowDense and slopeRad hug narrow hollows and fade out slopes and cliffs (1.0 when off).
	const float  W = (baseH / 70.0) * lerp(1.0, bank, FluffP.x) * rho * edge * (radiation * hollowDense * slopeRad + (SteamP.y > 0.0 ? 0.0 : steam));
	// The tall layer is its own column (OutUpper), marched next to the low one: one H per column either stretched
)" R"(
	// the low layer or, scaled back to its ground density, invented optical depth (GPT design review 2026-11-08).
	// Its parts add their W and take the taller H. Pooled fog: PlacementRules bakes the depth to a level lid into
	// p.w (closing of the terrain, lowered toward the basin floor as the fog weakens).
	float upperH = 0.0;
	float upperW = 0.0;
	if (SteamP.y > 0.0 && steam > 0.0) {
		const float wisp = smoothstep(0.3, 0.8, ValueNoise((world - Iter.zw) / 160.0 + Iter.y * float2(0.011, -0.027)));
		const float steamH = SteamP.y * min(steam, 3.0) * lerp(0.5, 1.0, wisp);
		upperH = steamH;
		upperW = (steamH / 70.0) * SteamP.z * lerp(0.2, 1.0, wisp) * rho * edge;
	}
	// Wide valleys: the coarse grid's pools (same closing, larger window) reach where the fine grid cannot see the
	// rims. Its lid (coarse ground + depth) over the fine ground, faded where the two grounds disagree (cliffs between
	// coarse samples; GPT design review 2026-11-08), and held to the fine rule's 2 x PoolMaxDepth (CoarseP.y).
	if (CoarseG.z > 0.0 && known > 0.5) {
		const float2 cg = (world - CoarseG.xy) / CoarseG.z;
		if (all(cg >= 0.0) && all(cg <= CoarseG.w - 1.0)) {
			const int2   cc = clamp(int2(floor(cg)), 0, (int)CoarseG.w - 2);
			const float2 cf = saturate(cg - float2(cc));
			const float2 c00 = InCoarse[cc], c10 = InCoarse[cc + int2(1, 0)], c01 = InCoarse[cc + int2(0, 1)], c11 = InCoarse[cc + int2(1, 1)];
			// Unknown coarse cells carry -1e30 as their ground: mixing one in would drag the lid (reviewer 2026-11-08).
			const bool cKnown = min(min(c00.x, c10.x), min(c01.x, c11.x)) > kKnownLimit;
			const float  cDepth = lerp(lerp(c00.y, c10.y, cf.x), lerp(c01.y, c11.y, cf.x), cf.y);
			const float  cGround = lerp(lerp(c00.x, c10.x, cf.x), lerp(c01.x, c11.x, cf.x), cf.y);
			const float  cLid = lerp(lerp(c00.x + c00.y, c10.x + c10.y, cf.x), lerp(c01.x + c01.y, c11.x + c11.y, cf.x), cf.y);
			if (cKnown && cDepth >= 1.0) {
				const float agree = 1.0 - smoothstep(0.5 * CoarseP.x, CoarseP.x, abs(ground - cGround));
				poolDepth = max(poolDepth, clamp(cLid - ground, 0.0, CoarseP.y) * agree);
			}
		}
	}
	if (SteamP.w > 0.0 && poolDepth >= 1.0) {
		// A deep pool shows less of the surface structure than the thin layer: 60 % of rho's departure from 1.
		// rho is held to the equilibrium pattern's peak, 1 + wisp amount (Counts.w): an impact or a runner can thin
		// a pool but not pile it up, so the pool's density never passes 1 + 0.6 x WispAmount times its setting,
		// the peak the visibility floor is computed for (FogRenderer.cpp PoolDensityNow; Codex review 2026-11-10).
		upperW += (poolDepth / 70.0) * SteamP.w * edge * lerp(1.0, min(rho, 1.0 + Counts.w), 0.6);
		// The height response lowers a pool's lid where the fog is thinned (s < 1), by 0.6 of at most one low layer's
		// height: a runner does not sink a 4 m lid by 4 m. Never raised, so the box keeps its top; upperW stays.
		upperH = max(upperH, poolDepth - min(poolDepth, Iter.x) * 0.6 * (1.0 - min(s, 1.0)));
	}
	// Projectile grooves (StreakCB; DESIGN-projectile-trails.md design v2), after the pools so nothing lifts them again:
	// along a projectile's flight the column top comes down toward the projectile's height above the ground, fading
	// out over the row's duration (field time, so it holds while paused). Each row's target is taken from the original
	// column and the lowest wins, so overlapping rows never dig deeper than one. The ground density is kept, W x H' / H:
	// renormalising the profile into the lower top would make the bottom denser (x 1.64 at half height) and break a
	// pool's visibility cap (Codex review of v2). A column is never raised. A fire row also thins what is left under
	// its path by up to its heat share. Above the fog (height over the top) a row does nothing.
	float lowH = H;
	float lowW = W;
	if (StreakHead.x > 0.5 && known > 0.5 && StreakHead.z > 0.5) {
		// Tunnel mode ([Wind] ProjectileTunnel 1; DESIGN-projectile-trails.md design v4): the columns stay as they are; the
		// march cuts round tubes along the flights itself (RaymarchShaders TubeSetup / TubeCut). Here only a fire row's
		// heat thins the column under its path, as in the V mode.
		float heat = 0.0;
		const int rows = min((int)StreakHead.x, MAX_STREAKS);
		for (int i = 0; i < rows; ++i) {
			const float4 a = Streak[i * 3];
			const float4 b = Streak[i * 3 + 1];
			const float4 c = Streak[i * 3 + 2];
			if (c.z <= 0.0) continue;
			const float2 seg = b.xy - a.xy;
			const float  len2 = dot(seg, seg);
			const float  along = len2 > 1e-4 ? saturate(dot(world - a.xy, seg) / len2) : (a.z <= b.z ? 0.0 : 1.0);
			const float2 d = world - (a.xy + seg * along);
			const float  wR = exp(-dot(d, d) * c.x);
			if (wR < 0.01) continue;
			const float age = max(Iter.y - lerp(a.w, b.w, along), 0.0);
			const float w = wR * (1.0 - smoothstep(0.35, 1.0, age * c.y)) * saturate(StreakHead.y);
			const float zLo = (len2 > 1e-4 ? lerp(a.z, b.z, along) : min(a.z, b.z)) - ground;
			const float zHi = (len2 > 1e-4 ? lerp(a.z, b.z, along) : max(a.z, b.z)) - ground;
			if (w > 0.0 && zHi > 0.0 && zLo < max(H, upperH)) heat = max(heat, w * c.z);
		}
		lowW = W * (1.0 - heat);
		upperW *= 1.0 - heat;
	} else if (StreakHead.x > 0.5 && known > 0.5) {
		float     cutLow = H;
		float     cutUp = upperH;
		float     heat = 0.0;
		const int rows = min((int)StreakHead.x, MAX_STREAKS);
		for (int i = 0; i < rows; ++i) {
			const float4 a = Streak[i * 3];
			const float4 b = Streak[i * 3 + 1];
			const float4 c = Streak[i * 3 + 2];
			const float2 seg = b.xy - a.xy;
			const float  len2 = dot(seg, seg);
			// A straight-down (or up) flight has no length across the ground: take its lower end, where it went deepest
			// into the fog (Codex and reviewer 2026-11-19: the start alone missed a drop from above the fog).
			const float  along = len2 > 1e-4 ? saturate(dot(world - a.xy, seg) / len2) : (a.z <= b.z ? 0.0 : 1.0);
			const float2 d = world - (a.xy + seg * along);
			const float  wR = exp(-dot(d, d) * c.x);
			if (wR < 0.01) continue;
			const float age = max(Iter.y - lerp(a.w, b.w, along), 0.0);
			const float w = wR * (1.0 - smoothstep(0.35, 1.0, age * c.y)) * saturate(StreakHead.y);
			if (w <= 0.0) continue;
			const float hzRaw = lerp(a.z, b.z, along) - ground;
			if (hzRaw <= 0.0) continue;   // under this texel's ground (beside a flight along a slope): the column is not in its way
			const float hz = hzRaw;
			if (hz < H) cutLow = min(cutLow, lerp(H, max(hz, min(H, 1.001)), w));
			if (hz < upperH) cutUp = min(cutUp, lerp(upperH, max(hz, min(upperH, 1.001)), w));
			if (hz < max(H, upperH)) heat = max(heat, w * c.z);
		}
		lowW = W * (H > 0.0 ? cutLow / H : 1.0) * (1.0 - heat);
		lowH = cutLow;
		upperW *= (upperH > 0.0 ? cutUp / upperH : 1.0) * (1.0 - heat);
		upperH = cutUp;
	}
	// z = ground * known, so linear filtering next to unknown cells fades the fog instead of dragging the ground
	// toward 0 (reviewer 2026-11-07); the march divides by w.
	const float  k = known * (InWall[p] > 0.5 ? 0.0 : 1.0);
	OutAny[p] = float4(lowH, lowW, ground * k, k);
	// H and W both x known, like the ground: filtering next to a wall texel then averages only the known heights
	// (the march divides H by the filtered known), so a wall's height cannot lift a pool's top (GPT review 2026-11-08).
	OutUpper[p] = float2(upperH * k, upperW * k);
	// For the composite's relief shading (RaymarchShaders CompositeOut, ReliefGain): x known and 0 at walls like the
	// rest, so filtering next to them fades it. 0 everywhere while the response is off.
	OutRelief[p] = (s - 1.0) * k;
}

// Precomputed 2D velocity gradient for FlowNoise shear guard (replaces 4 VelCols reads/step in RaymarchShaders::FlowGradient).
// Runs once per frame after the final velocity projection (outdoors and indoors alike) writing scalar gradient to R16_FLOAT.
[numthreads(8, 8, 1)]
void CSFlowGrad(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2   p = int2(id.xy);
	const int    n = (int)Res() - 1;
	const float2 vc = InVel[p];
	const float2 xp = IndoorMode() && SideBlocked(p, 0) ? vc : InVel[int2(min(p.x + 1, n), p.y)];
	const float2 xm = IndoorMode() && SideBlocked(p, 2) ? vc : InVel[int2(max(p.x - 1, 0), p.y)];
	const float2 yp = IndoorMode() && SideBlocked(p, 1) ? vc : InVel[int2(p.x, min(p.y + 1, n))];
	const float2 ym = IndoorMode() && SideBlocked(p, 3) ? vc : InVel[int2(p.x, max(p.y - 1, 0))];
	const float  d = max(Grid.z, 1.0);
	const float  gx = length(xp - xm) / (2.0 * d) + length(xp + xm - 2.0 * vc) / d;
	const float  gy = length(yp - ym) / (2.0 * d) + length(yp + ym - 2.0 * vc) / d;
	OutScalar[p] = 0.5 * (gx + gy);
}
)" R"(
// ---- static D8 steepest-descent map for outdoor cliff/ledge cascade & indoor step/balcony cascade (2026-12-06).
// Runs only when _landCache / _wall rebuilds (0 per-frame cost on static terrain or indoor cells).
// Inputs: InWall (t4), InAny (t7 = _landCache: x = ground), InSideBits (t10, indoor only: bits 4..7 = verified one-way drops).
// Output: OutUpper (u5 = _cascadeMap, RG32F): x = dir + 16 * role (dir 0..7 or 15 = none; role 0=none, 1=crest, 2=band, 3=foot), y = dropZ.
[numthreads(8, 8, 1)]
void CSCascadeMap(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2  p = int2(id.xy);
	const float ground = InAny[p].x;
	if (!(ground > kKnownLimit)) {
		OutUpper[p] = float2(15.0, 0.0);
		return;
	}
	const bool  isWall = InWall[p] > 0.5;
	const float minDrop = max(SlopeP.w, 8.0);
	if (IndoorMode()) {
		if (isWall) {
			OutUpper[p] = float2(15.0, 0.0);
			return;
		}
		const uint sb = InSideBits[p];
		int        bestDir = 15;
		float      bestDrop = 0.0;
		[unroll] for (int d = 0; d < 4; ++d) {
			if (((sb >> (uint)(d + 4)) & 1u) == 0u) continue;
			const int2 q = p + kDir8[d];
			if (!Inside(q) || InWall[q] > 0.5) continue;
			const float nh = InAny[q].x;
			if (!(nh > kKnownLimit)) continue;
			const float dz = ground - nh;
			if (dz >= minDrop && dz > bestDrop) {
				bestDrop = dz;
				bestDir = d;
			}
		}
		if (bestDir < 4) {
			OutUpper[p] = float2((float)(bestDir + 16 * 1), bestDrop);   // role 1 = indoor step/balcony crest
		} else {
			OutUpper[p] = float2((float)(15 + 16 * 3), 0.0);             // role 3 = indoor receiving floor
		}
		return;
	}
	int         bestDir = 15;
	float       bestSlope = 0.0;
	float       bestDrop = 0.0;
	bool        downIsWall = false;
	[unroll] for (int d = 0; d < 8; ++d) {
		const int2 q = p + kDir8[d];
		if (!Inside(q)) continue;
		const float nh = InAny[q].x;
		if (!(nh > kKnownLimit)) continue;
		const float dz = ground - nh;
		if (!(dz > 0.5)) continue;   // strict monotonic downhill: guarantees an acyclic DAG
		const float s = dz / (kDir8Dist[d] * max(Grid.z, 1.0));
		if (s > bestSlope) {
			bestSlope = s;
			bestDrop = dz;
			bestDir = d;
			downIsWall = InWall[q] > 0.5;
		}
	}
	int role = 0;
	if (!isWall) {
		if (bestDir < 8 && (downIsWall || bestDrop >= minDrop)) {
			role = 1;   // crest: elevated non-wall edge spilling into a cliff band or steep drop
		} else {
			role = 3;   // foot: non-wall receiving floor
			bestDir = 15;
			bestDrop = 0.0;
		}
	} else {
		if (bestDir < 8 && bestDrop > 0.5) {
			role = 2;   // cliff band cell forwarding downhill along steepest descent
		} else {
			role = 0;   // dead-end wall or unknown neighbour
			bestDir = 15;
			bestDrop = 0.0;
		}
	}
	OutUpper[p] = float2((float)(bestDir + 16 * role), bestDrop);
}

// ---- conservative gather step for cliff/ledge cascade curtain (2026-12-06).
// Inputs: InFog (t1, pre-step), InWall (t4), InAny (t7 = _landCache), InPlace (t8 = InCascade cur), InCoarse (t9 = _cascadeMap).
// Output: OutAny (u4 = OutCascade next, RGBA32F): (topZ * mass, botZ * mass, mass, phase).
[numthreads(8, 8, 1)]
void CSCascadeStep(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2  p = int2(id.xy);
	const float dt = Time.x;
	if (!CascadeSimOn()) {
		OutAny[p] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	const float ground = InAny[p].x;
	if (!(ground > kKnownLimit)) {
		OutAny[p] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	const float  minThick = max(SlopeP.z * 0.45, 28.0);
	const float  crestH = max(SlopeP.z * 0.85, 42.0);
	// Hug the cliff face instead of projecting a tall vertical veil into open sky above deep canyons (2026-12-06 Valtheim test).
	const float  maxCurtainH = min(max(crestH * 2.5, 200.0), 340.0);
	const float2 myMap = InCoarse[p];
	const int    myCode = (int)round(myMap.x);
	const int    myDir = myCode & 15;
	const int    myRole = myCode >> 4;
	const float4 oldC = InPlace[p];
	const float  oldMass = max(oldC.z, 0.0);
	const float  oldTop = oldMass > 1e-5 ? (oldC.x / oldMass) : (ground + minThick);
	const float  oldBot = oldMass > 1e-5 ? (oldC.y / oldMass) : ground;

	// 1. Outflow / landing of existing mass at p (exact mirror of CSAdvectFog FootLandAmount)
	float stayMass = 0.0;
	float stayTop = oldTop;
	float stayBot = oldBot;
	if (oldMass > 1e-5) {
		if (myRole == 1 || myRole == 2) {
			const float stepDist = myDir < 8 ? (kDir8Dist[myDir] * max(Grid.z, 1.0)) : max(Grid.z, 1.0);
			const float outFrac = saturate(kCascadeHorizSpeed * SlopeP.y * dt / stepDist);
			stayMass = oldMass * (1.0 - outFrac);
			stayBot = max(ground, oldBot - kCascadeFallSpeed * dt);
			stayTop = max(stayBot + minThick, min(lerp(oldTop, ground + crestH, saturate(0.45 * dt)), ground + maxCurtainH));
		} else if (myRole == 3) {
			const float land = FootLandAmount(oldMass, oldBot, ground, dt, InFog[p].x);
			stayMass = max(oldMass - land, 0.0);
			stayBot = max(ground, oldBot - kCascadeFallSpeed * dt);
			stayTop = max(stayBot + minThick * 0.7, oldTop - kCascadeFallSpeed * 0.65 * dt);
		} else {
			// Dead-end wall (no downhill target): dissipate softly so fog never traps on unknown borders
			stayMass = oldMass * exp(-2.5 * dt);
			stayBot = max(ground, oldBot - kCascadeFallSpeed * dt);
			stayTop = max(stayBot + minThick, oldTop);
		}
	}

	float totalMass = stayMass;
	float sumTop = stayMass * stayTop;
	float sumBot = stayMass * stayBot;

	// 2. Gather inflow from all 8 neighbours whose D8 steepest-descent target is p
	[unroll] for (int d = 0; d < 8; ++d) {
		const int2 q = p - kDir8[d];
		if (!Inside(q)) continue;
		const float2 qMap = InCoarse[q];
		const int    qCode = (int)round(qMap.x);
		const int    qDir = qCode & 15;
		const int    qRole = qCode >> 4;
		if (qDir != d) continue;
		const float qGround = InAny[q].x;
		if (!(qGround > kKnownLimit)) continue;

		// Crest spillover from non-wall upper fog (matches CSAdvectFog subtraction exactly)
		if (qRole == 1) {
			const float spill = CrestSpillAmount(q, qDir, qMap.y, InFog[q].x, dt);
			if (spill > 1e-6) {
				const float inTop = max(qGround + crestH, ground + minThick);
				const float inBot = max(ground, qGround - kCascadeFallSpeed * dt);
				totalMass += spill;
				sumTop += spill * inTop;
				sumBot += spill * inBot;
			}
		}

		// Cascade continuation from an upstream cliff/crest cell already carrying falling fog
		if (qRole == 1 || qRole == 2) {
			const float4 qCas = InPlace[q];
			const float  qMass = max(qCas.z, 0.0);
			if (qMass > 1e-5) {
				const float qDist = kDir8Dist[d] * max(Grid.z, 1.0);
				const float outFrac = saturate(kCascadeHorizSpeed * SlopeP.y * dt / qDist);
				const float inMass = qMass * outFrac;
				if (inMass > 1e-6) {
					const float qTop = qCas.x / qMass;
					const float qBot = qCas.y / qMass;
					const float inBot = max(ground, qBot - kCascadeFallSpeed * dt);
					// Keep the curtain hugging the rock face (capped to ground + maxCurtainH) so deep canyons do not draw tall sky veils
					const float inTop = max(inBot + minThick, min(max(qTop, qGround + crestH * 0.65), ground + maxCurtainH));
					totalMass += inMass;
					sumTop += inMass * inTop;
					sumBot += inMass * inBot;
				}
			}
		}
	}

	if (totalMass > 1e-5) {
		const float capped = min(totalMass, kMaxFog * 1.5);
		const float avgTop = sumTop / totalMass;
		const float avgBot = min(sumBot / totalMass, avgTop - 8.0);
		const float phase = min(oldC.w + dt, 100.0);
		OutAny[p] = float4(avgTop * capped, avgBot * capped, capped, phase);
	} else {
		OutAny[p] = float4(0.0, 0.0, 0.0, 0.0);
	}
}

// ---- render-only 3x3 tent pre-filter on outdoor CascadeCols (2026-12-07).
// Runs once per frame after the final CSCascadeStep swap (and after Shift) on the _res grid (~0.02 ms) so MarchPixel
// stays 1 bilinear fetch instead of 4-tap inside the raymarch loop. Filters pre-multiplied (topZ*m, botZ*m, m, phase)
// conservatively, bridging [m, 0, m] D8 channel gaps without altering the conservative ping-pong simulation or indoor masks.
[numthreads(8, 8, 1)]
void CSCascadeSmooth(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= Res())) return;
	const int2 p = int2(id.xy);
	const int  n = (int)Res() - 1;
	float4     sum = float4(0.0, 0.0, 0.0, 0.0);
	[unroll] for (int dy = -1; dy <= 1; ++dy) {
		const float wy = (dy == 0) ? 2.0 : 1.0;
		const int   py = clamp(p.y + dy, 0, n);
		[unroll] for (int dx = -1; dx <= 1; ++dx) {
			const float w = wy * ((dx == 0) ? 2.0 : 1.0);
			sum += w * InPlace[int2(clamp(p.x + dx, 0, n), py)];
		}
	}
	OutAny[p] = sum * (1.0 / 16.0);
}
)";
}
