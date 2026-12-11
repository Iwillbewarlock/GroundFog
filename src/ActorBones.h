#pragma once

// Feet, calves and swung weapon blades as extra movers for the wind field (WindFieldBonesBridge.h feeds them into the
// drag rows after the whole bodies). The math below has no game dependency and is checked offline
// (tools/offline/FogShaderCheck.cpp TestActorBones); the runtime part (ActorBones.cpp) reads the actors' skeletons with
// CommonLibSSE-NG only, so it works with or without Community Shaders and ENB.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifndef GROUNDFOG_OFFLINE
namespace RE
{
	class Actor;
}
#endif

namespace ActorBones
{
	// ---- limits

	inline constexpr float kBoneReachUnits = 1024.0f;   // bones only for actors within this of the player (horizontal, ~14.6 m)
	inline constexpr int   kMaxBoneMovers = 12;          // per frame: the 32 drag rows keep room for whole bodies
	inline constexpr float kMaxBoneSpeed = 1500.0f;      // units/s, the same cap FillActors puts on bodies
	inline constexpr float kTeleportResetDist = 350.0f;  // a bone jumping further than this in one frame gets no velocity
	inline constexpr float kFootMinSpeed = 35.0f;        // units/s; a planted foot or a calf at rest stirs nothing
	inline constexpr float kWeaponMinSpeed = 120.0f;     // units/s; idle weapon sway stirs nothing
	inline constexpr float kMinDt = 1e-3f;               // seconds; shorter = the same frame seen twice
	inline constexpr float kMaxDt = 0.5f;                // seconds; longer = a gap in tracking, not motion
	inline constexpr float kForgetSeconds = 2.0f;        // an actor not seen this long is dropped from the cache

	// ---- size and strength of each part's push

	inline constexpr float kBladeLength = 58.0f;         // units (~0.83 m) from the WEAPON node to the blade tip, x world scale
	inline constexpr float kFootRadius = 26.0f;          // units, x scale, kept within [kLegRadiusMin, kLegRadiusMax]
	inline constexpr float kCalfRadius = 30.0f;
	inline constexpr float kLegRadiusMin = 22.0f;
	inline constexpr float kLegRadiusMax = 36.0f;
	inline constexpr float kWeaponRadiusMin = 24.0f;     // a slow swing
	inline constexpr float kWeaponRadiusMax = 40.0f;     // a swing at kWeaponFullSpeed or faster
	inline constexpr float kWeaponFullSpeed = 900.0f;
	inline constexpr float kFootPush = 0.55f;            // share of ActorPush (0..1.5)
	inline constexpr float kCalfPush = 0.40f;
	inline constexpr float kCreatureLegPush = 0.60f;
	inline constexpr float kWeaponPush = 1.00f;
	inline constexpr float kWeaponPushFast = 1.50f;      // at kWeaponFullSpeed
	inline constexpr float kShieldPush = 0.80f;

	// ---- eddies shed along a fast blade arc

	inline constexpr float kEddyMinSpeed = 220.0f;       // units/s at the tip
	inline constexpr float kEddyStride = 90.0f;          // units of tip travel between two eddies (keeps the 8 player eddy slots from churning)

	// Which part a mover is; also the last tie-break in SelectTopBoneMovers, so the order is fixed for equal keys.
	enum Part : std::uint8_t
	{
		kLeftFoot = 0,
		kRightFoot,
		kLeftCalf,
		kRightCalf,
		kWeapon,
		kShield,
		kCreatureLeg0,   // up to 4 creature legs: kCreatureLeg0 .. kCreatureLeg0 + 3
		kPartCount = kCreatureLeg0 + 4
	};

	struct BoneMover
	{
		float         x{ 0.0f }, y{ 0.0f }, z{ 0.0f };   // world position
		float         vx{ 0.0f }, vy{ 0.0f };            // horizontal velocity, units/s
		float         radius{ 0.0f };                    // push radius, units
		float         pushScale{ 0.0f };                 // share of ActorPush, 0..1.5
		bool          isWeapon{ false };                 // weapon tip or shield
		bool          isPlayer{ false };
		std::uint32_t actorFormId{ 0 };
		std::uint8_t  part{ 0 };                         // Part
		float         dist2{ 0.0f };                     // squared horizontal distance to the player
		float         eddySpin{ 0.0f };                  // +1 / -1: shed an eddy at this mover this frame with that turn; 0: none
	};

	// ---- pure helpers (plugin and offline check)

	// Horizontal velocity from two positions a_dt seconds apart. False (and 0 velocity) for a frame that cannot be read as
	// motion: a_dt not above kMinDt or above kMaxDt, any value not finite, or a jump over kTeleportResetDist (a teleport,
	// a load, a 3D swap). The speed is capped at kMaxBoneSpeed, direction kept.
	inline bool ComputeBoneVelocity(float a_prevX, float a_prevY, float a_curX, float a_curY, float a_dt, float& a_outVx, float& a_outVy)
	{
		a_outVx = 0.0f;
		a_outVy = 0.0f;
		if (!(a_dt > kMinDt) || !(a_dt <= kMaxDt)) {
			return false;
		}
		if (!std::isfinite(a_prevX) || !std::isfinite(a_prevY) || !std::isfinite(a_curX) || !std::isfinite(a_curY)) {
			return false;
		}
		const float dx = a_curX - a_prevX;
		const float dy = a_curY - a_prevY;
		const float dist = std::hypot(dx, dy);
		if (!(dist <= kTeleportResetDist)) {
			return false;
		}
		float       vx = dx / a_dt;
		float       vy = dy / a_dt;
		const float speed = std::hypot(vx, vy);
		if (speed > kMaxBoneSpeed) {
			const float k = kMaxBoneSpeed / speed;
			vx *= k;
			vy *= k;
		}
		a_outVx = vx;
		a_outVy = vy;
		return true;
	}

	// The blade tip: a_bladeLen along the direction (a_dirX, a_dirY, a_dirZ) from the grip, the direction normalised here.
	// False (tip = grip) when the direction is zero or not finite, or the length is negative or not finite.
	inline bool EstimateWeaponTip(float a_gripX, float a_gripY, float a_gripZ, float a_dirX, float a_dirY, float a_dirZ, float a_bladeLen,
		float& a_outTipX, float& a_outTipY, float& a_outTipZ)
	{
		a_outTipX = a_gripX;
		a_outTipY = a_gripY;
		a_outTipZ = a_gripZ;
		const float len = std::sqrt(a_dirX * a_dirX + a_dirY * a_dirY + a_dirZ * a_dirZ);
		if (!std::isfinite(len) || len < 1e-6f || !std::isfinite(a_bladeLen) || a_bladeLen < 0.0f) {
			return false;
		}
		const float k = a_bladeLen / len;
		a_outTipX = a_gripX + a_dirX * k;
		a_outTipY = a_gripY + a_dirY * k;
		a_outTipZ = a_gripZ + a_dirZ * k;
		return std::isfinite(a_outTipX) && std::isfinite(a_outTipY) && std::isfinite(a_outTipZ);
	}

	// A swung weapon's push radius grows from kWeaponRadiusMin at kWeaponMinSpeed to kWeaponRadiusMax at kWeaponFullSpeed.
	inline float WeaponRadius(float a_speed)
	{
		const float t = std::clamp((a_speed - kWeaponMinSpeed) / (kWeaponFullSpeed - kWeaponMinSpeed), 0.0f, 1.0f);
		return std::isfinite(t) ? kWeaponRadiusMin + (kWeaponRadiusMax - kWeaponRadiusMin) * t : kWeaponRadiusMin;
	}

	inline float WeaponPush(float a_speed)
	{
		const float t = std::clamp((a_speed - kWeaponMinSpeed) / (kWeaponFullSpeed - kWeaponMinSpeed), 0.0f, 1.0f);
		return std::isfinite(t) ? kWeaponPush + (kWeaponPushFast - kWeaponPush) * t : kWeaponPush;
	}

	inline float LegRadius(float a_base, float a_scale)
	{
		const float s = std::isfinite(a_scale) && a_scale > 0.0f ? a_scale : 1.0f;
		return std::clamp(a_base * s, kLegRadiusMin, kLegRadiusMax);
	}

	// Which way a swing turns round its owner: the sign of (tip - owner) x velocity (+1 counter-clockwise seen from above).
	inline float SwingSide(float a_relX, float a_relY, float a_vx, float a_vy)
	{
		return a_relX * a_vy - a_relY * a_vx >= 0.0f ? 1.0f : -1.0f;
	}

	// Adds a fast tip's travel to a_stride; true once per kEddyStride of travel (the stride keeps the remainder). A tip
	// slower than kEddyMinSpeed resets the stride, so every swing starts from zero.
	inline bool AdvanceEddyStride(float& a_stride, float a_step, float a_speed)
	{
		if (!(a_speed >= kEddyMinSpeed) || !std::isfinite(a_step) || a_step < 0.0f) {
			a_stride = 0.0f;
			return false;
		}
		a_stride += a_step;
		if (a_stride >= kEddyStride) {
			a_stride = std::fmod(a_stride, kEddyStride);
			return true;
		}
		return false;
	}

	// Keeps the a_maxCount movers that matter most, in this order: the player's weapon, the player's legs (faster first),
	// then everyone else nearest first (faster first at equal distance). Equal keys fall back to the actor's FormID and
	// the part, so the result does not depend on the input order. NaN distances count as furthest, NaN speeds as 0.
	// O(n log n).
	inline void SelectTopBoneMovers(std::vector<BoneMover>& a_candidates, int a_maxCount)
	{
		if (a_maxCount <= 0) {
			a_candidates.clear();
			return;
		}
		auto tier = [](const BoneMover& a_m) { return a_m.isPlayer ? (a_m.isWeapon ? 0 : 1) : 2; };
		auto speed = [](const BoneMover& a_m) {
			const float s = std::hypot(a_m.vx, a_m.vy);
			return std::isfinite(s) ? s : 0.0f;
		};
		auto dist = [](const BoneMover& a_m) { return std::isfinite(a_m.dist2) ? a_m.dist2 : INFINITY; };
		std::stable_sort(a_candidates.begin(), a_candidates.end(), [&](const BoneMover& a_a, const BoneMover& a_b) {
			const int ta = tier(a_a), tb = tier(a_b);
			if (ta != tb) return ta < tb;
			if (ta == 2) {
				const float da = dist(a_a), db = dist(a_b);
				if (da != db) return da < db;
			}
			const float sa = speed(a_a), sb = speed(a_b);
			if (sa != sb) return sa > sb;
			if (a_a.actorFormId != a_b.actorFormId) return a_a.actorFormId < a_b.actorFormId;
			return a_a.part < a_b.part;
		});
		if (a_candidates.size() > static_cast<std::size_t>(a_maxCount)) {
			a_candidates.resize(static_cast<std::size_t>(a_maxCount));
		}
	}

#ifndef GROUNDFOG_OFFLINE
	// ---- runtime (ActorBones.cpp)

	// Forgets every actor's cached bone state. Call on kPreLoadGame / kNewGame, cell or mode switches (with WindField's
	// g_tracks.clear()) and before game exit while the engine string pool is still alive (releases BSFixedStrings).
	// Nothing here holds a reference to the game's 3D (only non-owning identity tokens and bone names). Internal cache
	// access is mutex-guarded.
	void Clear();

	// Fills a_out (cleared first) with all moving feet, calves, creature legs, blade tips and shields of a_player and of
	// a_nearbyActors within a_reach of the player, sorted by priority (SelectTopBoneMovers order, NOT truncated so the
	// bridge can filter by active fog layer height before enforcing kMaxBoneMovers).
	// a_nowSec: seconds on a clock that starts near 0 (e.g. since plugin start).
	// Call only on a thread where reading live actor 3D is safe (main/render thread, same as WindField::FillActors), while
	// keeping each nearby actor's NiPointer alive for the duration of the call. Internal cache access is mutex-guarded.
	void Collect(RE::Actor* a_player, const std::vector<RE::Actor*>& a_nearbyActors, float a_nowSec, std::vector<BoneMover>& a_out,
		float a_reach = kBoneReachUnits);

	// Sub-texel 3D player hand / forearm / drawn-blade capsule tracking for HandParting (2026-12-07).
	// UpdatePlayerHands reads the active player skeleton (1st-person/VR or 3rd-person; remaps 1st-person FOV to world FOV).
	// PackHandRows packs up to a_max active 3D capsules for RayCB::hands (mutex-guarded, safe from FogRenderer).
	void UpdatePlayerHands(RE::Actor* a_player, float a_nowSec, bool a_enabled);
	int  PackHandRows(float (*a_out)[2][4], int a_max);
#endif
}
