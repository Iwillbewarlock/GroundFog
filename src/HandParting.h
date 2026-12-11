#pragma once

// Sub-texel 3D hand / forearm / blade fog parting & toroidal curl-wake tracker (2026-12-07).
// Pure math + ring-buffer state (no game or SKSE headers), unit-tested offline in FogShaderCheck.
//
// Layout per slot (kMaxHandSweeps = 8; 0..3 Left, 4..7 Right):
//   row[0] = (ax, ay, az, radius)   capsule start (world units) + parting core radius
//   row[1] = (bx, by, bz, strength) capsule end   (world units) + strength (0..1)
//
// Slots 0 & 4 hold the live forearm->hand (or grip->blade tip when drawn) capsules;
// Slots 1..3 & 5..7 hold time-spaced 3D motion trail capsules (~1.25s lifetime, widening smoothly
// as the parted mist rolls outward and closes back in).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace HandParting
{
	inline constexpr int   kMaxHandSweeps = 8;      // = MAX_HAND_SWEEPS in RaymarchShaders.h
	inline constexpr int   kTrailsPerHand = 3;      // 1 live + 3 trail = 4 slots per hand
	inline constexpr float kMaxDt = 0.5f;
	inline constexpr float kMinDt = 1e-4f;
	inline constexpr float kTeleportDist = 350.0f;  // world units; reset trails on cell load / teleport
	inline constexpr float kTrailEmitMinDist = 10.0f;
	inline constexpr float kTrailEmitForceDist = 28.0f;
	inline constexpr float kTrailEmitInterval = 0.14f;  // seconds -> 3 slots cover >= 0.42s active + 0.8s decay
	inline constexpr float kTrailLifetime = 1.25f;
	inline constexpr float kTrailDecayTau = 0.55f;
	inline constexpr float kTrailExpandRate = 0.55f;    // radius multiplier growth per second of age
	inline constexpr float kBaseHandRadius = 13.0f;     // ~18.5 cm core radius (hand + immediate boundary layer)
	inline constexpr float kBaseBladeRadius = 14.5f;
	inline constexpr float kRestStrength = 0.55f;       // gentle parting even when holding hands/spell still in mist
	inline constexpr float kFullSpeed = 90.0f;          // units/s for full 1.0 live strength
	inline constexpr float kMaxValidSegLen = 140.0f;    // guard against degenerate bone stretch

	struct Vec3
	{
		float x{ 0.0f };
		float y{ 0.0f };
		float z{ 0.0f };
	};

	inline bool IsFinite(const Vec3& a_v)
	{
		return std::isfinite(a_v.x) && std::isfinite(a_v.y) && std::isfinite(a_v.z);
	}

	inline float Dist(const Vec3& a_a, const Vec3& a_b)
	{
		const float dx = a_b.x - a_a.x;
		const float dy = a_b.y - a_a.y;
		const float dz = a_b.z - a_a.z;
		return std::sqrt(dx * dx + dy * dy + dz * dz);
	}

	// Remaps a 1st-person skeleton point from firstPersonFOV camera space into worldFOV camera space so the
	// parted mist lands on the exact screen ray of the visible 1st-person hand (Codex 2026-12-07 design review #2).
	// Coordinate-basis invariant: decomposes (P - C) into parallel + perpendicular to unit camera forward.
	inline Vec3 ReprojectFirstPersonFov(const Vec3& a_pt, const Vec3& a_camPos, const Vec3& a_camFwd, float a_fpFovDeg, float a_worldFovDeg)
	{
		if (!IsFinite(a_pt) || !IsFinite(a_camPos) || !IsFinite(a_camFwd)) return a_pt;
		if (!(a_fpFovDeg > 10.0f && a_fpFovDeg < 165.0f && a_worldFovDeg > 10.0f && a_worldFovDeg < 165.0f)) return a_pt;
		if (std::fabs(a_worldFovDeg - a_fpFovDeg) <= 0.25f) return a_pt;
		const float flen = std::sqrt(a_camFwd.x * a_camFwd.x + a_camFwd.y * a_camFwd.y + a_camFwd.z * a_camFwd.z);
		if (!(flen > 1e-4f)) return a_pt;
		const float fx = a_camFwd.x / flen, fy = a_camFwd.y / flen, fz = a_camFwd.z / flen;
		const float dx = a_pt.x - a_camPos.x, dy = a_pt.y - a_camPos.y, dz = a_pt.z - a_camPos.z;
		const float zCam = dx * fx + dy * fy + dz * fz;
		if (!(zCam > 2.0f && zCam < 220.0f)) return a_pt;
		constexpr float kDegToHalfRad = 3.14159265358979323846f / 360.0f;
		const float     tanWorld = std::tan(a_worldFovDeg * kDegToHalfRad);
		const float     tanFp = std::tan(a_fpFovDeg * kDegToHalfRad);
		if (!(tanFp > 1e-4f)) return a_pt;
		const float s = std::clamp(tanWorld / tanFp, 0.4f, 2.5f);
		const float px = dx - zCam * fx;
		const float py = dy - zCam * fy;
		const float pz = dz - zCam * fz;
		return { a_camPos.x + zCam * fx + px * s, a_camPos.y + zCam * fy + py * s, a_camPos.z + zCam * fz + pz * s };
	}

	struct HandInput
	{
		bool  valid{ false };
		bool  hasForearm{ false };
		bool  hasTip{ false };      // drawn weapon blade/staff tip
		Vec3  hand{};
		Vec3  forearm{};
		Vec3  tip{};
		float scale{ 1.0f };
	};

	struct Capsule
	{
		Vec3  a{};
		Vec3  b{};
		float radius{ 0.0f };
		float strength{ 0.0f };
		float birthTime{ -1e9f };
		bool  active{ false };
	};

	class Tracker
	{
	public:
		void Clear()
		{
			_rootToken = 0;
			_lastTime = -1e9f;
			for (int h = 0; h < 2; ++h) {
				_live[h] = {};
				_havePrev[h] = false;
				_haveAnchor[h] = false;
				_wasBlade[h] = false;
				_lastEmit[h] = -1e9f;
				_nextTrail[h] = 0;
				for (auto& tr : _trails[h]) tr = {};
			}
		}

		void Update(std::uintptr_t a_rootToken, float a_nowSec, const HandInput& a_left, const HandInput& a_right)
		{
			if (!std::isfinite(a_nowSec)) return;
			const float dt = a_nowSec - _lastTime;
			if (a_rootToken == 0 || a_rootToken != _rootToken || dt < 0.0f || dt > kMaxDt) {
				Clear();
				_rootToken = a_rootToken;
			}
			_lastTime = a_nowSec;
			const float safeDt = (dt >= kMinDt && dt <= kMaxDt) ? dt : 0.0f;
			UpdateOne(0, a_nowSec, safeDt, a_left);
			UpdateOne(1, a_nowSec, safeDt, a_right);
		}

		int PackRows(float a_nowSec, float (*a_out)[2][4], int a_max) const
		{
			if (!a_out || a_max <= 0 || !std::isfinite(a_nowSec)) return 0;
			const int cap = std::min(a_max, kMaxHandSweeps);
			int       n = 0;
			auto      emit = [&](const Vec3& a_a, const Vec3& a_b, float a_rad, float a_str) {
				if (n >= cap || !(a_str > 0.03f) || !(a_rad > 1.0f)) return;
				if (!IsFinite(a_a) || !IsFinite(a_b)) return;
				a_out[n][0][0] = a_a.x;
				a_out[n][0][1] = a_a.y;
				a_out[n][0][2] = a_a.z;
				a_out[n][0][3] = a_rad;
				a_out[n][1][0] = a_b.x;
				a_out[n][1][1] = a_b.y;
				a_out[n][1][2] = a_b.z;
				a_out[n][1][3] = std::clamp(a_str, 0.0f, 1.0f);
				++n;
			};

			// Emit live capsules first (left, right), then active trails for both hands evenly.
			for (int h = 0; h < 2; ++h) {
				if (_live[h].active && (a_nowSec - _live[h].birthTime) <= kMaxDt) {
					emit(_live[h].a, _live[h].b, _live[h].radius, _live[h].strength);
				}
			}
			for (int k = 0; k < kTrailsPerHand; ++k) {
				for (int h = 0; h < 2; ++h) {
					const auto& tr = _trails[h][static_cast<std::size_t>(k)];
					if (!tr.active) continue;
					const float age = a_nowSec - tr.birthTime;
					if (age < 0.0f || age >= kTrailLifetime) continue;
					const float endFade = 1.0f - std::clamp((age - (kTrailLifetime - 0.30f)) / 0.30f, 0.0f, 1.0f);
					const float str = tr.strength * std::exp(-age / kTrailDecayTau) * (endFade * endFade * (3.0f - 2.0f * endFade));
					const float rad = tr.radius * (1.0f + kTrailExpandRate * age);
					emit(tr.a, tr.b, rad, str);
				}
			}
			return n;
		}

	private:
		void UpdateOne(int a_h, float a_nowSec, float a_dt, const HandInput& a_in)
		{
			if (!a_in.valid || !IsFinite(a_in.hand)) {
				_live[a_h].active = false;
				_havePrev[a_h] = false;
				_haveAnchor[a_h] = false;
				return;
			}
			const float scale = (std::isfinite(a_in.scale) && a_in.scale > 0.2f) ? std::clamp(a_in.scale, 0.5f, 2.0f) : 1.0f;
			const bool  useBlade = a_in.hasTip && IsFinite(a_in.tip) && Dist(a_in.hand, a_in.tip) <= kMaxValidSegLen;
			const bool  useArm = !useBlade && a_in.hasForearm && IsFinite(a_in.forearm) && Dist(a_in.forearm, a_in.hand) <= kMaxValidSegLen;
			const Vec3  segA = useBlade ? a_in.hand : (useArm ? a_in.forearm : a_in.hand);
			const Vec3  segB = useBlade ? a_in.tip : a_in.hand;
			const Vec3  trackPt = segB;   // hand palm or drawn blade tip drives trail emission

			// Drawing/sheathing switches trackPt between palm and blade tip (~58u apart): reset history so it never
			// emits a bogus high-speed swing trail (Codex 2026-12-07 review #3).
			if (useBlade != _wasBlade[a_h]) {
				_wasBlade[a_h] = useBlade;
				_havePrev[a_h] = false;
				_haveAnchor[a_h] = false;
			}

			float speed = 0.0f;
			if (_havePrev[a_h] && a_dt > 0.0f) {
				const float stepDist = Dist(_prevPos[a_h], trackPt);
				if (stepDist > kTeleportDist) {
					// Teleport or pose snap: clear this hand's trails and re-anchor cleanly.
					for (auto& tr : _trails[a_h]) tr = {};
					_haveAnchor[a_h] = false;
				} else {
					speed = std::min(stepDist / a_dt, 1500.0f);
				}
			}
			_prevPos[a_h] = trackPt;
			_havePrev[a_h] = true;

			const float speedT = std::clamp(speed / kFullSpeed, 0.0f, 1.0f);
			const float baseR = (useBlade ? kBaseBladeRadius : kBaseHandRadius) * scale;
			_live[a_h].a = segA;
			_live[a_h].b = segB;
			_live[a_h].radius = baseR;
			_live[a_h].strength = kRestStrength + (1.0f - kRestStrength) * speedT;
			_live[a_h].birthTime = a_nowSec;
			_live[a_h].active = true;

			if (!_haveAnchor[a_h]) {
				_anchorPos[a_h] = trackPt;
				_haveAnchor[a_h] = true;
				_lastEmit[a_h] = a_nowSec;
				return;
			}
			const float span = Dist(_anchorPos[a_h], trackPt);
			const float sinceEmit = a_nowSec - _lastEmit[a_h];
			if (span > kTeleportDist) {
				_anchorPos[a_h] = trackPt;
				_lastEmit[a_h] = a_nowSec;
				return;
			}
			if (span >= kTrailEmitMinDist && (sinceEmit >= kTrailEmitInterval || span >= kTrailEmitForceDist)) {
				auto& dst = _trails[a_h][static_cast<std::size_t>(_nextTrail[a_h])];
				dst.a = _anchorPos[a_h];
				dst.b = trackPt;
				dst.radius = std::clamp(baseR * 0.96f, 9.0f, 22.0f);
				dst.strength = std::clamp(0.40f + 0.60f * std::clamp(speed / 140.0f, 0.0f, 1.0f), 0.35f, 1.0f);
				dst.birthTime = a_nowSec;
				dst.active = true;
				_nextTrail[a_h] = (_nextTrail[a_h] + 1) % kTrailsPerHand;
				_anchorPos[a_h] = trackPt;
				_lastEmit[a_h] = a_nowSec;
			}
		}

		std::uintptr_t                                _rootToken{ 0 };
		float                                         _lastTime{ -1e9f };
		std::array<Capsule, 2>                        _live{};
		std::array<std::array<Capsule, kTrailsPerHand>, 2> _trails{};
		std::array<Vec3, 2>                           _prevPos{};
		std::array<Vec3, 2>                           _anchorPos{};
		std::array<bool, 2>                           _havePrev{};
		std::array<bool, 2>                           _haveAnchor{};
		std::array<bool, 2>                           _wasBlade{};
		std::array<float, 2>                          _lastEmit{ -1e9f, -1e9f };
		std::array<int, 2>                            _nextTrail{ 0, 0 };
	};
}
