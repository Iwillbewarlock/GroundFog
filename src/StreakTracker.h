#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Projectile grooves (DESIGN-projectile-trails.md, design v2): a projectile flying through the fog leaves a groove
// along its flight that closes after a few seconds. The tracker turns per-frame projectile positions into a short
// list of straight segments (rows) with the field time each end was passed; CSColumn (WindShaders.h) lowers the
// columns along them. Plain C++ so the offline checks run it (tools/offline/StreakCheck.cpp). Render thread only.
namespace Streaks
{
	inline constexpr int   kMaxRows = 24;          // must match WindShaders::kMaxStreaks and MAX_STREAKS (static_assert in WindField.cpp)
	inline constexpr float kStillSpeed = 150.0f;   // units/s: slower is an arrow stuck in the ground, not a flight
	inline constexpr float kSplitXY = 8.0f;        // units: a point the row passed may sit this far off its straight line
	inline constexpr float kSplitZ = 8.0f;         // units: and this far above or below it
	inline constexpr float kSplitAgeUnits = 16.0f; // units: where the row's time interpolation puts a point, at most this far from it
	inline constexpr float kForgetTrack = 1.0f;    // s: a projectile not seen for this long is forgotten
	inline constexpr int   kMaxPoints = 64;        // points kept per open row for the straightness test; more splits the row

	struct Kind
	{
		float radius{ 40.0f };    // units: Gaussian radius of the groove (half-width 1.67 x this)
		float duration{ 2.5f };   // s of field time until the groove has closed
		float heat{ 0.0f };       // 0..1: a fire projectile also thins the column under its path by up to this share
		bool  fire{ false };      // a fire spell (its sizes scale whatever the thinning is set to)
		bool  arrow{ false };     // an arrow or bolt (the air push: narrow, no sideways shove, no thinning)
		bool  frost{ false };     // a frost spell: pushes the air like any spell but does not thin the fog (cold air evaporates nothing)
	};

	struct Observation
	{
		std::uint64_t id{ 0 };
		float         x{ 0 }, y{ 0 }, z{ 0 };
		float         speed{ 0 };   // units/s from the game: informational only (the tracker measures speed from the positions)
		bool          nearLayer{ false };   // the point is within the fog's reach above the ground (or the ground is unknown)
		Kind          kind{};
		// A held spell (flames, frost spray, lightning: the projectile stands at the caster while it reaches out): the far end
		// of its reach. Such a projectile is one row from its point to here, renewed each frame while it is seen and closing
		// over its duration once it is gone (as roxorvic's fog-v3 takes beams, cones and flames: AirSources.cpp).
		bool          held{ false };
		float         rx{ 0 }, ry{ 0 }, rz{ 0 };
	};

	struct Row
	{
		float         x0{ 0 }, y0{ 0 }, z0{ 0 }, t0{ 0 };
		float         x1{ 0 }, y1{ 0 }, z1{ 0 }, t1{ 0 };
		Kind          kind{};
		std::uint64_t id{ 0 };
		bool          open{ false };   // still being extended by a flying projectile
		bool          held{ false };   // a held spell's reach (renewed each frame while it is cast)
	};

	struct Point
	{
		float x{ 0 }, y{ 0 }, z{ 0 }, t{ 0 };
	};

	// Whether every point a row has passed (a_pts, its start first) still lies on the straight line from its start to
	// the new point (nx, ny, nz at now) within the split bounds, passing times included: the row interpolates position
	// and time along its length, so a curve (an arc under gravity, a homing turn) and a speed change both split it.
	// Testing only the last end let a gentle arc grow to 30 units off (reviewer and Codex, 2026-11-19).
	// The test reads the row the way CSColumn does: the position along it comes from the projection on the ground (XY),
	// and height and time are interpolated at that position. A row with no length across the ground is drawn as a point
	// at its lower end, so its points need only stay over it (Codex round 2: a 3D projection passed a steep drop the
	// shader then read 40 units too high).
	inline constexpr float kFlatRow2 = 1e-4f;   // = the shader's len2 test (WindShaders.h CSColumn)

	inline bool StaysStraight(const std::vector<Point>& a_pts, float a_nx, float a_ny, float a_nz, float a_now)
	{
		if (a_pts.empty()) {
			return true;
		}
		const Point& p0 = a_pts.front();
		const float  dx = a_nx - p0.x, dy = a_ny - p0.y, dz = a_nz - p0.z;
		const float  len2 = dx * dx + dy * dy;
		if (!(a_now > p0.t)) {
			return true;   // nothing to compare against yet
		}
		const float len = std::sqrt(len2);
		for (std::size_t i = 1; i < a_pts.size(); ++i) {
			const Point& q = a_pts[i];
			const float  ex = q.x - p0.x, ey = q.y - p0.y, ez = q.z - p0.z;
			if (len2 <= kFlatRow2) {
				if (std::hypot(ex, ey) > kSplitXY) {
					return false;   // a straight-down row is one spot on the ground
				}
				continue;
			}
			const float s = std::clamp((ex * dx + ey * dy) / len2, 0.0f, 1.0f);
			if (std::hypot(ex - s * dx, ey - s * dy) > kSplitXY || std::fabs(ez - s * dz) > kSplitZ) {
				return false;
			}
			const float sTime = (q.t - p0.t) / (a_now - p0.t);   // where the time interpolation puts this point
			if (std::fabs(sTime - s) * len > kSplitAgeUnits) {
				return false;
			}
		}
		return true;
	}

	class Tracker
	{
	public:
		void Clear()
		{
			_rows.clear();
			_tracks.clear();
			_lastNow = 0.0f;
		}

		// One frame: a_obs = the projectiles seen now, a_now = field time (stops while paused).
		void Update(const std::vector<Observation>& a_obs, float a_now)
		{
			if (a_now < _lastNow) {
				Clear();   // the field's clock went back: a load or a reset
			}
			_lastNow = a_now;
			for (auto& t : _tracks) {
				t.seen = false;
			}
			for (const auto& o : a_obs) {
				Observe(o, a_now);
			}
			for (auto& t : _tracks) {
				if (!t.seen) {
					CloseRow(t);
				}
			}
			std::erase_if(_tracks, [a_now](const Track& a_t) { return a_now - a_t.t > kForgetTrack; });
			std::erase_if(_rows, [a_now](const Row& a_r) { return a_now - a_r.t1 > a_r.kind.duration; });
			Trim();
		}

		[[nodiscard]] const std::vector<Row>& Rows() const { return _rows; }
		[[nodiscard]] std::size_t             Tracks() const { return _tracks.size(); }
		[[nodiscard]] std::uint32_t           Evicted() const { return _evicted; }

	private:
		struct Track
		{
			std::uint64_t      id{ 0 };
			float              x{ 0 }, y{ 0 }, z{ 0 }, t{ 0 };
			bool               nearLayer{ false };
			bool               seen{ false };
			int                row{ -1 };   // index into _rows of its open row, -1 = none
			std::vector<Point> pts;         // the open row's points, its start first
		};

		void Observe(const Observation& a_o, float a_now)
		{
			if (a_o.held) {
				ObserveHeld(a_o, a_now);
				return;
			}
			auto it = std::find_if(_tracks.begin(), _tracks.end(), [&](const Track& a_t) { return a_t.id == a_o.id; });
			if (it == _tracks.end()) {
				// No row yet: the next frame opens one from this point if it moved. The game's speed fields are not trusted
				// (an arrow already stuck in the ground when the field reaches it could carry a stale value; reviewer).
				_tracks.push_back({ a_o.id, a_o.x, a_o.y, a_o.z, a_now, a_o.nearLayer, true, -1, {} });
				return;
			}
			Track& t = *it;
			t.seen = true;
			const float since = a_now - t.t;
			const float step = std::sqrt((a_o.x - t.x) * (a_o.x - t.x) + (a_o.y - t.y) * (a_o.y - t.y) + (a_o.z - t.z) * (a_o.z - t.z));
			if (!(since > 0.0f)) {
				return;   // met again in the same frame (the arrays can list a projectile twice)
			}
			const bool moving = step / since >= kStillSpeed;
			Row*       r = OpenRowOf(t);
			if (!moving || (!a_o.nearLayer && !t.nearLayer)) {
				CloseRow(t);   // stuck, or the whole step was above the fog's reach
			} else if (r && static_cast<int>(t.pts.size()) < kMaxPoints && StaysStraight(t.pts, a_o.x, a_o.y, a_o.z, a_now)) {
				r->x1 = a_o.x, r->y1 = a_o.y, r->z1 = a_o.z, r->t1 = a_now;
				t.pts.push_back({ a_o.x, a_o.y, a_o.z, a_now });
			} else {
				CloseRow(t);
				OpenRow(t, a_o, a_now);   // continues from the last point, so the groove has no gap
			}
			t.x = a_o.x, t.y = a_o.y, t.z = a_o.z, t.t = a_now;
			t.nearLayer = a_o.nearLayer;
		}

		// A held spell: its row is the reach (point -> far end) as it stands now, passed now along its whole length.
		void ObserveHeld(const Observation& a_o, float a_now)
		{
			auto it = std::find_if(_tracks.begin(), _tracks.end(), [&](const Track& a_t) { return a_t.id == a_o.id; });
			if (it == _tracks.end()) {
				_tracks.push_back({ a_o.id, a_o.x, a_o.y, a_o.z, a_now, a_o.nearLayer, true, -1, {} });
				it = std::prev(_tracks.end());
			}
			Track& t = *it;
			if (t.seen && t.t == a_now && OpenRowOf(t)) {
				return;   // met again in the same frame
			}
			t.seen = true;
			t.x = a_o.x, t.y = a_o.y, t.z = a_o.z, t.t = a_now;
			t.nearLayer = a_o.nearLayer;
			if (!a_o.nearLayer) {
				CloseRow(t);   // the whole reach is above the fog
				return;
			}
			if (Row* r = OpenRowOf(t)) {
				*r = { a_o.x, a_o.y, a_o.z, a_now, a_o.rx, a_o.ry, a_o.rz, a_now, a_o.kind, a_o.id, true, true };
			} else {
				_rows.push_back({ a_o.x, a_o.y, a_o.z, a_now, a_o.rx, a_o.ry, a_o.rz, a_now, a_o.kind, a_o.id, true, true });
				t.row = static_cast<int>(_rows.size()) - 1;
				t.pts.clear();
			}
		}

		Row* OpenRowOf(const Track& a_t)
		{
			if (a_t.row < 0 || a_t.row >= static_cast<int>(_rows.size())) {
				return nullptr;
			}
			Row& r = _rows[static_cast<std::size_t>(a_t.row)];
			return r.open && r.id == a_t.id ? &r : nullptr;
		}

		// A row from the track's last point to the new one.
		void OpenRow(Track& a_t, const Observation& a_o, float a_now)
		{
			_rows.push_back({ a_t.x, a_t.y, a_t.z, a_t.t, a_o.x, a_o.y, a_o.z, a_now, a_o.kind, a_o.id, true });
			a_t.row = static_cast<int>(_rows.size()) - 1;
			a_t.pts.assign({ Point{ a_t.x, a_t.y, a_t.z, a_t.t }, Point{ a_o.x, a_o.y, a_o.z, a_now } });
		}

		void CloseRow(Track& a_t)
		{
			if (Row* r = OpenRowOf(a_t)) {
				r->open = false;
			}
			a_t.row = -1;
			a_t.pts.clear();
		}

		// Over the shader's row count: drop closing grooves first, the oldest of them; then the youngest open rows (the
		// shortest), so grooves already on screen stay whole and a crowded volley does not blink (reviewer 2026-11-19:
		// dropping by end time removed the longest open rows first). Then point the tracks at their rows again.
		void Trim()
		{
			while (static_cast<int>(_rows.size()) > kMaxRows) {
				auto drop = _rows.end();
				for (auto it = _rows.begin(); it != _rows.end(); ++it) {
					if (drop == _rows.end()) {
						drop = it;
					} else if (it->open != drop->open) {
						if (!it->open) {
							drop = it;
						}
					} else if (it->open && it->held != drop->held) {
						if (!it->held) {
							drop = it;   // a held spell's row (its start renewed each frame) is kept over a flight's
						}
					} else if (it->open ? it->t0 > drop->t0 : it->t1 < drop->t1) {
						drop = it;
					}
				}
				_rows.erase(drop);
				++_evicted;
			}
			for (auto& t : _tracks) {
				t.row = -1;
				for (std::size_t i = 0; i < _rows.size(); ++i) {
					if (_rows[i].open && _rows[i].id == t.id) {
						t.row = static_cast<int>(i);
					}
				}
				if (t.row < 0) {
					t.pts.clear();
				}
			}
		}

		std::vector<Row>   _rows;
		std::vector<Track> _tracks;
		float              _lastNow{ 0.0f };
		std::uint32_t      _evicted{ 0 };
	};
}
