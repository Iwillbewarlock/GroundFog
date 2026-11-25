// Offline check of src/StreakTracker.h: projectile positions per frame -> groove rows (DESIGN-projectile-trails.md
// design v2). Straight flights at 30 / 60 / 120 fps give the same single row; a bend splits into rows that join without
// a gap; a stuck arrow closes its row and the row expires; a flight above the fog makes no row and one dropping into
// it starts from its last point; the row budget holds with open rows kept first; a clock going back clears; a second
// sighting in the same frame is ignored. Called from FogShaderCheck's main.

#include "StreakTracker.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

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

	std::string F(float a_v)
	{
		char b[32];
		std::snprintf(b, sizeof(b), "%.3f", a_v);
		return b;
	}

	Streaks::Observation Obs(std::uint64_t a_id, float a_x, float a_y, float a_z, bool a_near = true, float a_speed = 3000.0f)
	{
		return { a_id, a_x, a_y, a_z, a_speed, a_near, Streaks::Kind{ 40.0f, 2.5f, 0.0f } };
	}

	// An arrow flying +x at a_speed for a_seconds at a_fps, 60 units up; returns the tracker after its last frame.
	Streaks::Tracker Fly(float a_fps, float a_speed, float a_seconds)
	{
		Streaks::Tracker tr;
		const int        frames = static_cast<int>(std::lround(a_seconds * a_fps));
		for (int f = 0; f <= frames; ++f) {
			const float t = 10.0f + static_cast<float>(f) / a_fps;
			tr.Update({ Obs(1, 1000.0f + a_speed * (t - 10.0f), 2000.0f, 60.0f) }, t);
		}
		return tr;
	}
}

int RunStreakTrackerChecks()
{
	{   // 1. straight flight, three frame rates: one row from the first point to the last, the same at every rate
		std::string text;
		bool        ok = true;
		for (const float fps : { 30.0f, 60.0f, 120.0f }) {
			const auto  tr = Fly(fps, 3000.0f, 0.5f);
			const auto& rows = tr.Rows();
			const bool  one = rows.size() == 1;
			ok = ok && one && std::fabs(rows[0].x0 - 1000.0f) < 1e-3f && std::fabs(rows[0].x1 - 2500.0f) < 1e-2f && std::fabs(rows[0].t0 - 10.0f) < 1e-5f &&
			     std::fabs(rows[0].t1 - 10.5f) < 1e-4f && rows[0].open;
			text += (text.empty() ? "" : "; ") + F(fps) + " fps: " + std::to_string(rows.size()) + " row(s)" +
			        (one ? ", x " + F(rows[0].x0) + " -> " + F(rows[0].x1) + ", t " + F(rows[0].t0) + " -> " + F(rows[0].t1) : "");
		}
		Check(ok, "streaks: a straight flight is one row whatever the frame rate", text);
	}
	{   // 2. a bend: rows join end to start with no gap, each row's ends on the flight
		Streaks::Tracker tr;
		for (int f = 0; f <= 60; ++f) {
			const float t = static_cast<float>(f) / 60.0f;
			const float x = 3000.0f * t;
			const float y = f <= 30 ? 0.0f : 3000.0f * (t - 0.5f);   // turns 45 degrees half way
			tr.Update({ Obs(7, x, y, 50.0f) }, t);
		}
		const auto& rows = tr.Rows();
		bool        joined = rows.size() >= 2;
		for (std::size_t i = 1; i < rows.size(); ++i) {
			joined = joined && rows[i].x0 == rows[i - 1].x1 && rows[i].y0 == rows[i - 1].y1 && rows[i].t0 == rows[i - 1].t1;
		}
		Check(joined && rows.size() <= 3, "streaks: a bend splits the flight into rows that join without a gap", std::to_string(rows.size()) + " rows, joined " + (joined ? "yes" : "no"));
	}
	{   // 3. stuck arrow: the row closes when it stops, no new row while it sits, the row expires after its duration
		Streaks::Tracker tr;
		for (int f = 0; f <= 10; ++f) {
			tr.Update({ Obs(3, 100.0f * f, 0.0f, 40.0f) }, f / 60.0f);
		}
		for (int f = 11; f <= 20; ++f) {
			tr.Update({ Obs(3, 1000.0f, 0.0f, 40.0f, true, 0.0f) }, f / 60.0f);   // stuck where it stopped (its last flying point)
		}
		const bool closedOne = tr.Rows().size() == 1 && !tr.Rows()[0].open;
		tr.Update({ Obs(3, 1000.0f, 0.0f, 40.0f, true, 0.0f) }, 20.0f / 60.0f + 2.6f);
		Check(closedOne && tr.Rows().empty(), "streaks: a stuck arrow closes its row, and the row expires after its duration",
			std::string("after stopping: ") + (closedOne ? "one closed row" : "wrong") + "; 2.6 s later: " + std::to_string(tr.Rows().size()) + " rows");
	}
	{   // 4. above the fog: no row; dropping into the fog: the row starts at the last point above it
		Streaks::Tracker tr;
		for (int f = 0; f <= 5; ++f) {
			tr.Update({ Obs(4, 100.0f * f, 0.0f, 500.0f, false) }, f / 60.0f);
		}
		const bool none = tr.Rows().empty();
		tr.Update({ Obs(4, 600.0f, 0.0f, 60.0f, true) }, 6.0f / 60.0f);
		const bool fromLast = tr.Rows().size() == 1 && tr.Rows()[0].x0 == 500.0f && tr.Rows()[0].z0 == 500.0f && tr.Rows()[0].x1 == 600.0f;
		Check(none && fromLast, "streaks: no row above the fog; a projectile dropping into it starts its row at the last point",
			std::string("above: ") + (none ? "no rows" : "rows!") + "; dropping in: " + (fromLast ? "row from (500, 500 up) to 600" : "wrong"));
	}
	{   // 5. budget: 40 arrows in flight -> 24 rows, all open, the evictions counted
		Streaks::Tracker tr;
		for (int f = 0; f <= 3; ++f) {
			std::vector<Streaks::Observation> obs;
			for (int i = 0; i < 40; ++i) {
				obs.push_back(Obs(100 + i, 50.0f * f, 30.0f * i, 50.0f));
			}
			tr.Update(obs, f / 60.0f);
		}
		bool allOpen = true;
		for (const auto& r : tr.Rows()) {
			allOpen = allOpen && r.open;
		}
		Check(static_cast<int>(tr.Rows().size()) == Streaks::kMaxRows && allOpen && tr.Evicted() > 0, "streaks: the row budget holds, open rows kept",
			std::to_string(tr.Rows().size()) + " rows (budget " + std::to_string(Streaks::kMaxRows) + "), all open " + (allOpen ? "yes" : "no") + ", " +
				std::to_string(tr.Evicted()) + " evicted");
	}
	{   // 8. curves: an arc under gravity and a homing turn at 30 / 60 / 144 fps. Every observed point lies within the
		// split bounds of the row covering its time, read as CSColumn reads it: the position along the row from the
		// projection on the ground, height and time interpolated there (8 units off across, 8 in height, 16 along from
		// the time). A steep drop with little ground travel (Codex round 2) is the third shape.
		std::string text;
		bool        ok = true;
		for (const int shape : { 0, 1, 2 }) {
			for (const float fps : { 30.0f, 60.0f, 144.0f }) {
				Streaks::Tracker tr;
				std::vector<Streaks::Point> seen;
				const int frames = static_cast<int>(std::lround(fps * 1.0f));
				for (int f = 0; f <= frames; ++f) {
					const float t = static_cast<float>(f) / fps;
					float       x, y, z;
					if (shape == 0) {   // arrow arc: 3000 units/s forward, gravity 240 units/s^2, launched slightly up
						x = 3000.0f * t, y = 0.0f, z = 60.0f + 120.0f * t - 120.0f * t * t;
					} else if (shape == 1) {   // homing turn: radius 2000 at 1500 units/s
						const float a = 1500.0f * t / 2000.0f;
						x = 2000.0f * std::sin(a), y = 2000.0f * (1.0f - std::cos(a)), z = 60.0f;
					} else {            // steep drop: 160 units/s down while drifting 20 t^2 across
						x = 20.0f * t * t, y = 0.0f, z = 180.0f - 160.0f * t;
					}
					tr.Update({ Obs(9, x, y, z) }, t);
					seen.push_back({ x, y, z, t });
				}
				float worstXY = 0.0f, worstZ = 0.0f, worstT = 0.0f;
				for (const auto& p : seen) {
					float bestXY = 1e9f, bestZ = 1e9f, bestT = 1e9f;
					for (const auto& r : tr.Rows()) {
						if (p.t < r.t0 - 1e-5f || p.t > r.t1 + 1e-5f) {
							continue;
						}
						const float dx = r.x1 - r.x0, dy = r.y1 - r.y0, len2 = dx * dx + dy * dy;
						const bool  flat = len2 <= Streaks::kFlatRow2;
						const float s = flat ? (r.z0 <= r.z1 ? 0.0f : 1.0f) : std::clamp(((p.x - r.x0) * dx + (p.y - r.y0) * dy) / len2, 0.0f, 1.0f);
						const float offXY = std::hypot(p.x - (r.x0 + s * dx), p.y - (r.y0 + s * dy));
						const float offZ = flat ? 0.0f : std::fabs(p.z - (r.z0 + s * (r.z1 - r.z0)));   // a flat row is drawn at its lower end by design
						const float offT = flat || !(r.t1 > r.t0) ? 0.0f : std::fabs((p.t - r.t0) / (r.t1 - r.t0) - s) * std::sqrt(len2);
						if (offXY + offZ + offT < bestXY + bestZ + bestT) {
							bestXY = offXY, bestZ = offZ, bestT = offT;
						}
					}
					if (bestXY < 1e8f) {
						worstXY = std::max(worstXY, bestXY), worstZ = std::max(worstZ, bestZ), worstT = std::max(worstT, bestT);
					}
				}
				ok = ok && worstXY <= 8.01f && worstZ <= 8.01f && worstT <= 16.01f;
				const char* name = shape == 0 ? "arc " : shape == 1 ? "turn " : "steep drop ";
				text += (text.empty() ? "" : "; ") + std::string(name) + F(fps) + " fps: " + std::to_string(tr.Rows().size()) + " rows, worst across " + F(worstXY) +
				        " height " + F(worstZ) + " along " + F(worstT);
			}
		}
		Check(ok, "streaks: arcs, turns and steep drops stay within the split bounds at every frame rate, read as the shader reads them",
			text + " (bounds 8 / 8 / 16)");
	}
	{   // 9. budget: 24 grooves already flying keep their starts when 10 more projectiles appear
		Streaks::Tracker tr;
		for (int f = 0; f <= 3; ++f) {
			std::vector<Streaks::Observation> obs;
			for (int i = 0; i < 24; ++i) {
				obs.push_back(Obs(200 + i, 100.0f * f, 30.0f * i, 50.0f));
			}
			if (f >= 2) {
				for (int i = 0; i < 10; ++i) {
					obs.push_back(Obs(300 + i, 100.0f * f, 1000.0f + 30.0f * i, 50.0f));
				}
			}
			tr.Update(obs, f / 60.0f);
		}
		int keptOld = 0;
		for (const auto& r : tr.Rows()) {
			keptOld += r.id >= 200 && r.id < 224 && r.x0 == 0.0f ? 1 : 0;
		}
		Check(keptOld == 24, "streaks: a full budget keeps the grooves already on screen", std::to_string(keptOld) + " of 24 old rows kept from their start");
	}
	{   // 10. held spells (flames, lightning): one row from the point to the reach, renewed each frame while cast, moving with
		// the caster's aim; when it stops the row closes and expires after its duration; above the fog none; a full budget
		// keeps the held row over flights.
		Streaks::Tracker tr;
		auto held = [](float a_x, float a_y, float a_rx, float a_ry, bool a_near = true) {
			Streaks::Observation o{ 50, a_x, a_y, 60.0f, 0.0f, a_near, Streaks::Kind{ 80.0f, 2.8f, 0.0f } };
			o.held = true, o.rx = a_rx, o.ry = a_ry, o.rz = 40.0f;
			return o;
		};
		for (int f = 0; f <= 10; ++f) {
			tr.Update({ held(0.0f, 0.0f, 600.0f, 10.0f * f) }, f / 60.0f);   // the aim sweeps sideways
		}
		const bool one = tr.Rows().size() == 1 && tr.Rows()[0].open && tr.Rows()[0].held && tr.Rows()[0].x1 == 600.0f && tr.Rows()[0].y1 == 100.0f &&
		                 tr.Rows()[0].t0 == tr.Rows()[0].t1;
		tr.Update({}, 11.0f / 60.0f);
		const bool closed = tr.Rows().size() == 1 && !tr.Rows()[0].open;
		tr.Update({}, 11.0f / 60.0f + 2.9f);
		const bool gone = tr.Rows().empty();
		Streaks::Tracker high;
		high.Update({ held(0.0f, 0.0f, 600.0f, 0.0f, false) }, 1.0f);
		Streaks::Tracker full;
		for (int f = 0; f <= 3; ++f) {
			std::vector<Streaks::Observation> obs{ held(0.0f, 0.0f, 500.0f, 0.0f) };
			for (int i = 0; i < 30; ++i) {
				obs.push_back(Obs(400 + i, 100.0f * f, 40.0f * i, 50.0f));
			}
			full.Update(obs, f / 60.0f);
		}
		bool heldKept = false;
		for (const auto& r : full.Rows()) {
			heldKept = heldKept || (r.held && r.open);
		}
		Check(one && closed && gone && high.Rows().empty() && heldKept, "streaks: a held spell is one renewed row that closes when it stops; kept when the budget is full",
			std::string("while cast: ") + (one ? "one row to the current reach" : "WRONG") + "; stopped: " + (closed ? "closed" : "WRONG") + "; after its time: " +
				(gone ? "gone" : "WRONG") + "; above the fog: " + std::to_string(high.Rows().size()) + " rows; full budget: held row " + (heldKept ? "kept" : "DROPPED"));
	}
	{   // 6. the clock going back (a load) clears; 7. a second sighting in the same frame changes nothing
		auto       tr = Fly(60.0f, 3000.0f, 0.2f);
		const auto before = tr.Rows().front();
		tr.Update({ Obs(1, before.x1, 2000.0f, 60.0f), Obs(1, before.x1 + 500.0f, 2000.0f, 60.0f) }, before.t1);   // same time: met again
		const bool dupOk = tr.Rows().size() == 1 && tr.Rows().front().x1 == before.x1;
		tr.Update({}, 1.0f);   // back from 10.2 s to 1 s
		Check(dupOk && tr.Rows().empty() && tr.Tracks() == 0, "streaks: a same-frame second sighting is ignored, a clock going back clears",
			std::string("second sighting: ") + (dupOk ? "ignored" : "CHANGED the row") + "; after the clock went back: " + std::to_string(tr.Rows().size()) + " rows, " +
				std::to_string(tr.Tracks()) + " tracks");
	}
	return g_fail;
}
