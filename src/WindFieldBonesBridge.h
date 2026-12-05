#pragma once

// Feeds ActorBones movers (feet, calves, creature legs, blade tips, shields) into the wind field's drag rows, after the
// whole bodies have taken theirs, and sheds an eddy along a fast blade arc. Header-only so WindField::FillActors wires it
// in a few lines; the two callbacks reach what lives in WindField.cpp's anonymous namespace (the layer test and the eddy
// slots). Intended call, after the body loop and before a_cb.counts[0] is written:
//
//     ActorBones::Collect(player, nearbyActors, boneClockSeconds, g_boneMovers);
//     WindFieldBones::ApplyBoneMoversToSim(a_cb, count, WindShaders::kMaxDrags, g_boneMovers, Settings::actorPush, a_simCell, a_indoor,
//         [&](float& x, float& y, float z) { float g = 0.0f; const bool k = SampleActiveGround(x, y, z, a_indoor, g, &x, &y);
//                                            return WithinActiveLayer(z, k, g, a_indoor, a_layerThickness); },
//         [&](float x, float y, float vx, float vy, float r, float spin, float life, bool plr) { /* fill an Eddy, pick its slot as the walk eddies do */ });
//     a_cb.counts[0] = static_cast<float>(count);

#include "ActorBones.h"
#include "WindRules.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace WindFieldBones
{
	inline constexpr float kBladeEddyRadiusScale = 1.2f;   // x the mover's radius
	inline constexpr float kBladeEddyMinTexels = 2.5f;     // never smaller than this many sim texels (as the walk eddies)
	inline constexpr float kBladeEddyCarry = 0.20f;        // the eddy drifts at this share of the tip's velocity
	inline constexpr float kBladeEddySpinBase = 130.0f;    // units/s of tangential speed at kEddyMinSpeed...
	inline constexpr float kBladeEddySpinPerSpeed = 0.25f; // ...plus this x tip speed...
	inline constexpr float kBladeEddySpinMax = 320.0f;     // ...up to this
	inline constexpr float kBladeEddyLifetime = 1.6f;      // seconds outdoors
	inline constexpr float kBladeEddyLifetimeIndoor = 2.0f;
	inline constexpr float kMaxPushScale = 1.5f;

	// Adds up to min(free drag rows, ActorBones::kMaxBoneMovers) movers as drag rows starting at a_dragCount, and advances
	// a_dragCount; the caller still writes a_cb.counts[0]. a_movers should come from ActorBones::Collect (already chosen by
	// SelectTopBoneMovers); the order is kept.
	// a_inLayer(float& x, float& y, float z) -> bool: whether a point at that height disturbs the active layer
	//   (WindField.cpp SampleActiveGround + WithinActiveLayer); it may move x, y onto the floor texel indoors, as bodies do.
	// a_pushEddy(x, y, vx, vy, radius, spin, lifetime, isPlayer): one eddy for a mover with eddySpin != 0 that got a row;
	//   the caller scales by ActorEddies (or skips at 0) and picks the slot.
	// Each row's radius is the mover's own (SetDrag with width 0 keeps it), its push a_actorPush x pushScale, and it gets no
	// wake dose (step = run = 0): a foot must not evaporate a trail of its own beside the body's.
	// Returns the number of rows added.
	template <class InLayer, class PushEddy>
	int ApplyBoneMoversToSim(WindShaders::SimCB& a_cb, int& a_dragCount, int a_maxDrags, const std::vector<ActorBones::BoneMover>& a_movers, float a_actorPush,
		float a_simCell, bool a_indoor, InLayer&& a_inLayer, PushEddy&& a_pushEddy)
	{
		const int cap = std::clamp(a_maxDrags, 0, WindShaders::kMaxDrags);
		int       added = 0;
		if (!(a_actorPush >= 0.0f) || !std::isfinite(a_actorPush)) {
			return 0;
		}
		for (const auto& m : a_movers) {
			if (a_dragCount < 0 || a_dragCount >= cap || added >= ActorBones::kMaxBoneMovers) {
				break;
			}
			if (!std::isfinite(m.x) || !std::isfinite(m.y) || !std::isfinite(m.z) || !std::isfinite(m.vx) || !std::isfinite(m.vy) || !std::isfinite(m.radius) ||
				!std::isfinite(m.pushScale)) {
				continue;
			}
			float x = m.x;
			float y = m.y;
			if (!a_inLayer(x, y, m.z)) {
				continue;   // a swing over the layer's reach leaves the floor mist alone
			}
			const WindRules::Body body{ x, y, m.z, m.vx, m.vy, 0.0f, false, false, 0.0f };
			WindRules::SetDrag(a_cb, a_dragCount, body, std::max(m.radius, 1.0f), a_actorPush * std::clamp(m.pushScale, 0.0f, kMaxPushScale), 0.0f, 0.0f);
			++a_dragCount;
			++added;
			if (m.eddySpin != 0.0f) {
				const float speed = std::hypot(m.vx, m.vy);
				const float radius = std::max(m.radius * kBladeEddyRadiusScale, kBladeEddyMinTexels * a_simCell);
				const float spin = std::clamp(kBladeEddySpinBase + kBladeEddySpinPerSpeed * speed, kBladeEddySpinBase, kBladeEddySpinMax);
				a_pushEddy(x, y, kBladeEddyCarry * m.vx, kBladeEddyCarry * m.vy, radius, (m.eddySpin > 0.0f ? 1.0f : -1.0f) * spin,
					a_indoor ? kBladeEddyLifetimeIndoor : kBladeEddyLifetime, m.isPlayer);
			}
		}
		return added;
	}
}
