#include "PCH.h"

#include "ActorBones.h"
#include "HandParting.h"

#include <mutex>
#include <unordered_map>

// Reads feet, calves, creature legs, the WEAPON node and the SHIELD node of the player and the actors near it, and turns
// their frame-to-frame motion into ActorBones::BoneMover rows.
//
// No reference to the game's 3D is kept between frames (IndoorField.cpp MainTrack, Codex R2 #1): each frame the bones
// are looked up again by name on the actor's live root, and the cache holds only a non-owning identity token of that
// root (never dereferenced), the creature leg names found once per root, and each part's previous position. A replaced
// root (3D reload, race change) resets the actor's parts; an actor not seen for kForgetSeconds is dropped.

namespace ActorBones
{
	namespace
	{
		constexpr int kBfsNodes = 64;        // nodes visited per creature root when looking for legs (once per root)
		constexpr int kCreatureLegs = 4;
		constexpr std::size_t kMaxTracked = 256;   // a runaway guard: the cache is cleared past this many actors

		struct PartState
		{
			float x{ 0.0f }, y{ 0.0f };
			bool  have{ false };
			float eddyStride{ 0.0f };
		};

		struct Track
		{
			std::uintptr_t                    rootToken{ 0 };       // identity of the 3rd-person root; never dereferenced
			std::uintptr_t                    weaponRootToken{ 0 }; // identity of the weapon/shield root (1st-person for player in FP)
			bool                              humanoid{ false };
			bool                              leftWasBlade{ false };
			std::vector<RE::BSFixedString>    legNames;             // creature legs found by FindCreatureLegs (humanoids: empty)
			std::array<PartState, kPartCount> parts{};
			float                             lastTime{ 0.0f };     // a_nowSec of the parts' positions
			std::uint64_t                     lastCall{ 0 };        // the Collect call that last read this actor
		};

		std::mutex g_lock;
		HandParting::Tracker g_handTracker;
		float                g_handLastClock{ 0.0f };
		// Heap-allocated and never freed: the BSFixedStrings inside must not be released by static destructors after the
		// game's string pool is gone at exit. Clear() empties it while the game is alive.
		auto& Tracks()
		{
			static auto* tracks = new std::unordered_map<RE::FormID, Track>();
			return *tracks;
		}
		std::uint64_t g_call{ 0 };

		// The humanoid skeleton's names (vanilla and XPMSE). Built on first use, after the game's string pool exists;
		// never freed for the same reason as Tracks().
		const std::array<RE::BSFixedString, kCreatureLeg0>& HumanoidNames()
		{
			static const auto* names = new std::array<RE::BSFixedString, kCreatureLeg0>{ RE::BSFixedString("NPC L Foot [Lft ]"),
				RE::BSFixedString("NPC R Foot [Rft ]"), RE::BSFixedString("NPC L Calf [LClf]"), RE::BSFixedString("NPC R Calf [RClf]"),
				RE::BSFixedString("WEAPON"), RE::BSFixedString("SHIELD") };
			return *names;
		}

		const std::array<RE::BSFixedString, 4>& HandNames()
		{
			static const auto* names = new std::array<RE::BSFixedString, 4>{
				RE::BSFixedString("NPC L Hand [LHnd]"),
				RE::BSFixedString("NPC R Hand [RHnd]"),
				RE::BSFixedString("NPC L Forearm [LLar]"),
				RE::BSFixedString("NPC R Forearm [RLar]"),
			};
			return *names;
		}

		bool ContainsNoCase(std::string_view a_text, std::string_view a_word)
		{
			if (a_word.empty() || a_text.size() < a_word.size()) {
				return false;
			}
			const auto lower = [](char a_c) { return static_cast<char>(a_c >= 'A' && a_c <= 'Z' ? a_c - 'A' + 'a' : a_c); };
			for (std::size_t i = 0; i + a_word.size() <= a_text.size(); ++i) {
				std::size_t k = 0;
				while (k < a_word.size() && lower(a_text[i + k]) == a_word[k]) ++k;
				if (k == a_word.size()) return true;
			}
			return false;
		}

		bool IsLegName(std::string_view a_name)
		{
			constexpr std::string_view kWords[]{ "foot", "hoof", "paw", "claw", "ankle" };
			return std::any_of(std::begin(kWords), std::end(kWords), [&](std::string_view a_w) { return ContainsNoCase(a_name, a_w); });
		}

		// Breadth-first over at most kBfsNodes nodes under a creature's root: the first kCreatureLegs nodes whose names
		// read as a foot, hoof, paw, claw or ankle. A match directly under another match (a foot's claw) is skipped, so one
		// leg takes one slot. Only nodes with children are queued; leaves (meshes) are not walked into. Bounded: O(kBfsNodes).
		void FindCreatureLegs(RE::NiAVObject* a_root, std::vector<RE::BSFixedString>& a_out)
		{
			a_out.clear();
			struct Entry
			{
				RE::NiAVObject* obj;
				bool            parentMatched;
			};
			std::array<Entry, kBfsNodes> queue{};
			int                          head = 0, tail = 0;
			queue[tail++] = { a_root, false };
			while (head < tail && static_cast<int>(a_out.size()) < kCreatureLegs) {
				const Entry e = queue[head++];
				const char* name = e.obj->name.c_str();
				const bool  match = name && IsLegName(name);
				if (match && !e.parentMatched) {
					a_out.emplace_back(e.obj->name);
				}
				auto* node = e.obj->AsNode();
				if (!node) {
					continue;
				}
				for (auto& child : node->GetChildren()) {
					if (tail >= kBfsNodes) break;
					if (child && child->AsNode()) queue[tail++] = { child.get(), match };
				}
			}
		}

		bool Finite3(const RE::NiPoint3& a_p)
		{
			return std::isfinite(a_p.x) && std::isfinite(a_p.y) && std::isfinite(a_p.z);
		}

		// One actor's moving parts into a_out.
		void CollectActor(RE::Actor* a_actor, bool a_isPlayer, const RE::NiPoint3& a_playerPos, float a_nowSec, float a_reach, std::vector<BoneMover>& a_out)
		{
			if (!a_actor || a_actor->IsDisabled() || a_actor->IsMarkedForDeletion()) {
				return;
			}
			// Third-person 3D for legs (the player's first-person skeleton has no legs).
			RE::NiAVObject* const root = a_actor->Get3D(false);
			if (!root) {
				return;
			}
			const RE::NiPoint3 pos = a_actor->GetPosition();
			const float        dx = pos.x - a_playerPos.x;
			const float        dy = pos.y - a_playerPos.y;
			const float        dist2 = dx * dx + dy * dy;
			if (!(dist2 <= a_reach * a_reach)) {
				return;
			}
			auto& t = Tracks()[a_actor->GetFormID()];
			if (t.lastCall == g_call) {
				return;   // the same actor twice in one call (the player also in the nearby list)
			}
			t.lastCall = g_call;

			// In first person, read the player's visible weapon/shield from the 1st-person skeleton (Get3D(true)).
			RE::NiAVObject* weaponRoot = root;
			if (a_isPlayer) {
				if (const auto* cam = RE::PlayerCamera::GetSingleton(); cam && cam->IsInFirstPerson()) {
					if (RE::NiAVObject* const fp = a_actor->Get3D(true)) {
						weaponRoot = fp;
					}
				}
			}

			const auto token = reinterpret_cast<std::uintptr_t>(root);
			if (token != t.rootToken) {
				t.rootToken = token;
				t.parts = {};
				t.legNames.clear();
				const auto& names = HumanoidNames();
				t.humanoid = root->GetObjectByName(names[kLeftFoot]) != nullptr || root->GetObjectByName(names[kRightFoot]) != nullptr;
				if (!t.humanoid) {
					FindCreatureLegs(root, t.legNames);
				}
			}
			const auto weaponToken = reinterpret_cast<std::uintptr_t>(weaponRoot);
			if (weaponToken != t.weaponRootToken) {
				t.weaponRootToken = weaponToken;
				t.parts[kWeapon] = {};
				t.parts[kShield] = {};
			}
			const float dt = a_nowSec - t.lastTime;
			t.lastTime = a_nowSec;

			auto* const state = a_actor->AsActorState();
			const bool  drawn = state && state->IsWeaponDrawn();
			const auto* rightHand = drawn ? a_actor->GetEquippedObject(false) : nullptr;
			const auto* leftHand = drawn ? a_actor->GetEquippedObject(true) : nullptr;
			const bool  rightBlade = rightHand && rightHand->IsWeapon();
			const bool  leftBlade = leftHand && leftHand->IsWeapon();
			const bool  leftShield = leftHand && leftHand->IsArmor();
			if (leftBlade != t.leftWasBlade) {
				t.leftWasBlade = leftBlade;
				t.parts[kShield] = {};   // switching left hand between weapon and shield resets tip/grip history
			}
			const std::uint32_t formId = a_actor->GetFormID();
			const bool          mounted = a_actor->IsOnMount();

			auto emit = [&](int a_part, RE::NiAVObject* a_node) {
				PartState& p = t.parts[static_cast<std::size_t>(a_part)];
				if (!a_node) {
					p = {};
					return;
				}
				const auto&  w = a_node->world;
				RE::NiPoint3 at = w.translate;
				const bool   isWeapon = a_part == kWeapon || a_part == kShield;
				const bool   isBlade = (a_part == kWeapon && rightBlade) || (a_part == kShield && leftBlade);
				if (isBlade) {
					// Blade along local +Y (column 1 of world.rotate, verified against CommonLibSSE-NG GetVectorY and Precision).
					// EstimateWeaponTip falls back to the grip (world.translate) on a degenerate transform.
					const float scale = std::isfinite(w.scale) && w.scale > 0.0f ? std::min(w.scale, 4.0f) : 1.0f;
					EstimateWeaponTip(w.translate.x, w.translate.y, w.translate.z, w.rotate.entry[0][1], w.rotate.entry[1][1], w.rotate.entry[2][1],
						kBladeLength * scale, at.x, at.y, at.z);
				}
				if (!Finite3(at)) {
					p = {};
					return;
				}
				float      vx = 0.0f, vy = 0.0f;
				const bool valid = p.have && ComputeBoneVelocity(p.x, p.y, at.x, at.y, dt, vx, vy);
				p.x = at.x;
				p.y = at.y;
				p.have = true;   // always kept, so a rejected jump is followed by a valid frame from the new spot
				if (!valid) {
					p.eddyStride = 0.0f;
					return;
				}
				const float speed = std::hypot(vx, vy);
				if (speed < (isWeapon ? kWeaponMinSpeed : kFootMinSpeed)) {
					p.eddyStride = 0.0f;
					return;
				}
				BoneMover m{};
				m.x = at.x;
				m.y = at.y;
				m.z = at.z;
				m.vx = vx;
				m.vy = vy;
				m.isWeapon = isWeapon;
				m.isPlayer = a_isPlayer;
				m.actorFormId = formId;
				m.part = static_cast<std::uint8_t>(a_part);
				m.dist2 = dist2;
				const float actorScale = a_actor->GetScale();
				switch (a_part) {
				case kLeftFoot:
				case kRightFoot:
					m.radius = LegRadius(kFootRadius, actorScale);
					m.pushScale = kFootPush;
					break;
				case kLeftCalf:
				case kRightCalf:
					m.radius = LegRadius(kCalfRadius, actorScale);
					m.pushScale = kCalfPush;
					break;
				case kWeapon:
					m.radius = WeaponRadius(speed);
					m.pushScale = WeaponPush(speed);
					break;
				case kShield:
					m.radius = WeaponRadius(speed);
					m.pushScale = leftBlade ? WeaponPush(speed) : kShieldPush;
					break;
				default:   // creature legs
					m.radius = LegRadius(kFootRadius, actorScale);
					m.pushScale = kCreatureLegPush;
					break;
				}
				if (isBlade && AdvanceEddyStride(p.eddyStride, speed * dt, speed)) {
					m.eddySpin = SwingSide(at.x - pos.x, at.y - pos.y, vx, vy);
				}
				a_out.push_back(m);
			};

			const auto& names = HumanoidNames();
			if (mounted) {
				// Rider legs follow WindField's mount-exclusion policy (horse legs stir the fog; rider's mounted weapon still does).
				for (int part = kLeftFoot; part <= kRightCalf; ++part) t.parts[static_cast<std::size_t>(part)] = {};
				for (int i = 0; i < kCreatureLegs; ++i) t.parts[static_cast<std::size_t>(kCreatureLeg0 + i)] = {};
			} else {
				if (t.humanoid) {
					for (int part = kLeftFoot; part <= kRightCalf; ++part) {
						emit(part, root->GetObjectByName(names[static_cast<std::size_t>(part)]));
					}
				}
				for (int i = 0; i < kCreatureLegs; ++i) {
					RE::NiAVObject* leg = i < static_cast<int>(t.legNames.size()) ? root->GetObjectByName(t.legNames[static_cast<std::size_t>(i)]) : nullptr;
					emit(kCreatureLeg0 + i, leg);
				}
			}
			// Sheathed: no weapon or shield mover, and their positions are forgotten so drawing does not read as a swing.
			// SHIELD node also carries dual-wield left-hand weapons in Skyrim.
			emit(kWeapon, drawn ? weaponRoot->GetObjectByName(names[kWeapon]) : nullptr);
			emit(kShield, (leftBlade || leftShield) ? weaponRoot->GetObjectByName(names[kShield]) : nullptr);
		}
	}

	void Clear()
	{
		const std::scoped_lock lock(g_lock);
		Tracks().clear();
		g_handTracker.Clear();
		g_handLastClock = 0.0f;
	}

	void UpdatePlayerHands(RE::Actor* a_player, float a_nowSec, bool a_enabled)
	{
		const std::scoped_lock lock(g_lock);
		if (!a_enabled || !a_player || !std::isfinite(a_nowSec) || a_player->IsDisabled() || a_player->IsMarkedForDeletion()) {
			g_handTracker.Clear();
			return;
		}
		g_handLastClock = a_nowSec;
		const auto* const cam = RE::PlayerCamera::GetSingleton();
		const bool        isVR = REL::Module::IsVR();
		const bool        firstPerson = cam && cam->IsInFirstPerson();
		// Never fall back to 3rd-person pose in 1st-person (Codex 2026-12-07 review #2: poses diverge on screen).
		RE::NiAVObject* const handRoot = (firstPerson || isVR) ? a_player->Get3D(true) : a_player->Get3D(false);
		if (!handRoot) {
			g_handTracker.Clear();
			return;
		}
		bool              remapFp = false;
		HandParting::Vec3 camPos{};
		HandParting::Vec3 camFwd{};
		float             fpFov = 0.0f, worldFov = 0.0f;
		if (!isVR && firstPerson && cam && cam->cameraRoot) {
			const auto& rd2 = cam->GetRuntimeData2();
			fpFov = rd2.firstPersonFOV;
			worldFov = rd2.worldFOV;
			// Prefer NiCamera child world basis (col 0 = forward); fall back to cameraRoot col 1.
			RE::NiCamera* niCam = nullptr;
			for (const auto& ch : cam->cameraRoot->GetChildren()) {
				if (ch) {
					if (auto* c = netimmerse_cast<RE::NiCamera*>(ch.get())) {
						niCam = c;
						break;
					}
				}
			}
			if (niCam) {
				const auto& w = niCam->world;
				camPos = { w.translate.x, w.translate.y, w.translate.z };
				camFwd = { w.rotate.entry[0][0], w.rotate.entry[1][0], w.rotate.entry[2][0] };
				remapFp = true;
			} else {
				const auto& w = cam->cameraRoot->world;
				camPos = { w.translate.x, w.translate.y, w.translate.z };
				camFwd = { w.rotate.entry[0][1], w.rotate.entry[1][1], w.rotate.entry[2][1] };
				remapFp = true;
			}
		}
		auto mapPt = [&](const RE::NiPoint3& a_p) -> HandParting::Vec3 {
			HandParting::Vec3 v{ a_p.x, a_p.y, a_p.z };
			if (remapFp) v = HandParting::ReprojectFirstPersonFov(v, camPos, camFwd, fpFov, worldFov);
			return v;
		};
		const auto&       hNames = HandNames();
		const auto&       bNames = HumanoidNames();
		auto* const       state = a_player->AsActorState();
		const bool        drawn = state && state->IsWeaponDrawn();
		const auto*       rightObj = drawn ? a_player->GetEquippedObject(false) : nullptr;
		const auto*       leftObj = drawn ? a_player->GetEquippedObject(true) : nullptr;
		const bool        rightBlade = rightObj && rightObj->IsWeapon();
		const bool        leftBlade = leftObj && leftObj->IsWeapon();
		const float       actorScale = a_player->GetScale();
		const auto        buildHand = [&](int a_side) -> HandParting::HandInput {
			HandParting::HandInput out{};
			out.scale = actorScale;
			RE::NiAVObject* const hNode = handRoot->GetObjectByName(hNames[static_cast<std::size_t>(a_side)]);
			if (!hNode || !Finite3(hNode->world.translate)) return out;
			out.valid = true;
			out.hand = mapPt(hNode->world.translate);
			RE::NiAVObject* const fNode = handRoot->GetObjectByName(hNames[static_cast<std::size_t>(2 + a_side)]);
			if (fNode && Finite3(fNode->world.translate)) {
				out.hasForearm = true;
				out.forearm = mapPt(fNode->world.translate);
			}
			const bool hasBlade = (a_side == 0) ? leftBlade : rightBlade;
			if (hasBlade) {
				RE::NiAVObject* const wNode = handRoot->GetObjectByName(bNames[a_side == 0 ? kShield : kWeapon]);
				if (wNode && Finite3(wNode->world.translate)) {
					const auto&  w = wNode->world;
					const float  wScale = std::isfinite(w.scale) && w.scale > 0.0f ? std::min(w.scale, 4.0f) : 1.0f;
					RE::NiPoint3 tip = w.translate;
					if (EstimateWeaponTip(w.translate.x, w.translate.y, w.translate.z,
							w.rotate.entry[0][1], w.rotate.entry[1][1], w.rotate.entry[2][1],
							kBladeLength * wScale, tip.x, tip.y, tip.z)) {
						out.hasTip = true;
						out.tip = mapPt(tip);
					}
				}
			}
			return out;
		};
		const auto leftIn = buildHand(0);
		const auto rightIn = buildHand(1);
		g_handTracker.Update(reinterpret_cast<std::uintptr_t>(handRoot), a_nowSec, leftIn, rightIn);
	}

	int PackHandRows(float (*a_out)[2][4], int a_max)
	{
		const std::scoped_lock lock(g_lock);
		return g_handTracker.PackRows(g_handLastClock, a_out, a_max);
	}

	void Collect(RE::Actor* a_player, const std::vector<RE::Actor*>& a_nearbyActors, float a_nowSec, std::vector<BoneMover>& a_out, float a_reach)
	{
		const std::scoped_lock lock(g_lock);
		a_out.clear();
		auto& tracks = Tracks();
		if (!a_player || !std::isfinite(a_nowSec)) {
			return;
		}
		++g_call;
		const RE::NiPoint3 playerPos = a_player->GetPosition();
		const float        reach = std::isfinite(a_reach) && a_reach > 0.0f ? a_reach : kBoneReachUnits;
		CollectActor(a_player, true, playerPos, a_nowSec, reach, a_out);
		for (RE::Actor* actor : a_nearbyActors) {
			if (actor && actor != a_player) {
				CollectActor(actor, false, playerPos, a_nowSec, reach, a_out);
			}
		}
		// Forget actors not read for kForgetSeconds, and any whose time runs ahead of now (a clock reset).
		std::erase_if(tracks, [&](const auto& a_kv) {
			const float age = a_nowSec - a_kv.second.lastTime;
			return a_kv.second.lastCall != g_call && (age > kForgetSeconds || age < 0.0f);
		});
		if (tracks.size() > kMaxTracked) {
			tracks.clear();
		}
		// Sort all candidates by priority without truncating early: WindFieldBones::ApplyBoneMoversToSim filters by active
		// fog layer height first and then caps at kMaxBoneMovers, so out-of-layer upper-storey bones never crowd out floor feet.
		if (!a_out.empty()) {
			SelectTopBoneMovers(a_out, static_cast<int>(a_out.size()));
		}
	}
}
