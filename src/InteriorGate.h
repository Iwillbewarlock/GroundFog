#pragma once

#include "GateRule.h"

#include <cstdint>

// [Interior] Enable (step 1a of the indoor fog, DESIGN-indoor-1a-draw.md): for the interior cell the player is in, decides
// whether fog is on and with which kind (src/GateRule.h), feeds IndoorField::TickMainThread when on, and exposes the
// settled state to FogRenderer::Draw. Read at game start: with 0 nothing here runs (no evaluation, nothing allocated).
namespace InteriorGate
{
	struct ActiveState
	{
		bool           on{ false };
		std::uint32_t  cellFormId{ 0 };
		GateRule::Kind kind{ GateRule::Kind::kDungeon };
		std::uint64_t  entryGen{ 0 };
	};

	void Latch(bool a_enable);   // Hooks::Install, at game start: keeps [Interior] Enable for the whole session
	bool Active();

	void Register();   // kDataLoaded: resolves the rule's and the kinds' keywords and the [InteriorCells] entries, logs what fails
	void Reset();      // kPreLoadGame / kNewGame / kPostLoadGame: the state is cleared by the next main-thread Tick, before any evaluation

	// The RenderWaterEffects call hook (Main_RenderPlayerView, once per frame), on the game's main thread only.
	void Tick();

	// Thread-safe snapshot of the current settled gate decision for FogRenderer::Draw.
	ActiveState Current();
}
