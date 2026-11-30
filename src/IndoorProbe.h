#pragma once

// [Debug] IndoorProbe (step 0 of the indoor fog, PLAN-indoor-1a.md Part A): measures interior cells and draws nothing new.
// Read at game start; with 0 nothing here runs (no event sink; the callers check IndoorProbe::Active(), the value Latch kept
// from Settings::indoorProbe). The file's empty static containers exist from DLL load (a few hundred bytes, whatever the
// value); nothing else is allocated at 0.
namespace IndoorProbe
{
	// Hooks::Install, at game start: keeps [Debug] IndoorProbe (0, 1, 2) for the whole session, so the frame hook, the draw hook
	// and the event sink always agree (a later ini reload does not half switch it; Neon review 2026-11-27).
	void Latch(int a_mode);
	bool Active();

	void Register();   // kDataLoaded: the cell-loaded event sink
	void Reset();      // kPreLoadGame / kNewGame: the per-cell state is cleared (by Tick, on the main thread), so a load is measured again

	// The RenderWaterEffects call hook (Main_RenderPlayerView, once per frame): finds the interior cell the player is in
	// and runs the timed captures (seq 0 / 1 / 2, hook deltas, track lines); only on the game's main thread.
	void Tick();

	// FogRenderer::Draw's interior return (the draw-stage hook indoors): the bound targets, viewport and ratios, once per cell
	// (a_cellId: the player's cell as the draw hook sees it).
	void AtDrawIndoors(const char* a_stage, std::uint32_t a_rawTargetIndex, std::uint32_t a_cellId);
}
