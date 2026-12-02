#pragma once

// [Debug] IndoorProbe (step 0 of the indoor fog, PLAN-indoor-1a.md Part A): measures interior cells and draws nothing new.
// Read at game start; with 0 nothing here runs (no event sink; the callers check IndoorProbe::Active(), the value Latch kept
// from Settings::indoorProbe). The file's empty static containers exist from DLL load (a few hundred bytes, whatever the
// value); nothing else is allocated at 0.
#include "ResidentialRule.h"

namespace IndoorDump
{
	struct Residential;
}

namespace IndoorProbe
{
	// The residential rule's signals of a cell, read the way the step-0 residential line reads them (shared with the interior
	// gate, InteriorGate.cpp). unread names the first signal that could not be read: location (a keyword array of the own or
	// the parent location), vendors (no vendor-faction index) or base (a counted reference without a base); empty when all were read.
	struct ResidentialCounts
	{
		std::size_t counted{ 0 }, deleted{ 0 }, created{ 0 }, disabled{ 0 }, noBase{ 0 }, vendorActors{ 0 }, byParent{ 0 }, bySave{ 0 }, byNone{ 0 }, routesDiffer{ 0 };
	};

	struct ResidentialRead
	{
		ResidentialRule::Signals signals;
		std::string              unread;
		ResidentialCounts        counts;
		std::size_t              kitKeys{ 0 };
	};

	ResidentialRead ReadResidentialSignals(RE::TESObjectCELL* a_cell);

	// The editor ids of a location's keywords (one without an editor id as its form id); false when the array cannot be read.
	bool ReadLocationKeywords(const RE::BGSLocation* a_loc, std::vector<std::string>& a_out);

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
