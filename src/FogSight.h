#pragma once

// Fog sight (DESIGN-fog-sight.md, v2): an actor seen through the plugin's fog is seen in less light. Hooks the engine's
// own kModDetectionLight perk entry point call inside the detection function and, after it, multiplies the light by
// the fog's transmittance on the line between observer and target ([Gameplay] FogSight 1). [Debug] FogSightProbe 1
// logs the pairs that include the player and writes the hooked code beside the log. The outer call that leads to the
// detection function was found through powerof3's EnhancedInvisibility and PapyrusExtenderSSE (GPL-3.0).

struct ID3D11DeviceContext;
struct ID3D11Texture2D;

namespace FogSight
{
	// At SKSE load, after the trampoline is allocated; does nothing unless Settings::fogSight or fogSightProbe.
	void Install();

	// Render thread, after the columns were built: every few frames copies the column maps for the detection threads.
	// a_sigma = opacity x the weather factor (the march's FogP.x), a_worldspace = the player's worldspace form id.
	void UpdateSnapshot(ID3D11DeviceContext* a_ctx, ID3D11Texture2D* a_columns, ID3D11Texture2D* a_upper, float a_originX, float a_originY, float a_extent,
		float a_sigma, float a_steepness, std::uint32_t a_worldspace);

	// Drops the snapshot (indoors, a load, a reset): detection then sees no fog.
	void Clear();

	// One line for the self-test report.
	std::string Status();
}
