#pragma once

// [General] LowSpec (0.4.1): one switch for slow PCs, also on the settings page (Menu.cpp, Quality). A preset value
// replaces a setting only where the user's ini leaves it at the shipped value: GroundFog.ini is a copy of the shipped
// file, so every key is written there, and "the key is present" would make the switch do nothing (GPT and Neon plan
// reviews 2026-11-27). A value the user changed keeps theirs; to keep a shipped value with the switch on, set LowSpec 0
// and tune the keys one by one. Pure (no game or SKSE headers): the offline check runs it (tools/offline/LowSpecCheck.cpp).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace LowSpec
{
	struct Entry
	{
		const char* key;          // "section|key" in lower case, as Settings stores the ini
		const char* value;
		int         level;        // the lowest LowSpec level that sets it
		bool        grid{ false };   // one of the two grid sizes: set both or neither (see Apply)
	};

	// Level 1: the costs that grow on a slow GPU, the least visible first (OPTIMIZE-2026-11-27.md, weak-PC ladder);
	// [Wind] Resolution and [Terrain] HeightResolution change together (256 = 2 x (129 - 1): whole wind texels per
	// height cell, Settings.cpp). Level 2 adds the far fog: in an open view it is the largest share of the
	// full-resolution composite (CHANGELOG cost section: far layer 0.13 and far pools 0.09 of 0.31 ms).
	// 0.5.0: [Interior] StylizedMix (the indoor copy split from [Render] StylizedMix), [Wind] CliffCascade 0 (no
	// CSCascadeMap/CSCascadeStep/CSCascadeSmooth and no cascade read in the march) and [Render] FlowNoise 0 (no 2-pass
	// MacCormack Carry and no CarryCols read; WindSim.cpp runs Carry only while FlowNoise is on).
	inline constexpr Entry kEntries[] = {
		{ "render|raymarchsteps", "18", 1 },
		{ "render|raymarchscale", "0.375", 1 },
		{ "render|edgetolerance", "0.15", 1 },
		{ "wind|pressureiterations", "8", 1 },
		{ "wind|resolution", "256", 1, true },
		{ "terrain|heightresolution", "129", 1, true },
		{ "render|locallights", "8", 1 },
		{ "farfog|pools", "0", 1 },
		{ "wind|singlestepfps", "20", 1 },
		{ "render|finedetail", "0", 1 },
		{ "render|domainwarp", "0", 1 },
		{ "render|handparting", "0", 1 },
		{ "render|stylizedmix", "0", 1 },
		{ "interior|wispstrength", "0", 1 },
		{ "interior|stylizedmix", "0", 1 },
		{ "wind|cliffcascade", "0", 1 },
		{ "render|flownoise", "0", 1 },
		{ "farfog|enable", "0", 2 },
	};

	struct Result
	{
		std::vector<std::string> applied;   // "key old -> new"
		std::vector<std::string> kept;      // "key = user value (shipped x)"
	};

	// The same number however it is written (0.5 and 0.50), else the same text.
	inline bool Same(const std::string& a_a, const std::string& a_b)
	{
		char*        endA = nullptr;
		char*        endB = nullptr;
		const double a = std::strtod(a_a.c_str(), &endA);
		const double b = std::strtod(a_b.c_str(), &endB);
		if (endA != a_a.c_str() && *endA == '\0' && endB != a_b.c_str() && *endB == '\0') {
			return std::fabs(a - b) <= 1e-6 * std::max(1.0, std::fabs(b));
		}
		return a_a == a_b;
	}

	// The value a_values holds for a_key, or the shipped one when it holds none.
	inline bool AtShipped(const std::map<std::string, std::string>& a_values, const std::map<std::string, std::string>& a_shipped, const char* a_key)
	{
		const auto shipped = a_shipped.find(a_key);
		if (shipped == a_shipped.end()) {
			return false;
		}
		const auto it = a_values.find(a_key);
		return Same(it != a_values.end() ? it->second : shipped->second, shipped->second);
	}

	// a_values: the shipped ini with the user's file over it (Settings ParseFile); a_shipped: the shipped ini alone.
	// A preset key the shipped ini lacks is left alone (the offline check makes sure there is none). The two grid sizes
	// go together: with only one of them the user's, the other one alone would make Settings.cpp round the wind grid to
	// whole texels per height cell, which can raise it (the user's Resolution 320 with HeightResolution 129 gives 384;
	// Neon review 2026-11-27), so then both stay as they are.
	inline Result Apply(std::map<std::string, std::string>& a_values, const std::map<std::string, std::string>& a_shipped, int a_level)
	{
		Result r;
		if (a_level <= 0) {
			return r;
		}
		bool gridsShipped = true;
		for (const auto& e : kEntries) {
			if (e.grid && e.level <= a_level) {
				gridsShipped = gridsShipped && AtShipped(a_values, a_shipped, e.key);
			}
		}
		for (const auto& e : kEntries) {
			if (e.level > a_level) {
				continue;
			}
			const auto shipped = a_shipped.find(e.key);
			if (shipped == a_shipped.end()) {
				continue;
			}
			auto       it = a_values.find(e.key);
			const auto current = it != a_values.end() ? it->second : shipped->second;
			if (Same(current, shipped->second) && (!e.grid || gridsShipped)) {
				r.applied.push_back(std::string(e.key) + " " + current + " -> " + e.value);
				a_values[e.key] = e.value;
			} else {
				r.kept.push_back(std::string(e.key) + " = " + current + " (shipped " + shipped->second + (e.grid && !gridsShipped ? "; grid sizes kept together" : "") + ")");
			}
		}
		return r;
	}
}
