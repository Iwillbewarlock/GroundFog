// Offline check of LowSpec::Apply (src/LowSpec.h) against the shipped ini built into the DLL (DefaultIni.h):
//   every preset key exists in the shipped ini, on one line (counted in the text) and once in the preset; a full copy of
//   the shipped ini with LowSpec 1 and 2; a minimal user ini; a value the user changed is kept; a number written
//   differently counts as the shipped value; LowSpec 0 changes nothing; the two grid sizes go together (either one the
//   user's keeps both) and stay whole multiples (Settings.cpp's rule); the 0.5.0 keys (indoor StylizedMix, CliffCascade,
//   FlowNoise) are in the level-1 set.

#include "DefaultIni.h"
#include "LowSpec.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>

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

	using Map = std::map<std::string, std::string>;

	std::string Lower(std::string a_text)
	{
		for (auto& c : a_text) {
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		}
		return a_text;
	}

	std::string Trim(const std::string& a_text)
	{
		constexpr const char* kSpace = " \t\r\n";
		const auto            first = a_text.find_first_not_of(kSpace);
		if (first == std::string::npos) {
			return {};
		}
		return a_text.substr(first, a_text.find_last_not_of(kSpace) - first + 1);
	}

	// As Settings.cpp ParseText: ';' and '#' start a comment, keys "section|key" in lower case, the last line wins.
	// a_counts (optional): how many lines set each key (the map alone cannot show a key written twice).
	void Parse(const std::string& a_text, Map& a_out, std::map<std::string, int>* a_counts = nullptr)
	{
		std::istringstream in{ a_text };
		std::string        line;
		std::string        section;
		while (std::getline(in, line)) {
			if (const auto cut = line.find_first_of(";#"); cut != std::string::npos) {
				line.resize(cut);
			}
			line = Trim(line);
			if (line.empty()) {
				continue;
			}
			if (line.front() == '[' && line.back() == ']') {
				section = Lower(Trim(line.substr(1, line.size() - 2)));
				continue;
			}
			const auto eq = line.find('=');
			if (eq != std::string::npos) {
				const std::string key = section + "|" + Lower(Trim(line.substr(0, eq)));
				a_out[key] = Trim(line.substr(eq + 1));
				if (a_counts) {
					++(*a_counts)[key];
				}
			}
		}
	}

	const Map& Shipped()
	{
		static const Map shipped = [] {
			Map m;
			Parse(std::string(reinterpret_cast<const char*>(kDefaultIni), sizeof(kDefaultIni)), m);
			return m;
		}();
		return shipped;
	}

	// A value or "(none)": a missing key is reported, never thrown (the check must run to its end).
	std::string Get(const Map& a_values, const char* a_key)
	{
		const auto it = a_values.find(a_key);
		return it == a_values.end() ? std::string("(none)") : it->second;
	}

	// The shipped ini with a user's file over it, as Settings ParseFile builds it.
	Map Merged(const Map& a_shipped, const std::string& a_user)
	{
		Map m = a_shipped;
		Parse(a_user, m);
		return m;
	}

	bool GridsWhole(const Map& a_values)
	{
		const int res = std::atoi(Get(a_values, "wind|resolution").c_str());
		const int cells = std::atoi(Get(a_values, "terrain|heightresolution").c_str()) - 1;
		return cells > 0 && res % cells == 0 && res % 8 == 0;
	}
}

// For WindSimCheck's low-spec check: a shipped ini value ("section|key"), and a preset's value at a level ("" if none),
// so that check follows the preset instead of copies of its numbers (reviewer 2026-11-27).
std::string LowSpecShippedValue(const char* a_key)
{
	return Get(Shipped(), a_key);
}

std::string LowSpecPresetValue(const char* a_key, int a_level)
{
	for (const auto& e : LowSpec::kEntries) {
		if (e.level <= a_level && std::string(e.key) == a_key) {
			return e.value;
		}
	}
	return {};
}

int RunLowSpecChecks()
{
	const std::string          shippedText(reinterpret_cast<const char*>(kDefaultIni), sizeof(kDefaultIni));
	Map                        shipped;
	std::map<std::string, int> lines;
	Parse(shippedText, shipped, &lines);
	{
		// "once" in both: no preset key written twice in the shipped ini (the parse keeps only the last), none twice in the preset
		std::string           missing;
		std::string           twice;
		std::set<std::string> seen;
		for (const auto& e : LowSpec::kEntries) {
			if (!shipped.contains(e.key)) {
				missing += std::string(e.key) + " ";
			} else if (lines[e.key] > 1) {
				twice += std::string(e.key) + " (ini x" + std::to_string(lines[e.key]) + ") ";
			}
			if (!seen.insert(e.key).second) {
				twice += std::string(e.key) + " (preset) ";
			}
		}
		Check(missing.empty() && twice.empty() && Get(shipped, "general|lowspec") == "0" && lines["general|lowspec"] == 1,
			"low-spec: every preset key is in the shipped ini, once; LowSpec 0 there, once",
			"missing: [" + missing + "] twice: [" + twice + "] of " + std::to_string(std::size(LowSpec::kEntries)) + "; LowSpec " + Get(shipped, "general|lowspec") +
				" on " + std::to_string(lines["general|lowspec"]) + " line(s)");
	}
	{
		// A user's GroundFog.ini that is a full copy of the shipped one: every level-1 entry is set, the far fog stays.
		Map        v = Merged(shipped, shippedText);
		const auto r = LowSpec::Apply(v, shipped, 1);
		int        level1 = 0;
		bool       allSet = true;
		for (const auto& e : LowSpec::kEntries) {
			if (e.level == 1) {
				++level1;
				allSet = allSet && Get(v, e.key) == e.value;
			}
		}
		Check(allSet && r.kept.empty() && static_cast<int>(r.applied.size()) == level1 && Get(v, "farfog|enable") == Get(shipped, "farfog|enable") && GridsWhole(v),
			"low-spec 1 over a full copy of the shipped ini", std::to_string(r.applied.size()) + " set of " + std::to_string(level1) + ", far fog " + Get(v, "farfog|enable") +
				", grids " + Get(v, "wind|resolution") + " / " + Get(v, "terrain|heightresolution"));
	}
	{
		Map        v = Merged(shipped, shippedText);
		const auto r = LowSpec::Apply(v, shipped, 2);
		Check(Get(v, "farfog|enable") == "0" && Get(v, "farfog|pools") == "0" && r.applied.size() == std::size(LowSpec::kEntries), "low-spec 2 also turns the far fog off",
			"far fog " + Get(v, "farfog|enable") + ", far pools " + Get(v, "farfog|pools") + ", " + std::to_string(r.applied.size()) + " set");
	}
	{
		// A minimal user ini (only the switch): the shipped values underneath are replaced all the same.
		Map        v = Merged(shipped, "[General]\nLowSpec = 1\n");
		const auto r = LowSpec::Apply(v, shipped, 1);
		Check(Get(v, "render|raymarchsteps") == "18" && Get(v, "wind|singlestepfps") == "20" && r.kept.empty(), "low-spec 1 with a minimal user ini",
			"steps " + Get(v, "render|raymarchsteps") + ", one step down to " + Get(v, "wind|singlestepfps") + " fps");
	}
	{
		// 0.5.0 keys (18 entries: 17 at level 1, far fog at level 2): the indoor StylizedMix split from [Render], CliffCascade
		// and FlowNoise 0 (their compute passes and march reads off) are set at level 1 under a minimal user ini, and a preset
		// that moves CliffCascade off the shipped value (2. Realistic Nature 0.90) keeps it.
		constexpr const char* kNew[] = { "interior|stylizedmix", "wind|cliffcascade", "render|flownoise" };
		int                   level1 = 0;
		for (const auto& e : LowSpec::kEntries) {
			level1 += e.level == 1 ? 1 : 0;
		}
		Map         v = Merged(shipped, "[General]\nLowSpec = 1\n");
		const auto  r = LowSpec::Apply(v, shipped, 1);
		bool        allZero = true;
		std::string got;
		for (const auto* k : kNew) {
			allZero = allZero && LowSpecPresetValue(k, 1) == "0" && LowSpecPresetValue(k, 0).empty() && Get(v, k) == "0";
			got += std::string(k) + "=" + Get(v, k) + " ";
		}
		Map        nature = Merged(shipped, shippedText + "\n[Wind]\nCliffCascade = 0.90\n");
		const auto rn = LowSpec::Apply(nature, shipped, 1);
		Check(std::size(LowSpec::kEntries) == 18 && level1 == 17 && allZero && r.kept.empty() && Get(nature, "wind|cliffcascade") == "0.90" && rn.kept.size() == 1,
			"low-spec 0.5.0 keys: indoor stylized mix, cliff cascade and swirl flow off at level 1",
			std::to_string(std::size(LowSpec::kEntries)) + " entries (" + std::to_string(level1) + " at level 1); " + got + "; after a 0.90 CliffCascade " +
				Get(nature, "wind|cliffcascade") + " (kept " + std::to_string(rn.kept.size()) + ")");
	}
	{
		// A value the user changed is theirs; a number written differently (0.50 for 0.5) is still the shipped value.
		Map        v = Merged(shipped, shippedText + "\n[Render]\nRaymarchSteps = 30\nRaymarchScale = 0.50\n");
		const auto r = LowSpec::Apply(v, shipped, 1);
		Check(Get(v, "render|raymarchsteps") == "30" && Get(v, "render|raymarchscale") == "0.375" && r.kept.size() == 1, "low-spec keeps a changed value, takes a re-written shipped one",
			"steps " + Get(v, "render|raymarchsteps") + " (kept " + std::to_string(r.kept.size()) + "), scale " + Get(v, "render|raymarchscale"));
	}
	{
		Map        v = Merged(shipped, shippedText);
		const Map  before = v;
		const auto r = LowSpec::Apply(v, shipped, 0);
		Check(v == before && r.applied.empty() && r.kept.empty(), "low-spec 0 changes nothing", std::to_string(r.applied.size()) + " set");
	}
	{
		// One grid size the user's own: both stay (the preset's HeightResolution alone would round the user's Resolution 320
		// up to 384 in Settings.cpp), the rest of the preset still applies.
		Map        v = Merged(shipped, shippedText + "\n[Wind]\nResolution = 320\n");
		const auto r = LowSpec::Apply(v, shipped, 1);
		Check(Get(v, "wind|resolution") == "320" && Get(v, "terrain|heightresolution") == Get(shipped, "terrain|heightresolution") && r.kept.size() == 2 &&
				  Get(v, "render|raymarchsteps") == "18",
			"low-spec keeps both grid sizes when one is the user's", "Resolution " + Get(v, "wind|resolution") + ", HeightResolution " + Get(v, "terrain|heightresolution") +
				", kept " + std::to_string(r.kept.size()) + ", steps " + Get(v, "render|raymarchsteps"));
	}
	{
		// The other one the user's (HeightResolution 97): both stay as well.
		Map        v = Merged(shipped, shippedText + "\n[Terrain]\nHeightResolution = 97\n");
		const auto r = LowSpec::Apply(v, shipped, 1);
		Check(Get(v, "terrain|heightresolution") == "97" && Get(v, "wind|resolution") == Get(shipped, "wind|resolution") && r.kept.size() == 2 &&
				  Get(v, "render|raymarchsteps") == "18",
			"low-spec keeps both grid sizes when the height grid is the user's", "Resolution " + Get(v, "wind|resolution") + ", HeightResolution " +
				Get(v, "terrain|heightresolution") + ", kept " + std::to_string(r.kept.size()) + ", steps " + Get(v, "render|raymarchsteps"));
	}
	return g_fail;
}
