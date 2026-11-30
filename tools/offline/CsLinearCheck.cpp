// Offline check of CsLinearRules::Decide (src/CsLinearRules.h): whether Community Shaders lights the scene in linear
// colour, from CS's settings texts, the strings and version of the CS DLL, the feature ini files and the Effects 11
// preset on disk. Small synthetic files shaped like the real ones (SettingsUser.json of Bottled Shaders 2.0.3 and of
// CS 1.9, SettingsDefault.json of CS 1.9). Every expectation is written out by hand from the upstream code named in
// CsLinearRules.h, not taken from the rule.

#include "CsLinearRules.h"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
	int g_fail = 0;

	using CsLinearRules::DllStrings;
	using CsLinearRules::File;
	using CsLinearRules::Input;
	using CsLinearRules::Rule;

	// CS 1.9's SettingsDefault.json, the parts the rules read: Linear Lighting off, Post Processing disabled at boot.
	const std::string kDefault19 = R"({
  "Disable at Boot": {
    "PostProcessing": true,
    "Skin": true
  },
  "General": {
    "Enable Async": true,
    "Enable Shaders": true
  },
  "Linear Lighting": {
    "enableACEScg": 0,
    "enableLinearLighting": 0
  },
  "Version": "1-9-0-0"
})";

	// SettingsUser.json as Bottled Shaders 2.0.3 writes it: every feature in the boot list (false), no saved
	// post-processing mode, a Linear Lighting section with no enableLinearLighting, an empty preset pack.
	std::string Bottled(const std::string& a_boot = R"("Effects11": false, "LinearLighting": false, "PostProcessing": false)",
		const std::string& a_general = R"("Enable Async": true, "Enable Shaders": true, "Language": "en")",
		const std::string& a_linear = R"("ambientMult": 1.25)",
		const std::string& a_presets = R"("activePackId": "", "baselinePackIds": [])",
		const std::string& a_before = "")
	{
		return "{\n" + a_before + " \"Disable at Boot\": {\n  " + a_boot + "\n },\n \"Favorites\": {},\n \"General\": {\n  " + a_general +
		       "\n },\n \"Linear Lighting\": {\n  " + a_linear + "\n },\n \"Presets\": {\n  " + a_presets + "\n },\n \"Version\": \"2-0-0-0\"\n}\n";
	}

	// SettingsUser.json as CS 1.9 writes it: the whole Linear Lighting struct, no post-processing mode.
	std::string Cs19User(const std::string& a_enable, const std::string& a_boot = R"("LinearLighting": false)")
	{
		return "{\n \"Disable at Boot\": {\n  " + a_boot + "\n },\n \"General\": {\n  \"Enable Async\": true\n },\n \"Linear Lighting\": {\n  " +
		       "\"enableACEScg\": 0,\n  \"enableLinearLighting\": " + a_enable + ",\n  \"lightGamma\": 1.8\n },\n \"Version\": \"1-9-0-0\"\n}\n";
	}

	Input V2(const std::string& a_user, const std::string& a_default = kDefault19)
	{
		Input in;
		in.user = a_user;
		in.def = a_default;
		in.versionMajor = 2;
		in.versionText = "2.0.0.0";
		in.postProcessingIni = File::kPresent;
		in.linearLightingIni = File::kPresent;
		in.effects11Ini = File::kPresent;
		return in;
	}

	Input V19(const std::string& a_user, const std::string& a_default = kDefault19)
	{
		Input in = V2(a_user, a_default);
		in.versionMajor = 1;
		in.versionText = "1.9.0.0";
		return in;
	}

	Input Unknown(const std::string& a_user, const std::string& a_default = kDefault19)
	{
		Input in = V2(a_user, a_default);
		in.versionMajor = -1;
		in.versionText = "unknown";
		in.postProcessingIni = File::kUnknown;
		in.linearLightingIni = File::kUnknown;
		in.effects11Ini = File::kUnknown;
		return in;
	}

	// What the DLL search found: kMode / kSwitch / both / neither.
	DllStrings Strings(bool a_mode, bool a_switch)
	{
		DllStrings s;
		s.searched = true;
		s.mode = a_mode;
		s.linearSwitch = a_switch;
		return s;
	}
	const DllStrings kModeOnly = Strings(true, false);     // CS dev after #3212 (no useWithEffects11)
	const DllStrings kSwitchOnly = Strings(false, true);   // CS up to 1.9.1, Open Shaders
	const DllStrings kBoth = Strings(true, true);          // CS dev 2026-10-19 until #3212
	const DllStrings kNeither = Strings(false, false);
	const DllStrings kBottledDll = [] {                   // Bottled 2.0.3: the mode and its own useWithEffects11
		DllStrings s = Strings(true, false);
		s.withEffects11 = true;
		return s;
	}();

	// A DLL of the given version holding a_strings (feature inis present, Effects 11 preset unknown).
	Input Dll(const std::string& a_user, const DllStrings& a_strings, int a_major, const char* a_version, const std::string& a_default = kDefault19)
	{
		Input in = V2(a_user, a_default);
		in.dllStrings = a_strings;
		in.versionMajor = a_major;
		in.versionText = a_version;
		return in;
	}

	// Bottled Shaders 2.0.3's DLL, version 2.0.0.0.
	Input B2(const std::string& a_user)
	{
		return Dll(a_user, kBottledDll, 2, "2.0.0.0");
	}

	Input Preset(const std::string& a_user, File a_preset)
	{
		Input in = B2(a_user);
		in.effects11Preset = a_preset;
		return in;
	}

	// a_assumed: a piece the result's assumption must contain, or "" for no assumption at all.
	void Expect(const char* a_name, const Input& a_in, bool a_on, Rule a_rule, const char* a_assumed, const char* a_reason = "")
	{
		const auto r = CsLinearRules::Decide(a_in);
		const bool assumedOk = *a_assumed ? r.assumed.find(a_assumed) != std::string::npos : r.assumed.empty();
		const bool reasonOk = r.reason.find(a_reason) != std::string::npos;
		const bool ok = r.on == a_on && r.rule == a_rule && assumedOk && reasonOk;
		const auto text = [](bool a_v, Rule a_r) { return std::string(a_v ? "on" : "off") + (a_r == Rule::kNew ? ", new rule" : a_r == Rule::kMiddle ? ", middle rule" : ", old rule"); };
		std::printf("%s Linear Lighting: %s : expected %s%s%s%s%s, got %s (%s%s%s)\n", ok ? "PASS" : "FAIL", a_name, text(a_on, a_rule).c_str(),
			*a_assumed ? ", assumed '" : ", nothing assumed", a_assumed, *a_assumed ? "'" : "", *a_reason ? (std::string(", reason has '") + a_reason + "'").c_str() : "",
			text(r.on, r.rule).c_str(), r.reason.c_str(), r.assumed.empty() ? "" : "; assumed: ", r.assumed.c_str());
		if (!ok) {
			++g_fail;
		}
	}

	// A check on one helper of the rule; a_got says what came out.
	void ExpectTrue(const char* a_name, bool a_ok, const std::string& a_got)
	{
		std::printf("%s Linear Lighting: %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_got.c_str());
		if (!a_ok) {
			++g_fail;
		}
	}

	const char* FileName(File a_file)
	{
		return a_file == File::kPresent ? "present" : a_file == File::kMissing ? "missing" : "unknown";
	}
}

int RunCsLinearChecks()
{
	const Rule kOld = Rule::kOld;
	const Rule kNew = Rule::kNew;

	// The bug (first line, the revert check turns it to FAIL): Bottled 2.0.3 as installed, no mode saved, Post
	// Processing loaded, a stale CS 1.9 SettingsDefault.json beside it. Bottled picks PostProcessing (ResolveDefaultMode).
	Expect("Bottled 2.0.3 file, no mode saved, CS 2.0.0.0", V2(Bottled()), true, kNew, "mode not saved: no compiled Effects 11 preset",
		"mode PostProcessing (not saved); CS 2.0.0.0");

	// Old rule: CS 1.9 reads as before (a user section replaces the default section; missing key = struct default off).
	Expect("CS 1.9 user file with enableLinearLighting 1", V19(Cs19User("1")), true, kOld, "", "enableLinearLighting on; CS 1.9.0.0");
	Expect("CS 1.9 default file only (enableLinearLighting 0)", V19(""), false, kOld, "");
	Expect("CS 1.9 user 0 over default 1", V19(Cs19User("0"), R"({"Linear Lighting": {"enableLinearLighting": 1}})"), false, kOld, "");
	Expect("CS 1.9 no user section, default 1", V19(R"({"General": {"Enable Async": true}})", R"({"Linear Lighting": {"enableLinearLighting": 1}})"),
		true, kOld, "");
	Expect("CS 1.9 user section without the key, default 1 (struct default off)",
		V19(R"({"Linear Lighting": {"lightGamma": 1.8}})", R"({"Linear Lighting": {"enableLinearLighting": 1}})"), false, kOld, "");
	Expect("CS 1.9 user 1 but disabled at boot", V19(Cs19User("1", R"("LinearLighting": true)")), false, kOld, "", "disabled at boot");
	Expect("CS 1.9 boot list as a number 1: CS ignores the number, the old rule keeps the pre-0.4.1 answer (off)",
		V19(Cs19User("1", R"("LinearLighting": 1)")), false, kOld, "");
	Expect("CS 1.9 with a stray post-processing mode stays old", V19(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing")")),
		false, kOld, "");
	Expect("CS 1.9 both files missing", V19("", ""), false, kOld, "", "not readable");

	// New rule: the mode.
	Expect("saved Vanilla", V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Vanilla")")), false, kNew, "", "saved Vanilla");
	Expect("saved PostProcessing", V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing")")), true, kNew, "");
	Expect("Bottled, saved Effects11, useWithEffects11 false", B2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")", R"("useWithEffects11": false)")),
		false, kNew, "Effects 11 has a compiled preset", "useWithEffects11 off");
	Expect("Bottled, saved Effects11, useWithEffects11 true", B2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")", R"("useWithEffects11": true)")),
		true, kNew, "Effects 11 has a compiled preset", "useWithEffects11 on");
	Expect("CS dev (no useWithEffects11 in the DLL), saved Effects11, no key", Dll(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")"),
		kModeOnly, 2, "2.0.0.0"), false, kNew, "Effects 11 has a compiled preset", "this build has no useWithEffects11");
	// CS dev reads the file Bottled wrote and drops the key (LinearLighting.cpp LoadSettings); read, it would turn it on.
	Expect("CS dev (no useWithEffects11 in the DLL), saved Effects11, a leftover useWithEffects11 true from Bottled: off",
		Dll(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")", R"("useWithEffects11": true)"), kModeOnly, 2, "2.0.0.0"), false, kNew,
		"Effects 11 has a compiled preset", "Effects 11 active (this build has no useWithEffects11)");
	Expect("DLL not searched, saved Effects11, useWithEffects11 true: not applied, off, and said",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")", R"("useWithEffects11": true)")), false, kNew,
		"DLL not searched: useWithEffects11 applied only for a DLL that holds it", "useWithEffects11 on in the file, not applied");
	Expect("Bottled, saved Effects11 with useWithEffects11, Post Processing disabled at boot",
		B2(Bottled(R"("LinearLighting": false, "PostProcessing": true)", R"("Post Processing Mode": "Effects11")", R"("useWithEffects11": true)")), true, kNew,
		"Effects 11 has a compiled preset");
	Expect("mode written in lower case counts as not saved", V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "vanilla")")), true, kNew,
		"mode not saved");
	Expect("mode not a string counts as not saved", V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": 0)")), true, kNew, "mode not saved");

	// New rule: a saved mode whose pipeline cannot run falls back to the default (ApplyPending).
	Expect("saved PostProcessing, Post Processing disabled at boot",
		V2(Bottled(R"("LinearLighting": false, "PostProcessing": true)", R"("Post Processing Mode": "PostProcessing")")), false, kNew,
		"PostProcessing cannot run: no compiled Effects 11 preset");
	Expect("saved Effects11, Effects 11 disabled at boot",
		V2(Bottled(R"("Effects11": true, "LinearLighting": false, "PostProcessing": false)", R"("Post Processing Mode": "Effects11")")), true, kNew, "",
		"cannot run (Effects 11 not loaded): PostProcessing");
	{
		Input in = V2(Bottled());
		in.postProcessingIni = File::kMissing;
		Expect("no mode saved, PostProcessing.ini missing", in, false, kNew, "mode not saved", "mode Vanilla (not saved)");
	}

	// New rule: the boot list and the feature itself.
	Expect("Linear Lighting disabled at boot", V2(Bottled(R"("LinearLighting": true, "PostProcessing": false)")), false, kNew, "", "disabled at boot");
	Expect("boot list value 1 is not a boolean, CS ignores it", V2(Bottled(R"("LinearLighting": 1, "PostProcessing": false)")), true, kNew, "mode not saved");
	{
		Input in = V2(Bottled());
		in.linearLightingIni = File::kMissing;
		Expect("LinearLighting.ini missing", in, false, kNew, "", "LinearLighting.ini missing");
	}
	Expect("stale enableLinearLighting 0 (dropped by CS's first save) is ignored by a DLL with the mode only",
		Dll(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("enableLinearLighting": 0, "ambientMult": 1.25)"), kModeOnly, 2, "2.0.0.0"),
		true, kNew, "mode not saved", "by the DLL's strings");

	// New rule: a preset pack's pipeline.
	Expect("pack pipeline Vanilla, no mode saved", V2(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("ambientMult": 1.25)",
														  R"("activePackId": "pack1", "pipeline": "Vanilla", "pipelineRevision": 3)")),
		false, kNew, "", "preset pack Vanilla");
	Expect("saved PostProcessing at the pack's revision stands",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing", "Post Processing Mode Pack Revision": 3)", R"("ambientMult": 1.25)",
			R"("activePackId": "pack1", "pipeline": "Vanilla", "pipelineRevision": 3)")),
		true, kNew, "", "saved PostProcessing");
	Expect("pack applied after the save wins",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing", "Post Processing Mode Pack Revision": 2)", R"("ambientMult": 1.25)",
			R"("activePackId": "pack1", "pipeline": "Vanilla", "pipelineRevision": 3)")),
		false, kNew, "", "preset pack Vanilla");

	// New rule: no usable SettingsUser.json means CS's code defaults (CS reads no SettingsDefault.json).
	Expect("no SettingsUser.json, CS 2.0.0.0", V2(""), true, kNew, "no SettingsUser.json: CS defaults");
	// Both files hold a saved Vanilla: read, they would give off.
	{
		const std::string vanilla = Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Vanilla")");
		Expect("cut-off SettingsUser.json (saved Vanilla, last brace gone) is not read, CS 2.0.0.0", V2(vanilla.substr(0, vanilla.rfind('}'))), true, kNew,
			"is not one JSON object", "mode PostProcessing (not saved)");
		Expect("SettingsUser.json with text after the object (saved Vanilla) is not read", V2(vanilla + "x"), true, kNew, "is not one JSON object",
			"mode PostProcessing (not saved)");
	}

	// The scan takes keys of the outer object only: read, the nested General would turn it on.
	Expect("a nested General with the section names does not mislead",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Vanilla")", R"("ambientMult": 1.25)", R"("activePackId": "")",
			R"( "Advanced": {"General": {"Post Processing Mode": "PostProcessing"}, "note": "Linear Lighting"}, "Effects11": {"Linear Lighting": {"useWithEffects11": true}},)")),
		false, kNew, "", "saved Vanilla");
	// Saved Effects11: read, either decoy (the nested General, or the nested Linear Lighting that a first-match scan
	// reaches through the string value) would turn it on.
	Expect("saved Effects11: nested sections and a string value with the section names do not mislead",
		B2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")", R"("useWithEffects11": false)", R"("activePackId": "")",
			R"( "Advanced": {"General": {"Post Processing Mode": "PostProcessing"}, "note": "Linear Lighting"}, "Effects11": {"Linear Lighting": {"useWithEffects11": true}},)")),
		false, kNew, "Effects 11 has a compiled preset", "saved Effects11, useWithEffects11 off");

	// Version unknown: the file shows which build wrote it.
	Expect("version unknown, mode saved -> new rule", Unknown(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing")")), true, kNew, "",
		"CS version unknown, SettingsUser has a post-processing mode");
	Expect("version unknown, Linear Lighting without the key -> new rule", Unknown(Bottled()), true, kNew, "mode not saved",
		"Linear Lighting has no enableLinearLighting");
	Expect("version unknown, CS 1.9 file with the key 0 -> old rule", Unknown(Cs19User("0")), false, kOld, "", "CS version unknown");
	Expect("version unknown, CS 1.9 file with the key 1 -> old rule", Unknown(Cs19User("1")), true, kOld, "");
	Expect("version unknown, both files missing -> old rule", Unknown("", ""), false, kOld, "", "not readable");

	// ---- which rule: the DLL's strings decide, whatever the version (Open Shaders 2.13-2.19 has the switch only;
	// CS dev 1.9.0.0, 1.10.0-rc.1 and 2.0.0-rc.1 have both) ----
	Expect("DLL with the mode only, version 1.9.0.0: new rule", Dll(Bottled(), kModeOnly, 1, "1.9.0.0"), true, kNew, "mode not saved",
		"CS 1.9.0.0, by the DLL's strings");
	Expect("DLL with the mode only, version 2.0.0.0: new rule", Dll(Bottled(), kModeOnly, 2, "2.0.0.0"), true, kNew, "mode not saved",
		"CS 2.0.0.0, by the DLL's strings");
	Expect("DLL with the mode only, version 2.19.0.0: new rule", Dll(Bottled(), kModeOnly, 2, "2.19.0.0"), true, kNew, "mode not saved",
		"CS 2.19.0.0, by the DLL's strings");
	Expect("DLL with the switch only (Open Shaders), version 2.19.0.0, switch 0: old rule, off", Dll(Cs19User("0"), kSwitchOnly, 2, "2.19.0.0"), false, kOld,
		"", "enableLinearLighting off; CS 2.19.0.0, by the DLL's strings");
	Expect("DLL with the switch only (Open Shaders), version 2.19.0.0, switch 1, Post Processing disabled at boot: old rule, on",
		Dll(Cs19User("1", R"("LinearLighting": false, "PostProcessing": true)"), kSwitchOnly, 2, "2.19.0.0"), true, kOld, "", "by the DLL's strings");
	Expect("DLL with the switch only, version 2.0.0.0, switch 0: old rule, off", Dll(Cs19User("0"), kSwitchOnly, 2, "2.0.0.0"), false, kOld, "",
		"by the DLL's strings");
	Expect("DLL with the switch only, version 1.9.0.0, switch 1: old rule, on", Dll(Cs19User("1"), kSwitchOnly, 1, "1.9.0.0"), true, kOld, "",
		"enableLinearLighting on; CS 1.9.0.0, by the DLL's strings");
	Expect("DLL with both strings, version 1.9.0.0 (CS dev 10-19), switch not saved: middle rule, on", Dll(Bottled(), kBoth, 1, "1.9.0.0"), true,
		Rule::kMiddle, "middle-generation rule from source", "enableLinearLighting not saved (default on); CS 1.9.0.0, by the DLL's strings");
	Expect("DLL with both strings, version 2.0.0.0 (2.0.0-rc.1), switch 0: middle rule, off",
		Dll(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("enableLinearLighting": 0, "ambientMult": 1.25)"), kBoth, 2, "2.0.0.0"), false,
		Rule::kMiddle, "middle-generation rule from source", "enableLinearLighting off");
	Expect("DLL with both strings, version 2.19.0.0: middle rule", Dll(Bottled(), kBoth, 2, "2.19.0.0"), true, Rule::kMiddle,
		"middle-generation rule from source", "by the DLL's strings");
	Expect("DLL with neither string, version 2.0.0.0: by version, new rule", Dll(Bottled(), kNeither, 2, "2.0.0.0"), true, kNew, "mode not saved",
		"CS 2.0.0.0, by version (neither string found in the DLL)");
	Expect("DLL with neither string, version 2.19.0.0: by version, new rule", Dll(Bottled(), kNeither, 2, "2.19.0.0"), true, kNew, "mode not saved",
		"CS 2.19.0.0, by version (neither string found in the DLL)");
	Expect("DLL with neither string, version 1.9.0.0: by version, old rule", Dll(Cs19User("1"), kNeither, 1, "1.9.0.0"), true, kOld, "",
		"CS 1.9.0.0, by version (neither string found in the DLL)");
	Expect("DLL with neither string, version unknown, mode saved: by the settings file, new rule",
		Dll(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing")"), kNeither, -1, "unknown"), true, kNew, "",
		"CS version unknown, SettingsUser has a post-processing mode, by the settings file (neither string found in the DLL)");
	Expect("DLL not searched, version unknown, CS 1.9 file with the key 0: old rule", Unknown(Cs19User("0")), false, kOld, "",
		"CS version unknown (DLL not searched)");
	{
		DllStrings none;
		DllStrings s;
		CsLinearRules::SearchDllBytes("abcPost Processing Modexyz", s);
		const bool modeFound = s.searched && s.mode && !s.linearSwitch;
		CsLinearRules::SearchDllBytes("..enableLinearLighting", s);   // a second range; the string ends the range
		const bool bothFound = s.mode && s.linearSwitch;
		CsLinearRules::SearchDllBytes("Post Processing Mod", none);   // cut short: not found
		CsLinearRules::SearchDllBytes(std::string_view("enableLinear\0Lighting", 21), none);
		CsLinearRules::SearchDllBytes("useWithEffects1", none);
		const bool noneFound = none.searched && !none.mode && !none.linearSwitch && !none.withEffects11;
		const bool withBefore = s.withEffects11;
		CsLinearRules::SearchDllBytes("struct{useWithEffects11}", s);
		const bool withFound = !withBefore && s.withEffects11;
		ExpectTrue("the DLL search finds each string (useWithEffects11 too) in its range, at a range's end, across ranges, and not a cut or broken one",
			modeFound && bothFound && noneFound && withFound,
			std::string("mode only ") + (modeFound ? "ok" : "wrong") + ", both " + (bothFound ? "ok" : "wrong") + ", none " + (noneFound ? "ok" : "wrong") +
				", useWithEffects11 " + (withFound ? "ok" : "wrong"));
	}

	// ---- the middle rule (CS dev b06e94985 and a03587448, LinearLighting.cpp Reset, IsLinearLightingActive
	// :129-131, LoadSettings :112-113): switch (default on) and Post Processing loaded and the mode not Vanilla ----
	{
		const auto middle = [](const std::string& a_user) { return Dll(a_user, kBoth, 1, "1.9.0.0"); };
		Expect("middle rule: switch 1 but saved Vanilla: off",
			middle(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Vanilla")", R"("enableLinearLighting": 1)")), false, Rule::kMiddle,
			"middle-generation rule from source", "saved Vanilla, enableLinearLighting on");
		Expect("middle rule: switch not saved, Post Processing disabled at boot: off",
			middle(Bottled(R"("LinearLighting": false, "PostProcessing": true)")), false, Rule::kMiddle, "middle-generation rule from source",
			"mode Vanilla (not saved)");
		Expect("middle rule: saved Effects11, switch 1, useWithEffects11 true: off (Effects 11 active)",
			middle(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")", R"("enableLinearLighting": 1, "useWithEffects11": true)")),
			false, Rule::kMiddle, "Effects 11 has a compiled preset", "Effects 11 active (kept off)");
		Expect("middle rule: switch saved as false: off", middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("enableLinearLighting": false)")),
			false, Rule::kMiddle, "middle-generation rule from source", "enableLinearLighting off");
		Expect("middle rule: legacy mode 1 and no switch: on", middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("mode": 1)")), true,
			Rule::kMiddle, "middle-generation rule from source", "legacy mode 1 (on)");
		Expect("middle rule: legacy mode 0 and no switch: off", middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("mode": 0)")), false,
			Rule::kMiddle, "middle-generation rule from source", "legacy mode not 1 (off)");
		Expect("middle rule: no SettingsUser.json, a CS 1.9 SettingsDefault.json with the switch 0 beside it is not read: on", middle(""), true, Rule::kMiddle,
			"no SettingsUser.json: CS defaults", "enableLinearLighting not saved (default on)");
		Expect("middle rule: switch 0, a preset pack's PostProcessing runs: the pack turns the switch on",
			middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("enableLinearLighting": 0)",
				R"("activePackId": "pack1", "pipeline": "PostProcessing", "pipelineRevision": 3)")),
			true, Rule::kMiddle, "middle-generation rule from source", "preset pack PostProcessing, enableLinearLighting off, turned on by the preset pack");
		Expect("middle rule: switch 0, saved PostProcessing at the pack's revision: the pack does not apply, off",
			middle(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing", "Post Processing Mode Pack Revision": 3)",
				R"("enableLinearLighting": 0)", R"("activePackId": "pack1", "pipeline": "PostProcessing", "pipelineRevision": 3)")),
			false, Rule::kMiddle, "middle-generation rule from source", "saved PostProcessing, enableLinearLighting off");
		Expect("middle rule: switch saved as a string: its default (on)",
			middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", R"("enableLinearLighting": "yes")")), true, Rule::kMiddle,
			"enableLinearLighting is not a number: its default (on)");
		// The switch is a uint read by nlohmann (get<uint32_t>): only JSON numbers, kept to 32 bits.
		const auto linear = [&](const char* a_value) {
			return middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", std::string(R"("enableLinearLighting": )") + a_value));
		};
		const auto legacy = [&](const char* a_value) {
			return middle(Bottled(R"("LinearLighting": false)", R"("Enable Async": true)", std::string(R"("mode": )") + a_value));
		};
		Expect("middle rule: switch 0x0 is no JSON number: its default (on)", linear("0x0"), true, Rule::kMiddle,
			"enableLinearLighting is not a number: its default (on)");
		Expect("middle rule: switch 01 (leading zero) is no JSON number: its default (on)", linear("01"), true, Rule::kMiddle,
			"enableLinearLighting is not a number: its default (on)");
		Expect("middle rule: switch -nan is no JSON number: its default (on), said", linear("-nan"), true, Rule::kMiddle,
			"enableLinearLighting is not a number: its default (on)");
		Expect("middle rule: switch 4294967296 is 0 in 32 bits: off", linear("4294967296"), false, Rule::kMiddle, "middle-generation rule from source",
			"enableLinearLighting off");
		Expect("middle rule: switch -1 is 4294967295 in 32 bits: on", linear("-1"), true, Rule::kMiddle, "middle-generation rule from source",
			"enableLinearLighting on");
		Expect("middle rule: switch 0.9 is cut to 0: off", linear("0.9"), false, Rule::kMiddle, "middle-generation rule from source", "enableLinearLighting off");
		Expect("middle rule: switch 1e0 is 1: on", linear("1e0"), true, Rule::kMiddle, "middle-generation rule from source", "enableLinearLighting on");
		// Past double's range: nlohmann takes strtod's 0 for an underflow (get<uint32_t> 0); an overflow is no number.
		Expect("middle rule: switch 1e-400 underflows to 0: off", linear("1e-400"), false, Rule::kMiddle, "middle-generation rule from source",
			"enableLinearLighting off");
		Expect("middle rule: switch -0.00001e-320 underflows to 0: off", linear("-0.00001e-320"), false, Rule::kMiddle, "middle-generation rule from source",
			"enableLinearLighting off");
		Expect("middle rule: switch 1e400 overflows: its default (on)", linear("1e400"), true, Rule::kMiddle,
			"enableLinearLighting is not a number: its default (on)");
		// The two told apart by the size, not by the exponent's sign: 1 and 500 zeros e-100 is 1e400, 0. 500 zeros 1e+90 is 1e-411.
		const std::string bigNegative = "1" + std::string(500, '0') + "e-100";
		const std::string smallPositive = "0." + std::string(500, '0') + "1e+90";
		Expect("middle rule: switch 1e400 written with a negative exponent overflows: its default (on)", linear(bigNegative.c_str()), true, Rule::kMiddle,
			"enableLinearLighting is not a number: its default (on)");
		Expect("middle rule: switch 1e-411 written with a positive exponent underflows to 0: off", linear(smallPositive.c_str()), false, Rule::kMiddle,
			"middle-generation rule from source", "enableLinearLighting off");
		Expect("middle rule: legacy mode 4294967297 is 1 in 32 bits: on", legacy("4294967297"), true, Rule::kMiddle, "middle-generation rule from source",
			"legacy mode 1 (on)");
		Expect("middle rule: legacy mode -4294967295 is 1 in 32 bits: on", legacy("-4294967295"), true, Rule::kMiddle, "middle-generation rule from source",
			"legacy mode 1 (on)");
		// The read does not follow the C locale: under a decimal comma, strtod stopped at the '.' of 0.0.
		if (const char* before = std::setlocale(LC_NUMERIC, nullptr); before) {
			const std::string saved = before;
			if (std::setlocale(LC_NUMERIC, "de-DE")) {
				Expect("middle rule: switch 0.0 under a decimal-comma locale (de-DE) is 0: off", linear("0.0"), false, Rule::kMiddle,
					"middle-generation rule from source", "enableLinearLighting off");
				std::setlocale(LC_NUMERIC, saved.c_str());
			} else {
				std::printf("NOTE Linear Lighting: no de-DE locale here, so the decimal-comma case (switch 0.0) is not run\n");
			}
		}
	}

	// ---- the Effects 11 preset on disk (PresetManager.cpp; an unsaved mode is Effects11 when its preset compiles) ----
	Expect("no mode saved, no Effects 11 preset on disk: PostProcessing, nothing assumed", Preset(Bottled(), File::kMissing), true, kNew, "",
		"mode PostProcessing (not saved)");
	Expect("no mode saved, an Effects 11 preset on disk, no useWithEffects11: Effects11, off", Preset(Bottled(), File::kPresent), false, kNew,
		"mode not saved: the Effects 11 preset found on disk compiles", "mode Effects11 (not saved), useWithEffects11 off");
	Expect("no mode saved, an Effects 11 preset on disk, useWithEffects11 true: on",
		Preset(Bottled(R"("Effects11": false, "LinearLighting": false, "PostProcessing": false)", R"("Enable Async": true)", R"("useWithEffects11": true)"),
			File::kPresent),
		true, kNew, "the Effects 11 preset found on disk compiles", "mode Effects11 (not saved), useWithEffects11 on");
	Expect("saved Effects11, no Effects 11 preset on disk: falls back to PostProcessing, on",
		Preset(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Effects11")"), File::kMissing), true, kNew, "",
		"cannot run (no Effects 11 preset on disk): PostProcessing");
	Expect("saved PostProcessing, Post Processing disabled at boot, a preset on disk: falls back to Effects11, off",
		Preset(Bottled(R"("LinearLighting": false, "PostProcessing": true)", R"("Post Processing Mode": "PostProcessing")"), File::kPresent), false, kNew,
		"the Effects 11 preset found on disk compiles", "cannot run (Post Processing not loaded): Effects11");
	{
		using CsLinearRules::PresetDisk;
		const auto disk = [](auto a_set) {
			PresetDisk d;
			a_set(d);
			return CsLinearRules::Effects11Preset(d);
		};
		const struct
		{
			const char* name;
			File        got;
			File        want;
		} cases[] = {
			{ "nothing", disk([](PresetDisk&) {}), File::kMissing },
			{ "library preset", disk([](PresetDisk& d) { d.libraryPreset = true; }), File::kPresent },
			{ "pack folder", disk([](PresetDisk& d) { d.packFolder = true; d.libraryPreset = true; }), File::kUnknown },
			{ "read error", disk([](PresetDisk& d) { d.readError = true; }), File::kUnknown },
			{ "Data pair with enbeffect.fx", disk([](PresetDisk& d) { d.dataPair = true; d.dataEffect = true; }), File::kPresent },
			{ "Data pair without enbeffect.fx, game folder complete", disk([](PresetDisk& d) { d.dataPair = true; d.rootPair = true; d.rootEffect = true; }),
				File::kMissing },
			{ "game folder pair with enbeffect.fx", disk([](PresetDisk& d) { d.rootPair = true; d.rootEffect = true; }), File::kPresent },
			{ "game folder pair without enbeffect.fx beside a library preset (Legacy stays chosen)",
				disk([](PresetDisk& d) { d.rootPair = true; d.libraryPreset = true; }), File::kMissing },
			{ "Data pair without enbeffect.fx beside a library preset (Legacy stays chosen)",
				disk([](PresetDisk& d) { d.dataPair = true; d.libraryPreset = true; }), File::kMissing },
			{ "enbeffect.fx in the game folder without enbseries.ini (no legacy pair)", disk([](PresetDisk& d) { d.rootEffect = true; }), File::kMissing },
			{ "Data enbeffect.fx without Data's pair, nothing in the game folder", disk([](PresetDisk& d) { d.dataEffect = true; }), File::kMissing },
			{ "the library preset activePackId names, beside a Data pair without enbeffect.fx (SetActivePreset replaces Legacy)",
				disk([](PresetDisk& d) { d.dataPair = true; d.libraryPreset = true; d.activeLibraryPreset = true; }), File::kPresent },
			{ "the library preset activePackId names, beside a pack that may hold a preset",
				disk([](PresetDisk& d) { d.packFolder = true; d.libraryPreset = true; d.activeLibraryPreset = true; }), File::kPresent },
			{ "the library preset activePackId names, with a read error", disk([](PresetDisk& d) { d.readError = true; d.activeLibraryPreset = true; }),
				File::kUnknown },
		};
		bool        all = true;
		std::string got;
		for (const auto& c : cases) {
			const bool ok = c.got == c.want;
			all = all && ok;
			got += std::string(got.empty() ? "" : "; ") + c.name + " " + FileName(c.got) + (ok ? "" : std::string(" (expected ") + FileName(c.want) + ")");
		}
		ExpectTrue("the Effects 11 preset on disk is read as CS's preset search finds it", all, got);
	}
	// The disk search itself (ReadPresetDisk) on game folders made in the temp folder.
	{
		namespace fs = std::filesystem;
		std::error_code ec;
		const fs::path  base = fs::temp_directory_path(ec) / ("GroundFogCsPresetCheck-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
		struct Game
		{
			fs::path root, data, cs;
		};
		int        made = 0;
		const auto game = [&] {
			Game g;
			g.root = base / std::to_string(++made);
			g.data = g.root / L"Data";
			g.cs = g.data / L"SKSE" / L"Plugins" / L"CommunityShaders";
			fs::create_directories(g.cs);
			return g;
		};
		const auto write = [](const fs::path& a_file, std::string_view a_text = "") {
			fs::create_directories(a_file.parent_path());
			std::ofstream(a_file, std::ios::binary) << a_text;
		};
		// enbseries.ini, enbseries/ and, with a_effect, enbseries/enbeffect.fx in a_dir.
		const auto preset = [&](const fs::path& a_dir, bool a_effect = true) {
			write(a_dir / L"enbseries.ini");
			fs::create_directories(a_dir / L"enbseries");
			if (a_effect) {
				write(a_dir / L"enbseries" / L"enbeffect.fx");
			}
		};
		// The legacy pair in the game folder without enbeffect.fx: Legacy stays chosen and compiles nothing.
		const auto brokenLegacy = [&](const Game& a_game) {
			write(a_game.root / L"enbseries.ini");
			fs::create_directories(a_game.root / L"enbseries");
		};
		const auto found = [](const Game& a_game, std::string_view a_user = "", bool a_codePage = false) {
			return CsLinearRules::Effects11Preset(CsLinearRules::ReadPresetDisk(a_game.cs, a_game.data, a_game.root, a_user, a_codePage));
		};
		const auto library = [](const Game& a_game, const fs::path& a_name) { return a_game.cs / L"Effects11" / L"Presets" / a_name; };
		const auto pack = [](const Game& a_game, const fs::path& a_name) { return a_game.cs / L"Presets" / a_name; };
		const auto e11 = [](const char* a_name) { return std::string(R"({"Presets": {"activePackId": "e11:)") + a_name + "\"}}"; };

		struct Case
		{
			const char* name;
			File        got;
			File        want;
		};
		std::vector<Case> cases;
		{
			// CS dev's own payload pack (features/Post Processing/.../Presets/Default Post Processing): no Effects 11 root.
			const Game g = game();
			write(pack(g, L"Default Post Processing") / L"Default Post Processing.json", R"({"name": "Default Post Processing", "type": "CS"})");
			write(pack(g, L"Default Post Processing") / L"Weather" / L"Clear.json", "{}");
			cases.push_back({ "a payload-only pack (type CS, no effects11)", found(g), File::kMissing });
			preset(library(g, L"Mine"));
			cases.push_back({ "a payload-only pack beside a library preset", found(g), File::kPresent });
		}
		{
			const Game g = game();
			preset(pack(g, L"P") / L"effects11");
			cases.push_back({ "a pack with a preset in effects11/", found(g), File::kUnknown });
		}
		{
			const Game g = game();
			preset(pack(g, L"NAT"));
			cases.push_back({ "a pack with a preset at its root (an ENB drop)", found(g), File::kUnknown });
		}
		{
			const Game g = game();
			preset(pack(g, L"P") / L"effects11", false);
			cases.push_back({ "a pack whose effects11/ lacks enbeffect.fx", found(g), File::kMissing });
			write(pack(g, L"P") / L"P.json", R"({"type": "E11", "effects11": {"path": "elsewhere"}})");
			cases.push_back({ "the same pack, its manifest's effects11.path names no folder (CS skips the pack)", found(g), File::kMissing });
			preset(pack(g, L"P") / L"elsewhere");
			cases.push_back({ "the same, effects11.path names a valid preset", found(g), File::kUnknown });
			write(pack(g, L"P") / L"P.json", R"({"type": "E11", "backends": {"effects11": false}, "effects11": {"path": "elsewhere"}})");
			cases.push_back({ "the same, backends.effects11 false (CS skips the pack)", found(g), File::kMissing });
		}
		{
			const Game g = game();
			write(pack(g, L"Q") / L"preset.json", R"({"effects11": {"path": "e"}})");
			cases.push_back({ "a pack whose preset.json (no Q.json) names a path that is no folder", found(g), File::kMissing });
			preset(pack(g, L"Q") / L"e");
			cases.push_back({ "the same, the path made a valid preset", found(g), File::kUnknown });
		}
		{
			const Game g = game();
			write(pack(g, L"T") / L"T.json", R"({"name": "T", "note": "effects11 later", "type": "E11"})");
			cases.push_back({ "a pack whose manifest only mentions effects11 in a text", found(g), File::kMissing });
		}
		{
			const Game g = game();
			preset(pack(g, L"R") / L"effects11");
			write(pack(g, L"R") / L"R.json", R"({"backends": {"effects11": false}})");
			cases.push_back({ "a pack with a valid effects11/ and backends.effects11 false (CS skips it)", found(g), File::kMissing });
			write(pack(g, L"R") / L"R.json", R"({"backends": {"effects11": true}})");
			cases.push_back({ "the same, backends.effects11 true", found(g), File::kUnknown });
			write(pack(g, L"R") / L"R.json", R"({"backends": {"effects11": false}} x)");
			cases.push_back({ "the same, backends.effects11 false in a manifest that is not one object (CS reads it as {})", found(g), File::kUnknown });
		}
		{
			const Game g = game();
			fs::create_directories(pack(g, L"S") / L"S.json");
			cases.push_back({ "a pack whose manifest cannot be opened (a folder named S.json): read error", found(g), File::kUnknown });
		}
		{
			const Game g = game();
			preset(pack(g, L"_Off") / L"effects11");
			cases.push_back({ "a pack folder starting with _ (CS does not list it)", found(g), File::kMissing });
		}
		{
			const Game g = game();
			brokenLegacy(g);
			preset(library(g, L"MyPreset"));
			preset(library(g, L"Broken"), false);
			preset(library(g, L"Préset"));
			cases.push_back({ "a broken legacy pair beside library presets, no activePackId", found(g), File::kMissing });
			cases.push_back({ "the same, activePackId e11:MyPreset", found(g, e11("MyPreset")), File::kPresent });
			cases.push_back({ "the same, e11:mypreset (CS compares ids exactly)", found(g, e11("mypreset")), File::kMissing });
			cases.push_back({ "the same, e11:Broken (no enbeffect.fx)", found(g, e11("Broken")), File::kMissing });
			cases.push_back({ "the same, e11:Missing", found(g, e11("Missing")), File::kMissing });
			cases.push_back({ "the same, e11:Pr\xC3\xA9set (UTF-8 name)", found(g, e11("Pr\xC3\xA9set")), File::kPresent });
			cases.push_back({ "the same, e11:Pr\\u00e9set (the name saved with an escape)", found(g, e11("Pr\\u00e9set")), File::kPresent });
			bool baseNarrow = true;
			try {
				[[maybe_unused]] const auto text = fs::absolute(g.root).string();
			} catch (const std::exception&) {
				baseNarrow = false;
			}
			if (baseNarrow) {
				cases.push_back({ "the same, e11:MyPreset, build with the code-page check (Bottled, an ASCII name)", found(g, e11("MyPreset"), true), File::kPresent });
			} else {
				std::printf("NOTE Linear Lighting: the temp folder has no narrow form here, so the code-page case that keeps a preset is not run\n");
			}
			cases.push_back({ "the same, the pack id MyPreset (not an e11: id)", found(g, R"({"Presets": {"activePackId": "MyPreset"}})"), File::kMissing });
			cases.push_back({ "the same, e11:MyPreset in a file that is not one JSON object", found(g, e11("MyPreset") + "x"), File::kMissing });
		}
		{
			// A folder name the ANSI code page cannot hold: Bottled drops the preset (IsCodePagePath), CS dev keeps it. Runic
			// is in no legacy code page; under the UTF-8 code page (65001) only a lone surrogate has no narrow form.
			const Game g = game();
			fs::path   odd;
			for (const fs::path name : { fs::path(L"runeᚠ"), fs::path(std::wstring(L"lone") + wchar_t(0xD800)) }) {
				try {
					[[maybe_unused]] const auto text = name.string();
				} catch (const std::exception&) {
					odd = name;
					break;
				}
			}
			if (!odd.empty()) {
				preset(library(g, odd));
				cases.push_back({ "a library preset whose path the code page cannot hold, build without the check (CS dev)", found(g, "", false), File::kPresent });
				cases.push_back({ "the same, build with the check (Bottled)", found(g, "", true), File::kMissing });
			} else {
				std::printf("NOTE Linear Lighting: every test name has a narrow form here, so the code-page case is not run\n");
			}
		}
		fs::remove_all(base, ec);
		bool        all = true;
		std::string got;
		for (const auto& c : cases) {
			const bool ok = c.got == c.want;
			all = all && ok;
			got += std::string(got.empty() ? "" : "; ") + c.name + " " + FileName(c.got) + (ok ? "" : std::string(" (expected ") + FileName(c.want) + ")");
		}
		ExpectTrue("the Effects 11 preset search on real folders (packs, activePackId e11:, code page)", all, got);
	}

	// ---- the JSON scan (each read would differ from nlohmann::json, which CS uses) ----
	// The next two rows catch a read one past the end only through STL hardening (_MSVC_STL_HARDENING=1 on this target,
	// CMakeLists.txt): the byte there is the std::string's terminator, so the read never changes the result, and the
	// Release build otherwise checks no index (a Debug build's assert dialog would stop build.cmd; ASan misses it).
	Expect("version unknown, a file that ends after \"General\": (no read past the end)", Unknown(R"({"General":)"), false, kOld, "",
		"CS version unknown (DLL not searched)");
	Expect("version unknown, a file that ends after \"Linear Lighting\": (no read past the end)", Unknown(R"({"Linear Lighting": )"), false, kOld, "",
		"CS version unknown (DLL not searched)");
	// With the version unknown the rule is chosen from the file before LooksLikeObject runs (ChooseRule -> StringIn ->
	// Section -> ValueOf), so these reach the bracket stacks: read with a depth counter, General would be found (new rule).
	// Both also pass on b6af289, whose ValueOf and Section already had the bracket stacks: they guard against a return to
	// a depth counter and were not seen failing on b6af289.
	Expect("version unknown, a section closed by ]: no General, old rule", Unknown(R"({"General": {"Post Processing Mode": "Vanilla"]})"), false, kOld, "",
		"CS version unknown (DLL not searched)");
	Expect("version unknown, General well formed but a later { closed by ]: no General, old rule",
		Unknown(R"({"General": {"Post Processing Mode": "Vanilla"}, "X": {]})"), false, kOld, "", "CS version unknown (DLL not searched)");
	Expect("brackets that do not pair up ({ closed by ]): not one object, CS defaults",
		V2(R"({"General": {"Post Processing Mode": "Vanilla"], "Linear Lighting": {}})"), true, kNew, "is not one JSON object", "mode PostProcessing (not saved)");
	Expect("a section closed by ] at the end: not one object, CS defaults", V2(R"({"General": {"Post Processing Mode": "Vanilla"]})"), true, kNew,
		"is not one JSON object", "mode PostProcessing (not saved)");
	Expect("a revision past 64 bits is not a revision (0): the pack wins",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing", "Post Processing Mode Pack Revision": 18446744073709551617)",
			R"("ambientMult": 1.25)", R"("activePackId": "pack1", "pipeline": "Vanilla", "pipelineRevision": 1)")),
		false, kNew, "", "preset pack Vanilla");
	Expect("a revision is read to 32 bits as CS does (4294967297 is 1): the saved mode stands",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing", "Post Processing Mode Pack Revision": 4294967297)",
			R"("ambientMult": 1.25)", R"("activePackId": "pack1", "pipeline": "Vanilla", "pipelineRevision": 1)")),
		true, kNew, "", "saved PostProcessing");
	Expect("a boot value true0 is not true", V2(Bottled(R"("Effects11": false, "LinearLighting": true0, "PostProcessing": false)")), true, kNew,
		"mode not saved", "mode PostProcessing (not saved)");
	Expect("a revision 3x is not 3: the pack wins",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Vanilla", "Post Processing Mode Pack Revision": 3)", R"("ambientMult": 1.25)",
			R"("activePackId": "pack1", "pipeline": "PostProcessing", "pipelineRevision": 3x)")),
		true, kNew, "", "preset pack PostProcessing");
	Expect("a key written twice takes the last value",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "Vanilla", "Post Processing Mode": "PostProcessing")")), true, kNew, "",
		"saved PostProcessing");
	Expect("a section written twice takes the last one",
		V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "PostProcessing")", R"("ambientMult": 1.25)", R"("activePackId": "")",
			R"( "General": {"Post Processing Mode": "Vanilla"},)")),
		true, kNew, "", "saved PostProcessing");
	Expect("a mode written as \\u0056anilla is Vanilla", V2(Bottled(R"("LinearLighting": false)", R"("Post Processing Mode": "\u0056anilla")")), false, kNew,
		"", "saved Vanilla");
	{
		const auto read = [](const char* a_value, std::string& a_out) {
			return CsLinearRules::StringIn(std::string(R"({"S": {"k": )") + a_value + "}}", "S", "k", a_out);
		};
		using CsLinearRules::Kind;
		std::string newline, quote, wide, pair, unknown, cut, high, highThenA, low, cutPair;
		const bool  ok = read(R"("a\nb")", newline) == Kind::kValue && newline == "a\nb" && read(R"("a\"b\/")", quote) == Kind::kValue && quote == "a\"b/" &&
		                read(R"("a\u00e9\u20AC")", wide) == Kind::kValue && wide == "a\xC3\xA9\xE2\x82\xAC" &&
		                read(R"("\ud83d\ude00!")", pair) == Kind::kValue && pair == "\xF0\x9F\x98\x80!" && read(R"("a\q")", unknown) == Kind::kOther &&
		                read(R"("a\u00")", cut) == Kind::kOther && read(R"("\ud83d")", high) == Kind::kOther && read(R"("\ud83d\u0041")", highThenA) == Kind::kOther &&
		                read(R"("\ude00")", low) == Kind::kOther && read(R"("\ud83d\ude0")", cutPair) == Kind::kOther;
		ExpectTrue("string escapes: \\n, \\\", \\/ and \\u (to UTF-8, a surrogate pair as one code point) decoded; \\q, a cut \\u and a lone surrogate not (other)",
			ok, std::string(ok ? "as JSON" : "not as JSON") + " (quote read as '" + quote + "')");
	}

	return g_fail;
}
