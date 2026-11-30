#pragma once

// Is the scene lit in linear colour under Community Shaders (CS) Linear Lighting? Kept free of game and Windows types
// so the offline check can run it (tools/offline/CsLinearCheck.cpp). Inputs are CS's settings texts, which settings
// keys the loaded CommunityShaders.dll holds, its version, whether three feature ini files exist and whether Effects 11
// has a preset on disk; the caller reads them.
//
// CS builds have decided this three ways (upstream code read 2026-11-27/28). Every one ships a CommunityShaders.dll:
//  1. The old rule: CS up to 1.9.1 (file version 1.9.x) and the fork Open Shaders (file versions 2.13 to 2.19):
//     Linear Lighting's enableLinearLighting alone, default false (community-shaders/skyrim-community-shaders v1.9.1
//     src/Features/LinearLighting.h:28). Their DLLs hold "enableLinearLighting" and not "Post Processing Mode".
//  2. The middle rule: CS dev from b06e94985 (2026-10-19) until #3212, file versions 1.9.0.0, 1.10.0-rc.1 and
//     2.0.0-rc.1 (a03587448): enableLinearLighting (a number, default TRUE: these builds save only values the user
//     changed) and Post Processing loaded and the post-processing mode not Vanilla (LinearLighting.cpp Reset,
//     a03587448 :147-148, b06e94985 :148-149); in Effects 11 mode CS keeps it off (IsLinearLightingActive :129-131:
//     configured and Effects 11 not active; no useWithEffects11 key). A Linear Lighting section with a legacy "mode"
//     and no enableLinearLighting takes the switch from mode == 1 (LoadSettings :112-113), and a preset pack's
//     PostProcessing that runs turns the switch on at startup (PostProcessingMode.cpp ApplyPending). Their DLLs hold both strings (the mode key is in
//     PostProcessingMode.cpp at both commits). No such DLL was at hand, so this rule rests on the source alone and
//     says so in its result. The mode is resolved as in the new rule, as a03587448 does; b06e94985 turned a saved
//     Effects11 that cannot run into Vanilla instead of the default, which this rule does not follow.
//  3. The new rule: CS dev after #3212 (merge 4fe6cad, 2026-11-20) and Bottled Shaders 2.0.3 (InTheBottle/Bottled-
//     Shaders, Bottle-Compendium 68bc01b): the key is gone. LinearLighting.cpp Reset (Bottled :154-171, CS dev
//     :141-156): on when Post Processing is loaded and the mode is not Vanilla; in Effects 11 mode CS keeps it off
//     (IsLinearLightingActive, CS dev :130-133) and Bottled turns it on only with Linear Lighting's useWithEffects11
//     (Bottled :143-146, :162-164). CS dev has no such key and drops it from a file Bottled wrote (LoadSettings
//     settings = o_json), so the key counts only when the loaded DLL holds the string "useWithEffects11" (Bottled's
//     DLL does: its settings struct names it; checked on the installed 2.0.3 DLL). Their DLLs hold "Post Processing
//     Mode" and not "enableLinearLighting".
//
// Which rule: by the two strings in the loaded DLL (SearchDllBytes), since the file version does not tell the forks
// and the dev builds apart. Only when neither string is found, or the DLL could not be searched: by version (major
// >= 2 -> new, a known major below 2 -> old), and with the version unknown by SettingsUser (new only when it shows a
// build with the mode: a "Post Processing Mode" value, or a Linear Lighting section without enableLinearLighting,
// which 1.9 writes in full), else old.
//
// The mode (PostProcessingMode.cpp, the same in both, Bottled :97-150): General "Post Processing Mode", a string that
// must be exactly Vanilla, PostProcessing or Effects11 (magic_enum, case-sensitive; anything else counts as not saved).
// A preset pack's pipeline (Presets "pipeline") replaces it when no mode is saved or when General "Post Processing
// Mode Pack Revision" differs from Presets "pipelineRevision" (both read as unsigned 32-bit). Not saved: Effects11 if
// Effects 11 has a compiled preset, else PostProcessing if Post Processing is loaded, else Vanilla. A saved mode whose
// pipeline cannot run falls back to that default.
//
// The middle and new rules read SettingsUser.json only: those builds read no SettingsDefault.json (State.cpp Load,
// Bottled :563-600; b06e94985 State.cpp has no read of it) and build their defaults from code. A missing or unparsable
// SettingsUser.json therefore means code defaults: no mode saved, nothing disabled at boot.
//
// Limits: (a) Whether the Effects 11 preset found on disk compiles cannot be read from files: a preset on disk is
// assumed to compile; with the disk state unknown (a preset pack that gives CS an Effects 11 root, or a read error)
// a saved or pack Effects11 mode is assumed to run and an unsaved mode assumes no preset;
// the result says so. CS also scans the real folder of CommunityShaders.dll (FileSystem.cpp
// GetCommunityShaderScanRoots, GetRootRealPath: under MO2 the CS mod folder, which the game already sees through Data;
// a preset CS writes there during a session may only show in Data after a restart); only the folder the game sees is
// read here. (b) Baseline packs' feature values, the pack state in Presets/_active.json (older builds) and a feature
// ini's version check are not read. (c) "Disable at Boot" counts only true/false values (as CS), and a feature missing
// from it counts as enabled: Linear Lighting and Post Processing are not disabled by default in either source
// (Feature.h IsDisabledByDefault: core and not Release). (d) The scan below is not a JSON validator: a file CS cannot
// parse because of a bad value token (CS then uses code defaults) is read with that one value taken as not of the
// asked type, and keys written with \u escapes are not matched.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>

namespace CsLinearRules
{
	// ---- the JSON scan the old rule always used (moved here unchanged from WeatherFog.cpp) ----

	// The JSON object that follows `"section"`. A small scan, not a JSON parser: enough for CS's flat settings
	// blocks; returns false when the section is missing.
	inline bool JsonBlock(const std::string& a_text, std::string_view a_section, std::string& a_block)
	{
		const auto s = a_text.find("\"" + std::string(a_section) + "\"");
		if (s == std::string::npos) {
			return false;
		}
		const auto open = a_text.find('{', s);
		if (open == std::string::npos) {
			return false;
		}
		int         depth = 0;
		std::size_t close = open;
		for (; close < a_text.size(); ++close) {
			if (a_text[close] == '{') ++depth;
			if (a_text[close] == '}' && --depth == 0) break;
		}
		a_block = a_text.substr(open, close - open);
		return true;
	}

	// Finds `"key": value` inside a section; returns false when the section or key is missing.
	inline bool JsonNumberIn(const std::string& a_text, std::string_view a_section, std::string_view a_key, double& a_out)
	{
		std::string block;
		if (!JsonBlock(a_text, a_section, block)) {
			return false;
		}
		const auto        k = block.find("\"" + std::string(a_key) + "\"");
		if (k == std::string::npos) {
			return false;
		}
		const auto colon = block.find(':', k);
		if (colon == std::string::npos) {
			return false;
		}
		std::size_t p = colon + 1;
		while (p < block.size() && (block[p] == ' ' || block[p] == '\t' || block[p] == '\r' || block[p] == '\n')) ++p;
		if (block.compare(p, 4, "true") == 0) { a_out = 1.0; return true; }
		if (block.compare(p, 5, "false") == 0) { a_out = 0.0; return true; }
		char* end = nullptr;
		a_out = std::strtod(block.c_str() + p, &end);
		return end != block.c_str() + p;
	}

	// A value from CS's settings as CS merges them (State.cpp Load): a section in SettingsUser replaces the whole
	// SettingsDefault section, and a key missing from the section CS uses takes the feature's struct default
	// (a_fallback). Limit: CS's override packs and .user overrides are not read (upgrade path: read CS's
	// Overrides folder in its order).
	inline double CsValue(const std::string& a_default, const std::string& a_user, std::string_view a_section, std::string_view a_key, double a_fallback)
	{
		std::string block;
		const std::string& source = JsonBlock(a_user, a_section, block) ? a_user : a_default;
		double v = a_fallback;
		return JsonNumberIn(source, a_section, a_key, v) ? v : a_fallback;
	}

	// ---- a stricter scan for the middle and new rules: only keys directly inside the outer object, never a string
	// value or a key of a nested object with the same text; brackets must pair up as in JSON ----

	inline std::size_t SkipSpace(std::string_view a_text, std::size_t a_p)
	{
		while (a_p < a_text.size() && (a_text[a_p] == ' ' || a_text[a_p] == '\t' || a_text[a_p] == '\r' || a_text[a_p] == '\n')) ++a_p;
		return a_p;
	}

	// End of the string that opens at a_open (the closing quote), or npos.
	inline std::size_t StringEnd(std::string_view a_text, std::size_t a_open)
	{
		for (auto p = a_open + 1; p < a_text.size(); ++p) {
			if (a_text[p] == '\\') ++p;
			else if (a_text[p] == '"') return p;
		}
		return std::string_view::npos;
	}

	// Whether a value that ends before a_p is followed by what JSON allows after a value inside an object.
	inline bool DelimiterAt(std::string_view a_text, std::size_t a_p)
	{
		a_p = SkipSpace(a_text, a_p);
		return a_p >= a_text.size() || a_text[a_p] == ',' || a_text[a_p] == '}' || a_text[a_p] == ']';
	}

	// Position of the value of `"key":` directly inside the first object in a_text, or npos. A key written twice takes
	// the last one (as nlohmann::json); npos when brackets do not pair up. An object cut off before it closes gives
	// the last match before the cut (the position may be a_text.size(): callers check it).
	inline std::size_t ValueOf(std::string_view a_text, std::string_view a_key)
	{
		std::string closers;   // the closing bracket each open one expects
		std::size_t found = std::string_view::npos;
		for (std::size_t p = 0; p < a_text.size(); ++p) {
			const char c = a_text[p];
			if (c == '"') {
				const auto close = StringEnd(a_text, p);
				if (close == std::string_view::npos) {
					return found;
				}
				if (closers == "}" && a_text.substr(p + 1, close - p - 1) == a_key) {
					const auto colon = SkipSpace(a_text, close + 1);
					if (colon < a_text.size() && a_text[colon] == ':') {
						found = SkipSpace(a_text, colon + 1);
					}
				}
				p = close;
			} else if (c == '{') {
				closers.push_back('}');
			} else if (c == '[') {
				closers.push_back(']');
			} else if (c == '}' || c == ']') {
				if (closers.empty() || closers.back() != c) {
					return std::string_view::npos;
				}
				closers.pop_back();
				if (closers.empty()) {
					return found;
				}
			}
		}
		return found;
	}

	// The object that is the value of the top-level key `"section"`; false when it is missing or not an object.
	inline bool Section(std::string_view a_text, std::string_view a_section, std::string& a_block)
	{
		const auto open = ValueOf(a_text, a_section);
		if (open == std::string_view::npos || open >= a_text.size() || a_text[open] != '{') {
			return false;
		}
		std::string closers;
		for (auto p = open; p < a_text.size(); ++p) {
			const char c = a_text[p];
			if (c == '"') {
				p = StringEnd(a_text, p);
				if (p == std::string_view::npos) {
					return false;
				}
			} else if (c == '{') {
				closers.push_back('}');
			} else if (c == '[') {
				closers.push_back(']');
			} else if (c == '}' || c == ']') {
				if (closers.empty() || closers.back() != c) {
					return false;
				}
				closers.pop_back();
				if (closers.empty()) {
					a_block = std::string(a_text.substr(open, p - open + 1));
					return true;
				}
			}
		}
		return false;
	}

	enum class Kind
	{
		kMissing,   // no such section or key
		kOther,     // present, but not the asked type
		kValue
	};

	inline Kind BoolIn(std::string_view a_text, std::string_view a_section, std::string_view a_key, bool& a_out)
	{
		std::string block;
		if (!Section(a_text, a_section, block)) {
			return Kind::kMissing;
		}
		const auto p = ValueOf(block, a_key);
		if (p == std::string_view::npos) {
			return Kind::kMissing;
		}
		if (block.compare(p, 4, "true") == 0 && DelimiterAt(block, p + 4)) { a_out = true; return Kind::kValue; }
		if (block.compare(p, 5, "false") == 0 && DelimiterAt(block, p + 5)) { a_out = false; return Kind::kValue; }
		return Kind::kOther;
	}

	// A string value with JSON's escapes decoded as nlohmann does: a \u escape (a surrogate pair as one code point) to
	// UTF-8, so a preset id saved with escapes matches its folder; kOther for a lone surrogate or an escape JSON does
	// not have.
	inline Kind StringIn(std::string_view a_text, std::string_view a_section, std::string_view a_key, std::string& a_out)
	{
		std::string block;
		if (!Section(a_text, a_section, block)) {
			return Kind::kMissing;
		}
		const auto p = ValueOf(block, a_key);
		if (p == std::string_view::npos) {
			return Kind::kMissing;
		}
		if (block[p] != '"') {
			return Kind::kOther;
		}
		std::string out;
		for (auto q = p + 1; q < block.size(); ++q) {
			const char c = block[q];
			if (c == '"') {
				if (!DelimiterAt(block, q + 1)) {
					return Kind::kOther;
				}
				a_out = out;
				return Kind::kValue;
			}
			if (c != '\\') {
				out += c;
				continue;
			}
			if (++q >= block.size()) {
				return Kind::kOther;
			}
			switch (block[q]) {
			case '"':
			case '\\':
			case '/':
				out += block[q];
				break;
			case 'b': out += '\b'; break;
			case 'f': out += '\f'; break;
			case 'n': out += '\n'; break;
			case 'r': out += '\r'; break;
			case 't': out += '\t'; break;
			case 'u':
				{
					// the four hex digits after block[a_u] == 'u', or -1
					const auto hex4 = [&](std::size_t a_u) -> long {
						if (a_u + 4 >= block.size()) {
							return -1;
						}
						long code = 0;
						for (std::size_t i = 1; i <= 4; ++i) {
							const char h = block[a_u + i];
							const int  digit = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
							if (digit < 0) {
								return -1;
							}
							code = code * 16 + digit;
						}
						return code;
					};
					long code = hex4(q);
					if (code < 0 || (code >= 0xDC00 && code <= 0xDFFF)) {
						return Kind::kOther;   // nlohmann rejects a lone low surrogate too
					}
					q += 4;
					if (code >= 0xD800 && code <= 0xDBFF) {
						// a high surrogate needs \u and a low one right after it
						if (q + 2 >= block.size() || block[q + 1] != '\\' || block[q + 2] != 'u') {
							return Kind::kOther;
						}
						const long low = hex4(q + 2);
						if (low < 0xDC00 || low > 0xDFFF) {
							return Kind::kOther;
						}
						code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
						q += 6;
					}
					const auto byte = [&](long a_value) { out += static_cast<char>(static_cast<unsigned char>(a_value)); };
					if (code < 0x80) {
						byte(code);
					} else if (code < 0x800) {
						byte(0xC0 | (code >> 6));
						byte(0x80 | (code & 0x3F));
					} else if (code < 0x10000) {
						byte(0xE0 | (code >> 12));
						byte(0x80 | ((code >> 6) & 0x3F));
						byte(0x80 | (code & 0x3F));
					} else {
						byte(0xF0 | (code >> 18));
						byte(0x80 | ((code >> 12) & 0x3F));
						byte(0x80 | ((code >> 6) & 0x3F));
						byte(0x80 | (code & 0x3F));
					}
					break;
				}
			default:
				return Kind::kOther;
			}
		}
		return Kind::kOther;
	}

	// A non-negative whole number (nlohmann is_number_unsigned) read as CS reads a revision, get<uint32_t>(): kept to
	// its low 32 bits. A sign, fraction or exponent counts as kOther, and so does a number past 64 bits (nlohmann makes
	// it a float).
	inline Kind UnsignedIn(std::string_view a_text, std::string_view a_section, std::string_view a_key, std::uint32_t& a_out)
	{
		std::string block;
		if (!Section(a_text, a_section, block)) {
			return Kind::kMissing;
		}
		const auto p = ValueOf(block, a_key);
		if (p == std::string_view::npos) {
			return Kind::kMissing;
		}
		constexpr unsigned long long kMost = ~0ull;
		auto                         q = p;
		unsigned long long           v = 0;
		bool                         tooBig = false;
		while (q < block.size() && block[q] >= '0' && block[q] <= '9') {
			const auto digit = static_cast<unsigned long long>(block[q] - '0');
			if (v > (kMost - digit) / 10) {
				tooBig = true;
			} else {
				v = v * 10 + digit;
			}
			++q;
		}
		if (q == p || tooBig || (q < block.size() && (block[q] == '.' || block[q] == 'e' || block[q] == 'E')) || !DelimiterAt(block, q)) {
			return Kind::kOther;
		}
		a_out = static_cast<std::uint32_t>(v);
		return Kind::kValue;
	}

	// A number or a boolean as CS reads a uint setting, nlohmann's get<uint32_t>(): true 1, false 0; a whole number kept
	// to its low 32 bits (a negative one as two's complement, as static_cast from int64); a fraction or exponent, or a
	// whole number past 64 bits (nlohmann makes it a float), cut toward zero, and kOther when that is outside 0 to
	// 2^32-1 (the cast is undefined there); one too small for a double is 0, as strtod gives it to nlohmann. Only
	// JSON's number grammar counts (no 0x, nan, inf, + or leading zero), read with std::from_chars, which does not
	// depend on the locale.
	inline Kind NumberIn(std::string_view a_text, std::string_view a_section, std::string_view a_key, std::uint32_t& a_out)
	{
		std::string block;
		if (!Section(a_text, a_section, block)) {
			return Kind::kMissing;
		}
		const auto p = ValueOf(block, a_key);
		if (p == std::string_view::npos) {
			return Kind::kMissing;
		}
		if (block.compare(p, 4, "true") == 0 && DelimiterAt(block, p + 4)) { a_out = 1; return Kind::kValue; }
		if (block.compare(p, 5, "false") == 0 && DelimiterAt(block, p + 5)) { a_out = 0; return Kind::kValue; }
		// -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
		const auto digit = [&](std::size_t a_q) { return a_q < block.size() && block[a_q] >= '0' && block[a_q] <= '9'; };
		std::size_t q = p;
		bool        whole = true;
		if (q < block.size() && block[q] == '-') ++q;
		if (!digit(q)) return Kind::kOther;
		if (block[q] == '0') {
			++q;
		} else {
			while (digit(q)) ++q;
		}
		if (q < block.size() && block[q] == '.') {
			whole = false;
			++q;
			if (!digit(q)) return Kind::kOther;
			while (digit(q)) ++q;
		}
		if (q < block.size() && (block[q] == 'e' || block[q] == 'E')) {
			whole = false;
			++q;
			if (q < block.size() && (block[q] == '+' || block[q] == '-')) ++q;
			if (!digit(q)) return Kind::kOther;
			while (digit(q)) ++q;
		}
		if (!DelimiterAt(block, q)) {
			return Kind::kOther;
		}
		const char* first = block.data() + p;
		const char* last = block.data() + q;
		if (whole) {
			if (*first == '-') {
				long long v = 0;
				if (std::from_chars(first, last, v).ec == std::errc{}) {
					a_out = static_cast<std::uint32_t>(static_cast<unsigned long long>(v));
					return Kind::kValue;
				}
			} else {
				unsigned long long v = 0;
				if (std::from_chars(first, last, v).ec == std::errc{}) {
					a_out = static_cast<std::uint32_t>(v);
					return Kind::kValue;
				}
			}
		}
		double v = 0.0;
		if (const auto ec = std::from_chars(first, last, v).ec; ec == std::errc::result_out_of_range) {
			// Past double's range either way. nlohmann's lexer takes strtod's result unchecked: an underflow is 0 (or a
			// denormal), which get<uint32_t> gives as 0, so a number below 1 reads as 0; an overflow stays kOther. Below
			// 1 means the first non-zero digit's decimal place plus the exponent is negative (the grammar is checked).
			long long place = 0;   // decimal place of the first non-zero digit, before the exponent
			std::size_t d = p + (block[p] == '-' ? 1 : 0);
			if (block[d] != '0') {
				while (digit(d + 1)) { ++d; ++place; }
			} else {
				place = -1;
				d += block[d + 1] == '.' ? 2 : 1;   // past "0."
				while (d < q && block[d] == '0') { ++d; --place; }
			}
			long long exponent = 0;
			if (const auto e = block.find_first_of("eE", p); e < q) {
				std::size_t x = e + 1;
				const bool  negative = block[x] == '-';
				if (block[x] == '+' || block[x] == '-') ++x;
				for (; x < q; ++x) {
					exponent = std::min(exponent * 10 + (block[x] - '0'), 1'000'000'000LL);   // capped: far past double either way
				}
				exponent = negative ? -exponent : exponent;
			}
			if (place + exponent >= 0) {
				return Kind::kOther;
			}
			v = 0.0;
		} else if (ec != std::errc{}) {
			return Kind::kOther;
		}
		const double cut = std::trunc(v);
		if (!(cut >= 0.0 && cut <= 4294967295.0)) {
			return Kind::kOther;
		}
		a_out = static_cast<std::uint32_t>(cut);
		return Kind::kValue;
	}

	// One JSON object with brackets that pair up and nothing after it (strings skipped); what CS's ReadJsonObject
	// needs before it uses the file at all. Not a validator: a bad value inside is not found.
	inline bool LooksLikeObject(std::string_view a_text)
	{
		std::size_t p = 0;
		if (a_text.substr(0, 3) == "\xEF\xBB\xBF") {
			p = 3;
		}
		p = SkipSpace(a_text, p);
		if (p >= a_text.size() || a_text[p] != '{') {
			return false;
		}
		std::string closers;
		bool        inString = false;
		for (; p < a_text.size(); ++p) {
			const char c = a_text[p];
			if (inString) {
				if (c == '\\') ++p;
				else if (c == '"') inString = false;
				continue;
			}
			if (c == '"') {
				inString = true;
			} else if (c == '{') {
				closers.push_back('}');
			} else if (c == '[') {
				closers.push_back(']');
			} else if (c == '}' || c == ']') {
				if (closers.empty() || closers.back() != c) {
					return false;
				}
				closers.pop_back();
				if (closers.empty()) {
					break;
				}
			}
		}
		return closers.empty() && p < a_text.size() && SkipSpace(a_text, p + 1) == a_text.size();
	}

	// ---- what the loaded DLL holds ----

	inline constexpr std::string_view kModeString = "Post Processing Mode";     // generations 2 and 3
	inline constexpr std::string_view kSwitchString = "enableLinearLighting";   // generations 1 and 2
	inline constexpr std::string_view kWithE11String = "useWithEffects11";      // Bottled Shaders only (its settings key)

	struct DllStrings
	{
		bool searched{ false };   // false: the DLL was not searched (not loaded, or the search failed)
		bool mode{ false };       // kModeString found
		bool linearSwitch{ false };   // kSwitchString found
		bool withEffects11{ false };  // kWithE11String found: Bottled Shaders, not CS dev
	};

	// Searches one byte range (a whole file, or one readable section of the loaded image; a string never spans two
	// sections) and adds what it finds to a_io.
	inline void SearchDllBytes(std::string_view a_bytes, DllStrings& a_io)
	{
		const auto has = [&](std::string_view a_needle) {
			return std::search(a_bytes.begin(), a_bytes.end(), std::boyer_moore_horspool_searcher(a_needle.begin(), a_needle.end())) != a_bytes.end();
		};
		a_io.searched = true;
		a_io.mode = a_io.mode || has(kModeString);
		a_io.linearSwitch = a_io.linearSwitch || has(kSwitchString);
		a_io.withEffects11 = a_io.withEffects11 || has(kWithE11String);
	}

	// Whether the loaded build drops an Effects 11 preset whose folder path the ANSI code page cannot hold (Bottled
	// 68bc01b PresetManager.cpp IsCodePagePath, in ScanLibraryDirectory). CS dev (01e6baa) has no such check; the two are
	// told apart by Bottled's own key in the DLL. A DLL that was not searched is read as CS dev.
	inline bool SkipsCodePagePaths(const DllStrings& a_dll)
	{
		return a_dll.searched && a_dll.withEffects11;
	}

	// ---- the decision ----

	enum class File
	{
		kUnknown,
		kMissing,
		kPresent
	};

	// What CS's Effects 11 preset search finds on disk at boot (PresetManager.cpp ScanPresets, ScanLibraryDirectory,
	// EnsureDefaultSelection, SelectDefaultPreset, HasLegacyInstall, ValidateLibraryPreset, SetActivePreset;
	// Effects11.cpp SetupResources: the active pack's preset, or the library preset that Presets.activePackId
	// "e11:<name>" names (UnifiedPresetCatalog GetEffects11PresetId), replaces the default choice when it is valid).
	// Paths are those CS uses: Data and the game folder, and CommunityShaders under SKSE/Plugins. A valid preset folder
	// has enbseries.ini, enbseries/ and enbseries/enbeffect.fx, and with Bottled a path the ANSI code page can hold
	// (SkipsCodePagePaths); folders starting with _ or . are not listed (FileSystem.cpp IsHiddenLibraryEntry).
	struct PresetDisk
	{
		bool readError{ false };       // a folder or file could not be checked
		bool packFolder{ false };      // a preset pack (CommunityShaders/Presets/*) that gives CS an Effects 11 root (ResolveEffects11Root)
		bool libraryPreset{ false };   // a valid preset folder in CommunityShaders/Effects11/Presets/*
		bool activeLibraryPreset{ false };   // Presets.activePackId "e11:<name>" and CommunityShaders/Effects11/Presets/<name> is valid
		bool dataPair{ false };        // Data/enbseries.ini and the folder Data/enbseries
		bool dataEffect{ false };      // Data/enbseries/enbeffect.fx
		bool rootPair{ false };        // enbseries.ini and the folder enbseries in the game folder
		bool rootEffect{ false };      // enbseries/enbeffect.fx in the game folder
	};

	inline File Effects11Preset(const PresetDisk& a_disk)
	{
		if (a_disk.readError) {
			return File::kUnknown;
		}
		// SetActivePreset of a valid library preset replaces whatever the default was, packs included.
		if (a_disk.activeLibraryPreset) {
			return File::kPresent;
		}
		if (a_disk.packFolder) {
			return File::kUnknown;
		}
		// The choice at boot starts as Legacy and stays Legacy while the legacy pair exists (EnsureDefaultSelection; the
		// pair's check does not look for enbeffect.fx, so a pair without it compiles nothing). Legacy compiles from
		// Data's enbseries when Data has the pair, else from the game folder's. Without a pair: the first valid library
		// preset (valid includes enbeffect.fx).
		if (a_disk.dataPair) {
			return a_disk.dataEffect ? File::kPresent : File::kMissing;
		}
		if (a_disk.rootPair) {
			return a_disk.rootEffect ? File::kPresent : File::kMissing;
		}
		return a_disk.libraryPreset ? File::kPresent : File::kMissing;
	}

	// The library preset that Presets.activePackId "e11:<name>" selects at boot, or "" (UnifiedPresetCatalog
	// LoadActiveState, IsActivePackId, IsPackFolderId, GetEffects11PresetId). CS reads nothing from a file it cannot
	// parse and drops an id that is not a string; the name must be a plain folder name. Matched to a folder name as an
	// exact UTF-8 string (PresetManager FindPreset; ids are ToUtf8 of the folder name).
	inline std::string ActiveLibraryPresetName(std::string_view a_user)
	{
		constexpr std::string_view kPrefix = "e11:";
		std::string                id;
		if (!LooksLikeObject(a_user) || StringIn(a_user, "Presets", "activePackId", id) != Kind::kValue || !id.starts_with(kPrefix)) {
			return {};
		}
		std::string name = id.substr(kPrefix.size());
		if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\:") != std::string::npos) {
			return {};
		}
		return name;
	}

	// The disk side of the Effects 11 preset search, with the paths CS uses: a_csDir Data/SKSE/Plugins/CommunityShaders,
	// a_data Data, a_root the game folder. a_user: SettingsUser.json's text (for Presets.activePackId); a_codePage: the
	// build drops a preset path the ANSI code page cannot hold (SkipsCodePagePaths). Uses only std::filesystem, so the
	// offline check runs it on temporary folders.
	inline PresetDisk ReadPresetDisk(const std::filesystem::path& a_csDir, const std::filesystem::path& a_data, const std::filesystem::path& a_root,
		std::string_view a_user, bool a_codePage)
	{
		namespace fs = std::filesystem;
		PresetDisk disk;
		// exists for files and is_directory for folders, as CS checks them (IsValidEnbSeriesLayout, ValidateLibraryPreset).
		const auto has = [&](const fs::path& a_path, bool a_folder) {
			std::error_code ec;
			const bool      there = fs::exists(a_path, ec) && (!a_folder || fs::is_directory(a_path, ec));
			disk.readError = disk.readError || static_cast<bool>(ec);
			return there && !ec;
		};
		// Bottled's IsCodePagePath, the same expression: the narrow (ANSI code page) form of the absolute path.
		const auto codePageOk = [&](const fs::path& a_path) {
			if (!a_codePage) {
				return true;
			}
			try {
				[[maybe_unused]] const auto narrow = fs::absolute(a_path).string();
				return true;
			} catch (const std::exception&) {
				return false;
			}
		};
		const auto validPreset = [&](const fs::path& a_dir) {
			return has(a_dir / L"enbseries.ini", false) && has(a_dir / L"enbseries", true) && has(a_dir / L"enbseries" / L"enbeffect.fx", false) &&
			       codePageOk(a_dir);
		};
		const auto hidden = [](const fs::path& a_name) {
			const auto& text = a_name.native();
			return text.empty() || text.front() == L'_' || text.front() == L'.';
		};
		// Calls a_each for every non-hidden folder in a_parent (a missing a_parent has none).
		const auto folders = [&](const fs::path& a_parent, const auto& a_each) {
			if (!has(a_parent, true)) {
				return;
			}
			std::error_code ec;
			for (fs::directory_iterator it(a_parent, ec), end; !ec && it != end; it.increment(ec)) {
				std::error_code typeEc;
				if (it->is_directory(typeEc) && !hidden(it->path().filename())) {
					a_each(it->path());
				}
				disk.readError = disk.readError || static_cast<bool>(typeEc);
			}
			disk.readError = disk.readError || static_cast<bool>(ec);
		};
		// A preset pack gives CS an Effects 11 root as UnifiedPresetCatalog ResolveEffects11Root (CS dev 01e6baa :307-328)
		// finds one: none when the manifest says backends.effects11 false; else the first valid preset of the manifest's
		// effects11.path (relative to the pack), <pack>/effects11 and <pack>. The manifest is <pack>/<pack>.json, else
		// preset.json when only that exists (GetPackManifestPath); one that does not parse as one object is an empty
		// object to CS (ReadPackManifest), so only the two folders count then. A manifest that cannot be opened is a read
		// error (unknown). Payload-only packs such as CS dev's "Default Post Processing" give no root.
		folders(a_csDir / L"Presets", [&](const fs::path& a_pack) {
			fs::path manifest = a_pack / a_pack.filename();
			manifest += L".json";
			std::error_code ec;
			if (!fs::exists(manifest, ec) && fs::exists(a_pack / L"preset.json", ec)) {
				manifest = a_pack / L"preset.json";
			}
			disk.readError = disk.readError || static_cast<bool>(ec);
			std::string text;
			if (has(manifest, false)) {
				std::ifstream file(manifest, std::ios::binary);
				if (!file) {
					disk.readError = true;
					return;
				}
				text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
			}
			fs::path named;   // the manifest's effects11.path, or empty
			if (LooksLikeObject(text)) {
				bool backend = true;
				if (BoolIn(text, "backends", "effects11", backend) == Kind::kValue && !backend) {
					return;
				}
				std::string path;
				if (StringIn(text, "effects11", "path", path) == Kind::kValue) {
					try {
						named = a_pack / fs::path(std::u8string(path.begin(), path.end()));
					} catch (const std::exception&) {
						// not UTF-8: nlohmann would not have parsed the manifest, so CS reads no path
					}
				}
			}
			if ((!named.empty() && validPreset(named)) || validPreset(a_pack / L"effects11") || validPreset(a_pack)) {
				disk.packFolder = true;
			}
		});
		const std::string active = ActiveLibraryPresetName(a_user);
		folders(a_csDir / L"Effects11" / L"Presets", [&](const fs::path& a_preset) {
			if (!validPreset(a_preset)) {
				return;
			}
			disk.libraryPreset = true;
			if (active.empty()) {
				return;
			}
			try {
				const auto name = a_preset.filename().u8string();
				if (std::string_view(reinterpret_cast<const char*>(name.data()), name.size()) == active) {
					disk.activeLibraryPreset = true;
				}
			} catch (const std::exception&) {
				// a name with no UTF-8 form (an unpaired surrogate) is no id CS could have saved
			}
		});
		disk.dataPair = has(a_data / L"enbseries.ini", false) && has(a_data / L"enbseries", true);
		disk.dataEffect = has(a_data / L"enbseries" / L"enbeffect.fx", false);
		disk.rootPair = has(a_root / L"enbseries.ini", false) && has(a_root / L"enbseries", true);
		disk.rootEffect = has(a_root / L"enbseries" / L"enbeffect.fx", false);
		return disk;
	}

	struct Input
	{
		std::string user;           // SettingsUser.json ("" when missing)
		std::string def;            // SettingsDefault.json ("" when missing); the old rule only
		DllStrings  dllStrings;     // what the loaded CommunityShaders.dll holds
		int         versionMajor{ -1 };   // CommunityShaders.dll file version, -1 when unknown
		std::string versionText{ "unknown" };
		File        postProcessingIni{ File::kUnknown };   // Data/Shaders/Features/PostProcessing.ini
		File        linearLightingIni{ File::kUnknown };   // .../LinearLighting.ini
		File        effects11Ini{ File::kUnknown };        // .../Effects11.ini
		File        effects11Preset{ File::kUnknown };     // Effects11Preset()
	};

	enum class Rule
	{
		kOld,
		kMiddle,
		kNew
	};

	enum class Mode
	{
		kVanilla,
		kPostProcessing,
		kEffects11
	};

	struct Result
	{
		bool        on{ false };
		Rule        rule{ Rule::kOld };
		std::string assumed;   // what the files could not show, "" when nothing was assumed
		std::string reason;    // why, for the log
	};

	inline const char* ModeName(Mode a_mode)
	{
		return a_mode == Mode::kVanilla ? "Vanilla" : a_mode == Mode::kPostProcessing ? "PostProcessing" : "Effects11";
	}

	inline const char* RuleName(Rule a_rule)
	{
		return a_rule == Rule::kNew    ? "new rule (Bottled Shaders 2.0.3, CS after #3212)" :
		       a_rule == Rule::kMiddle ? "middle rule (CS dev 2026-10-19 until #3212)" :
		                                 "old rule (CS up to 1.9.1, Open Shaders)";
	}

	// magic_enum::enum_cast as CS uses it: the exact enum name or nothing.
	inline bool ParseMode(std::string_view a_text, Mode& a_out)
	{
		if (a_text == "Vanilla") { a_out = Mode::kVanilla; return true; }
		if (a_text == "PostProcessing") { a_out = Mode::kPostProcessing; return true; }
		if (a_text == "Effects11") { a_out = Mode::kEffects11; return true; }
		return false;
	}

	inline Rule ChooseRule(const Input& a_in, std::string* a_why)
	{
		const std::string cs = a_in.versionMajor >= 0 ? "CS " + a_in.versionText : "CS version unknown";
		const auto&       s = a_in.dllStrings;
		if (s.searched && (s.mode || s.linearSwitch)) {
			*a_why = cs + ", by the DLL's strings";
			return !s.linearSwitch ? Rule::kNew : !s.mode ? Rule::kOld : Rule::kMiddle;
		}
		const std::string fallback = s.searched ? " (neither string found in the DLL)" : " (DLL not searched)";
		if (a_in.versionMajor >= 2) {
			*a_why = cs + ", by version" + fallback;
			return Rule::kNew;
		}
		if (a_in.versionMajor >= 0) {
			*a_why = cs + ", by version" + fallback;
			return Rule::kOld;
		}
		std::string mode;
		if (StringIn(a_in.user, "General", "Post Processing Mode", mode) != Kind::kMissing) {
			*a_why = cs + ", SettingsUser has a post-processing mode, by the settings file" + fallback;
			return Rule::kNew;
		}
		std::string block;
		if (Section(a_in.user, "Linear Lighting", block) && ValueOf(block, "enableLinearLighting") == std::string_view::npos) {
			*a_why = cs + ", SettingsUser's Linear Lighting has no enableLinearLighting, by the settings file" + fallback;
			return Rule::kNew;
		}
		*a_why = cs + fallback;
		return Rule::kOld;
	}

	// As WeatherFog.cpp ReadCommunityShaders decided before 0.4.1 (fallbacks: CS 1.9 struct defaults; boot list:
	// not disabled); kept the same for every input.
	inline Result OldRule(const Input& a_in)
	{
		Result r;
		r.rule = Rule::kOld;
		if (a_in.def.empty() && a_in.user.empty()) {
			r.reason = "CS settings not readable";
			return r;
		}
		const bool disabledAtBoot = CsValue(a_in.def, a_in.user, "Disable at Boot", "LinearLighting", 0.0) != 0.0;
		const bool enabled = CsValue(a_in.def, a_in.user, "Linear Lighting", "enableLinearLighting", 0.0) != 0.0;
		r.on = !disabledAtBoot && enabled;
		r.reason = disabledAtBoot ? "disabled at boot" : enabled ? "enableLinearLighting on" : "enableLinearLighting off";
		return r;
	}

	// The steps the middle and new rules share: the usable SettingsUser text, the boot list, LinearLighting.ini, then
	// the post-processing mode as PostProcessingMode.cpp resolves it.
	struct ModeSteps
	{
		std::string_view user;          // SettingsUser.json, or "" when CS would not use it
		bool             stopped{ false };   // Linear Lighting is off before the mode matters (from says why)
		bool             ppLoaded{ false };
		bool             packRan{ false };   // a preset pack's pipeline chose the mode and it runs as chosen
		Mode             mode{ Mode::kVanilla };
		std::string      from;
		std::string      assumed;

		void Assume(std::string_view a_what)
		{
			assumed += assumed.empty() ? "" : "; ";
			assumed += a_what;
		}
	};

	inline ModeSteps ResolveMode(const Input& a_in)
	{
		ModeSteps s;
		// CS reads nothing from a file it cannot parse (ReadJsonObject): code defaults then.
		const bool userOk = LooksLikeObject(a_in.user);
		s.user = userOk ? std::string_view(a_in.user) : std::string_view();
		if (!userOk) {
			s.Assume(a_in.user.empty() ? "no SettingsUser.json: CS defaults" : "SettingsUser.json is not one JSON object: CS defaults");
		}
		const auto bootOff = [&](std::string_view a_feature) {
			bool v = false;
			return BoolIn(s.user, "Disable at Boot", a_feature, v) == Kind::kValue && v;
		};
		if (bootOff("LinearLighting")) {
			s.stopped = true;
			s.from = "Linear Lighting disabled at boot";
			return s;
		}
		if (a_in.linearLightingIni == File::kMissing) {
			s.stopped = true;
			s.from = "Shaders/Features/LinearLighting.ini missing (feature not loaded)";
			return s;
		}
		s.ppLoaded = !bootOff("PostProcessing") && a_in.postProcessingIni != File::kMissing;
		const bool e11Off = bootOff("Effects11") || a_in.effects11Ini == File::kMissing;
		const bool noPreset = a_in.effects11Preset == File::kMissing;
		// ResolveDefaultMode: Effects11 when it has a compiled preset, else PostProcessing when loaded, else Vanilla.
		const auto defaultMode = [&](std::string_view a_because) {
			if (!e11Off && a_in.effects11Preset == File::kPresent) {
				s.Assume(std::string(a_because) + ": the Effects 11 preset found on disk compiles");
				return Mode::kEffects11;
			}
			if (!e11Off && a_in.effects11Preset == File::kUnknown) {
				s.Assume(std::string(a_because) + ": no compiled Effects 11 preset");
			}
			return s.ppLoaded ? Mode::kPostProcessing : Mode::kVanilla;
		};

		std::string   text;
		Mode          saved{};
		const bool    hasSaved = StringIn(s.user, "General", "Post Processing Mode", text) == Kind::kValue && ParseMode(text, saved);
		std::string   packText;
		Mode          pack{};
		const bool    hasPack = StringIn(s.user, "Presets", "pipeline", packText) == Kind::kValue && ParseMode(packText, pack);
		std::uint32_t savedRevision = 0;
		std::uint32_t packRevision = 0;
		if (UnsignedIn(s.user, "General", "Post Processing Mode Pack Revision", savedRevision) != Kind::kValue) savedRevision = 0;
		if (UnsignedIn(s.user, "Presets", "pipelineRevision", packRevision) != Kind::kValue) packRevision = 0;

		Mode chosen = Mode::kVanilla;
		bool detect = false;
		bool fromPack = false;
		if (hasPack && (!hasSaved || savedRevision != packRevision)) {
			chosen = pack;
			fromPack = true;
			s.from = std::string("preset pack ") + ModeName(pack);
		} else if (hasSaved) {
			chosen = saved;
			s.from = std::string("saved ") + ModeName(saved);
		} else {
			detect = true;
		}
		if (detect) {
			s.mode = defaultMode("mode not saved");
			s.from = std::string("mode ") + ModeName(s.mode) + " (not saved)";
		} else if (chosen == Mode::kPostProcessing && !s.ppLoaded) {
			s.mode = defaultMode("PostProcessing cannot run");
			s.from += std::string(", cannot run (Post Processing not loaded): ") + ModeName(s.mode);
		} else if (chosen == Mode::kEffects11 && (e11Off || noPreset)) {
			s.mode = defaultMode("Effects11 cannot run");
			s.from += std::string(e11Off ? ", cannot run (Effects 11 not loaded): " : ", cannot run (no Effects 11 preset on disk): ") + ModeName(s.mode);
		} else {
			s.mode = chosen;
			s.packRan = fromPack;
			if (s.mode == Mode::kEffects11) {
				s.Assume(a_in.effects11Preset == File::kPresent ? "the Effects 11 preset found on disk compiles" : "Effects 11 has a compiled preset");
			}
		}
		return s;
	}

	inline Result NewRule(const Input& a_in)
	{
		ModeSteps s = ResolveMode(a_in);
		Result    r;
		r.rule = Rule::kNew;
		if (!s.stopped) {
			if (s.mode == Mode::kPostProcessing) {
				r.on = true;
			} else if (s.mode == Mode::kEffects11) {
				// Only Bottled has the key; CS dev keeps Linear Lighting off with Effects 11 active, whatever the file says.
				const auto& d = a_in.dllStrings;
				bool        with = false;
				const bool  saved = BoolIn(s.user, "Linear Lighting", "useWithEffects11", with) == Kind::kValue && with;
				r.on = saved && d.searched && d.withEffects11;
				if (d.searched && d.withEffects11) {
					s.from += r.on ? ", useWithEffects11 on" : ", useWithEffects11 off";
				} else if (d.searched) {
					s.from += ", Effects 11 active (this build has no useWithEffects11)";
				} else if (saved) {
					s.from += ", useWithEffects11 on in the file, not applied";
					s.Assume("DLL not searched: useWithEffects11 applied only for a DLL that holds it (Bottled Shaders)");
				} else {
					s.from += ", useWithEffects11 off";
				}
			}
		}
		r.reason = s.from;
		r.assumed = s.assumed;
		return r;
	}

	inline Result MiddleRule(const Input& a_in)
	{
		ModeSteps s = ResolveMode(a_in);
		Result    r;
		r.rule = Rule::kMiddle;
		const std::string steps = s.assumed;
		s.assumed = "middle-generation rule from source";
		if (!steps.empty()) {
			s.Assume(steps);
		}
		if (!s.stopped) {
			bool          enabled = true;   // the struct default (uint); a value equal to it is not saved
			std::uint32_t v = 0;
			const Kind    kind = NumberIn(s.user, "Linear Lighting", "enableLinearLighting", v);
			if (kind == Kind::kValue) {
				enabled = v != 0u;
				s.from += enabled ? ", enableLinearLighting on" : ", enableLinearLighting off";
			} else if (kind == Kind::kMissing && NumberIn(s.user, "Linear Lighting", "mode", v) == Kind::kValue) {
				enabled = v == 1u;   // o_json.value("mode", 0u) == 1u
				s.from += enabled ? ", legacy mode 1 (on)" : ", legacy mode not 1 (off)";
			} else if (kind == Kind::kMissing) {
				s.from += ", enableLinearLighting not saved (default on)";
			} else {
				s.Assume("enableLinearLighting is not a number: its default (on)");
			}
			// A preset pack's PostProcessing turns the switch on at startup (PostProcessingMode.cpp ApplyPending,
			// pendingFromPack).
			if (s.packRan && s.mode == Mode::kPostProcessing && !enabled) {
				enabled = true;
				s.from += ", turned on by the preset pack's PostProcessing";
			}
			// Post Processing loaded and not Vanilla; Effects 11 active keeps it off.
			r.on = enabled && s.mode == Mode::kPostProcessing;
			if (enabled && s.mode == Mode::kEffects11) {
				s.from += ", Effects 11 active (kept off)";
			}
		}
		r.reason = s.from;
		r.assumed = s.assumed;
		return r;
	}

	inline Result Decide(const Input& a_in)
	{
		std::string why;
		const Rule  rule = ChooseRule(a_in, &why);
		Result      r = rule == Rule::kNew ? NewRule(a_in) : rule == Rule::kMiddle ? MiddleRule(a_in) : OldRule(a_in);
		r.reason = std::string(RuleName(r.rule)) + ": " + r.reason + "; " + why;
		return r;
	}
}
