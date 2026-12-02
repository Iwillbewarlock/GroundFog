"""Generates src/VanillaLgtmTable.h from the 5 official Skyrim master ESMs' interior cell LGTM dump.

Usage:
  python -I tools/offline/gen_vanilla_lgtm.py [--stats <stats folder>] [--out src/VanillaLgtmTable.h] [--check]

Reads only (never writes) stats/cell_vanilla.jsonl and stats/lgtm.jsonl produced by houseCARL
from Skyrim.esm, Update.esm, Dawnguard.esm, HearthFires.esm, and Dragonborn.esm.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys

log = logging.getLogger("gen_vanilla_lgtm")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_STATS = "D:/DEV/GroundFog-handoff/indoor-fog-reference/stats"
DEFAULT_OUT = os.path.join(REPO_ROOT, "src", "VanillaLgtmTable.h")

PLUGINS = (
    "skyrim.esm",
    "update.esm",
    "dawnguard.esm",
    "hearthfires.esm",
    "dragonborn.esm",
)
PLUGIN_INDEX = {name: i for i, name in enumerate(PLUGINS)}

# Matches VanillaLgtm::KindFromEditorId in the generated header.
KIND_ENUM = {
    "crypt": "PresetKind::kCrypt",
    "icecave": "PresetKind::kIceCave",
    "hive": "PresetKind::kHive",
    "dwemer": "PresetKind::kDwemer",
    "mine": "PresetKind::kMine",
    "cave": "PresetKind::kCave",
    "fortcellar": "PresetKind::kFortCellar",
}


def _is_trail_boundary(raw: str, idx: int, prev_char: str) -> bool:
    if idx >= len(raw):
        return True
    ch = raw[idx]
    if not ch.isalpha():
        return True
    if ch.isupper():
        if prev_char.islower():
            return True
        # ALL-CAPS token (e.g. MINEClose vs MINERAL_HALL): only a boundary if next char starts a lowercase word
        return idx + 1 < len(raw) and raw[idx + 1].islower()
    return False


def has_token_prefix(raw: str, token_lower: str, whole_word: bool = False) -> bool:
    """Case-insensitive match anchored at a CamelCase or non-letter boundary.

    When whole_word is True (short tokens like 'mine' / 'cave'), also requires a trailing
    word boundary (end, non-letter, CamelCase boundary, or plural 's' + boundary)
    to prevent false positives such as 'MineralHall', 'MINERAL_HALL_LT', or 'CAVEAT_SANCTUM_LT'.
    """
    n = len(token_lower)
    if n == 0 or len(raw) < n:
        return False
    low = raw.lower()
    start = 0
    while True:
        pos = low.find(token_lower, start)
        if pos == -1:
            return False
        at_boundary = (
            pos == 0
            or not raw[pos - 1].isalpha()
            or (raw[pos - 1].islower() and raw[pos].isupper())
            or (raw[pos - 1].isupper() and raw[pos].isupper() and pos + 1 < len(raw) and raw[pos + 1].islower())
        )
        if at_boundary:
            if not whole_word:
                return True
            end = pos + n
            if _is_trail_boundary(raw, end, raw[end - 1]):
                return True
            if end < len(raw) and raw[end] in ("s", "S") and _is_trail_boundary(raw, end + 1, raw[end]):
                return True
        start = pos + 1


def classify_lgtm_editor_id(ed: str) -> str | None:
    if not ed:
        return None
    if has_token_prefix(ed, "icecave"):
        return "icecave"
    for p in ("draugr", "bleakfalls", "nordic", "ustengrav", "rannveig", "barrow", "crypt"):
        if has_token_prefix(ed, p):
            return "crypt"
    if has_token_prefix(ed, "falmer"):
        return "hive"
    for p in ("dwarven", "dwemer", "nchuandzel", "arkngthamz"):
        if has_token_prefix(ed, p):
            return "dwemer"
    if has_token_prefix(ed, "mine", whole_word=True):
        return "mine"
    if has_token_prefix(ed, "greencave") or has_token_prefix(ed, "watercave") or has_token_prefix(ed, "cavern"):
        return "cave"
    if has_token_prefix(ed, "cave", whole_word=True):
        return "cave"
    for p in ("imperialfort", "helgenkeep"):
        if has_token_prefix(ed, p):
            return "fortcellar"
    return None


def read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            yield json.loads(line)


def build_header(stats_dir: str) -> tuple[str, dict]:
    lgtm_ed: dict[str, str] = {}
    for row in read_jsonl(os.path.join(stats_dir, "lgtm.jsonl")):
        lgtm_ed[row["formid"]] = row.get("editorid") or ""

    entries: list[tuple[int, str, str, str, str]] = []
    counts = collections.Counter()
    total_cells = 0
    seen_keys: set[int] = set()

    for row in read_jsonl(os.path.join(stats_dir, "cell_vanilla.jsonl")):
        total_cells += 1
        fid_str = row["formid"]
        local_hex, plugin_raw = fid_str.split(":", 1)
        plugin_low = plugin_raw.lower()
        if plugin_low not in PLUGIN_INDEX:
            raise ValueError(f"unexpected plugin in cell_vanilla.jsonl: {plugin_raw}")
        local_id = int(local_hex, 16)
        if local_id > 0x00FFFFFF:
            raise ValueError(f"local form id out of 24-bit range: {fid_str}")
        pidx = PLUGIN_INDEX[plugin_low]
        key = (pidx << 24) | local_id
        if key in seen_keys:
            raise ValueError(f"duplicate cell key in cell_vanilla.jsonl: {fid_str}")
        seen_keys.add(key)

        fields = {x["path"]: x.get("value") for x in row.get("fields", [])}
        lt_id = fields.get("LightingTemplate", "")
        lt_name = lgtm_ed.get(lt_id, "") if lt_id else ""
        kind = classify_lgtm_editor_id(lt_name)
        if kind:
            counts[kind] += 1
            entries.append((key, kind, fid_str, row.get("editorid") or "-", lt_name))

    entries.sort(key=lambda e: e[0])

    lines = [
        "#pragma once",
        "",
        "// Static vanilla lighting-template family table for the 5 official Skyrim master plugins.",
        f"// Generated by tools/offline/gen_vanilla_lgtm.py from the vanilla ESM interior cells ({total_cells} cells;",
        f"// {len(entries)} mapped to a specific indoor fog preset kind). Lighting mods such as Lux replace",
        "// the runtime LightingTemplate on over 500 vanilla cells, so vanilla cells look up this table by",
        "// (defining plugin, local FormID) while non-vanilla mod cells fall back to KindFromEditorId().",
        "// Header only, no game types.",
        "",
        "#include <algorithm>",
        "#include <array>",
        "#include <cctype>",
        "#include <cstdint>",
        "#include <optional>",
        "#include <string_view>",
        "",
        "namespace VanillaLgtm",
        "{",
        "\tusing namespace std::string_view_literals;",
        "",
        "\tenum class PresetKind : std::uint8_t",
        "\t{",
        "\t\tkCrypt = 0,",
        "\t\tkIceCave = 1,",
        "\t\tkHive = 2,",
        "\t\tkDwemer = 3,",
        "\t\tkMine = 4,",
        "\t\tkCave = 5,",
        "\t\tkFortCellar = 6,",
        "\t};",
        "",
        "\tinline constexpr std::array<std::string_view, 5> kVanillaPlugins = {",
        '\t\t"skyrim.esm"sv,',
        '\t\t"update.esm"sv,',
        '\t\t"dawnguard.esm"sv,',
        '\t\t"hearthfires.esm"sv,',
        '\t\t"dragonborn.esm"sv,',
        "\t};",
        "",
        "\tinline std::optional<std::uint8_t> VanillaPluginIndex(std::string_view a_pluginLower)",
        "\t{",
        "\t\tfor (std::uint8_t i = 0; i < kVanillaPlugins.size(); ++i) {",
        "\t\t\tif (kVanillaPlugins[i] == a_pluginLower) return i;",
        "\t\t}",
        "\t\treturn std::nullopt;",
        "\t}",
        "",
        "\tinline bool IsVanillaPlugin(std::string_view a_pluginLower) { return VanillaPluginIndex(a_pluginLower).has_value(); }",
        "",
        "\tstruct Entry",
        "\t{",
        "\t\tstd::uint32_t key;    // (pluginIndex << 24) | localFormId",
        "\t\tPresetKind    kind;",
        "\t};",
        "",
        f"\tinline constexpr std::array<Entry, {len(entries)}> kEntries = {{{{",
    ]
    for key, kind, fid_str, cell_ed, lt_name in entries:
        lines.append(f"\t\t{{ 0x{key:08X}u, {KIND_ENUM[kind]} }},   // {fid_str} {cell_ed} ({lt_name})")
    lines.extend([
        "\t}};",
        "",
        "\tinline std::optional<PresetKind> LookupCell(std::string_view a_pluginLower, std::uint32_t a_local)",
        "\t{",
        "\t\tif (a_local > 0x00FFFFFFu) return std::nullopt;",
        "\t\tconst auto idx = VanillaPluginIndex(a_pluginLower);",
        "\t\tif (!idx) return std::nullopt;",
        "\t\tconst std::uint32_t target = (static_cast<std::uint32_t>(*idx) << 24) | a_local;",
        "\t\tconst auto          it = std::lower_bound(kEntries.begin(), kEntries.end(), target,",
        "\t\t\t[](const Entry& a_e, std::uint32_t a_k) { return a_e.key < a_k; });",
        "\t\tif (it == kEntries.end() || it->key != target) return std::nullopt;",
        "\t\treturn it->kind;",
        "\t}",
        "",
        "\t// Case-insensitive match anchored at a CamelCase or non-letter boundary (matches gen_vanilla_lgtm.py).",
        "\t// When a_wholeWord is true (short tokens 'mine' / 'cave'), also requires a trailing word boundary (or plural 's').",
        "\tinline bool HasTokenPrefix(std::string_view a_raw, std::string_view a_tokenLower, bool a_wholeWord = false)",
        "\t{",
        "\t\tif (a_tokenLower.empty() || a_raw.size() < a_tokenLower.size()) return false;",
        "\t\tconst std::size_t limit = a_raw.size() - a_tokenLower.size();",
        "\t\tauto isTrailBoundary = [&](std::size_t a_idx, unsigned char a_prevChar) {",
        "\t\t\tif (a_idx >= a_raw.size()) return true;",
        "\t\t\tconst auto ch = static_cast<unsigned char>(a_raw[a_idx]);",
        "\t\t\tif (!std::isalpha(ch)) return true;",
        "\t\t\tif (std::isupper(ch)) {",
        "\t\t\t\tif (std::islower(a_prevChar)) return true;",
        "\t\t\t\treturn a_idx + 1 < a_raw.size() && std::islower(static_cast<unsigned char>(a_raw[a_idx + 1])) != 0;",
        "\t\t\t}",
        "\t\t\treturn false;",
        "\t\t};",
        "\t\tfor (std::size_t pos = 0; pos <= limit; ++pos) {",
        "\t\t\tconst auto prev = pos > 0 ? static_cast<unsigned char>(a_raw[pos - 1]) : 0u;",
        "\t\t\tconst auto cur = static_cast<unsigned char>(a_raw[pos]);",
        "\t\t\tconst auto next = pos + 1 < a_raw.size() ? static_cast<unsigned char>(a_raw[pos + 1]) : 0u;",
        "\t\t\tconst bool atBoundary = pos == 0 || !std::isalpha(prev) || (std::islower(prev) && std::isupper(cur)) ||",
        "\t\t\t                        (std::isupper(prev) && std::isupper(cur) && pos + 1 < a_raw.size() && std::islower(next));",
        "\t\t\tif (!atBoundary) continue;",
        "\t\t\tbool match = true;",
        "\t\t\tfor (std::size_t j = 0; j < a_tokenLower.size(); ++j) {",
        "\t\t\t\tif (static_cast<char>(std::tolower(static_cast<unsigned char>(a_raw[pos + j]))) != a_tokenLower[j]) {",
        "\t\t\t\t\tmatch = false;",
        "\t\t\t\t\tbreak;",
        "\t\t\t\t}",
        "\t\t\t}",
        "\t\t\tif (!match) continue;",
        "\t\t\tif (!a_wholeWord) return true;",
        "\t\t\tconst std::size_t end = pos + a_tokenLower.size();",
        "\t\t\tif (isTrailBoundary(end, static_cast<unsigned char>(a_raw[end - 1]))) return true;",
        "\t\t\tif (end < a_raw.size() && (a_raw[end] == 's' || a_raw[end] == 'S') &&",
        "\t\t\t    isTrailBoundary(end + 1, static_cast<unsigned char>(a_raw[end]))) return true;",
        "\t\t}",
        "\t\treturn false;",
        "\t}",
        "",
        "\t// Runtime lighting-template EditorID fallback for non-vanilla mod cells.",
        "\tinline std::optional<PresetKind> KindFromEditorId(std::string_view a_lgtmEditorId)",
        "\t{",
        "\t\tif (a_lgtmEditorId.empty()) return std::nullopt;",
        '\t\tif (HasTokenPrefix(a_lgtmEditorId, "icecave"sv)) return PresetKind::kIceCave;',
        '\t\tfor (const auto p : { "draugr"sv, "bleakfalls"sv, "nordic"sv, "ustengrav"sv, "rannveig"sv, "barrow"sv, "crypt"sv }) {',
        "\t\t\tif (HasTokenPrefix(a_lgtmEditorId, p)) return PresetKind::kCrypt;",
        "\t\t}",
        '\t\tif (HasTokenPrefix(a_lgtmEditorId, "falmer"sv)) return PresetKind::kHive;',
        '\t\tfor (const auto p : { "dwarven"sv, "dwemer"sv, "nchuandzel"sv, "arkngthamz"sv }) {',
        "\t\t\tif (HasTokenPrefix(a_lgtmEditorId, p)) return PresetKind::kDwemer;",
        "\t\t}",
        '\t\tif (HasTokenPrefix(a_lgtmEditorId, "mine"sv, true)) return PresetKind::kMine;',
        '\t\tfor (const auto p : { "greencave"sv, "watercave"sv, "cavern"sv }) {',
        "\t\t\tif (HasTokenPrefix(a_lgtmEditorId, p)) return PresetKind::kCave;",
        "\t\t}",
        '\t\tif (HasTokenPrefix(a_lgtmEditorId, "cave"sv, true)) return PresetKind::kCave;',
        '\t\tfor (const auto p : { "imperialfort"sv, "helgenkeep"sv }) {',
        "\t\t\tif (HasTokenPrefix(a_lgtmEditorId, p)) return PresetKind::kFortCellar;",
        "\t\t}",
        "\t\treturn std::nullopt;",
        "\t}",
        "}",
        "",
    ])

    stats = {
        "total_vanilla_cells": total_cells,
        "mapped_entries": len(entries),
        "by_kind": dict(sorted(counts.items())),
    }
    return "\n".join(lines), stats


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stats", default=DEFAULT_STATS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="verify generated output matches existing header without writing")
    args = ap.parse_args()

    cell_path = os.path.join(args.stats, "cell_vanilla.jsonl")
    lgtm_path = os.path.join(args.stats, "lgtm.jsonl")
    if not (os.path.isfile(cell_path) and os.path.isfile(lgtm_path)):
        log.error("missing cell_vanilla.jsonl or lgtm.jsonl in %s", args.stats)
        return 2

    text, stats = build_header(args.stats)
    log.info("%s", json.dumps(stats, ensure_ascii=False))
    if args.check:
        try:
            with open(args.out, encoding="utf-8", newline="") as f:
                same = f.read() == text
        except FileNotFoundError:
            same = False
        log.info("header %s: %s", args.out, "same" if same else "DIFFERS")
        return 0 if same else 1

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    log.info("wrote %s (%d entries)", args.out, stats["mapped_entries"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
