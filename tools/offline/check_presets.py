#!/usr/bin/env python3
"""Offline gate for the GroundFog INI presets and the settings page's one-click presets.

Checks (exit 0 when every check passes, 1 otherwise; INFO/WARN lines never fail the run):
  1. The four INIs (dist/SKSE/Plugins/GroundFog.ini and presets/GroundFog_{1,2,3}_*.ini) have the same sections
     and keys, no key twice in a section, and [WeatherOverrides]/[Regions]/[Worldspaces] hold no live key
     (Settings.cpp ParseFile: the shipped ini must keep them as comments only).
  2. GroundFog.ini equals GroundFog_1_SkyrimVanilla.ini byte for byte (and parsed).
  3. Every key whose value differs among the three presets is written by Menu.cpp's preset halves
     (AssignOutdoorPreset + AssignIndoorPreset, which ApplyOutdoorPreset / ApplyIndoorPreset / ApplyFullPreset call;
     else a key changed by one preset survives a switch to another), and each FullPreset field is assigned to a
     Settings variable and written to the ini exactly once, to the variable Settings.cpp reads for that key.
  4. kPresetVanilla / kPresetNature / kPresetCartoon match their INI within 1e-6 (relative for values over 1).
  5. Every numeric value of the four INIs lies inside its Settings.cpp ReadFloat/ReadInt/ReadBool range
     (ReadInt values integral, ReadBool values 0 or 1), and every preset value lies inside its settings-page slider.
  6. LowSpec.h has EXPECTED_LOWSPEC entries, no key twice; every key is in GroundFog.ini exactly once, is read by
     Settings.cpp and its preset value lies inside that read's range; [General] LowSpec = 0 in all four INIs.
  7. The outdoor and indoor halves split the FullPreset fields with no overlap: AssignOutdoorPreset writes only
     [Render]/[Wind] keys (24 fields), AssignIndoorPreset only [Interior] keys (12 fields), 24 + 12 = all fields;
     ApplyOutdoorPreset calls only the outdoor half, ApplyIndoorPreset only the indoor half, ApplyFullPreset both,
     each with HoldReload and exactly one WriteValues batch and no Settings assignment of its own.

The INI is parsed the way Settings.cpp ParseText does it: UTF-8 BOM dropped, text after ';' or '#' cut, trimmed,
section and key lower-cased. Standard library only, Python 3.10+.

    python -I tools/offline/check_presets.py [--root <repo>] [--verbose]
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("check_presets")

DEFAULT_INI = Path("dist/SKSE/Plugins/GroundFog.ini")
PRESET_INIS = {
    "kPresetVanilla": Path("dist/SKSE/Plugins/presets/GroundFog_1_SkyrimVanilla.ini"),
    "kPresetNature": Path("dist/SKSE/Plugins/presets/GroundFog_2_RealisticNature.ini"),
    "kPresetCartoon": Path("dist/SKSE/Plugins/presets/GroundFog_3_Cartoon.ini"),
}
MENU_CPP = Path("src/Menu.cpp")
SETTINGS_CPP = Path("src/Settings.cpp")
LOWSPEC_H = Path("src/LowSpec.h")
COMMENT_ONLY_SECTIONS = ("weatheroverrides", "regions", "worldspaces")
EXPECTED_FIELDS = 36
EXPECTED_LOWSPEC = 18   # LowSpec.h kEntries (0.5.0: + [Interior] StylizedMix, [Wind] CliffCascade, [Render] FlowNoise)
# Menu.cpp preset halves: function name -> (ini sections it may write, expected field count)
HALVES = {
    "AssignOutdoorPreset": ({"render", "wind"}, 24),
    "AssignIndoorPreset": ({"interior"}, 12),
}
# Menu.cpp apply functions -> the halves each must call (once each), and no other
APPLIES = {
    "ApplyOutdoorPreset": ("AssignOutdoorPreset",),
    "ApplyIndoorPreset": ("AssignIndoorPreset",),
    "ApplyFullPreset": ("AssignOutdoorPreset", "AssignIndoorPreset"),
}
TOLERANCE = 1e-6


# ---------------------------------------------------------------------------------------------------------------
# INI


@dataclass
class Ini:
    path: Path
    values: dict[str, str] = field(default_factory=dict)        # "section|key" -> value (last one wins, as Settings)
    lines: dict[str, list[int]] = field(default_factory=dict)   # "section|key" -> line numbers it appears on
    sections: list[str] = field(default_factory=list)


def parse_ini(path: Path) -> Ini:
    ini = Ini(path)
    section = ""
    text = path.read_bytes().decode("utf-8")
    if text.startswith("﻿"):
        text = text[1:]
    for number, raw in enumerate(text.splitlines(), start=1):
        line = re.split(r"[;#]", raw, maxsplit=1)[0].strip(" \t\r\n")
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            if section not in ini.sections:
                ini.sections.append(section)
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        full = f"{section}|{key.strip().lower()}"
        ini.values[full] = value.strip()
        ini.lines.setdefault(full, []).append(number)
    return ini


def to_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(1.0, abs(b))


# ---------------------------------------------------------------------------------------------------------------
# C++ sources


def strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def function_body(text: str, signature: str) -> str:
    start = text.find(signature)
    if start < 0:
        raise ValueError(f"'{signature}' not found")
    brace = text.find("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : i]
    raise ValueError(f"unbalanced braces after '{signature}'")


@dataclass
class MenuPresets:
    fields: list[str]
    presets: dict[str, list[float]]                  # "kPresetVanilla" -> 36 values in field order
    assigned: dict[str, list[str]]                   # field -> Settings variables it is assigned to (both halves)
    edits: dict[str, list[tuple[str, str]]]          # field -> (section, key) it is written to (both halves)
    sliders: dict[str, tuple[float, float, int]]     # "section|key" -> (min, max, line)
    half_assigned: dict[str, dict[str, list[str]]]   # half function -> field -> Settings variables
    half_edits: dict[str, dict[str, list[tuple[str, str]]]]   # half function -> field -> (section, key)
    apply_bodies: dict[str, str]                     # apply function -> its body (comments stripped)


def parse_menu(path: Path) -> MenuPresets:
    raw = path.read_text(encoding="utf-8")
    text = strip_cpp_comments(raw)

    struct = function_body(text, "struct FullPreset")
    fields: list[str] = []
    for decl in re.findall(r"float\s+([^;]+);", struct):
        fields += [name.strip() for name in decl.split(",")]

    presets: dict[str, list[float]] = {}
    for name, body in re.findall(r"constexpr\s+FullPreset\s+(\w+)\s*\{(.*?)\};", text, flags=re.S):
        numbers = re.findall(r"(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)f?\b", re.sub(r'"[^"]*"', "", body))
        presets[name] = [float(n) for n in numbers]

    assigned: dict[str, list[str]] = {}
    edits: dict[str, list[tuple[str, str]]] = {}
    half_assigned: dict[str, dict[str, list[str]]] = {}
    half_edits: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for half in HALVES:
        body = function_body(text, f"void {half}(")
        ha = half_assigned.setdefault(half, {})
        he = half_edits.setdefault(half, {})
        for var, fld in re.findall(r"Settings::(\w+)\s*=\s*a_p\.(\w+)\s*;", body):
            assigned.setdefault(fld, []).append(var)
            ha.setdefault(fld, []).append(var)
        for sec, key, fld in re.findall(r'\{\s*"(\w+)"\s*,\s*"(\w+)"\s*,\s*Number\(\s*a_p\.(\w+)\s*\)\s*\}', body):
            edits.setdefault(fld, []).append((sec, key))
            he.setdefault(fld, []).append((sec, key))
    apply_bodies = {name: function_body(text, f"void {name}(") for name in APPLIES}

    sliders: dict[str, tuple[float, float, int]] = {}
    slider = re.compile(
        r'\b(?:Float|FloatOnRelease|Int)\(\s*\{[^{}]*\}\s*,\s*"(\w+)"\s*,\s*"(\w+)"\s*,\s*Settings::\w+\s*,\s*'
        r"(-?[\d.]+)f?\s*,\s*(-?[\d.]+)f?"
    )
    for m in slider.finditer(raw):
        sliders[f"{m.group(1).lower()}|{m.group(2).lower()}"] = (
            float(m.group(3)), float(m.group(4)), raw.count("\n", 0, m.start()) + 1)
    return MenuPresets(fields, presets, assigned, edits, sliders, half_assigned, half_edits, apply_bodies)


@dataclass
class Read:
    kind: str           # Float / Int / Bool
    var: str
    lo: float
    hi: float
    line: int


def parse_settings(path: Path) -> dict[str, Read]:
    raw = path.read_text(encoding="utf-8")
    reads: dict[str, Read] = {}
    pattern = re.compile(
        r'Read(Float|Int|Bool)\(\s*L"(\w+)"\s*,\s*L"(\w+)"\s*,\s*(\w+)\s*(?:,\s*([-\d.e]+)f?\s*,\s*([-\d.e]+)f?)?\s*\)')
    for m in pattern.finditer(raw):
        kind, sec, key, var, lo, hi = m.groups()
        if kind == "Bool":
            lo, hi = "0", "1"
        reads[f"{sec.lower()}|{key.lower()}"] = Read(kind, var, float(lo), float(hi), raw.count("\n", 0, m.start()) + 1)
    return reads


def parse_lowspec(path: Path) -> list[tuple[str, str, int]]:
    raw = path.read_text(encoding="utf-8")
    table = raw[raw.find("kEntries[]") :]
    table = table[: table.find("};")]
    return [(k, v, int(lvl)) for k, v, lvl in re.findall(r'\{\s*"([\w|]+)"\s*,\s*"([^"]*)"\s*,\s*(\d+)', table)]


# ---------------------------------------------------------------------------------------------------------------
# checks


class Report:
    def __init__(self) -> None:
        self.failures: dict[str, list[str]] = {}

    def check(self, name: str, problems: list[str], summary: str) -> None:
        if problems:
            self.failures[name] = problems
            log.error("FAIL %s: %d problem(s)", name, len(problems))
            for p in problems:
                log.error("    - %s", p)
        else:
            log.info("PASS %s: %s", name, summary)


def check_key_sets(inis: dict[str, Ini]) -> list[str]:
    problems: list[str] = []
    ref_name, ref = next(iter(inis.items()))
    for name, ini in inis.items():
        for key, lines in ini.lines.items():
            if len(lines) > 1:
                problems.append(f"{ini.path.name}: [{key.replace('|', '] ')} appears {len(lines)} times (lines {lines})")
        for sec in COMMENT_ONLY_SECTIONS:
            live = [k for k in ini.values if k.startswith(sec + "|")]
            if live:
                problems.append(f"{ini.path.name}: [{sec}] must hold comments only, has {live}")
        if name == ref_name:
            continue
        missing = sorted(set(ref.values) - set(ini.values))
        extra = sorted(set(ini.values) - set(ref.values))
        if missing:
            problems.append(f"{ini.path.name}: missing keys present in {ref.path.name}: {missing}")
        if extra:
            problems.append(f"{ini.path.name}: keys not in {ref.path.name}: {extra}")
        if ini.sections != ref.sections:
            problems.append(f"{ini.path.name}: section order {ini.sections} differs from {ref.sections}")
    return problems


def check_default_is_vanilla(root: Path, inis: dict[str, Ini]) -> list[str]:
    a = (root / DEFAULT_INI).read_bytes()
    b = (root / PRESET_INIS["kPresetVanilla"]).read_bytes()
    problems: list[str] = []
    if a != b:
        problems.append(f"{DEFAULT_INI} and {PRESET_INIS['kPresetVanilla']} differ in bytes ({len(a)} vs {len(b)})")
    if inis["default"].values != inis["kPresetVanilla"].values:
        diff = sorted(k for k in set(inis["default"].values) | set(inis["kPresetVanilla"].values)
                      if inis["default"].values.get(k) != inis["kPresetVanilla"].values.get(k))
        problems.append(f"parsed values differ for {diff}")
    return problems


def field_keys(menu: MenuPresets) -> dict[str, str]:
    return {f: f"{e[0][0].lower()}|{e[0][1].lower()}" for f, e in menu.edits.items() if e}


def check_apply_coverage(menu: MenuPresets, inis: dict[str, Ini], reads: dict[str, Read]) -> list[str]:
    problems: list[str] = []
    if len(menu.fields) != EXPECTED_FIELDS:
        problems.append(f"FullPreset has {len(menu.fields)} fields, expected {EXPECTED_FIELDS}")
    for f in menu.fields:
        if len(menu.assigned.get(f, [])) != 1:
            problems.append(f"field {f}: assigned to Settings {len(menu.assigned.get(f, []))} times {menu.assigned.get(f)}")
        if len(menu.edits.get(f, [])) != 1:
            problems.append(f"field {f}: written to the ini {len(menu.edits.get(f, []))} times {menu.edits.get(f)}")
    for f in set(menu.assigned) | set(menu.edits):
        if f not in menu.fields:
            problems.append(f"a preset half uses a_p.{f}, not a FullPreset field")
    keys = field_keys(menu)
    for f, key in keys.items():
        read = reads.get(key)
        var = (menu.assigned.get(f) or ["?"])[0]
        if read is None:
            problems.append(f"field {f} writes [{key}], which Settings.cpp never reads")
        elif read.var != var:
            problems.append(f"field {f}: assigns Settings::{var} but Settings.cpp:{read.line} reads [{key}] into {read.var}")
    written = set(keys.values())
    if len(written) != len(keys):
        problems.append("two FullPreset fields write the same ini key")
    presets = [inis[n] for n in PRESET_INIS]
    differing = sorted(k for k in presets[0].values
                       if len({p.values.get(k) if to_float(p.values.get(k, "")) is None else round(float(p.values[k]), 9)
                               for p in presets}) > 1)
    log.info("INFO keys that differ among the three presets: %d %s", len(differing), differing)
    for k in differing:
        if k not in written:
            vals = ", ".join(f"{p.path.name}={p.values.get(k)}" for p in presets)
            problems.append(f"[{k}] differs among presets ({vals}) but no preset half writes it: residual value")
    unused = sorted(written - set(differing))
    if unused:
        log.info("INFO keys the preset halves write that are equal in all three presets: %s", unused)
    return problems


def check_split(menu: MenuPresets) -> list[str]:
    problems: list[str] = []
    owner: dict[str, list[str]] = {}
    for half, (sections, expected) in HALVES.items():
        ha = menu.half_assigned.get(half, {})
        he = menu.half_edits.get(half, {})
        if set(ha) != set(he):
            problems.append(f"{half}: fields assigned {sorted(set(ha) - set(he))} but not written, "
                            f"written {sorted(set(he) - set(ha))} but not assigned")
        if len(he) != expected:
            problems.append(f"{half} writes {len(he)} fields, expected {expected}")
        for f, places in he.items():
            owner.setdefault(f, []).append(half)
            for sec, key in places:
                if sec.lower() not in sections:
                    problems.append(f"{half}: field {f} writes [{sec}] {key}, outside its sections {sorted(sections)}")
    for f in menu.fields:
        halves = owner.get(f, [])
        if len(halves) != 1:
            problems.append(f"field {f} is written by {len(halves)} halves {halves} (expected exactly one)")
    total = sum(n for _, n in HALVES.values())
    if total != len(menu.fields):
        problems.append(f"halves expect {total} fields in all, FullPreset has {len(menu.fields)}")
    for name, wanted in APPLIES.items():
        body = menu.apply_bodies.get(name, "")
        for half in HALVES:
            n = len(re.findall(rf"\b{half}\s*\(", body))
            want = 1 if half in wanted else 0
            if n != want:
                problems.append(f"{name} calls {half} {n} times, expected {want}")
        writes = list(re.finditer(r"\bSettings::WriteValues\s*\(", body))
        if len(writes) != 1:
            problems.append(f"{name}: expected exactly one Settings::WriteValues batch")
        hold = re.search(r"\bSettings::HoldReload\s*\(", body)
        if not hold or (len(writes) == 1 and hold.start() >= writes[0].start()):
            problems.append(f"{name}: expected Settings::HoldReload() before Settings::WriteValues()")
        own = re.findall(r"\bSettings::(\w+)\s*=", body)
        if own:
            problems.append(f"{name} assigns Settings {own} itself instead of through a half (bypasses checks 3 and 7)")
    return problems


def check_preset_values(menu: MenuPresets, inis: dict[str, Ini]) -> list[str]:
    problems: list[str] = []
    keys = field_keys(menu)
    for name in PRESET_INIS:
        values = menu.presets.get(name)
        if values is None:
            problems.append(f"{name} not found in Menu.cpp")
            continue
        if len(values) != len(menu.fields):
            problems.append(f"{name} has {len(values)} numbers, FullPreset has {len(menu.fields)} fields")
            continue
        ini = inis[name]
        for f, v in zip(menu.fields, values):
            key = keys.get(f)
            text = ini.values.get(key or "")
            ini_v = to_float(text) if text is not None else None
            if ini_v is None:
                problems.append(f"{name}.{f}: [{key}] missing or not a number in {ini.path.name} ({text!r})")
            elif not close(v, ini_v):
                problems.append(f"{name}.{f} = {v:g} but {ini.path.name}:{ini.lines[key][-1]} [{key}] = {text}")
    return problems


def check_ranges(menu: MenuPresets, inis: dict[str, Ini], reads: dict[str, Read]) -> list[str]:
    problems: list[str] = []
    unread: set[str] = set()
    for name, ini in inis.items():
        for key, text in ini.values.items():
            read = reads.get(key)
            if read is None:
                unread.add(key)
                continue
            v = to_float(text)
            if v is None:
                problems.append(f"{ini.path.name}:{ini.lines[key][-1]} [{key}] = {text!r} is not a number (Settings.cpp:{read.line})")
                continue
            if not (read.lo <= v <= read.hi):
                problems.append(f"{ini.path.name}:{ini.lines[key][-1]} [{key}] = {text} outside Settings.cpp:{read.line} [{read.lo:g}, {read.hi:g}]")
            if read.kind in ("Int", "Bool") and v != int(v):
                problems.append(f"{ini.path.name}:{ini.lines[key][-1]} [{key}] = {text} is not an integer (Read{read.kind})")
    log.info("INFO keys in the INIs that Settings::Load does not read (read elsewhere or by list parsers): %d %s",
             len(unread), sorted(unread))
    keys = field_keys(menu)
    for name in PRESET_INIS:
        for f, v in zip(menu.fields, menu.presets.get(name, [])):
            key = keys.get(f, "")
            if key in menu.sliders:
                lo, hi, line = menu.sliders[key]
                if not (lo <= v <= hi):
                    problems.append(f"{name}.{f} = {v:g} outside its slider Menu.cpp:{line} [{lo:g}, {hi:g}] (touching it would clamp)")
            else:
                log.info("INFO %s.%s [%s] has no slider on the settings page", name, f, key)
    narrower = []
    for key, (lo, hi, line) in sorted(menu.sliders.items()):
        read = reads.get(key)
        if read and (lo > read.lo or hi < read.hi):
            narrower.append(f"[{key}] slider Menu.cpp:{line} [{lo:g}, {hi:g}] vs ini Settings.cpp:{read.line} [{read.lo:g}, {read.hi:g}]")
        if read and (lo < read.lo or hi > read.hi):
            problems.append(f"[{key}] slider Menu.cpp:{line} [{lo:g}, {hi:g}] reaches outside the ini range Settings.cpp:{read.line} [{read.lo:g}, {read.hi:g}]")
    log.info("INFO sliders narrower than the ini range (clamped only when touched): %d", len(narrower))
    for n in narrower:
        log.info("    %s", n)
    return problems


def check_lowspec(inis: dict[str, Ini], entries: list[tuple[str, str, int]], reads: dict[str, Read]) -> list[str]:
    problems: list[str] = []
    if not entries:
        return ["no kEntries parsed from LowSpec.h"]
    if len(entries) != EXPECTED_LOWSPEC:
        problems.append(f"LowSpec.h kEntries has {len(entries)} entries, expected {EXPECTED_LOWSPEC} (update EXPECTED_LOWSPEC "
                        f"with the table, the GroundFog.ini [General] comment and the Menu.cpp low-spec texts)")
    keys = [k for k, _, _ in entries]
    for key in sorted({k for k in keys if keys.count(k) > 1}):
        problems.append(f"LowSpec key [{key}] is listed {keys.count(key)} times in kEntries")
    default = inis["default"]
    for key, value, level in entries:
        n = len(default.lines.get(key, []))
        if n != 1:
            problems.append(f"LowSpec key [{key}] appears {n} times in {default.path.name}")
        if level not in (1, 2):
            problems.append(f"LowSpec key [{key}] has level {level}, expected 1 or 2 ([General] LowSpec range)")
        # The preset value goes through the same Settings.cpp read as an ini value: a wrong section or key would be
        # silently ignored, an out-of-range value silently clamped.
        read = reads.get(key)
        v = to_float(value)
        if read is None:
            problems.append(f"LowSpec key [{key}] is never read by Settings.cpp (wrong section or key name?)")
        elif v is None:
            problems.append(f"LowSpec [{key}] = {value!r} is not a number (Settings.cpp:{read.line})")
        elif not (read.lo <= v <= read.hi) or (read.kind in ("Int", "Bool") and v != int(v)):
            problems.append(f"LowSpec [{key}] = {value} outside Settings.cpp:{read.line} Read{read.kind} [{read.lo:g}, {read.hi:g}]")
    for name, ini in inis.items():
        if ini.values.get("general|lowspec") is None or to_float(ini.values["general|lowspec"]) != 0:
            problems.append(f"{ini.path.name}: [General] LowSpec = {ini.values.get('general|lowspec')!r}, expected 0")
    # INFO: LowSpec::Apply replaces only values still at the shipped value, so a preset that moves one keeps it.
    for name in ("kPresetNature", "kPresetCartoon"):
        moved = [f"{k}={inis[name].values.get(k)} (shipped {default.values.get(k)}, low {v})"
                 for k, v, _ in entries
                 if to_float(inis[name].values.get(k, "")) is not None and to_float(default.values.get(k, "")) is not None
                 and not close(float(inis[name].values[k]), float(default.values[k]))]
        log.info("INFO after %s, LowSpec keeps the user's value for %d key(s): %s", name, len(moved), moved)
    return problems


# ---------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="repository root")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s", stream=sys.stdout)

    root: Path = args.root.resolve()
    needed = [DEFAULT_INI, *PRESET_INIS.values(), MENU_CPP, SETTINGS_CPP, LOWSPEC_H]
    missing = [str(p) for p in needed if not (root / p).is_file()]
    if missing:
        log.error("FAIL: files not found under %s: %s (pass --root <repository root>)", root, missing)
        return 1

    inis = {"default": parse_ini(root / DEFAULT_INI)}
    inis.update({name: parse_ini(root / p) for name, p in PRESET_INIS.items()})
    menu = parse_menu(root / MENU_CPP)
    reads = parse_settings(root / SETTINGS_CPP)
    entries = parse_lowspec(root / LOWSPEC_H)
    log.info("parsed: %d keys per ini, %d Settings reads, %d FullPreset fields, %d sliders, %d LowSpec entries",
             len(inis["default"].values), len(reads), len(menu.fields), len(menu.sliders), len(entries))

    report = Report()
    report.check("1 key sets", check_key_sets(inis), f"{len(inis)} INIs share {len(inis['default'].values)} keys, no duplicates")
    report.check("2 default == vanilla", check_default_is_vanilla(root, inis), "byte-identical and parse-identical")
    report.check("3 preset coverage", check_apply_coverage(menu, inis, reads),
                 f"{len(menu.fields)} fields, each assigned and written once to the variable Settings.cpp reads; every differing key covered")
    report.check("4 preset constants", check_preset_values(menu, inis), f"3 x {len(menu.fields)} values match their INI within {TOLERANCE:g}")
    report.check("5 ranges", check_ranges(menu, inis, reads), "every INI value inside its Settings.cpp range, every preset value inside its slider")
    report.check("6 LowSpec", check_lowspec(inis, entries, reads),
                 f"{len(entries)} LowSpec keys once each in GroundFog.ini, each read by Settings.cpp and inside its range, LowSpec = 0 in all INIs")
    split = " + ".join(f"{n} {sorted(s)}" for s, n in HALVES.values())
    report.check("7 outdoor/indoor split", check_split(menu),
                 f"{split} = {len(menu.fields)} fields, no overlap; apply functions call the right halves with one batch each")

    checks = 7
    if report.failures:
        log.error("RESULT: FAIL (%d of %d checks)", len(report.failures), checks)
        return 1
    log.info("RESULT: PASS (%d of %d checks)", checks, checks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
