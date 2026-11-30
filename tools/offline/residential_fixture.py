"""Writes tools/offline/residential_fixture.txt for ResidentialCheck.cpp (FogShaderCheck): the residential fog rule of B5
draft 4 (configuration "Q" of decide/provisional2.py) on the 577 cells of cells_primary.csv, with the signals the C++ port
reads, the table's decision, the exact kit counts, and model names with the signals the table counted them toward.

Usage:  python -I tools/offline/residential_fixture.py [--data <indoor-residential folder>] [--out <fixture>] [--check]

Reads only (never writes) the indoor-residential folder: cells_primary.csv, decide/variants.py (imported, no bytecode
written), apply/rules.py (through variants), raw/kywd.jsonl, raw/bases.jsonl, raw/refs_g*.jsonl, raw/tag_*_bases.txt.
--check compares the fixture it would write with the existing one and writes nothing. Takes about a minute (1.5 M refs).

Fixture lines ('|' separated; model paths and plugin names hold spaces):
  C|formid|editor id|own keywords (',')|direct parent keywords (',')|lights|beds|bedrolls|crafting|fire|coffins|merchant
    containers|doors exterior|interior|same|unresolved|kit flags from kit_top (caveFirst mineFirst nordicFirst
    imperialFirst riftenFirst caveTop3 as 0/1)|exact kit counts (key=count;...)|Q decision line|Q line with A9's
    unresolved-door condition|1 when the strict tie rule gives the same kit flags as kit_top
  M|kind|model path|keywords of the rule (',')|bench type number|tags (b bed, r bedroll, c craft, f fire, o coffin, l light,
    s static: the table's raw/tag_*_bases.txt and the base type)
  K|static model path|kit key as the table's builder computes it
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys

sys.dont_write_bytecode = True  # the handoff folder is read-only: importing variants must not leave __pycache__ there

log = logging.getLogger("residential_fixture")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = "D:/DEV/GroundFog-handoff/indoor-residential"
DEFAULT_OUT = os.path.join(HERE, "residential_fixture.txt")

# provisional2.py's configuration Q, and A6 (R7a, R7b) dropped by the author's decision of 2026-11-28: lived-in cave
# and ruin cells (the Dark Brotherhood sanctuaries) get no fog, 71 allowed cells -> 68
DROP_Q = frozenset({"R6d", "R9b", "R10b", "R10c", "R7a", "R7b"})
LINE_OF_BRANCH = {"R2": "A1", "R3": "A2", "R4a": "A3", "R4b": "A3", "R4c": "A3", "R5": "A4", "R6a": "A5", "R6b": "A5", "R6c": "A5",
                  "R7a": "A6", "R7b": "A6", "R8a": "A7", "R8b": "A7", "R8c": "A7", "R9a": "A8", "R10a": "A9", "R11a": "A10", "R11b": "A10"}
STRUCT_TYPES = {"Static", "MoveableStatic", "Activator", "Container", "Furniture", "Door", "Light", "TalkingActivator"}
KIND_CODE = {"Static": "static", "MoveableStatic": "movable", "Activator": "activator", "TalkingActivator": "talking", "Container": "container",
             "Furniture": "furniture", "Door": "door", "Light": "light"}
BENCH = {"None": 0, "CreateObject": 1, "SmithingWeapon": 2, "Enchanting": 3, "EnchantingExperiment": 4, "Alchemy": 5, "AlchemyExperiment": 6,
         "SmithingArmor": 7}
RULE_FURNITURE_KEYWORDS = {"FurnitureBedRoll", "CraftingSmithingForge", "CraftingSmithingSkyforge", "DLC2CraftingSmithingSkaalForge",
                           "DLC1LD_CraftingForgeAetherium", "DLC1CraftingDawnguard", "CraftingSmithingArmorTable", "CraftingSmithingSharpeningWheel",
                           "CraftingSmelter", "CraftingTanningRack", "CraftingCookpot", "BYOHCraftingOven", "isAlchemy", "isEnchanting",
                           "WICraftingAlchemy", "WICraftingEnchanting", "WICraftingSmithing", "WICraftingSmithingTempering"}
TAG_FILES = {"bed": "b", "bedroll": "r", "craft": "c", "fire": "f", "coffin": "o"}
NEAR_MISS = ("bed", "urn", "coffin", "sarcoph", "fire", "hearth", "brazier", "camp", "off", "forge", "anvil", "empty", "trap", "loadscreen", "rock")
KIT_TWO_LEVEL = {"dungeons", "architecture", "landscape"}
FLAG_DELETED = 0x20
KIT_FLAGS = (("dungeons/caves", 1), ("dungeons/mines", 1), ("dungeons/nordic", 1), ("dungeons/imperial", 1), ("dungeons/riften", 1), ("dungeons/caves", 3))


def jsonl(path: str):
    """Rows of a houseCARL artifact (the first line is its manifest)."""
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            yield json.loads(line)


def fields(row: dict) -> dict:
    out = {}
    for x in row.get("fields", []):
        if "value" in x:
            out.setdefault(x["path"], x["value"])
    return out


def listvals(d: dict, name: str) -> list:
    out, i = [], 0
    while f"{name}[{i}]" in d or f"{name}[{i + 1}]" in d:
        if f"{name}[{i}]" in d:
            out.append(d[f"{name}[{i}]"])
        i += 1
    return out


def kit_key_table(model: str) -> str:
    """The kit key exactly as scripts/build.py computes it (no 'meshes/' strip: the records hold none, see the K check)."""
    parts = model.replace("\\", "/").lower().split("/")[:-1]
    if len(parts) > 2 and parts[0] == "_pgpatcher_dups":
        parts = parts[2:]
    if not parts:
        return ""
    return "/".join(parts[:2]) if parts[0] in KIT_TWO_LEVEL and len(parts) > 1 else parts[0]


def kit_flags_from_top(kit_top: str) -> str:
    """The kit flags as provisional2/variants read them: startswith / substring of kit_top."""
    return "".join("1" if (kit_top.startswith(k + ":") if top == 1 else (k + ":") in kit_top) else "0" for k, top in KIT_FLAGS)


def kit_flags_strict(counts: collections.Counter) -> str:
    """Draft 4's tie rule: a key tied with another for its rank does not count."""
    out = []
    for key, top in KIT_FLAGS:
        n = counts.get(key, 0)
        larger = sum(1 for k, v in counts.items() if k != key and v > n)
        equal = sum(1 for k, v in counts.items() if k != key and v == n)
        out.append("1" if n > 0 and larger < top and equal == 0 else "0")
    return "".join(out)


def kit_top_of(counts: collections.Counter) -> str:
    total = sum(counts.values())
    return "|".join(f"{k}:{v / total:.2f}" for k, v in counts.most_common(3)) if total else ""


class Reference:
    """Configuration Q of provisional2.py, imported from decide/variants.py, optionally with A9's unresolved-door condition."""

    def __init__(self, data: str) -> None:
        sys.path.insert(0, os.path.join(data, "decide"))
        import variants as V  # noqa: E402  (path set above)
        self.V = V
        self.orig = (V.no_merch_both, V.no_vendor, V.ALLOW_BRANCHES)

    def _branches(self, unresolved: bool):
        V = self.V
        out = []
        for b in self.orig[2]:
            pred = b.pred
            if unresolved and b.bid == "R10a":
                pred = (lambda p: (lambda r, c: p(r, c) and r["n_doors_unresolved"] == 0))(pred)
            pred = (lambda p: (lambda r, c: V.no_ph(r) and p(r, c)))(pred)  # provisional2.branches(ph_first=True)
            out.append(V.Branch(b.bid, b.line, pred, b.cols, b.text))
        return tuple(out)

    def decide(self, rows: list[dict], unresolved: bool = False) -> list[tuple[str, str]]:
        """(class, decider) per row, as provisional2.run("Q", DROP_Q), DROP_Q also holding A6 (R7a, R7b)."""
        V = self.V
        cfg = V.Cfg("Q", acoustic_off=True, removed=DROP_Q, npcs_off=True, doors_off=False)
        V.no_merch_both = lambda r, c: r["n_merchant_containers"] == 0 and V.no_store_inn(r)
        V.no_vendor = V.no_merch_both
        V.ALLOW_BRANCHES = self._branches(unresolved)
        try:
            return [V.neon_variant(r, cfg) for r in rows]
        finally:
            V.no_merch_both, V.no_vendor, V.ALLOW_BRANCHES = self.orig

    def line(self, row: dict, cls: str, decider: str) -> str:
        """The draft's line names: A1..A10 for an allow branch, 1 no light, 2 player house, off otherwise."""
        if cls == "allowed":
            return LINE_OF_BRANCH[decider]
        if decider == "R1":
            return "1"
        return "2" if "LocTypePlayerHouse" in self.V.kw(row, "own_keywords") else "off"

    def load_rows(self, path: str) -> list[dict]:
        return self.V.load_cells(path)


def parent1(row: dict) -> list[str]:
    return [k[2:] for k in row["parent_keywords"].split("|") if k.startswith("1:")]


def field_ok(text: str) -> str:
    if "|" in text or "\n" in text:
        raise ValueError(f"fixture field holds a separator: {text!r}")
    return text


def build(data: str) -> tuple[list[str], dict]:
    ref = Reference(data)
    rows = ref.load_rows(os.path.join(data, "cells_primary.csv"))
    q = ref.decide(rows)
    qx = ref.decide(rows, unresolved=True)
    stats = {"cells": len(rows), "allowed": sum(c == "allowed" for c, _ in q), "unresolved_condition_changes": sum(a != b for a, b in zip(q, qx))}

    kw_ed = {r["formid"]: r.get("editorid") for r in jsonl(os.path.join(data, "raw/kywd.jsonl"))}
    bases = {}
    for r in jsonl(os.path.join(data, "raw/bases.jsonl")):
        if "error" in r:
            continue
        d = fields(r)
        bases[r["formid"]] = (r["type"], (d.get("Model.File") or ""), [kw_ed.get(k) or k for k in listvals(d, "Keywords")], d.get("WorkbenchData.BenchType"))
    tags = collections.defaultdict(str)
    for name, code in TAG_FILES.items():
        with open(os.path.join(data, f"raw/tag_{name}_bases.txt"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    tags[line.split("\t", 1)[0]] += code

    primary = {r["formid"] for r in rows}
    kits = collections.defaultdict(collections.Counter)
    kits_draft = collections.defaultdict(collections.Counter)  # with draft 4's 'meshes/' strip (the C++ KitKey)
    static_models = {}
    for name in sorted(os.listdir(os.path.join(data, "raw"))):
        if not (name.startswith("refs_g") and name.endswith(".jsonl")):
            continue
        for r in jsonl(os.path.join(data, "raw", name)):
            d = fields(r)
            cell = d.get("*parent.FormKey")
            if cell not in primary or int(d.get("MajorRecordFlagsRaw", "0") or 0) & FLAG_DELETED:
                continue
            b = bases.get(d.get("Base"))
            if b and b[0] == "Static" and b[1]:
                key = kit_key_table(b[1])
                if key:
                    kits[cell][key] += 1
                path = b[1].replace("\\", "/").lower()
                draft_key = kit_key_table(path[7:] if path.startswith("meshes/") else path)
                if draft_key:
                    kits_draft[cell][draft_key] += 1
                folder = b[1].replace("\\", "/").lower().rsplit("/", 1)[0]
                static_models.setdefault(folder, b[1])

    out = []
    top_mismatch, tie_changes = [], []
    for r, (cls, dec), (clsx, decx) in zip(rows, q, qx):
        counts = kits.get(r["formid"], collections.Counter())
        if kit_top_of(counts) != r["kit_top"]:
            top_mismatch.append(r["editor_id"])
        top_flags, strict_flags = kit_flags_from_top(r["kit_top"]), kit_flags_strict(counts)
        if top_flags != strict_flags:
            tie_changes.append(r["editor_id"])
        kit_text = ";".join(f"{field_ok(k)}={v}" for k, v in sorted(counts.items())) or "-"
        if "=" in "".join(counts) or ";" in "".join(counts):
            raise ValueError(f"kit key with '=' or ';' in {r['formid']}")
        own = ",".join(k for k in r["own_keywords"].split("|") if k) or "-"
        par = ",".join(parent1(r)) or "-"
        nums = [r[c] for c in ("n_light_refs", "n_beds", "n_bedrolls", "n_crafting", "n_fire_sources", "n_coffins_urns", "n_merchant_containers",
                               "n_doors_to_exterior", "n_doors_to_interior", "n_doors_same_cell", "n_doors_unresolved")]
        out.append("|".join(["C", field_ok(r["formid"]), field_ok(r["editor_id"] or "-"), own, par] + [str(n) for n in nums]
                            + [top_flags, kit_text, ref.line(r, cls, dec), ref.line(r, clsx, decx), "1" if top_flags == strict_flags else "0"]))
    stats["kit_top_recomputed_differs"] = len(top_mismatch)
    stats["kit_top_recomputed_differs_cells"] = top_mismatch[:10]
    meshes_changes = [r["editor_id"] for r in rows if kit_flags_strict(kits.get(r["formid"], collections.Counter()))
                      != kit_flags_strict(kits_draft.get(r["formid"], collections.Counter()))]
    stats["meshes_strip_cells_touched"] = sum(1 for r in rows if kits.get(r["formid"]) != kits_draft.get(r["formid"]))
    stats["meshes_strip_kit_flags_differ"] = len(meshes_changes)
    stats["strict_tie_flags_differ"] = len(tie_changes)
    stats["strict_tie_flags_differ_cells"] = tie_changes[:10]

    m_lines = []
    for fid, (typ, model, kws, bench) in sorted(bases.items()):
        if typ not in STRUCT_TYPES or not model:
            continue
        file = model.replace("\\", "/").lower().rsplit("/", 1)[-1]
        t = tags.get(fid, "")
        if not t and not any(p in file for p in NEAR_MISS):
            continue  # neither counted nor a near miss: no information for the patterns
        expected = "".join(sorted(set(t))) + ("l" if typ == "Light" else "") + ("s" if typ == "Static" else "")
        rule_kws = ",".join(sorted(k for k in kws if k in RULE_FURNITURE_KEYWORDS)) if typ == "Furniture" else ""
        m_lines.append("|".join(["M", KIND_CODE[typ], field_ok(model), rule_kws or "-", str(BENCH.get(bench, 0) if typ == "Furniture" else 0), expected or "-"]))
    # identical lines once (many bases share a model)
    m_lines = sorted(set(m_lines))
    k_lines = sorted("|".join(["K", field_ok(model), kit_key_table(model) or "-"]) for model in static_models.values())
    stats["model_lines"] = len(m_lines)
    stats["kit_lines"] = len(k_lines)
    stats["meshes_prefixed_static_folders"] = sum(1 for f in static_models if f.startswith("meshes/"))
    head = [f"# residential_fixture.txt: written by tools/offline/residential_fixture.py from {os.path.basename(data)} (see its docstring); "
            f"{len(out)} cells, {len(m_lines)} model lines, {len(k_lines)} kit lines"]
    return head + out + m_lines + k_lines, stats


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="compare with the existing fixture, write nothing")
    a = ap.parse_args()
    if not os.path.isfile(os.path.join(a.data, "cells_primary.csv")):
        log.error("no cells_primary.csv in %s: pass --data <indoor-residential folder>", a.data)
        return 2
    lines, stats = build(a.data)
    log.info("%s", json.dumps(stats, ensure_ascii=False))
    text = "\n".join(lines) + "\n"
    if a.check:
        try:
            with open(a.out, encoding="utf-8", newline="") as f:
                same = f.read() == text
        except FileNotFoundError:
            same = False
        log.info("fixture %s: %s", a.out, "same" if same else "DIFFERS")
        return 0 if same else 1
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    log.info("wrote %s (%d lines)", a.out, len(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
