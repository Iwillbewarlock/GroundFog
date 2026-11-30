"""Compares the residential signal dumps of the measurement build ([Debug] IndoorProbe 1 or 2, dump version 3 or 4) with the
table the residential rule was measured on (PLAN-indoor-1a.md B5, draft 4, "Step 0b").

Usage:
  python -I tools/offline/residential_compare.py <dump file or folder> [--data <indoor-residential folder>]
  python -I tools/offline/residential_compare.py --selftest <table formid, e.g. 01605E:Skyrim.esm> [--data ...]

For each dump that holds the residential records (RS, RO, RP, RR, RK, RD) it finds the cell in cells_all.csv by its defining
plugin and local form id, rebuilds the expected reference list per signal from the raw files (raw/refs_g*.jsonl,
raw/bases.jsonl, raw/tag_*_bases.txt, raw/fact.jsonl, raw/doors.jsonl, raw/door_dest.jsonl, raw/cells.jsonl) and reports
per signal PASS / FAIL with the references missing from the dump and the extra ones, the kit counts per key and the Static
references counted toward each kit (RR kit:<key>, dump version 4; a version 3 dump has no such rows and is compared by
count only, with a note, while a version 4 dump without them fails), the load
doors (class; target cell for interior and same-cell doors, a note for exterior ones), the own and the direct parent
location's keywords (RO, RP; A10 reads the parent's), and the decided line, scope and fog against the table's (configuration
Q of provisional2.py with A9's unresolved-door condition, from residential_fixture.py). It ends with how many of the table's
in-scope cells were dumped, how many were dumped but refused and how many were not visited. References are matched by the
raw files' runtime_formid, so the comparison assumes the game runs the load order of the table's epoch. Placed actors count as vendor actors as the table
counted them: when the factions of their base NPC (raw/npc_chain.jsonl, following the template when its flags inherit
factions) include a vendor faction that names a merchant container (raw/fact.jsonl). The table resolves a leveled actor to
its list's first entry, while the game reads the NPC it spawned, so a vendor difference on a leveled actor can be the
table's approximation rather than the dump. A dump without its END line (cut short), with a malformed residential record or
with an H version missing or outside 1 to 4 is refused and reported, never skipped; the coverage line counts refused cells in
scope as dumped but refused and the others as refused cells out of scope. Exit code 0 when everything compared passes and no
dump was refused.

--selftest writes a dump for one cell from the table itself (expect PASS), then the same dump with one counted reference
removed (expect FAIL naming it), the same dump with one kit reference removed (expect the kits line to FAIL naming it), the
same dump without any kit reference row (version 4: expect the kits line to FAIL; written as version 3: expect the
counts-only note), then the table dump without its END line (expect it refused, and the coverage line to count its cell as
dumped but refused, or as a refused cell out of scope when the cell is out of scope), into a temporary folder. A cell without
kit references cannot run the kit checks: the self-test then fails (exit code 2) and asks for a cell with statics.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys
import tempfile
import urllib.parse

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import residential_fixture as fx  # noqa: E402  (the same folder; the Q reference and the raw readers)

log = logging.getLogger("residential_compare")
PRIMARY = {"residential", "residential+dungeon", "civic"}
SIGNAL_TAGS = {"bed": "b", "bedroll": "r", "craft": "c", "fire": "f", "coffin": "o"}
# RS key -> cells_all.csv column
VALUE_COLUMNS = {"lights": "n_light_refs", "beds": "n_beds", "bedrolls": "n_bedrolls", "crafting": "n_crafting", "fire": "n_fire_sources",
                 "coffins": "n_coffins_urns", "merchantContainers": "n_merchant_containers", "vendorActors": "n_vendor_npcs_with_chest",
                 "doorsExterior": "n_doors_to_exterior", "doorsInterior": "n_doors_to_interior", "doorsSame": "n_doors_same_cell",
                 "doorsUnresolved": "n_doors_unresolved"}
# RR signal -> RS key whose count it makes
REF_SIGNALS = {"bed": "beds", "bedroll": "bedrolls", "craft": "crafting", "fire": "fire", "coffin": "coffins", "light": "lights",
               "merchant": "merchantContainers", "vendor": "vendorActors"}


# ---- dumps ----

KIT_ROWS_VERSION = 4   # the first dump version that writes the RR kit:<key> rows (src/IndoorDump.h)
OLDEST_VERSION, NEWEST_VERSION = 1, 4   # the dump versions IndoorDump::Read accepts (kOldestVersion, kVersion in src/IndoorDump.h)
HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def hex8(text: str) -> bool:
    """Exactly 8 hex digits, as IndoorDump's Hex8 writes a form id (int(text, 16) alone would take 0x, + and _)."""
    return len(text) == 8 and all(c in HEX_DIGITS for c in text)


class DumpRefused(ValueError):
    """A dump that cannot be compared: cut short (no END line), a malformed residential record, or an H version missing or
    outside OLDEST_VERSION..NEWEST_VERSION. cell is the dump's CELL text when it was read before the fault ('' otherwise),
    so refused cells are counted apart from cells never visited."""

    def __init__(self, message: str, cell: str = "") -> None:
        super().__init__(message)
        self.cell = cell


def kit_signal(key: str) -> str:
    """The RR signal of a Static counted toward a kit, as ResidentialRule::KitSignal writes it (one token)."""
    return "kit:" + key.replace("%", "%25").replace(" ", "%20")


def kit_of(signal: str) -> str:
    return urllib.parse.unquote(signal[4:])


def read_dump(path: str) -> dict | None:
    """The residential part of one dump, or None when it has none (an older version or IndoorProbe off for it).
    Raises DumpRefused for a file without its END line, with a malformed residential record or with an H version missing or
    outside OLDEST_VERSION..NEWEST_VERSION."""
    d = {"path": path, "cell": "", "version": 0, "values": {}, "own": [], "parent": [], "refs": [], "kits": {}, "doors": []}
    ended = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            tag, _, rest = line.partition(" ")
            try:
                if tag == "H":
                    d["version"] = int(rest)
                elif tag == "CELL":
                    d["cell"] = rest
                elif tag == "RS":
                    d["values"] = dict(kv.split("=", 1) for kv in rest.split())
                elif tag in ("RO", "RP"):
                    d["own" if tag == "RO" else "parent"] = [] if rest == "-" else rest.split(",")
                elif tag == "RR":
                    # split on single ASCII spaces, as IndoorDump::Write writes the record (its reader, IndoorDump::Read, takes any
                    # whitespace); a doubled space leaves an empty field and refuses the dump
                    fields = rest.split(" ")
                    if len(fields) != 4 or not all(fields) or not hex8(fields[0]) or not hex8(fields[1]):
                        raise ValueError(f"reference record needs '<ref> <base> <signal> <disabled>', ref and base 8 hex digits each: {rest!r}")
                    ref, base, signal, disabled = fields
                    d["refs"].append((ref.upper(), base.upper(), signal, int(disabled)))
                elif tag == "RK":
                    count, _, key = rest.partition(" ")
                    n = int(count)
                    key = key.lstrip()   # as IndoorDump::Read (getline after ws): leading whitespace dropped, inner and trailing kept
                    if not key.strip() or n < 0:
                        raise ValueError(f"kit record needs '<count> <key>' with a count of 0 or more and a key that is not blank: {rest!r}")
                    d["kits"][key] = n
                elif tag == "RD":
                    door, cls, target, attached, route = rest.split()
                    d["doors"].append((door.upper(), cls, target.upper(), int(attached), route))
                elif tag == "END":
                    ended = True
            except ValueError as e:   # a line cut in the middle, or a record this reader cannot split
                raise DumpRefused(f"{path}: line {number} ({tag}) malformed: {e}; write the dump again", d["cell"]) from e
    if not OLDEST_VERSION <= d["version"] <= NEWEST_VERSION:   # checked before END, as IndoorDump::Read does; no H line reads as 0
        raise DumpRefused(f"{path}: version {d['version']}, expected {OLDEST_VERSION} to {NEWEST_VERSION} (no H line, or a dump of another "
                          f"build): write it again with this build", d["cell"])
    if not ended:
        raise DumpRefused(f"{path}: no END line: the dump was cut short (the game may have stopped while writing); write it again", d["cell"])
    return d if d["values"] else None


def cell_key(cell_text: str) -> str:
    """CELL '<plugin> <local id> <editor id>' (the plugin name may hold spaces) -> the table's 'LOCALID:Plugin'."""
    parts = cell_text.rsplit(" ", 2)
    if len(parts) != 3:
        raise ValueError(f"CELL line not '<plugin> <local id> <editor id>': {cell_text!r}")
    return f"{parts[1].upper()}:{parts[0]}"


# ---- the table's raw files ----

class Raw:
    def __init__(self, data: str) -> None:
        self.data = data
        raw = os.path.join(data, "raw")
        self.kw = {r["formid"]: r.get("editorid") for r in fx.jsonl(os.path.join(raw, "kywd.jsonl"))}
        self.bases = {}
        for r in fx.jsonl(os.path.join(raw, "bases.jsonl")):
            if "error" not in r:
                self.bases[r["formid"]] = (r["type"], fx.fields(r).get("Model.File") or "")
        self.tags = collections.defaultdict(str)
        for name, code in SIGNAL_TAGS.items():
            with open(os.path.join(raw, f"tag_{name}_bases.txt"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.tags[line.split("\t", 1)[0]] += code
        self.merchant, self.vendor_facs = set(), set()   # merchant container refs; the vendor factions that name one
        for r in fx.jsonl(os.path.join(raw, "fact.jsonl")):
            d = fx.fields(r)
            if "Vendor" in [x.strip() for x in (d.get("Flags") or "").split(",")] and d.get("MerchantContainer"):
                self.merchant.add(d["MerchantContainer"])
                self.vendor_facs.add(r["formid"])
        self.npc = {}   # base NPC / leveled NPC -> what the table's builder (scripts/build.py) reads to resolve factions
        for r in fx.jsonl(os.path.join(raw, "npc_chain.jsonl")):
            if "error" in r:
                continue
            d = fx.fields(r)
            if r["type"] == "Npc":
                facs, i = [], 0
                while f"Factions[{i}].Faction" in d:
                    facs.append(d[f"Factions[{i}].Faction"])
                    i += 1
                tflags = {x.strip() for x in (d.get("Configuration.TemplateFlags") or "").split(",") if x.strip() and x.strip() != "0"}
                self.npc[r["formid"]] = ("Npc", facs, d.get("Template"), "Factions" in tflags)
            else:
                ents, i = [], 0
                while f"Entries[{i}].Data.Reference" in d:
                    ents.append(d[f"Entries[{i}].Data.Reference"])
                    i += 1
                self.npc[r["formid"]] = ("Lvln", ents, None, False)
        self.prefix = {}   # plugin -> runtime form id prefix, learnt from every row read
        self.cell_runtime = {}
        for r in fx.jsonl(os.path.join(raw, "cells.jsonl")):
            self.cell_runtime[r["formid"]] = r["runtime_formid"].upper()
            self._learn(r)
        self.group_of = {}
        gdir = os.path.join(raw, "groups")
        for name in os.listdir(gdir):
            with open(os.path.join(gdir, name), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.group_of[line.strip()] = name[:-4]   # g00

    def _learn(self, r: dict) -> None:
        local, _, plugin = r["formid"].partition(":")
        rt = (r.get("runtime_formid") or "").upper()
        if len(rt) == 8 and plugin not in self.prefix:
            self.prefix[plugin] = rt[:5] if rt.startswith("FE") else rt[:2]

    def factions(self, fid: str | None, depth: int = 0) -> list[str] | None:
        """build.py's resolve(fid, 'Factions'): follow the template when its flags inherit factions; a leveled list yields
        its first resolvable entry."""
        n = self.npc.get(fid)
        if not n or depth > 12:
            return None
        kind, items, tpl, inherits = n
        if kind == "Lvln":
            for e in items:
                v = self.factions(e, depth + 1)
                if v is not None:
                    return v
            return None
        if tpl and inherits:
            v = self.factions(tpl, depth + 1)
            if v is not None:
                return v
        return items

    def runtime(self, formkey: str) -> str:
        local, _, plugin = formkey.partition(":")
        p = self.prefix.get(plugin)
        if p is None:
            return "?"
        return (p + local[-3:]) if p.startswith("FE") else (p + local[-6:])

    def expected(self, cells: set[str]) -> dict:
        """Per table cell: refs per signal (runtime ids; kit:<key> for the Static references of each kit), kit counts
        (draft key), load doors."""
        out = {c: {"refs": collections.defaultdict(set), "kits": collections.Counter(), "doors": {}} for c in cells}
        files = sorted({self.group_of[c] for c in cells if c in self.group_of})
        for g in files:
            for r in fx.jsonl(os.path.join(self.data, "raw", f"refs_{g}.jsonl")):
                self._learn(r)
                d = fx.fields(r)
                c = d.get("*parent.FormKey")
                if c not in out or int(d.get("MajorRecordFlagsRaw", "0") or 0) & fx.FLAG_DELETED:
                    continue
                rid = (r.get("runtime_formid") or "?").upper()
                e = out[c]
                if r["formid"] in self.merchant:
                    e["refs"]["merchant"].add(rid)
                if r["type"] == "PlacedNpc":
                    if set(self.factions(d.get("Base")) or []) & self.vendor_facs:
                        e["refs"]["vendor"].add(rid)
                    continue
                b = self.bases.get(d.get("Base"))
                if not b:
                    continue
                for name, code in SIGNAL_TAGS.items():
                    if code in self.tags.get(d.get("Base"), ""):
                        e["refs"][name].add(rid)
                if b[0] == "Light":
                    e["refs"]["light"].add(rid)
                if b[0] == "Static" and b[1]:
                    path = b[1].replace("\\", "/").lower()
                    key = fx.kit_key_table(path[7:] if path.startswith("meshes/") else path)   # draft 4's key (the C++ KitKey)
                    if key:
                        e["kits"][key] += 1
                        e["refs"][kit_signal(key)].add(rid)
        dest = {}
        for r in fx.jsonl(os.path.join(self.data, "raw", "door_dest.jsonl")):
            self._learn(r)
            d = fx.fields(r)
            dest[r["formid"]] = (d.get("*parent.FormKey"), "IsInteriorCell" in (d.get("*parent.Flags") or ""))
        for r in fx.jsonl(os.path.join(self.data, "raw", "doors.jsonl")):
            d = fx.fields(r)
            c = d.get("*parent.FormKey")
            if c not in out or int(d.get("MajorRecordFlagsRaw", "0") or 0) & fx.FLAG_DELETED:
                continue
            t = dest.get(d.get("TeleportDestination.Door"))
            if not t or not t[0]:
                cls, target = "unresolved", "-"
            elif t[0] == c:
                cls, target = "same", self.cell_runtime.get(t[0], "?")
            elif t[1]:
                cls, target = "interior", self.cell_runtime.get(t[0], "?")
            else:
                cls, target = "exterior", self.runtime(t[0])
            out[c]["doors"][(r.get("runtime_formid") or "?").upper()] = (cls, target)
        return out


# ---- comparing ----

def table_decision(ref: fx.Reference, row: dict) -> tuple[str, str, str]:
    """(scope, fog, line) the table gives the cell, in the RS values' words (ResidentialRule::ScopeText, fog 1 / 0)."""
    if row["gate_class"] not in PRIMARY:
        return "out", "0", "out-of-scope"
    cls, dec = ref.decide([row], unresolved=True)[0]
    return row["gate_class"], "1" if cls == "allowed" else "0", ref.line(row, cls, dec)


def few(ids: list[str]) -> str:
    return f"{ids[:12]}{' ...' if len(ids) > 12 else ''}"


def compare(dumps: list[dict], data: str, refused_cells: list[str] = ()) -> tuple[int, list[str]]:
    """Per dump PASS / FAIL lines and the failure count. refused_cells are the CELL texts of refused dumps, counted apart in
    the closing coverage line."""
    ref = fx.Reference(data)
    rows = {r["formid"]: r for r in ref.load_rows(os.path.join(data, "cells_all.csv"))}
    report, fails = [], 0
    known = {}
    for d in dumps:
        try:
            key = cell_key(d["cell"])
        except ValueError as e:
            report.append(f"{d['path']}: {e}")
            fails += 1
            continue
        if key not in rows:
            report.append(f"{d['path']}: cell {key} is not in cells_all.csv (another load order or a cell the table could not read)")
            fails += 1
            continue
        known[d["path"]] = key
    raw = Raw(data)
    exp = raw.expected(set(known.values()))
    tally = collections.Counter()
    for d in dumps:
        key = known.get(d["path"])
        if not key:
            continue
        row, e, v = rows[key], exp[key], d["values"]
        report.append(f"== {key} {row['editor_id']} ({os.path.basename(d['path'])}, dump version {d['version']})")
        for name, col in VALUE_COLUMNS.items():
            got, want = v.get(name), row[col]
            ok = got is not None and int(got) == want
            line = f"   {name:18s} dump {got} table {want}"
            sig = next((s for s, k in REF_SIGNALS.items() if k == name), None)
            if sig:
                dumped = {r[0] for r in d["refs"] if r[2] == sig}
                missing, extra = sorted(e["refs"][sig] - dumped), sorted(dumped - e["refs"][sig])
                ok = ok and not missing and not extra
                if missing or extra:
                    line += f"; missing {few(missing)} extra {few(extra)}"
            tally[(name, ok)] += 1
            fails += not ok
            report.append(("PASS" if ok else "FAIL") + line)
        kit_ok = d["kits"] == dict(e["kits"])
        diff = {k: (d["kits"].get(k, 0), e["kits"].get(k, 0)) for k in set(d["kits"]) | set(e["kits"]) if d["kits"].get(k, 0) != e["kits"].get(k, 0)}
        kit_line = f"   kits               {len(d['kits'])} keys" + ("" if kit_ok else f"; dump/table differ {dict(sorted(diff.items()))}")
        dumped_kit = {(r[0], r[2]) for r in d["refs"] if r[2].startswith("kit:")}
        if d["version"] >= KIT_ROWS_VERSION or dumped_kit or not d["kits"]:
            want_kit = {(rid, sig) for sig, ids in e["refs"].items() if sig.startswith("kit:") for rid in ids}
            missing = sorted(f"{rid} {kit_of(sig)}" for rid, sig in want_kit - dumped_kit)
            extra = sorted(f"{rid} {kit_of(sig)}" for rid, sig in dumped_kit - want_kit)
            kit_ok = kit_ok and not missing and not extra
            kit_line += f", {len(dumped_kit)} references" + (f"; missing {few(missing)} extra {few(extra)}" if missing or extra else "")
        else:
            kit_line += f"; note, no kit reference rows (dump version {d['version']}, written before them): counts only"
        report.append(("PASS" if kit_ok else "FAIL") + kit_line)
        tally[("kits", kit_ok)] += 1
        fails += not kit_ok
        dumped_doors = {x[0]: (x[1], x[2]) for x in d["doors"]}
        door_bad, door_notes = [], []
        for door in sorted(set(dumped_doors) | set(e["doors"])):
            got, want = dumped_doors.get(door), e["doors"].get(door)
            if got is None or want is None or got[0] != want[0]:
                door_bad.append(f"{door} dump {got} table {want}")
            elif want[1] not in ("-", "?") and got[1] != want[1]:
                # an exterior target is the worldspace's persistent cell in the table (e.g. 000D74:Skyrim.esm); which cell the
                # game returns for it is not known, so exterior doors are judged by class only and the id is a note
                (door_notes if want[0] == "exterior" else door_bad).append(f"{door} target dump {got[1]} table {want[1]}")
        report.append(("PASS" if not door_bad else "FAIL") + f"   load doors         {len(dumped_doors)} in the dump, {len(e['doors'])} in the table"
                      + ("" if not door_bad else "; " + "; ".join(door_bad[:8]))
                      + ("" if not door_notes else "; note, exterior target cell differs: " + "; ".join(door_notes[:8])))
        tally[("doors", not door_bad)] += 1
        fails += bool(door_bad)
        own_ok = sorted(d["own"]) == sorted(k for k in row["own_keywords"].split("|") if k)
        report.append(("PASS" if own_ok else "FAIL") + f"   own keywords       dump {d['own']} table {row['own_keywords']}")
        tally[("own keywords", own_ok)] += 1
        fails += not own_ok
        want_parent = fx.parent1(row)   # the direct parent location's keywords (A10 reads LocTypeDungeon there)
        parent_ok = sorted(d["parent"]) == sorted(want_parent)
        report.append(("PASS" if parent_ok else "FAIL") + f"   parent keywords    dump {d['parent']} table {want_parent}")
        tally[("parent keywords", parent_ok)] += 1
        fails += not parent_ok
        want_scope, want_fog, want_line = table_decision(ref, row)
        line_ok = v.get("line") == want_line and v.get("scope") == want_scope and v.get("fog") == want_fog
        report.append(("PASS" if line_ok else "FAIL") + f"   decided line       dump {v.get('line')} (scope {v.get('scope')}, fog {v.get('fog')}) "
                      f"table {want_line} (scope {want_scope}, fog {want_fog})")
        tally[("line", line_ok)] += 1
        fails += not line_ok
    report.append("== per signal: " + ", ".join(f"{n} {tally[(n, True)]} PASS {tally[(n, False)]} FAIL"
                                                 for n in list(VALUE_COLUMNS) + ["kits", "doors", "own keywords", "parent keywords", "line"]))
    scope = {k for k, r in rows.items() if r["gate_class"] in PRIMARY}
    visited = set(known.values())
    refused = set()
    for c in refused_cells:
        try:
            refused.add(cell_key(c))
        except ValueError:   # refused before its CELL line, or a CELL line that does not split: counted as not visited
            pass
    refused -= visited
    refused_out = (refused & rows.keys()) - scope   # refused cells the table holds but out of scope (cells not in it are not counted)
    report.append(f"== cells: {len(known)} dump(s) of {len(visited)} distinct cell(s); {len(visited & scope)} of the table's {len(scope)} in-scope cells "
                  f"dumped, {len(refused & scope)} dumped but refused, {len(scope - visited - refused)} not visited"
                  + (f"; {len(visited - scope)} dumped cell(s) out of scope" if visited - scope else "")
                  + (f"; {len(refused_out)} refused cell(s) out of scope" if refused_out else ""))
    return fails, report


def dumps_in(path: str) -> tuple[list[dict], list[str], list[str]]:
    """The dumps with residential records, why each refused file was refused (cut short, malformed or of another version) and the CELL text of
    each refused file ('' when it was refused before that line)."""
    files = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.endswith(".txt")] if os.path.isdir(path) else [path]
    out, refused, refused_cells = [], [], []
    for f in files:
        try:
            d = read_dump(f)
        except DumpRefused as e:
            log.error("REFUSED %s", e)
            refused.append(str(e))
            refused_cells.append(e.cell)
            continue
        if d is None:
            log.info("%s: no residential records (dump version 2 or older, or not written by this build)", f)
        else:
            out.append(d)
    return out, refused, refused_cells


# ---- self-test ----

def write_table_dump(path: str, data: str, key: str, drop: str | None, cut: bool = False, no_kit_refs: bool = False,
                     version: int = KIT_ROWS_VERSION) -> str | None:
    """A dump whose residential records are the table's own values for one cell; returns the dropped ref as '<rid> (<signal>)'.
    drop removes the first counted reference whose signal starts with it ('' = the first of all, None = none); the RK counts
    stay. cut leaves out the END line (a dump cut short); no_kit_refs leaves out every RR kit:<key> row."""
    ref = fx.Reference(data)
    rows = {r["formid"]: r for r in ref.load_rows(os.path.join(data, "cells_all.csv"))}
    row = rows[key]
    raw = Raw(data)
    e = raw.expected({key})[key]
    refs = sorted((rid, sig) for sig, ids in e["refs"].items() for rid in ids)
    if no_kit_refs:
        refs = [r for r in refs if not r[1].startswith("kit:")]
    dropped = None if drop is None else next((r for r in refs if r[1].startswith(drop)), None)
    if dropped:
        refs.remove(dropped)
    vendor = row["n_vendor_npcs_with_chest"]
    doors = collections.Counter(c for c, _ in e["doors"].values())
    values = {name: row[col] for name, col in VALUE_COLUMNS.items()}
    values.update(doorsExterior=doors["exterior"], doorsInterior=doors["interior"], doorsSame=doors["same"], doorsUnresolved=doors["unresolved"], vendorActors=vendor)
    values["scope"], values["fog"], values["line"] = table_decision(ref, row)
    local, _, plugin = key.partition(":")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"H {version}\nCELL {plugin} {local} {row['editor_id'] or '-'}\nPLAYER 0 0 0\n")
        f.write("RS " + " ".join(f"{k}={v}" for k, v in values.items()) + "\n")
        f.write("RO " + (",".join(k for k in row["own_keywords"].split("|") if k) or "-") + "\n")
        f.write("RP " + (",".join(fx.parent1(row)) or "-") + "\n")
        for rid, sig in refs:
            f.write(f"RR {rid} 00000000 {sig} 0\n")
        for k, n in sorted(e["kits"].items()):
            f.write(f"RK {n} {k}\n")
        for door, (cls, target) in sorted(e["doors"].items()):
            f.write(f"RD {door} {cls} {target if target not in ('-', '?') else '00000000'} 0 parent\n")
        if not cut:
            f.write("END\n")
    return f"{dropped[0]} ({dropped[1]})" if dropped else None


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dumps", nargs="?")
    ap.add_argument("--data", default=fx.DEFAULT_DATA)
    ap.add_argument("--selftest", metavar="FORMID")
    a = ap.parse_args()
    if not os.path.isfile(os.path.join(a.data, "cells_all.csv")):
        log.error("no cells_all.csv in %s: pass --data <indoor-residential folder>", a.data)
        return 2
    if a.selftest:
        with tempfile.TemporaryDirectory() as tmp:
            def at(name: str) -> str:
                return os.path.join(tmp, name + ".txt")

            def kits_line(rep: list[str]) -> str:
                return next((line for line in rep if line[4:].lstrip().startswith("kits ")), "")

            write_table_dump(at("good"), a.data, a.selftest, None)
            dropped = write_table_dump(at("dropped"), a.data, a.selftest, "")
            kit_dropped = write_table_dump(at("kitdrop"), a.data, a.selftest, "kit:")
            write_table_dump(at("nokit4"), a.data, a.selftest, None, no_kit_refs=True)
            write_table_dump(at("nokit3"), a.data, a.selftest, None, no_kit_refs=True, version=KIT_ROWS_VERSION - 1)
            write_table_dump(at("cut"), a.data, a.selftest, None, cut=True)
            got = {n: dumps_in(at(n)) for n in ("good", "dropped", "kitdrop", "nokit4", "nokit3", "cut")}
            reps = {n: compare(got[n][0], a.data) for n in ("good", "dropped", "kitdrop", "nokit4", "nokit3")}
            fails_good, rep_good = reps["good"]
            fails_bad, rep_bad = reps["dropped"]
            log.info("%s", "\n".join(rep_good))
            log.info("--- with %s removed:\n%s", dropped, "\n".join(rep_bad))
            named = any(dropped and dropped.split()[0] in line and line.startswith("FAIL") for line in rep_bad)
            refused_none = not any(got[n][1] for n in reps)
            cut_ok = not got["cut"][0] and len(got["cut"][1]) == 1 and "no END line" in got["cut"][1][0]
            if kit_dropped:   # the cell has kit references: one dropped, or all of them in a version 4 dump, must fail the kits line
                kl, kl4, kl3 = kits_line(reps["kitdrop"][1]), kits_line(reps["nokit4"][1]), kits_line(reps["nokit3"][1])
                log.info("--- with %s removed:\n%s", kit_dropped, kl)
                log.info("--- without kit reference rows, version %d:\n%s", KIT_ROWS_VERSION, kl4)
                log.info("--- without kit reference rows, version %d:\n%s", KIT_ROWS_VERSION - 1, kl3)
                kit_named = kl.startswith("FAIL") and kit_dropped.split()[0] in kl
                nokit_ok = kl4.startswith("FAIL") and kl3.startswith("PASS") and "counts only" in kl3
            else:
                kit_named = nokit_ok = False
            # the coverage line comes out also when every dump was refused, the refused cell counted apart: as dumped but
            # refused when it is in scope, as a refused cell out of scope otherwise
            _, rep_cut = compare(got["cut"][0], a.data, got["cut"][2])
            cover = next((line for line in rep_cut if line.startswith("== cells:")), "")
            log.info("--- every dump refused:\n%s", cover)
            in_scope = next(r["gate_class"] in PRIMARY for r in fx.Reference(a.data).load_rows(os.path.join(a.data, "cells_all.csv"))
                            if r["formid"] == a.selftest)
            if in_scope:
                cover_ok = ", 1 dumped but refused" in cover and "refused cell(s) out of scope" not in cover
            else:
                cover_ok = ", 0 dumped but refused" in cover and cover.endswith("; 1 refused cell(s) out of scope")
            if not kit_dropped:
                log.error("selftest FAIL: cell %s has no kit references, so the kit reference checks cannot run: pick a cell with statics",
                          a.selftest)
                return 2
            ok = fails_good == 0 and fails_bad > 0 and named and refused_none and cut_ok and kit_named and nokit_ok and cover_ok
            log.info("selftest %s: table dump %d failures, dump without %s %d failures (named: %s), dump without kit reference %s named on the kits "
                     "line: %s, no kit reference rows FAIL at version %d and counts only before: %s, dump without END refused: %s, coverage "
                     "line with it refused: %s", "PASS" if ok else "FAIL", fails_good, dropped, fails_bad, named, kit_dropped, kit_named,
                     KIT_ROWS_VERSION, nokit_ok, cut_ok, cover_ok)
            return 0 if ok else 1
    if not a.dumps:
        ap.error("give a dump file or folder, or --selftest FORMID")
    dumps, refused, refused_cells = dumps_in(a.dumps)
    if not dumps and not refused:
        log.error("no dump with residential records in %s", a.dumps)
        return 2
    fails, rep = compare(dumps, a.data, refused_cells)   # also when every dump was refused: the coverage line still comes out
    rep += [f"REFUSED {why}" for why in refused]
    if refused:
        rep.append(f"== {len(refused)} dump(s) refused (cut short, malformed or of another version): not compared, write them again")
    print("\n".join(rep))
    return 0 if fails == 0 and not refused else 1


if __name__ == "__main__":
    sys.exit(main())
