"""Split raw-string chunks of src/RaymarchShaders.h that are near MSVC's limit (C2026: 16380 bytes a literal piece).
A chunk runs from `R"(` to the next `)"`. A long one is cut at a blank line that follows a line holding only `}` (the
end of a top-level function), nearest its middle, by inserting a line `)" R"(` there."""
import sys

LIMIT = 15000
p = sys.argv[1]
s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
out = []
pos = 0
cuts = 0
while True:
    a = s.find('R"(', pos)
    if a < 0:
        out.append(s[pos:])
        break
    b = s.find(')"', a + 3)
    if b < 0:
        out.append(s[pos:])
        break
    out.append(s[pos:a + 3])
    body = s[a + 3:b]
    while len(body.encode("utf-8")) > LIMIT:
        lines = body.split(nl)
        # candidate cut points: index i where lines[i] == "" and lines[i-1] == "}"
        sizes = []
        acc = 0
        for ln in lines:
            sizes.append(acc)
            acc += len(ln.encode("utf-8")) + len(nl)
        cands = [i for i in range(1, len(lines)) if lines[i] == "" and lines[i - 1] == "}" and 2000 < sizes[i] < LIMIT]
        if not cands:
            raise SystemExit(f"no cut point in a chunk of {len(body)} bytes starting {body[:60]!r}")
        i = max(cands)   # the largest piece that still fits
        head = nl.join(lines[:i]) + nl
        tail = nl.join(lines[i:])
        out.append(head + ')" R"(' )
        body = tail
        cuts += 1
    out.append(body)
    pos = b
open(p, "w", encoding="utf-8", newline="").write("".join(out))
print("cuts", cuts)
