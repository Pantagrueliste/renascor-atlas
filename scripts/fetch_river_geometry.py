"""River lines for the globe page (owner decision of 28 Nov 2026: a river is drawn as the whole river, not as a point).

For every river of the page (kind n, type river) that has a QID, the OpenStreetMap ways and waterway relations tagged with that QID are fetched
from the Overpass API, joined into chains, simplified (Douglas-Peucker) and rounded to 3 decimals. The result is keyed by QID, so it does not
depend on the row numbers of a build:

    {"licence": ..., "rivers": {"Q584": {"name": ..., "lines": [[[lon, lat], ...], ...], "n_ways": ..., "km": ...}}, "missing": {...}}

Relation members whose role is a side stream, tributary or spring are left out (the main stem only). Data: (c) OpenStreetMap contributors, ODbL 1.0;
the file is a separate database and keeps that licence (the atlas tables stay CC0).

Usage: python scripts/fetch_river_geometry.py <page index.html> <out.json> [--extra Q1678,Q602] [--offline]
"""
import json, math, sys, time, urllib.parse, urllib.request
from collections import defaultdict
from pathlib import Path

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter"]
UA = {"User-Agent": "atlas-river-geometry/0.1"}
TOL = 0.004              # degrees, Douglas-Peucker tolerance (~300-450 m)
SKIP_ROLES = {"side_stream", "tributary", "spring", "source", "mouth", "anabranch"}


def page_rivers(index_html):
    line = next(x for x in Path(index_html).read_text(encoding="utf-8").split("\n") if x.startswith("const D = "))
    D = json.loads(line[10:].rstrip().rstrip(";"))
    out = {}
    for i, r in enumerate(D["rows"]):
        if len(r) > 15 and r[15] == 1:
            continue
        if r[11] == "n" and (D["extra"].get(str(i)) or [None])[0] == "river" and r[6]:
            out.setdefault(r[6], r[0])
    return out


def overpass(qids, tries=2):
    """Elements tagged with these QIDs; the two Overpass servers in turn; None when every try failed."""
    if "--offline" in sys.argv or "--only-done" in sys.argv:        # build from the cache only (the rest stays missing)
        return None
    rx = "^(" + "|".join(qids) + ")$"
    q = f'[out:json][timeout:600];(relation["wikidata"~"{rx}"]["type"="waterway"];way["wikidata"~"{rx}"]["waterway"];);out geom;'
    for attempt in range(tries):
        url = OVERPASS[attempt % len(OVERPASS)]
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
        try:
            return json.load(urllib.request.urlopen(req, timeout=900))["elements"]
        except Exception as e:                                       # 429 / 502 / 504: wait, other server
            print("  retry", attempt + 1, url.split("/")[2], e, file=sys.stderr)
            time.sleep(20 * (attempt + 1))
    return None


def fetch(qids, cache):
    """Elements per QID, from the cache directory when there; a failing batch is split down to single rivers."""
    todo = [q for q in qids if not (cache / f"{q}.json").exists()]
    if todo:
        els = overpass(todo)
        if els is None and len(todo) > 1:
            for q in todo:
                fetch([q], cache)
        elif els is None:
            print("  FAILED", todo[0], file=sys.stderr)
        else:
            by = defaultdict(list)
            for e in els:
                by[(e.get("tags") or {}).get("wikidata")].append(e)
            for q in todo:
                (cache / f"{q}.json").write_text(json.dumps(by.get(q, [])), encoding="utf-8")
        time.sleep(3)
    out = []
    for q in qids:
        f = cache / f"{q}.json"
        if f.exists():
            out += json.loads(f.read_text(encoding="utf-8"))
    return out


def chain2(segments):
    """Join segments sharing end points (both directions), greedy and simple."""
    segs = [tuple(map(tuple, s)) for s in segments if len(s) >= 2]
    ends = defaultdict(set)
    for k, s in enumerate(segs):
        ends[s[0]].add(k)
        ends[s[-1]].add(k)
    used, out = set(), []
    for k in range(len(segs)):
        if k in used:
            continue
        used.add(k)
        line = list(segs[k])
        grew = True
        while grew:
            grew = False
            for j in list(ends[line[-1]]):
                if j in used:
                    continue
                s = segs[j] if segs[j][0] == line[-1] else segs[j][::-1]
                line += list(s[1:])
                used.add(j)
                grew = True
                break
            if grew:
                continue
            for j in list(ends[line[0]]):
                if j in used:
                    continue
                s = segs[j] if segs[j][-1] == line[0] else segs[j][::-1]
                line = list(s[:-1]) + line
                used.add(j)
                grew = True
                break
        out.append(line)
    return out


def dp(pts, tol):
    if len(pts) < 3:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        (x1, y1), (x2, y2) = pts[a], pts[b]
        dx, dy = x2 - x1, y2 - y1
        n = math.hypot(dx, dy) or 1e-12
        best, idx = -1, None
        for i in range(a + 1, b):
            x, y = pts[i]
            d = abs(dy * x - dx * y + x2 * y1 - y2 * x1) / n if (dx or dy) else math.hypot(x - x1, y - y1)
            if d > best:
                best, idx = d, i
        if best > tol and idx is not None:
            keep[idx] = True
            stack += [(a, idx), (idx, b)]
    return [p for p, k in zip(pts, keep) if k]


def km_len(line):
    p = math.pi / 180
    return sum(6371 * math.hypot((b[0] - a[0]) * p * math.cos((a[1] + b[1]) / 2 * p), (b[1] - a[1]) * p) for a, b in zip(line, line[1:]))


def main():
    index_html, out = sys.argv[1], Path(sys.argv[2])
    rivers = page_rivers(index_html)
    if "--extra" in sys.argv:
        for q in sys.argv[sys.argv.index("--extra") + 1].split(","):
            rivers.setdefault(q, q)
    if "--only" in sys.argv:                                        # fetch only the --extra QIDs (the others come from the cache)
        only = set(sys.argv[sys.argv.index("--extra") + 1].split(","))
        todo = sorted(only)
        for q in todo:
            fetch([q], out.parent / "osm_cache")
        sys.argv.append("--only-done")
    qids = sorted(rivers)
    print(len(qids), "river QIDs", file=sys.stderr)
    segs, nways = defaultdict(list), defaultdict(int)
    cache = out.parent / "osm_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(qids), 5):
        batch = qids[k:k + 5]
        els = fetch(batch, cache)
        for e in els:
            q = (e.get("tags") or {}).get("wikidata")
            if q not in rivers:
                continue
            if e["type"] == "way" and e.get("geometry"):
                segs[q].append([(round(g["lon"], 5), round(g["lat"], 5)) for g in e["geometry"]])
                nways[q] += 1
            elif e["type"] == "relation":
                for m in e.get("members", []):
                    if m["type"] == "way" and m.get("geometry") and m.get("role", "") not in SKIP_ROLES:
                        segs[q].append([(round(g["lon"], 5), round(g["lat"], 5)) for g in m["geometry"]])
                        nways[q] += 1
        print(f"  {k + len(batch)}/{len(qids)}", file=sys.stderr)
    res, missing = {}, {}
    for q in qids:
        if not segs[q]:
            missing[q] = rivers[q]
            continue
        uniq = list({tuple(s): s for s in segs[q]}.values())      # a way can come both as a way and as a relation member
        lines = [dp(l, TOL) for l in chain2(uniq)]
        lines = [[[round(x, 3), round(y, 3)] for x, y in l] for l in lines]
        lines = [l for l in ([p for i, p in enumerate(l) if i == 0 or p != l[i - 1]] for l in lines) if len(l) >= 2]
        res[q] = {"name": rivers[q], "lines": lines, "n_ways": nways[q], "km": round(sum(km_len(l) for l in lines))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"licence": "Data (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)",
                               "generated": time.strftime("%Y-%m-%d"), "tolerance_deg": TOL, "rivers": res, "missing": missing},
                              ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"rivers": len(res), "missing": len(missing), "points": sum(len(p) for r in res.values() for p in r["lines"]),
                      "bytes": out.stat().st_size}), file=sys.stderr)


if __name__ == "__main__":
    main()
