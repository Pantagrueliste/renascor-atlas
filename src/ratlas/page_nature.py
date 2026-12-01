"""Natural features on the globe page (owner remarks of 1 Dec 2026).

1. Rivers found by the model. The page draws a river as its whole line when the river is an editors' point (a row of ``D.rows`` of type river with a
   QID, ``build_v29.river_lines``). A river that only the model found (Augmented reading) stayed a dot: the Manzanares was a dot under Madrid, the Volga a dot
   in the steppe. ``data/curation/model_rivers.tsv`` names those points (name, point, QID); their lines go to ``geo/rivers.json`` under the id of the model
   point, and the page gives them to the point when the model layer is loaded (``RIVER_PATCHES``).
2. Mountains, valleys and passes are drawn with a mountain icon instead of a dot (``PEAK_PATCHES``): same size rule and same date colour as the dots.

3. A river whose point lies far from its own line (the Ganges: the point of the editors' authority file is at the mouths, in Bangladesh, 270 km from the
   end of the river's line) gets its point moved onto the line (``anchor_on_line``): the point feeds the card, the heat view and the columns.

All are changes of drawing only: no figure of the page changes.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .artempire_globe import km

MODEL_RIVERS = Path(__file__).resolve().parents[2] / 'data' / 'curation' / 'model_rivers.tsv'
PEAK_TYPES = ('mountain', 'valley', 'pass')
MAX_KM = 20             # a curated model river is found again by its name within this distance of the curated point


def load_model_rivers(path: Path | None = None) -> list:
    with open(path or MODEL_RIVERS, encoding='utf-8', newline='') as fh:
        return [dict(r, lat=float(r['lat']), lon=float(r['lon'])) for r in csv.DictReader(fh, delimiter='\t')]


def model_river_lines(model_rows: list, geometry: dict, curated: list) -> tuple:
    """({model id: lines}, report). ``model_rows``: rows of model/points.json ([id, name, lat, lon, kind, n, ..., row of the editor point or -1 at index 10]);
    ``geometry``: {QID: {'lines': [[[lon, lat], ...], ...]}} (page_kit/geo/rivers_osm.json). Only a point that stands alone (not merged into an editor row) and
    is a natural feature gets a line; an entry that finds no such point, or no geometry, is listed in the report."""
    out, rep = {}, {'drawn': [], 'no_point': [], 'no_line': []}
    for c in curated:
        hit = [r for r in model_rows if r[1] == c['name'] and r[4] == 'n' and r[10] == -1 and km(r[2], r[3], c['lat'], c['lon']) <= MAX_KM]
        if len(hit) != 1:
            rep['no_point'].append(c['name'])
            continue
        g = geometry.get(c['qid'])
        if not g or not g.get('lines'):
            rep['no_line'].append(c['name'])
            continue
        out[hit[0][0]] = g['lines']
        rep['drawn'].append([c['name'], hit[0][0], c['qid'], hit[0][5]])
    return out, rep


ANCHOR_MAX_KM = 100     # beyond this distance from its line, the point of a river is put on the line


def anchor_on_line(rows: list, lines_by_row: dict, max_km: float = ANCHOR_MAX_KM) -> list:
    """Move the point of a drawn river onto its line when it is farther than ``max_km`` from it: the middle (by length) of the longest line.
    ``lines_by_row``: geo/rivers.json ({row index as str: [[[lon, lat], ...], ...]}; other keys are ignored). Returns [[name, row, km, old point, new point]]."""
    moved = []
    for k, lines in lines_by_row.items():
        if not str(k).isdigit() or int(k) >= len(rows):
            continue
        r = rows[int(k)]
        d = min(km(r[1], r[2], y, x) for line in lines for x, y in line)
        if d <= max_km:
            continue
        seg = lambda line: [km(a[1], a[0], b[1], b[0]) for a, b in zip(line, line[1:])]
        line = max(lines, key=lambda l: sum(seg(l)))
        half, run = sum(seg(line)) / 2, 0.0
        for pt, step in zip(line[1:], seg(line)):
            run += step
            if run >= half:
                break
        moved.append([r[0], int(k), round(d), [r[1], r[2]], [pt[1], pt[0]]])
        r[1], r[2] = pt[1], pt[0]
    return moved


RIVER_TRIMS = Path(__file__).resolve().parents[2] / 'data' / 'curation' / 'river_trims.tsv'


def trim_rivers(rows: list, lines_by_row: dict, path: Path | None = None) -> list:
    """Cut the part of a river's line that runs out to sea (owner remark of 1 Dec 2026: the Elbe of OpenStreetMap goes on 30 km past Cuxhaven, along the
    shipping channel). ``data/curation/river_trims.tsv``: qid, name, side (west | east | north | south), limit (degrees): the points of the line beyond the
    limit on that side are dropped. The river is found by the QID of its row. Returns [[name, row, points dropped]]."""
    with open(path or RIVER_TRIMS, encoding='utf-8', newline='') as fh:
        trims = list(csv.DictReader(fh, delimiter='\t'))
    out = []
    for t in trims:
        lim = float(t['limit'])
        beyond = {'west': lambda x, y: x < lim, 'east': lambda x, y: x > lim, 'north': lambda x, y: y > lim, 'south': lambda x, y: y < lim}[t['side']]
        for k, lines in lines_by_row.items():
            if not str(k).isdigit() or int(k) >= len(rows) or rows[int(k)][6] != t['qid']:
                continue
            n0 = sum(len(l) for l in lines)
            kept = [[p for p in l if not beyond(p[0], p[1])] for l in lines]
            lines_by_row[k] = [l for l in kept if len(l) >= 2]
            out.append([t['name'], int(k), n0 - sum(len(l) for l in lines_by_row[k])])
    return out


RIVER_PATCHES = [
    ('      P.push(p); MONLY.push(p);\n',
     '      P.push(p); MONLY.push(p); if(GEO[m.id]) GEO[p.i] = GEO[m.id];   // a river found by the model only: its line is keyed by the model id\n'),
    ('getJSON("geo/rivers.json").then(d=>{ GEO=d; update(); })',
     'getJSON("geo/rivers.json").then(d=>{ GEO=d; for(const p of MONLY) if(GEO[p.ms[0].id]) GEO[p.i] = GEO[p.ms[0].id]; update(); })'),
]

_PEAK_LAYER = (
    '{id:"peaks", type:"symbol", source:"places", filter:["==",["get","mt"],1], layout:{"icon-image":"peak","icon-allow-overlap":true,"icon-ignore-placement":true,\n'
    '          "icon-size":["interpolate",["linear"],["zoom"],0,["+",0.3,["*",1.2,["get","r"]]],3,["+",0.42,["*",2,["get","r"]]],6,["+",0.6,["*",3.4,["get","r"]]],10,["+",0.9,["*",5.5,["get","r"]]]]},\n'
    '          paint:{"icon-color":dateColor, "icon-opacity":0.92, "icon-halo-color":css("--halo"), "icon-halo-width":0.6}},\n        ')

PEAK_PATCHES = [
    # the feature says whether the place is a mountain, a valley or a pass
    ('function fc(){\n', 'const PEAK = new Set(' + str(list(PEAK_TYPES)).replace("'", '"') + ');   // drawn with a mountain icon, not a dot\nfunction fc(){\n'),
    ('y, g:GEO[p.i]?1:0}}))};', 'y, g:GEO[p.i]?1:0, mt:PEAK.has(p.ft)?1:0}}))};'),
    # the dots leave those places to the icon layer
    ('{id:"circles", type:"circle", source:"places", filter:["!=",["get","g"],1], paint:{',
     '{id:"circles", type:"circle", source:"places", filter:["all",["!=",["get","g"],1],["!=",["get","mt"],1]], paint:{'),
    ('{id:"hit", type:"circle", source:"places"', _PEAK_LAYER + '{id:"hit", type:"circle", source:"places"'),
    ('for(const id of ["rivlines","rivhit","rivpick"]) map.setLayoutProperty(id,"visibility", v==="circles"?"visible":"none");',
     'for(const id of ["rivlines","rivhit","rivpick","peaks"]) map.setLayoutProperty(id,"visibility", v==="circles"?"visible":"none");'),
    ('const PLACE_LAYERS=["circles","heat","cols","hit","pick","rivlines","rivhit","rivpick"]',
     'const PLACE_LAYERS=["circles","heat","cols","hit","pick","rivlines","rivhit","rivpick","peaks"]'),
    ('function addArrow(){\n',
     'function addPeak(){   // two summits, filled; drawn as a signed-distance image so that it takes the date colour\n'
     '  const S=48, c=document.createElement("canvas"); c.width=c.height=S; const g=c.getContext("2d");\n'
     '  g.fillStyle="#000"; g.beginPath(); g.moveTo(3,41); g.lineTo(18,9); g.lineTo(27,26); g.lineTo(32,18); g.lineTo(45,41); g.closePath(); g.fill();\n'
     '  map.addImage("peak", g.getImageData(0,0,S,S), {sdf:true, pixelRatio:2});\n}\n'
     'function addArrow(){\n'),
    ('map.on("load", () => { addArrow(); ', 'map.on("load", () => { addArrow(); addPeak(); '),
    ('<span>rivers (the whole river)',
     '<span><svg width="15" height="11" viewBox="0 0 48 36" aria-hidden="true" style="vertical-align:-1px"><path d="M3 34L18 2l9 17 5-8 13 23z" fill="currentColor"/></svg> mountains, valleys &amp; passes</span>'
     '<span>rivers (the whole river)'),
]


def apply_patches(html: str, patches: list) -> str:
    for a, b in patches:
        if html.count(a) != 1:
            raise ValueError(f'page code not found once: {a[:70]}')
        html = html.replace(a, b)
    return html
