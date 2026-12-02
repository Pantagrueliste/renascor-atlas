"""ArtEmpire on the globe page: places, documents and letters added to a built page (page_kit/build_v30.py).

ArtEmpire is a database, not a TEI edition, and it was harvested after the v2.4 tables that the page is built from. Its
places are therefore added to the built page as a separate, small step instead of a full rebuild of the atlas tables:

1. **Where a place is** (``decide``). The database's own point comes first (``coord_source`` ``json:geom`` of
   ``collections/artempire.py``); a place without a point is not placed (no guess from the name). The name is then
   checked against the atlas's own points and their Wikidata names in seven languages (``row_keys``):
   * a point of the same name, of a compatible kind, within 30 km (400 km for countries, regions and natural
     features: the page builder's rule) is the same place: the ArtEmpire place is attached to it (``attach``);
   * a point of the same name farther away is a namesake (Cartagena de Indias and Cartagena in Spain): the ArtEmpire
     place becomes a point of its own and the pair is written to the homonym list (``homonym``);
   * no point of that name: a new point (``new``).
   ``data/curation/artempire_places.tsv`` is read first and overrides the rule place by place (attach / apart / drop / coord).
2. **The page** (``apply``). A new point is a row with source code ``r`` (the edition's own index), so it counts in both
   readings. An attached place is added to the existing point as one more member row, which keeps the point's earlier
   documents untouched; the point's figures, its strict figures and its document count are raised by the same numbers.
3. **Letters** (``letters``). A letter is a document of type ``Carta`` dated 1450-1700. It is an arc when its place of
   issue and its place of reception are both known and both on the globe (a letter inside one town is a loop, as elsewhere).
   A letter with only its place of issue (most of them: the database seldom records where a letter was received) is a
   point on that place in the Letters mode, never an arc (owner, 1 Dec 2026): ``to_row`` -1 in ``D.letters``, and four
   small changes to the page's code (``PAGE_PATCHES``), which already drew such a point for the loops.

Everything here is plain data in, plain data out, so that it can be tested on toy tables (tests/test_artempire.py).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional

from .name_variants import fold_key

SLUG = 'artempire'
ENTRY = ['artempire', 'ArtEmpire']
CATALOGUE_URL = 'https://pantagrueliste.github.io/renascor/#artempire'
DOC_URL = 'https://artempire.cica.es/historic/documents/{}'      # the page of one document on the ArtEmpire site (the title's link; owner, 1 Dec 2026)
DOC_SHARD = 65                                   # docs/65.json: the documents of the ArtEmpire places (64 is the audit's shard)
NEAR_REPORT_KM = 10.0                            # a nearer atlas point of another name is shown in the table, for review
NEAR_KM, FAR_KM = 30.0, 400.0                    # same-name limits of the page builder (settlements / areas and natural features)
CURATION = Path(__file__).resolve().parents[2] / 'data' / 'curation' / 'artempire_places.tsv'

# the database's own place types -> (type code of ratlas.placetypes, coarse kind c a n b u). Islands are drawn with the areas (owner, 28 Nov 2026).
TYPE_OF = {
    'ciudad': ('city', 'c'), 'villa': ('town', 'c'), 'pueblo': ('village', 'c'), 'lugar': ('village', 'c'), 'aldea': ('village', 'c'),
    'puerto': ('settlement', 'c'), 'asiento': ('settlement', 'c'), 'poblado': ('settlement', 'c'), 'pueblo de indios': ('village', 'c'),
    'isla': ('island', 'a'), 'region': ('region', 'a'), 'provincia': ('province', 'a'), 'cacicazgo': ('area', 'a'), 'reino': ('kingdom', 'a'),
    'pais': ('country', 'a'), 'continente': ('continent', 'a'), 'gobernacion': ('province', 'a'), 'virreinato': ('area', 'a'), 'audiencia': ('area', 'a'),
    'rio': ('river', 'n'), 'mar': ('sea', 'n'), 'golfo': ('bay', 'n'), 'bahia': ('bay', 'n'), 'cerro': ('mountain', 'n'), 'monte': ('mountain', 'n'),
    'punta': ('cape', 'n'), 'cabo': ('cape', 'n'), 'laguna': ('lake', 'n'), 'lago': ('lake', 'n'), 'estero': ('natural', 'n'), 'ensenada': ('bay', 'n'),
    'iglesia': ('church', 'b'), 'catedral': ('church', 'b'), 'convento': ('monastery', 'b'), 'monasterio': ('monastery', 'b'), 'hospital': ('building', 'b'),
    'casa': ('building', 'b'), 'edificio': ('building', 'b'), 'fortaleza': ('fort', 'b'), 'fuerte': ('fort', 'b'), 'castillo': ('castle', 'b'),
    'calle': ('street', 'b'), 'plaza': ('square', 'b'), 'puente': ('bridge', 'b'), 'camino': ('site', 'b'), 'solar': ('site', 'b'), 'hacienda': ('site', 'b'),
    'estancia': ('site', 'b'), 'mina': ('site', 'b'), 'minas': ('site', 'b'), 'hato': ('site', 'b'), 'venta': ('inn', 'b'), 'capilla': ('church', 'b'),
    'ermita': ('church', 'b'), 'carniceria': ('building', 'b'), 'cabildo': ('building', 'b'), 'aduana': ('building', 'b'), 'carcel': ('building', 'b'),
}
# first word(s) of a name, when the database gives no type ('Catedral de Panamá', 'Convento de San Francisco 1', 'Isla de Otoque', 'Río Chagres')
NAME_WORDS = ('catedral', 'iglesia', 'convento', 'monasterio', 'hospital', 'casas', 'casa', 'fortaleza', 'fuerte', 'castillo', 'calle', 'plaza', 'puente',
              'isla', 'islas', 'rio', 'golfo', 'bahia', 'cerro', 'punta', 'cabo', 'puerto', 'laguna', 'mar', 'camino', 'ermita', 'capilla', 'carniceria',
              'cabildo', 'aduana', 'carcel', 'provincia', 'reino', 'minas', 'mina', 'hato', 'venta', 'estancia', 'solar')
_NAME_ALIAS = {'casas': 'casa', 'islas': 'isla'}
BUILT_WORDS = ('catedral', 'iglesia', 'convento', 'monasterio', 'hospital', 'casas', 'casa', 'capilla', 'ermita', 'carniceria', 'cabildo', 'aduana', 'carcel')
# fold_key writes u for v and i for j / y: the tables are looked up by folded key
_TYPE_F = {fold_key(k): v for k, v in TYPE_OF.items()}
_WORD_F = {fold_key(w): _NAME_ALIAS.get(w, w) for w in NAME_WORDS}
_BUILT_F = {fold_key(w) for w in BUILT_WORDS}


def _fold(s) -> str:
    return fold_key(s) if isinstance(s, str) else ''


def place_type(note_type, name) -> tuple:
    """(type code, kind, how) of an ArtEmpire place: the database's type, else the first word of the name, else ('other', 'u', 'none').
    A name that begins with the word for a building ('Hospital de San Sebastián, Panamá', typed Ciudad by the database) is a building."""
    words = _fold(name).split()
    first = words[0] if words else ''
    if first in _BUILT_F:
        return TYPE_OF[_WORD_F[first]] + ('name',)
    t = _fold(note_type)
    if t in _TYPE_F:
        return _TYPE_F[t] + ('type',)
    if first in _WORD_F:
        return TYPE_OF[_WORD_F[first]] + ('name',)
    return ('other', 'u', 'none')


def name_keys(name) -> set:
    """Folded keys of a name: the whole name, the name without a bracket ('Veragua (región)'), the part before a comma ('Santo Domingo, Panamá' is NOT
    cut: the comma there tells two places apart, so only brackets are dropped)."""
    out = set()
    n = name if isinstance(name, str) else ''
    for v in (n, re.sub(r'\s*\([^)]*\)', '', n)):
        k = _fold(v)
        if len(k) >= 3:
            out.add(k)
    return out


def km(lat1, lon1, lat2, lon2) -> float:
    r = math.pi / 180
    a = math.sin((lat2 - lat1) * r / 2) ** 2 + math.cos(lat1 * r) * math.cos(lat2 * r) * math.sin((lon2 - lon1) * r / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(a)))


def quarter(y) -> Optional[int]:
    return min((int(y) - 1450) // 25, 9) if y is not None and 1450 <= int(y) <= 1700 else None


def doc_key(doc_id: int) -> str:
    from .collections.artempire import LINKS
    return hashlib.sha1(f'{SLUG}|{LINKS}/basic-{doc_id}.json|documento-{doc_id}'.encode('utf-8')).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------------------------- page rows
def is_gone(r) -> bool:
    return len(r) > 15 and r[15] == 1


def leaders(rows) -> dict:
    """{row index: index of the shown row that holds it} (an absorbed row points to its leader, a shown row to itself)."""
    lead = {}
    for i, r in enumerate(rows):
        if is_gone(r):
            continue
        lead[i] = i
        if len(r) > 14 and r[14]:
            for j, _ in r[14]:
                lead[j] = i
    return lead


def row_keys(D) -> dict:
    """{folded name: set of shown rows} from the rows' names, first spellings, members and the Wikidata names (seven languages) of their QID."""
    rows, lead = D['rows'], leaders(D['rows'])
    out = defaultdict(set)

    def add(i, s):
        k = _fold(s)
        if len(k) >= 3:
            out[k].add(i)
    for j, r in enumerate(rows):
        i = lead.get(j)
        if i is None:
            continue
        add(i, r[0])
        add(i, r[10])
        w = D.get('wd', {}).get(r[6]) if r[6] else None
        if w and len(w) > 5 and isinstance(w[5], dict):
            for labs in w[5].values():
                for lab in labs:
                    add(i, lab)
    return out


def load_curation(path: Optional[Path] = None) -> dict:
    """{id_lugar: row of data/curation/artempire_places.tsv}. Columns: id_lugar, name, action, target, lat, lon, type, note.
    action: ``attach`` (target = name of the atlas point), ``apart`` (never attach), ``drop`` (not a place), ``coord`` (lat / lon given by hand),
    ``nopoint`` (the point of the database is a placeholder: the place stays without a point). An empty action only gives a type."""
    p = Path(path) if path else CURATION
    if not p.exists():
        return {}
    with p.open(encoding='utf-8', newline='') as fh:
        return {int(r['id_lugar']): r for r in csv.DictReader(fh, delimiter='\t') if (r.get('id_lugar') or '').strip().isdigit()}


def decide(places: list, D: dict, curation: Optional[dict] = None) -> list:
    """One decision per ArtEmpire place. ``places``: dicts with id, name, note_type, lat, lon (None when the database has no point).
    Returns dicts: the place plus ``type``, ``kind``, ``action`` (attach | new | homonym | unplaced | drop), ``row`` (attach), ``row_name``, ``km``, ``why``."""
    rows, keys, cur = D['rows'], row_keys(D), curation or {}
    shown = {i for i, r in enumerate(rows) if not is_gone(r)}
    out = []
    for p in places:
        d = dict(p)
        c = cur.get(int(p['id']), {})
        act = (c.get('action') or '').strip()
        tcode, kind, how = place_type(p.get('note_type'), p.get('name'))
        if (c.get('type') or '').strip():                      # type given by hand (a type code of ratlas.placetypes)
            from .placetypes import TYPES
            tcode = c['type'].strip()
            kind, how = ('a' if tcode == 'island' else TYPES[tcode].kind), 'curation'
        d.update(type=tcode, kind=kind, type_from=how, row=None, row_name=None, km=None, why='', curated=bool(c), near=None, near_km=None)
        if act == 'drop':
            d.update(action='drop', why=c.get('note') or 'curation')
            out.append(d)
            continue
        if act == 'nopoint':                                   # the database's point is a placeholder (in the open sea): no point
            d.update(lat=None, lon=None, action='unplaced', why=c.get('note') or 'curation: the point of the database is not usable')
            out.append(d)
            continue
        if act == 'coord' or (act and (c.get('lat') or '').strip()):
            d['lat'], d['lon'] = float(c['lat']), float(c['lon'])
            d['coord_by_hand'] = True
        if d.get('lat') is None or d.get('lon') is None:
            d.update(action='unplaced', why='the database gives no point')
            out.append(d)
            continue
        cands = sorted(((km(d['lat'], d['lon'], rows[i][1], rows[i][2]), i) for k in name_keys(d['name']) for i in keys.get(k, ())), key=lambda x: x[0])
        nb = min(((km(d['lat'], d['lon'], r[1], r[2]), r[0]) for i, r in enumerate(rows) if i in shown and abs(r[1] - d['lat']) < 0.2), default=None)
        if nb and nb[0] <= NEAR_REPORT_KM:
            d.update(near=nb[1], near_km=round(nb[0], 1))            # for the reader of the table: the nearest atlas point, whatever its name
        seen: set = set()
        cands = [x for x in cands if not (x[1] in seen or seen.add(x[1]))]
        if act == 'attach':
            tgt = _fold(c.get('target'))
            hit = sorted((km(d['lat'], d['lon'], rows[i][1], rows[i][2]), i) for i in keys.get(tgt, ()))
            if hit:
                d.update(action='attach', row=hit[0][1], row_name=rows[hit[0][1]][0], km=round(hit[0][0], 1), kind=rows[hit[0][1]][11], why='curation')
                out.append(d)
                continue
            d['why'] = f'curation target {c.get("target")!r} not found; '
        chosen = None
        if act != 'apart':
            for dist, i in cands:
                rk = rows[i][11]
                lim = FAR_KM if rk in ('a', 'n') else NEAR_KM
                if how != 'none' and kind != rk and not (kind in ('a', 'n') and rk in ('a', 'n')):
                    continue                                   # a town is not a country of the same name
                if dist <= lim:
                    chosen = (dist, i)
                    break
        if chosen:
            dist, i = chosen
            d.update(action='attach', row=i, row_name=rows[i][0], km=round(dist, 1), why=d['why'] + f'same name within {FAR_KM if rows[i][11] in ("a", "n") else NEAR_KM:.0f} km')
            if how == 'none':
                d['kind'] = rows[i][11]
        elif cands:
            dist, i = cands[0]
            d.update(action='homonym', row_name=rows[i][0], km=round(dist, 1),
                     why=d['why'] + ('kept apart by hand' if act == 'apart' else 'a point of this name exists elsewhere or is of another kind'))
        else:
            d.update(action='new', why=d['why'] + 'no atlas point of this name')
        out.append(d)
    return out


# ---------------------------------------------------------------------------------------------------------------- letters
NO_PLACE = -1          # to_row of a letter whose place of receipt the source does not give
# The page already draws a point for the letters written and received in one place (``self``). A letter with only its place
# of writing is drawn the same way (``solo``): a point on the place of writing, never an arc.
PAGE_PATCHES = [
    ('t:P[e[1]], cq:e[2], keys:e[3], q, n, self:e[0]===e[1]}; });',
     't:P[e[1]<0?e[0]:e[1]], cq:e[2], keys:e[3], q, n, self:e[0]===e[1]||e[1]<0, solo:e[1]<0}; });'),
    ('self=es.filter(([e])=>e.self);', 'self=es.filter(([e])=>e.self && !e.solo), solo=es.filter(([e])=>e.solo);'),
    ('written and received there</dd>`:""}',
     'written and received there</dd>`:""}\n      ${solo.length?`<dt>Written here</dt><dd>${fmt(sum(solo))} with no place of receipt recorded</dd>`:""}'),
    ('Some editions tag only the place of writing (${D.lstats.sender_only}).`;',
     '${D.lstats.writing_only?`A further ${fmt(D.lstats.writing_only)} letters, whose place of receipt is not recorded, are shown as a point on their place of writing.`:`Some editions tag only the place of writing (${D.lstats.sender_only}).`}`;'),
    ('dot: letters sent and received</span>', 'dot: letters sent and received in one place, or with no place of receipt recorded</span>'),
]


@dataclass
class Source:
    """What the page step needs to know of one source (``apply``). The defaults are ArtEmpire's; another source of the same shape (documents linked to
    places by an identifier, letters with a place of writing) gives its own: see ``collections.lettres_catherine_de_medicis`` and its page build."""
    slug: str = SLUG
    entry: tuple = tuple(ENTRY)
    shard: int = DOC_SHARD
    letter_type: str = 'Carta'
    key_prefix: str = 'ae'                                   # of the keys of letters/docs.json
    code: str = 'r'                                          # source code of a new row (r: the edition's own point; w: the edition's Wikidata identifier)
    tier: int = 2
    doc_key: Callable = lambda d: doc_key(d['id'])
    doc_url: Callable = lambda d: DOC_URL.format(d['id'])


def letters(docs: list, row_of: dict, letter_type: Optional[str] = None) -> tuple:
    """(edges, stats, rows). ``docs``: facts of ``collections.artempire.read_document``; ``row_of``: {id_lugar: shown row}.
    edges: {(from_row, to_row): {'n', 'q', 'docs'}}; stats: counts over the letters dated 1450-1700; rows: one line per letter (for letters.tsv)."""
    if letter_type is None:
        from .collections.artempire import LETTER_TYPE as letter_type
    edges, st, lines = {}, Counter(), []
    for d in docs:
        if d.get('type') != letter_type:
            continue
        st['letters_all'] += 1
        qi = quarter(d.get('year'))
        if qi is None:
            st['undated' if d.get('year') is None else 'out_of_period'] += 1
            continue
        st['letters'] += 1
        st[f'subtype:{(d.get("subtype") or "?").capitalize()}'] += 1
        f, t = d.get('from'), d.get('to')
        fr = row_of.get(f[0]) if f else None
        tr = row_of.get(t[0]) if t else None
        if f and t:
            status = 'both_places'
        elif f:
            status = 'only_place_of_issue'
        elif t:
            status = 'only_place_of_reception'
        else:
            status = 'no_place'
        st[status] += 1
        arc = False
        if f and t:
            if fr is not None and tr is not None:
                arc = True
                st['arcs'] += 1
                st['loops'] += int(fr == tr)
                e = edges.setdefault((fr, tr), {'n': 0, 'q': [0] * 10, 'docs': []})
                e['n'] += 1
                e['q'][qi] += 1
                e['docs'].append(d['id'])
            else:
                st['both_places_not_on_globe'] += 1
        elif f and fr is not None:                     # only the place of writing: a point on that place, no arc (to_row -1)
            st['points_place_of_issue_only'] += 1
            e = edges.setdefault((fr, NO_PLACE), {'n': 0, 'q': [0] * 10, 'docs': []})
            e['n'] += 1
            e['q'][qi] += 1
            e['docs'].append(d['id'])
        if f and fr is None:
            st['issue_place_not_on_globe'] += 1
        if t and tr is None:
            st['reception_place_not_on_globe'] += 1
        lines.append({'id': d['id'], 'subtype': d.get('subtype'), 'date': d.get('date'), 'year': d.get('year'), 'from_id': f[0] if f else None,
                      'from': f[1] if f else None, 'to_id': t[0] if t else None, 'to': t[1] if t else None, 'status': status, 'arc': arc})
    return edges, dict(st), lines


# ---------------------------------------------------------------------------------------------------------------- page
def _const(html: str, name: str):
    """(value, start, end) of the JSON literal of the line ``const NAME = <json>;`` (whatever follows the literal on the line is kept)."""
    m = re.search(rf'^const {name} = ', html, re.M)
    if not m:
        raise ValueError(f'const {name} not found')
    value, end = json.JSONDecoder().raw_decode(html, m.end())
    return value, m.end(), end


def _dump(o) -> str:
    return json.dumps(o, ensure_ascii=False, separators=(',', ':'))


def _set_const(html: str, name: str, value) -> str:
    _, a, b = _const(html, name)
    return html[:a] + _dump(value) + html[b:]


def apply(html: str, decisions: list, place_mentions: list, docs: list, all_place_mentions: Optional[int] = None, model_points: Optional[dict] = None,
          src: Optional[Source] = None) -> tuple:
    """Add ArtEmpire to a built page. ``place_mentions``: (doc id, id_lugar) per counted place mention (in period, not excluded);
    ``docs``: facts per document; ``all_place_mentions``: the counted place mentions, placed or not (for the share of placed mentions).
    Returns (html, doc shard {row: [...]}, letter lists {key: [...]}, report, row_of {id_lugar: shown row})."""
    D = _const(html, 'D')[0]
    STR = _const(html, 'STR')[0]
    ND = _const(html, 'ND')[0]
    rows = D['rows']
    src = src or Source()
    SHARD = src.shard
    if src.slug in D['slugs']:
        raise ValueError(f'{src.slug} is already in this page')
    J = len(D['slugs'])
    D['slugs'].append(src.slug)
    D['entries'].append([list(src.entry)])
    by_doc = {d['id']: d for d in docs}
    dec = {int(d['id']): d for d in decisions}
    per_place = defaultdict(Counter)                          # id_lugar -> {doc id: mentions}
    for did, pid in place_mentions:
        if int(pid) in dec and dec[int(pid)]['action'] in ('attach', 'new', 'homonym'):
            per_place[int(pid)][int(did)] += 1
    rep = Counter()
    row_of, member_of, shard = {}, {}, {}
    tagged = D['mentions'] / D['share']

    def figures(pid):
        q, n = [0] * 10, 0
        for did, k in per_place[pid].items():
            qi = quarter(by_doc[did]['year'])
            q[qi] += k
            n += k
        return q, n

    def doc_rows(pid):
        out = []
        for did, k in per_place[pid].items():
            d = by_doc[did]
            snd = '; '.join(x[1] for x in d['persons'] if x[2] == 'sender') or None
            adr = '; '.join(x[1] for x in d['persons'] if x[2] == 'addressee') or None
            out.append([src.doc_key(d), d.get('title') or f'Document {did}', d.get('date'), d.get('year'), snd, adr,
                        'letter' if d.get('type') == src.letter_type else 'record', J, k, src.doc_url(d), None])
        out.sort(key=lambda r: (r[3] if r[3] is not None else 9999, r[2] or '', r[1]))
        return out

    for pid in sorted(per_place, key=lambda p: (-sum(per_place[p].values()), p)):
        d = dec[pid]
        q, n = figures(pid)
        if n == 0:
            continue
        name = d['name']
        new = [name, round(float(d['lat']), 3), round(float(d['lon']), 3), q, 1, [J], d.get('qid'), src.code, src.tier, n, name, d['kind'], [[J, q]], SHARD]
        idx = len(rows)
        ndocs = len(per_place[pid])
        if d['action'] == 'attach':
            i = d['row']
            r = rows[i]
            new[11] = r[11]
            rows.append(new + [None, 1])                       # absorbed member: holds the ArtEmpire documents of the point
            ND.append(None)
            if not (len(r) > 14 and r[14]):
                while len(r) < 15:
                    r.append(None)
                r[14] = [[i, r[13]]]
            r[14].append([idx, SHARD])
            r[3] = [a + b for a, b in zip(r[3], q)]
            r[9] += n
            cq = r[12] or []
            e = next((c for c in cq if c[0] == J), None)
            if e:
                e[1] = [a + b for a, b in zip(e[1], q)]
            else:
                cq.append([J, q[:]])
                r[4] += 1
            cq.sort(key=lambda c: (-sum(c[1]), c[0]))
            r[12] = cq
            r[5] = [c[0] for c in cq[:3]]
            o = STR['o'].get(str(i))
            if o == 0:
                STR['o'][str(i)] = [n, q[:], [[J, q[:]]], 1, []]
            elif isinstance(o, list):
                o[0] += n
                o[1] = [a + b for a, b in zip(o[1], q)]
                se = next((c for c in o[2] if c[0] == J), None)
                if se:
                    se[1] = [a + b for a, b in zip(se[1], q)]
                else:
                    o[2].append([J, q[:]])
                    o[3] += 1
                o[2].sort(key=lambda c: (-sum(c[1]), c[0]))
            nd = ND[i]
            a, s = (nd if isinstance(nd, list) else [nd or 0, nd or 0])
            a, s = a + ndocs, s + ndocs
            ND[i] = a if a == s else [a, s]
            row_of[pid], member_of[pid] = i, idx
            rep['places_attached'] += 1
            rep['mentions_attached'] += n
        else:
            rows.append(new)
            ND.append(ndocs)
            D['extra'][str(idx)] = [d['type'], [], 0]
            row_of[pid], member_of[pid] = idx, idx
            rep['places_new'] += 1
            rep['mentions_new'] += n
        shard[str(idx)] = doc_rows(pid)
        rep['mentions'] += n
    D['mentions'] += rep['mentions']
    if all_place_mentions is not None:
        D['share'] = round(D['mentions'] / (tagged + all_place_mentions), 4)

    # letters
    edges, lst, lines = letters(docs, row_of, src.letter_type)
    old = {(e[0], e[1]): e for e in D['letters']}
    lists = {}
    for n_e, ((f, t), e) in enumerate(sorted(edges.items(), key=lambda kv: (-kv[1]['n'], kv[0]))):
        key = f'{src.key_prefix}{n_e}'
        rws = []
        for did in e['docs']:
            d = by_doc[did]
            rws.append([d.get('title') or f'Document {did}', d.get('date'), d.get('year'), '; '.join(x[1] for x in d['persons'] if x[2] == 'sender') or None,
                        '; '.join(x[1] for x in d['persons'] if x[2] == 'addressee') or None, J, src.doc_url(d)])
        rws.sort(key=lambda x: (x[2] if x[2] is not None else 9999, x[1] or '', x[0]))
        lists[key] = rws
        if (f, t) in old:
            old[(f, t)][2].append([J, e['q'], e['n']])
            old[(f, t)][3].append(key)
            rep['edges_joined'] += 1
        else:
            D['letters'].append([f, t, [[J, e['q'], e['n']]], [key]])
            rep['edges_new'] += 1
    D['letters'].sort(key=lambda e: -sum(c[2] for c in e[2]))
    D['lstats']['letters'] += lst.get('letters', 0)
    D['lstats']['in_edges'] += lst.get('arcs', 0)
    D['lstats']['writing_only'] = D['lstats'].get('writing_only', 0) + lst.get('points_place_of_issue_only', 0)
    for a, b in PAGE_PATCHES:
        if b in html:                                           # a page that already draws the letters with only their place of writing
            continue
        if html.count(a) != 1:
            raise ValueError(f'page code not found once: {a[:60]}')
        html = html.replace(a, b)

    # model points of the same name next to a NEW ArtEmpire point are linked to it (the builder's second pass: same name, 30 / 400 km)
    linked = []
    if model_points:
        newkeys = defaultdict(list)
        for pid, i in row_of.items():
            if dec[pid]['action'] != 'attach':
                for k in name_keys(dec[pid]['name']):
                    newkeys[k].append(i)
        for m in model_points['rows']:
            if m[10] is not None and m[10] >= 0:
                continue
            ks = name_keys(m[1]) | {k for f in (m[8] or []) for k in name_keys(f[0])}
            best = None
            for k in ks:
                for i in newkeys.get(k, ()):
                    dist = km(m[2], m[3], rows[i][1], rows[i][2])
                    lim = FAR_KM if rows[i][11] in ('a', 'n') else NEAR_KM
                    if dist <= lim and (best is None or dist < best[0]):
                        best = (dist, i)
            if best:
                m[10] = best[1]
                linked.append([m[0], m[1], rows[best[1]][0], round(best[0], 1), m[5]])
    html = _set_const(html, 'D', D)
    html = _set_const(html, 'STR', STR)
    html = _set_const(html, 'ND', ND)
    report = {'slug_index': J, 'page': dict(rep), 'letters': lst, 'model_points_linked': linked, 'rows': len(rows), 'mentions_total': D['mentions'],
              'share': D['share'], 'lstats': D['lstats']}
    return html, shard, lists, report, {'row_of': row_of, 'member_of': member_of, 'letters': lines}
