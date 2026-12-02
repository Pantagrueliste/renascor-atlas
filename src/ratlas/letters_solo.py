"""Letters with only their place of writing, for every edition of the globe page (owner decision of 1 Dec 2026).

The page draws a letter as an arc when its place of writing and its place of receipt are both tagged and each is one point of
the globe (``cards_globe.build_letters``). A letter whose edition gives the place of writing and NO place of receipt was left
out. It is now drawn as a point on its place of writing, the rule first taken for ArtEmpire (``artempire_globe``): an edge
``[from_row, -1, [[slug, q10, n]], [keys]]``.

Nothing else changes: a letter with both places stays as it was (an arc, or nothing when one of the two has no point or names
two points), and a letter with only its place of receipt is not drawn.

The place of writing is followed to the row the page shows today: the row of the atlas tables, then the corrections of the
homonym audit (``curation_page.json`` of the page build: a place taken off the globe gives no point, a place moved gives its new
row), then the merged rows (``artempire_globe.leaders``). ``check_edges`` rebuilds the arcs the page already has by the same
path, as a test of that path.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .artempire_globe import NO_PLACE, leaders, quarter

LETTER_ENDS = ('sent_from', 'sent_to')
STATUSES = ('arc', 'same_place', 'both_no_point', 'both_two_points', 'point', 'point_no_year', 'writing_no_point', 'writing_two_points', 'receipt_only', 'no_place')


def read_ends(atlas: Path):
    """(ends, row_of_ent): the place mentions of role sent_from / sent_to (canonical, in period, not excluded), and {(slug, entity_key): row of the atlas
    tables} for the places on the globe. The joins of ``cards_globe.letters_only``."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from .merge import _norm
    G = json.loads((atlas / 'globe_places.json').read_text('utf-8'))
    row_of = {p['id']: i for i, p in enumerate(G['places'])}
    pg = pd.read_parquet(atlas / 'places_global.parquet', columns=['id', 'globe_id'])
    pg = pg[pg['globe_id'].isin(row_of)]
    pg_row = dict(zip(pg['id'], pg['globe_id'].map(row_of)))
    pl = pd.read_parquet(atlas / 'places_local_geo.parquet', columns=['coll_slug', 'entity_key', 'global_id', 'name'])
    pl['row'] = pl['global_id'].map(pg_row)
    cols = ['coll_slug', 'kind', 'canonical', 'excluded', 'local_key', 'surface', 'in_period', 'source_path', 'doc_id', 'role', 'doc_year']
    t = pq.read_table(atlas / 'mentions.parquet', columns=cols)
    t = t.filter(pc.and_(pc.and_(pc.equal(t['kind'], 'place'), pc.equal(t['canonical'], True)), pc.equal(t['in_period'], True)))
    t = t.filter(pc.is_in(t['role'], value_set=pa.array(list(LETTER_ENDS))))
    m = t.to_pandas()
    m = m[~m['excluded'].fillna(False).astype(bool)].copy()
    surf = m['surface'].fillna('')
    nn = surf.map({s: _norm(s) for s in surf.unique()})
    m['entity_key'] = np.where(m['local_key'].notna(), m['local_key'], 'surf:' + nn)
    m = m[(m['local_key'].notna() | (nn != '')).to_numpy()]
    key = pl[pl['row'].notna()].drop_duplicates(['coll_slug', 'entity_key'])
    row_of_ent = {(c, k): int(r) for c, k, r in zip(key['coll_slug'], key['entity_key'], key['row'])}
    return m[['coll_slug', 'source_path', 'doc_id', 'role', 'entity_key', 'surface', 'doc_year']], row_of_ent


def align_documents(docs, ends):
    """The documents table re-keyed like the mentions: four editions were harvested again under another folder, so their doc_key (which hashes the raw path)
    differs between the two tables. A document is then found by (edition, document id), when that pair is unique. Returns the table indexed by doc_key."""
    from .docs_table import doc_key as dk
    d = docs.drop_duplicates('doc_key').copy()
    have = set(d['doc_key'])
    u = ends.drop_duplicates(['coll_slug', 'source_path', 'doc_id'])
    pair = d.drop_duplicates(['coll_slug', 'doc_id'], keep=False)
    by_pair = dict(zip(zip(pair['coll_slug'], pair['doc_id']), pair['doc_key']))
    ren = {}
    for a, b, c in zip(u['coll_slug'], u['source_path'], u['doc_id']):
        k = dk(a, b, c)
        if k not in have and (a, c) in by_pair:
            ren[by_pair[(a, c)]] = k
    d['doc_key'] = d['doc_key'].map(lambda k: ren.get(k, k))
    return d.set_index('doc_key')


def page_rows(row_of_ent: dict, rows: list, curation: dict | None = None, fresh: bool = True) -> dict:
    """{(slug, entity_key): shown row of the page} from the rows of the atlas tables: audit corrections first, merged rows next.
    ``fresh=False`` leaves out the places that had no point before the audit gave them one (``from_rows`` empty): the page built its arcs without them."""
    out = dict(row_of_ent)
    cur = curation or {}
    moved = {}
    for nr in cur.get('new_rows', []):
        if not fresh and not nr.get('from_rows'):
            continue
        for slug, key in nr.get('keys', []):
            moved[(slug, key)] = nr['into'] if nr.get('into') is not None else nr['row']
    for p in cur.get('plan', []):
        k = (p['coll_slug'], p['entity_key'])
        if p['action'] in ('unplace', 'not_a_place'):
            out.pop(k, None)
        elif p['action'] == 'move':
            if k in moved:
                out[k] = moved[k]
            else:
                out.pop(k, None)
    for k, r in moved.items():                                 # a place that had no point: it is in no row of the atlas tables
        out.setdefault(k, r)
    lead = leaders(rows)
    return {k: lead[r] for k, r in out.items() if r in lead}


def classify(ends, row_of: dict, letter_docs=None) -> list:
    """One dict per letter: doc_key, slug, year, status (one of STATUSES), from_row, to_row, from_name.
    ``letter_docs``: DataFrame(doc_key, coll_slug, year_from) of the documents typed letter and in period; those without any end are 'no_place'."""
    from .docs_table import doc_key as dk
    e = ends.copy()
    e['doc_key'] = [dk(a, b, c) for a, b, c in zip(e['coll_slug'], e['source_path'], e['doc_id'])]
    e['row'] = [row_of.get((a, b)) for a, b in zip(e['coll_slug'], e['entity_key'])]
    per = {}
    for (dkey, role), g in e.groupby(['doc_key', 'role']):
        rws = sorted({int(r) for r in g['row'].dropna()})
        yrs = [y for y in g['doc_year'].dropna()]
        per[(dkey, role)] = (g['coll_slug'].iat[0], rws, min(yrs) if yrs else None, g['surface'].iat[0])
    out = []
    for d in sorted({k[0] for k in per}):
        a, b = per.get((d, 'sent_from')), per.get((d, 'sent_to'))
        slug = (a or b)[0]
        year = a[2] if a and a[2] is not None else (b[2] if b else None)
        rec = {'doc_key': d, 'slug': slug, 'year': year, 'from_row': None, 'to_row': None, 'from_name': a[3] if a else None}
        if a and b:
            if len(a[1]) > 1 or len(b[1]) > 1:
                rec['status'] = 'both_two_points'
            elif not a[1] or not b[1]:
                rec['status'] = 'both_no_point'
            else:
                rec['from_row'], rec['to_row'] = a[1][0], b[1][0]
                rec['status'] = 'same_place' if a[1][0] == b[1][0] else 'arc'
        elif a:
            if len(a[1]) > 1:
                rec['status'] = 'writing_two_points'
            elif not a[1]:
                rec['status'] = 'writing_no_point'
            else:
                rec['from_row'], rec['status'] = a[1][0], 'point'
        else:
            rec['status'] = 'receipt_only'
        out.append(rec)
    if letter_docs is not None and len(letter_docs):
        have = {r['doc_key'] for r in out}
        for d, slug, y in zip(letter_docs['doc_key'], letter_docs['coll_slug'], letter_docs['year_from']):
            if d not in have:
                out.append({'doc_key': d, 'slug': slug, 'year': None if y != y else y, 'from_row': None, 'to_row': None, 'from_name': None, 'status': 'no_place'})
    return out


def check_edges(recs: list, D: dict, skip_slugs=()) -> dict:
    """Compare the arcs and loops rebuilt here with those of the page (per (from, to, slug) letter counts)."""
    sidx = {s: i for i, s in enumerate(D['slugs'])}
    skip = {sidx[s] for s in skip_slugs if s in sidx}
    mine = Counter()
    for r in recs:
        if r['status'] in ('arc', 'same_place') and r['slug'] in sidx:
            mine[(r['from_row'], r['to_row'], sidx[r['slug']])] += 1
    page = Counter()
    for f, t, cq, _ in D['letters']:
        if t == NO_PLACE:
            continue
        for s, _, n in cq:
            if s not in skip:
                page[(f, t, s)] += n
    diff = {k for k in set(mine) | set(page) if mine.get(k, 0) != page.get(k, 0)}
    return {'page_letters': sum(page.values()), 'rebuilt_letters': sum(mine.values()), 'pairs_differing': len(diff),
            'letters_differing': sum(abs(mine.get(k, 0) - page.get(k, 0)) for k in diff)}


def apply_arcs(D: dict, recs: list, shown: set, docs=None) -> tuple:
    """Add to D['letters'] the letters with both places that the page does not draw yet (``shown``: doc keys already drawn): the letters one of
    whose places had no point until the audit gave it one. Returns (lists, report) as ``apply``; keys ``n<i>``."""
    sidx = {s: i for i, s in enumerate(D['slugs'])}
    by = {}
    for r in recs:
        if r['status'] not in ('arc', 'same_place') or r['doc_key'] in shown or r['slug'] not in sidx or quarter(r['year']) is None:
            continue
        e = by.setdefault((r['from_row'], r['to_row'], sidx[r['slug']]), {'n': 0, 'q': [0] * 10, 'docs': []})
        e['n'] += 1
        e['q'][quarter(r['year'])] += 1
        e['docs'].append(r['doc_key'])
    old = {(e[0], e[1]): e for e in D['letters']}
    lists, n = {}, 0

    def s(v):
        return v if isinstance(v, str) and v.strip() else None
    for i, ((f, t, j), e) in enumerate(sorted(by.items())):
        key = f'n{i}'
        rws = []
        for k in e['docs']:
            d = docs.loc[k] if docs is not None and k in docs.index else None
            y = d['year_from'] if d is not None else None
            rws.append([(s(d['title']) if d is not None else None) or k, s(d['date']) if d is not None else None, int(y) if y is not None and y == y else None,
                        (s(d['sender']) or s(d['author'])) if d is not None else None, s(d['addressee']) if d is not None else None, j, s(d['url']) if d is not None else None])
        lists[key] = sorted(rws, key=lambda x: (x[2] if x[2] is not None else 9999, x[1] or '', x[0]))
        ed = old.get((f, t))
        if ed is None:
            ed = old[(f, t)] = [f, t, [], []]
            D['letters'].append(ed)
        ed[2].append([j, e['q'], e['n']])
        ed[2].sort(key=lambda c: -c[2])
        ed[3].append(key)
        n += e['n']
    D['letters'].sort(key=lambda e: -sum(c[2] for c in e[2]))
    D['lstats']['in_edges'] += n
    return lists, {'letters': n, 'pairs': len(by)}


def apply(D: dict, recs: list, docs=None) -> tuple:
    """Add the 'point' letters to D['letters'] and D['lstats']['writing_only']. Returns (lists, report): lists = {key: [[title, date, year, sender, addressee,
    slug_idx, url], ...]} for letters/docs.json. ``docs``: DataFrame indexed by doc_key (title, date, year_from, author, sender, addressee, url)."""
    sidx = {s: i for i, s in enumerate(D['slugs'])}
    by = {}
    for r in recs:
        if r['status'] != 'point' or r['slug'] not in sidx:
            continue
        qi = quarter(r['year'])
        if qi is None:
            r['status'] = 'point_no_year'                      # a place of writing with a point, but no year in the mention table: not drawn
            continue
        e = by.setdefault((r['from_row'], sidx[r['slug']]), {'n': 0, 'q': [0] * 10, 'docs': []})
        e['n'] += 1
        e['q'][qi] += 1
        e['docs'].append(r['doc_key'])
    old = {(e[0], e[1]): e for e in D['letters']}
    lists, rep = {}, Counter()

    def s(v):
        return v if isinstance(v, str) and v.strip() else None
    for n_e, ((row, j), e) in enumerate(sorted(by.items(), key=lambda kv: (-kv[1]['n'], kv[0]))):
        key = f'w{n_e}'
        rws = []
        for k in e['docs']:
            if docs is not None and k in docs.index:
                d = docs.loc[k]
                y = d['year_from']
                rws.append([s(d['title']) or k, s(d['date']), int(y) if y == y and y is not None else None, s(d['sender']) or s(d['author']), s(d['addressee']), j, s(d['url'])])
            else:
                rws.append(['Letter (no title in the documents table)', None, None, None, None, j, None])
                rep['without_document_row'] += 1
        rws.sort(key=lambda x: (x[2] if x[2] is not None else 9999, x[1] or '', x[0]))
        lists[key] = rws
        ed = old.get((row, NO_PLACE))
        if ed is None:
            ed = old[(row, NO_PLACE)] = [row, NO_PLACE, [], []]
            D['letters'].append(ed)
            rep['points'] += 1
        ed[2].append([j, e['q'], e['n']])
        ed[2].sort(key=lambda c: -c[2])
        ed[3].append(key)
        rep['letters'] += e['n']
    D['letters'].sort(key=lambda e: -sum(c[2] for c in e[2]))
    D['lstats']['writing_only'] = D['lstats'].get('writing_only', 0) + rep['letters']
    return lists, dict(rep)
