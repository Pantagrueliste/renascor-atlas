"""Lettres de Catherine de Médicis, 1564-1566 (Beatrice Mundo, Université Gustave Eiffel): 433 letters of the royal tour of France.

Licence: the catalogue records "Not stated" for the texts -> ``LicenseRef-NotStated``, T3 (names and counts only, no context).
Raw: ``renascor_2026-12a/lettres-catherine-de-medicis-1564-1566/files/lettres.html`` (the corpus harvest: one page, one
``<article>`` per letter) and ``..._table/files/table.csv`` + ``wikidata.json`` (``scripts/medicis_table_harvest.py``: the edition's own
public table of the letters, and what Wikidata says of each identifier of that table).

**Not TEI.** The page gives, per letter, an identifier (``640315.LCM10.SENS``: date, volume, a code of the place of writing),
the address line and the text. The place of writing and the addressee are in the edition's table, with a Wikidata identifier:

  ``table:lieu``           place of writing of the letter (role ``sent_from``, part ``hdr``); ``id:code`` when the letter is not in the
                           table and the place is the one its identifier's code stands for in the other letters
  ``edition:author``       Catherine de Médicis, sender of every letter (role ``sender``)
  ``table:destinataire``   the addressee(s) the table names (role ``addressee``); the address line when the table has none
  ``rs@personne-...``      a person tagged in the text (``<rs type="personne-pouvoir">``, no identifier; role ``mention``, part ``txt``).
                           The other ``rs`` (``passage-...``, ``famillepouvoir``) mark passages and themes and are not read.

The table is typed by hand and some of its place identifiers are wrong (a column filled by dragging: Narbonne Q6555, Q6556,
Q6557 ...). ``place_ids`` repairs them with one rule: the letters whose identifier bears the same place code share one place,
the identifier most of them give and that Wikidata knows as a place with coordinates; an identifier that is not a place, or
lies more than ``SAME_PLACE_KM`` from it, is replaced. Every replacement is listed in the report.
A letter of the page that the table does not list (five; their identifiers differ) keeps its text, takes its place from its
code and its addressee from the address line. The place of receipt is never given.
Decisions taken by hand are in ``data/curation/medicis_letters.tsv`` (letter, action, qid, name, lat, lon, note) and are applied last:
``place`` gives the letter another place of writing, ``uncertain`` keeps the edition's place and marks the letter (its title says so),
``keep`` records that a place the checks pointed at was read and is right.
Dating: the year of the ``date`` attribute of the letter, else of its identifier (date_source ``letter``).
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from .. import common as C
from ..model import Entity, Mention, empty_auth, period_overlap

SLUG = 'lettres_catherine_de_medicis'
COLLS = ['Renascor_lettres-catherine-de-medicis-1564-1566']
RENASCOR_IDS = ['lettres-catherine-de-medicis-1564-1566']
LICENCE = 'LicenseRef-NotStated'
TIER = 'T3'
DESCRIPTION = 'Letters of Catherine de Médicis, 1564-1566: place of writing, sender and addressees from the edition\'s table; persons tagged in the text'

PAGE = 'renascor_2026-12a/lettres-catherine-de-medicis-1564-1566/files/lettres.html'
TABLE = 'renascor_2026-12a/lettres-catherine-de-medicis-1564-1566_table/files'
SITE = 'https://beatricemundo.com/lettresmedicis6466/lettres.html#{}'
SENDER, SENDER_QID = 'Catherine de Médicis', 'Q131552'
NEAR_DAYS = 15
CURATION = Path(__file__).resolve().parents[3] / 'data' / 'curation' / 'medicis_letters.tsv'
UNCERTAIN = ' (place of writing uncertain)'
NO_PLACE_CODE = 'SL'                                   # "sans lieu"
SAME_PLACE_KM = 50.0
HUMAN = 'Q5'

_ART = re.compile(r'<article>(.*?)</article>', re.S)
_ID = re.compile(r"<h2 id='([^']*)'")
_ADDR = re.compile(r'<strong>(.*?)</strong>', re.S)
_DATE = re.compile(r'<discours[^>]*\bdate="([^"]*)"')
_RS = re.compile(r'<rs type="(personne[^"]*)">((?:(?!<rs\b).)*?)</rs>', re.S)
_TAG = re.compile(r'<[^>]+>')


def clean(s) -> str:
    return re.sub(r'\s+', ' ', _TAG.sub('', s)).strip() if isinstance(s, str) else ''


def code_of(letter_id: str) -> Optional[str]:
    p = letter_id.split('.')
    return p[2] if len(p) > 2 else None


def date_of(letter_id: str, date_attr: str = '') -> tuple:
    """(year, ISO date as far as known) from the ``date`` attribute (year) and the identifier (``640315`` = 15 March 1564)."""
    m = re.search(r'1[56]\d\d', date_attr or '')
    d = letter_id.split('.')[0]
    yy, mm, dd = (d[0:2], d[2:4], d[4:6]) if re.fullmatch(r'\d{6}', d) else ('00', '00', '00')
    y = int(m.group(0)) if m else (1500 + int(yy) if yy != '00' else None)
    if y is None:
        return None, None
    iso = f'{y:04d}' + (f'-{mm}' + (f'-{dd}' if dd != '00' else '') if mm != '00' and 1500 + int(yy) == y else '')
    return y, iso


def read_page(html: str) -> list:
    """One dict per letter of the page, in page order: uid (unique), anchor (the page's identifier), address, year, date, persons tagged in the text."""
    out, seen = [], Counter()
    for a in _ART.findall(html):
        m = _ID.search(a)
        if not m:
            continue
        lid = m.group(1)
        seen[lid] += 1
        ad, da = _ADDR.search(a), _DATE.search(a)
        y, iso = date_of(lid, da.group(1) if da else '')
        out.append({'uid': lid if seen[lid] == 1 else f'{lid}#{seen[lid]}', 'anchor': lid, 'address': clean(ad.group(1)).rstrip('.') if ad else '',
                    'year': y, 'date': iso, 'rs': [(t, clean(s)) for t, s in _RS.findall(a) if clean(s)]})
    return out


def _day(letter_id: str) -> int:
    d = letter_id.split('.')[0]
    return int(d[0:2]) * 372 + max(int(d[2:4]), 1) * 31 + max(int(d[4:6]), 1) if re.fullmatch(r'\d{6}', d) else -10 ** 6


def _km(a, b) -> float:
    from ..artempire_globe import km
    return km(a[0], a[1], b[0], b[1])


def is_place(q, wd: dict) -> bool:
    w = wd.get(q) or {}
    return bool(w.get('coord')) and HUMAN not in (w.get('instance_of') or [])


def name_key(written) -> str:
    """A written place name without its brackets, its leading preposition and its accents ("D'Arles" -> "arles", "[Valence]" -> "valence")."""
    from ..name_variants import fold_key
    k = fold_key(re.sub(r"^(d['’]|de |du |au |a |à )", '', re.sub(r'[\[\]]', '', clean(written)), flags=re.I))
    return re.sub(r'[^a-z]', '', k)


def _alike(written, q, wd) -> float:
    from difflib import SequenceMatcher
    a, b = name_key(written), name_key((wd.get(q) or {}).get('name') or '')
    return 1.0 if a and b and (a in b or b in a) else SequenceMatcher(None, a, b).ratio()


def place_ids(rows: list, wd: dict) -> tuple:
    """({letter id: place QID or None}, fixes). ``rows``: the table as dicts; ``wd``: wikidata.json.
    The letters whose place is written the same way share one identifier: the one most of them give among those Wikidata knows as a place (a tie goes to the
    identifier whose Wikidata name is nearest to the written name). An identifier that is not a place, or lies more than ``SAME_PLACE_KM`` from it, is
    replaced by it. When no letter of that spelling has a usable identifier, the place of the other letters of the same place code is taken if its name
    is like the written one; else the letter has no place. fixes: [letter, written, identifier of the table, identifier kept, why]."""
    def best(cnt, written):
        return sorted(cnt.items(), key=lambda kv: (-kv[1], -_alike(written, kv[0], wd), int(kv[0][1:])))[0][0]
    by_name, by_code = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        q = (r.get('id wikidata lieu') or '').strip()
        if is_place(q, wd):
            by_name[name_key(r.get('lieu'))][q] += 1
    acc_name = {k: best(cnt, k) for k, cnt in by_name.items() if k}
    out, fixes, later = {}, [], []
    for r in rows:
        lid, q, w = r['id lettre'].strip(), (r.get('id wikidata lieu') or '').strip(), r.get('lieu')
        acc = acc_name.get(name_key(w))
        if not q:
            out[lid] = None
        elif acc is None:
            later.append(r)
        elif q == acc or (is_place(q, wd) and _km(wd[q]['coord'], wd[acc]['coord']) <= SAME_PLACE_KM):
            out[lid] = q
        else:
            out[lid] = acc
            fixes.append([lid, clean(w), q, acc, 'not a place on Wikidata' if not is_place(q, wd) else f'{_km(wd[q]["coord"], wd[acc]["coord"]):.0f} km from the place the other letters written "{clean(w)}" give'])
        if out.get(lid) and code_of(lid) != NO_PLACE_CODE:
            by_code[code_of(lid)][out[lid]] += 1
    for r in later:                                            # no letter of this spelling has a usable identifier
        lid, q, w = r['id lettre'].strip(), (r.get('id wikidata lieu') or '').strip(), r.get('lieu')
        cand = sorted(by_code.get(code_of(lid), {}), key=lambda c: -_alike(w, c, wd))
        ok = cand and _alike(w, cand[0], wd) >= 0.6
        out[lid] = cand[0] if ok else None
        fixes.append([lid, clean(w), q, out[lid], 'not a place on Wikidata; ' + ('the place of the other letters of this place code' if ok else 'no other identifier to take: no place')])
    return out, fixes


def load_curation(path: Optional[Path] = None) -> dict:
    p = Path(path) if path else CURATION
    if not p.exists():
        return {}
    with p.open(encoding='utf-8', newline='') as fh:
        return {r['letter'].strip(): r for r in csv.DictReader(fh, delimiter='\t') if (r.get('letter') or '').strip()}


def read_letters(html: Optional[str] = None, table: Optional[str] = None, wd: Optional[dict] = None, curation: Optional[dict] = None) -> tuple:
    """(docs, report). One doc per letter of the page: id (its rank), uid, anchor, type 'letter', title, date, year, from (place number, name) or None,
    place_qid, place_written, place_source (table | code | None), persons [(key or None, name, role, raw)], rs. ``report``: what was joined, repaired, left."""
    if html is None:
        html = C.read_raw(PAGE).decode('utf-8')
    if table is None:
        table = C.read_raw(f'{TABLE}/table.csv').decode('utf-8')
    if wd is None:
        wd = json.loads(C.read_raw(f'{TABLE}/wikidata.json').decode('utf-8'))
    rows = [r for r in csv.DictReader(io.StringIO(table)) if (r.get('id lettre') or '').strip()]
    cur = load_curation() if curation is None else curation
    by_hand = []
    by_id = {r['id lettre'].strip(): r for r in rows}
    qid_of, fixes = place_ids(rows, wd)
    letters = read_page(html)
    docs, st, not_in_table = [], Counter(), []

    def person(name, q):
        name, q = clean(name).rstrip(' ?'), (q or '').strip()
        if not name:
            return None
        ok = q.startswith('Q') and HUMAN in ((wd.get(q) or {}).get('instance_of') or [])
        return (q if ok else None, name, 'addressee', q or None)
    for n, L in enumerate(letters):
        r = by_id.get(L['uid'])
        d = {'id': n, 'uid': L['uid'], 'anchor': L['anchor'], 'type': 'letter', 'subtype': None, 'year': L['year'], 'date': L['date'], 'to': None, 'places': [],
             'rs': L['rs'], 'from': None, 'place_qid': None, 'place_written': None, 'place_source': None, 'persons': [(SENDER_QID, SENDER, 'sender', None)]}
        if r:
            st['in_table'] += 1
            q = qid_of.get(L['uid'])
            d['place_written'] = re.sub(r'^\[|\]$', '', (r.get('lieu') or '').strip()) or None
            if q:
                d['place_qid'], d['place_source'] = q, 'table'
            addr = clean(r.get('destinataire(s)')) or L['address']
            for k in ('1', '2'):
                p = person(r.get(f'destinataire {k}'), r.get(f'id wikidata destinataire {k}'))
                if p and p[1] != 'à':
                    d['persons'].append(p)
        else:
            st['not_in_table'] += 1
            c = code_of(L['anchor'])
            mates = [(abs(_day(k) - _day(L['anchor'])), q) for k, q in qid_of.items() if q and code_of(k) == c and c != NO_PLACE_CODE]
            if mates and min(mates)[0] <= NEAR_DAYS:              # the place of the letter of the same place code nearest in date
                d['place_qid'], d['place_source'] = min(mates)[1], 'code'
            addr = L['address'].lower() if L['address'].isupper() else L['address']
            not_in_table.append([L['uid'], L['address'], c, d['place_qid']])
        if len(d['persons']) == 1 and addr:                                       # no addressee identified: the address line stands for the addressee
            d['persons'].append((None, re.sub(r'^(à|au|aux|a)\s+', '', addr, flags=re.I) or addr, 'addressee', None))
        d['title'] = f'{SENDER} {addr[:1].lower() + addr[1:]}' if addr else f'{SENDER}, letter {L["anchor"]}'
        c = cur.get(L['uid'])
        d['curation'] = c['action'].strip() if c else None
        if c and d['curation'] == 'place':                                     # a place of writing given by hand
            q = c['qid'].strip()
            wd.setdefault(q, {'name': c['name'].strip(), 'coord': [float(c['lat']), float(c['lon'])], 'instance_of': []})
            by_hand.append([L['uid'], d['place_qid'], q, c['name'].strip()])
            d['place_qid'], d['place_source'] = q, 'curation'
        elif c and d['curation'] == 'uncertain':
            d['title'] += UNCERTAIN
            by_hand.append([L['uid'], d['place_qid'], d['place_qid'], 'uncertain'])
        if d['place_qid']:
            d['from'] = (int(d['place_qid'][1:]), (wd.get(d['place_qid']) or {}).get('name') or d['place_written'])
        st['with_place' if d['from'] else 'without_place'] += 1
        st['with_year' if d['year'] is not None else 'without_year'] += 1
        docs.append(d)
    on_page = {L['uid'] for L in letters}
    rep = {'letters_on_page': len(letters), 'table_rows': len(rows), **dict(st), 'identifiers_repeated_on_the_page': sorted(k for k, v in Counter(L['anchor'] for L in letters).items() if v > 1),
           'letters_not_in_table': not_in_table, 'table_rows_without_letter': sorted(set(by_id) - on_page), 'place_identifiers_replaced': fixes, 'decided_by_hand': by_hand,
           'places': len({d['place_qid'] for d in docs if d['place_qid']}), 'addressees_identified': sum(1 for d in docs if any(p[0] and p[2] == 'addressee' for p in d['persons'])),
           'persons_tagged_in_text': sum(len(d['rs']) for d in docs)}
    return docs, rep


def itinerary_flags(docs: list, wd: dict, limit_km: float = 250.0) -> list:
    """Places to look at, from the order of the letters by date. The sender travels: the letters of one stay follow each other. A stay is flagged when it
    lies more than ``limit_km`` from both the stay before and the stay after ('far'), or when the stays before and after are one same other place
    ('between'). [[first letter, date, place, letters, why, place before, place after, km]]."""
    seq = sorted((d for d in docs if d['from'] and d['date'] and len(d['date']) == 10), key=lambda d: d['date'])
    read = {d['uid'] for d in docs if d.get('curation')}                   # decided by hand: not flagged again
    stays = []
    for d in seq:
        if stays and stays[-1][0] == d['place_qid']:
            stays[-1][1].append(d)
        else:
            stays.append((d['place_qid'], [d]))
    out = []
    for (qa, _), (qb, ds), (qc, _) in zip(stays, stays[1:], stays[2:]):
        ka, kc = _km(wd[qa]['coord'], wd[qb]['coord']), _km(wd[qb]['coord'], wd[qc]['coord'])
        why = 'far' if ka > limit_km and kc > limit_km else ('between' if qa == qc else None)
        if why and not all(x['uid'] in read for x in ds):
            out.append([ds[0]['uid'], ds[0]['date'], ds[0]['from'][1], len(ds), why, wd[qa]['name'], wd[qc]['name'], round(min(ka, kc))])
    return out


# ---------------------------------------------------------------------------------------------------------------- standard tables
def iter_files(ctx, include_dups: bool = False):
    return [C.FileRecord(path=PAGE, coll=COLLS[0])]


def prepare(ctx):
    wd = json.loads(C.read_raw(f'{TABLE}/wikidata.json').decode('utf-8'))
    docs, _ = read_letters(wd=wd)
    ents, forms = {}, defaultdict(Counter)
    for d in docs:
        if d['place_qid']:
            forms[d['place_qid']][d['place_written'] or ''] += 1
    for q, cnt in forms.items():
        key = C.make_key(SLUG, q)
        name = (wd.get(q) or {}).get('name') or cnt.most_common(1)[0][0]
        ents[key] = Entity(local_key=key, coll_slug=SLUG, kind='place', name=name, source_path=f'{TABLE}/table.csv', renascor_id=ctx.renascor_id,
                           variants=sorted(v for v in cnt if v and v != name), auth=empty_auth() | {'wikidata': q}, note_type='place')
    for d in docs:
        for q, name, _, _ in d['persons']:
            if q:
                key = C.make_key(SLUG, q)
                if key not in ents:
                    ents[key] = Entity(local_key=key, coll_slug=SLUG, kind='person', name=(wd.get(q) or {}).get('name') or name, source_path=f'{TABLE}/table.csv',
                                       renascor_id=ctx.renascor_id, auth=empty_auth() | {'wikidata': q}, note_type='person')
    for e in ents.values():
        ctx.shared.add(e, aliases=[e.local_key])
    ctx.options['docs'] = docs
    return list(ents.values())


def extract(rec, ctx):
    docs = ctx.options.get('docs') or read_letters(html=rec.read().decode('utf-8'))[0]
    ms = []
    for d in docs:
        y = d['year']

        def mention(kind, tag, surface, q, role, zone):
            key = C.make_key(SLUG, q) if q else None
            return Mention(coll_slug=SLUG, source_path=rec.path, doc_id=d['uid'], kind=kind, tag=tag, surface=surface, renascor_id=ctx.renascor_id, doc_year=y,
                           doc_year_from=y, doc_year_to=y, date_source='letter' if y is not None else None, in_period=period_overlap(y, y), role=role, zone=zone,
                           local_key=key, in_register=bool(key) and ctx.shared.lookup(key) is not None, auth=empty_auth() | ({'wikidata': q} if q else {}), context=None, lang='fr')
        if d['from']:
            ms.append(mention('place', 'table:lieu' if d['place_source'] == 'table' else 'id:code', d['place_written'] or d['from'][1], d['place_qid'], 'sent_from', 'hdr'))
        for q, name, role, _ in d['persons']:
            ms.append(mention('person', 'edition:author' if role == 'sender' else 'table:destinataire', name, q, role, 'hdr'))
        for t, s in d['rs']:
            ms.append(mention('person', f'rs@{t}', s, None, 'mention', 'txt'))
    return ms, []
