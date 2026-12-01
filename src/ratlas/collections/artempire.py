"""ArtEmpire (ERC CoG 648535, Universidad Pablo de Olavide): archival documents on the Isthmus of Panama, 15th-17th c.

Licence: the site shows a CC BY-NC logo without a version number -> ``LicenseRef-CC-BY-NC-unversioned``, T2.
Raw: ``renascor_2026-11g/artempire/`` (the documents, harvested for the catalogue and the corpus on 2026-11-30) and
``renascor_2026-11g/artempire_links/`` (the links, ``scripts/artempire_links_harvest.py``).

**Not TEI.** ArtEmpire is a database. Its editors linked every document to the persons and the places it names, and
recorded for a letter who issued it, who received it, and where. Those database links are what this module reads; there
is no tag in a running text, so ``surface`` is the name the database gives the person or the place, ``context`` is
always empty and ``tag`` names the database field:

  ``db:lugar_emision`` / ``db:lugar_recepcion``   place of issue / of reception of the document (``basic-<id>.json``,
                                                  roles ``sent_from`` / ``sent_to``, part ``hdr``)
  ``db:lugar``                                    another place linked to the document (``places-<id>.json``, role
                                                  ``mention``, part ``txt``)
  ``db:persona``                                  a person linked to the document (``people-<id>.json``): role ``sender``
                                                  when ``tipo_atr_doc`` is ``Emisor``, ``addressee`` when ``Destinatario``,
                                                  else ``mention``; the database's own role word is kept in ``ref_raw``

One "file" of the run is one document (its ``basic-<id>.json``); the two sibling files are read with it.
Register (``prepare``): persons from the ``people-*.json`` files (``id_persona_historica``, key ``artempire:p<id>``);
places from the ``place-<id>.json`` files (key ``artempire:l<id>``), with the type the database gives (``note_type``)
and the database's own geometry: a point, or the mean of the corners of a small polygon (buildings of Panamá Viejo),
``coord_source`` ``json:geom``. Longitudes stored one turn off (-440.36) are brought back to -180..180.
A place of issue that the list of places repeats is one mention, not two. The placeholders ``Desconocido`` /
``Desconocida`` / ``Anónimo`` are not names and are left out.
Dating: ``fecha_emision`` of the document (date_source ``header``), else ``fecha_inicio`` of the catalogue list. The
database's precision flag (``<`` before, ``>`` after, ``c`` about) is not applied: the year is kept as given.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Optional

from .. import common as C
from ..model import Entity, Mention, period_overlap

SLUG = 'artempire'
COLLS = ['artempire']
RENASCOR_IDS = ['artempire']
LICENCE = 'LicenseRef-CC-BY-NC-unversioned'
TIER = 'T2'
DESCRIPTION = 'ArtEmpire database: persons (sender, addressee, named) and places (of issue, of reception, named) linked to each document'

LINKS = 'renascor_2026-11g/artempire_links/files'
DOCS = 'renascor_2026-11g/artempire/files'
LETTER_TYPE = 'Carta'                                   # tipo of the documents that are letters (Carta, Cédula, Consulta)
PLACEHOLDERS = {'desconocido', 'desconocida', 'anonimo', 'anónimo', 'anonima', 'anónima', 's.l.', 's.n.'}
ROLE_OF = {'emisor': 'sender', 'destinatario': 'addressee'}
_YEAR = re.compile(r'^(\d{4})-\d\d-\d\d')


def clean(s) -> str:
    return re.sub(r'\s+', ' ', s).strip() if isinstance(s, str) else ''


def is_placeholder(name: str) -> bool:
    return clean(name).casefold() in PLACEHOLDERS or not clean(name)


def year_of(s) -> Optional[int]:
    m = _YEAR.match(s) if isinstance(s, str) else None
    return int(m.group(1)) if m else None


def norm_lon(x: float) -> float:
    return ((x + 180.0) % 360.0) - 180.0


def geom_point(geom) -> Optional[tuple]:
    """(lat, lon, shape) of a GeoJSON geometry given as a string: the point itself, or the mean of the corners of a polygon / line. None when empty or unusable."""
    if not geom:
        return None
    try:
        g = json.loads(geom) if isinstance(geom, str) else geom
        t, c = g.get('type'), g.get('coordinates')
        if t == 'Point':
            pts = [c]
        elif t in ('LineString', 'MultiPoint'):
            pts = list(c)
        elif t == 'Polygon':
            pts = list(c[0][:-1] if len(c[0]) > 1 and c[0][0] == c[0][-1] else c[0])
        elif t in ('MultiPolygon', 'MultiLineString'):
            pts = [p for part in c for p in (part[0] if t == 'MultiPolygon' else part)]
        else:
            return None
        lon = sum(norm_lon(float(p[0])) for p in pts) / len(pts)
        lat = sum(float(p[1]) for p in pts) / len(pts)
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
        return None
    if not (-90 <= lat <= 90):
        return None
    return round(lat, 6), round(lon, 6), t


def _load(path: str):
    try:
        d = json.loads(C.read_raw(path).decode('utf-8'))
    except FileNotFoundError:
        return None
    return d


def _doc_ids() -> list:
    root = C.raw_root() / LINKS
    return sorted(int(p.stem.split('-', 1)[1]) for p in root.glob('basic-*.json'))


def iter_files(ctx, include_dups: bool = False):
    return [C.FileRecord(path=f'{LINKS}/basic-{i}.json', coll='artempire') for i in _doc_ids()]


def prepare(ctx):
    """The register: every person and every place the harvested links name."""
    root = C.raw_root() / LINKS
    ents: dict = {}
    for p in sorted(root.glob('place-*.json')):
        for r in json.loads(p.read_text(encoding='utf-8')):
            name = clean(r.get('nombre'))
            if is_placeholder(name):
                continue
            key = C.make_key(SLUG, f'l{int(r["id_lugar"])}')
            pt = geom_point(r.get('geom'))
            ents[key] = Entity(local_key=key, coll_slug=SLUG, kind='place', name=name, source_path=f'{LINKS}/{p.name}', renascor_id=ctx.renascor_id,
                               variants=[v for v in [clean(r.get('localizacion')), clean(r.get('region_cont'))] if v],
                               lat=pt[0] if pt else None, lon=pt[1] if pt else None, coord_source='json:geom' if pt else None,
                               note_type=clean(r.get('tipo_lugar')) or None)
    names: dict = {}
    for p in sorted(root.glob('people-*.json')):
        for r in json.loads(p.read_text(encoding='utf-8')):
            pid = r.get('id_persona_historica')
            name = clean(r.get('nombre'))
            if pid is None or is_placeholder(name):
                continue
            names.setdefault(int(pid), (Counter(), f'{LINKS}/{p.name}'))[0][name] += 1
    for pid, (cnt, src) in sorted(names.items()):
        key = C.make_key(SLUG, f'p{pid}')
        name = cnt.most_common(1)[0][0]
        ents[key] = Entity(local_key=key, coll_slug=SLUG, kind='person', name=name, source_path=src, renascor_id=ctx.renascor_id,
                           variants=sorted(n for n in cnt if n != name), note_type='person')
    for e in ents.values():
        ctx.shared.add(e, aliases=[e.local_key])
    ctx.options['artempire_list'] = {int(d['id_documento']): d for d in (_load(f'{DOCS}/list.json') or [])}
    return list(ents.values())


def read_document(doc_id: int, basic=None, people=None, places=None, listed: Optional[dict] = None) -> dict:
    """One document as plain facts: dates, type, the place of issue / of reception, the other places, the persons with their role.
    The three arguments are the parsed JSON of the three link files (read from the harvest when None)."""
    if basic is None:
        basic = _load(f'{LINKS}/basic-{doc_id}.json')
    if people is None:
        people = _load(f'{LINKS}/people-{doc_id}.json')
    if places is None:
        places = _load(f'{LINKS}/places-{doc_id}.json')
    b = (basic[0] if isinstance(basic, list) and basic else basic) or {}
    listed = listed or {}
    y = year_of(b.get('fecha_emision'))
    src = 'header'
    if y is None:
        y = year_of(listed.get('fecha_inicio'))
    out = {'id': int(doc_id), 'type': clean(b.get('tipo') or listed.get('tipo')) or None, 'subtype': clean(b.get('subtipo') or listed.get('subtipo')) or None,
           'title': clean(b.get('titulo') or listed.get('titulo')) or None, 'year': y, 'date_source': src if y is not None else None,
           'date': (b.get('fecha_emision') or listed.get('fecha_inicio') or '')[:10] or None, 'date_precision': b.get('precision_fecha_emision'),
           'shelfmark': clean(listed.get('css')) or None, 'from': None, 'to': None, 'places': [], 'persons': []}
    used = Counter()
    for field, slot in (('lugar_emision', 'from'), ('lugar_recepcion', 'to')):
        pl = b.get(field)
        if isinstance(pl, dict) and pl.get('id_lugar') is not None and not is_placeholder(pl.get('nombre')):
            out[slot] = (int(pl['id_lugar']), clean(pl['nombre']))
            used[int(pl['id_lugar'])] += 1
    for pl in places or []:
        pid = int(pl['id_lugar'])
        if is_placeholder(pl.get('nombre')):
            continue
        if used[pid] > 0:                      # the place of issue / of reception, listed again
            used[pid] -= 1
            continue
        out['places'].append((pid, clean(pl['nombre'])))
    for pe in people or []:
        pid = pe.get('id_persona_historica')
        name = clean(pe.get('nombre'))
        if pid is None or is_placeholder(name):
            continue
        raw = clean(pe.get('tipo_atr_doc'))
        out['persons'].append((int(pid), name, ROLE_OF.get(raw.casefold(), 'mention'), raw or None))
    return out


def extract(rec, ctx):
    doc_id = int(rec.stem.replace('.json', '').split('-', 1)[1])
    d = read_document(doc_id, basic=json.loads(rec.read().decode('utf-8')), listed=(ctx.options.get('artempire_list') or {}).get(doc_id))
    y = d['year']

    def mention(kind, tag, surface, ident, role, zone, raw=None):
        key = C.make_key(SLUG, ident)
        return Mention(coll_slug=SLUG, source_path=rec.path, doc_id=f'documento-{doc_id}', kind=kind, tag=tag, surface=surface, renascor_id=ctx.renascor_id,
                       doc_year=y, doc_year_from=y, doc_year_to=y, date_source=d['date_source'], in_period=period_overlap(y, y), role=role, zone=zone,
                       ref_raw=raw, local_key=key, in_register=ctx.shared.lookup(key) is not None, context=None, lang='es')
    ms = []
    if d['from']:
        ms.append(mention('place', 'db:lugar_emision', d['from'][1], f'l{d["from"][0]}', 'sent_from', 'hdr'))
    if d['to']:
        ms.append(mention('place', 'db:lugar_recepcion', d['to'][1], f'l{d["to"][0]}', 'sent_to', 'hdr'))
    for pid, name in d['places']:
        ms.append(mention('place', 'db:lugar', name, f'l{pid}', 'mention', 'txt'))
    for pid, name, role, raw in d['persons']:
        ms.append(mention('person', 'db:persona', name, f'p{pid}', role, 'hdr' if role != 'mention' else 'txt', raw))
    return ms, []
