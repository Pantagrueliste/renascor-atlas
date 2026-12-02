#!/usr/bin/env python3
"""Lettres de Catherine de Médicis (1564-1566): the edition's own table of the letters, and a check of its Wikidata identifiers.

The letters themselves are in the corpus harvest (``renascor_2026-12a/lettres-catherine-de-medicis-1564-1566/files/lettres.html``).
The place of writing and the addressee of each letter are not in that page: the site reads them from a public table (the
address is in ``infos-lettresmedicis6466.json`` of the edition's repository). This script copies that table next to the
harvest, and asks Wikidata what each identifier of the table is (label, coordinates, kind), so that a wrong identifier can be seen.

Usage : .venv/bin/python -I scripts/medicis_table_harvest.py
Writes: <raw>/renascor_2026-12a/lettres-catherine-de-medicis-1564-1566_table/files/{table.csv, wikidata.json}, ../source.json
"""
import csv, io, json, sys, time, urllib.parse, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ratlas import common as C                                                       # noqa: E402
from ratlas.collections.lettres_catherine_de_medicis import SENDER_QID, TABLE         # noqa: E402

INFOS = 'https://raw.githubusercontent.com/beatricemundo/lettresmedicis6466/main/infos-lettresmedicis6466.json'
API = 'https://www.wikidata.org/w/api.php'
UA = {'User-Agent': 'atlas-harvest/0.1'}


def get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def main():
    out = C.raw_root() / TABLE
    out.mkdir(parents=True, exist_ok=True)
    url = json.loads(get(INFOS).decode('utf-8'))['url']
    raw = get(url)
    (out / 'table.csv').write_bytes(raw)
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    ids = {SENDER_QID}
    for r in rows:
        for f in ('id wikidata lieu', 'id wikidata destinataire 1', 'id wikidata destinataire 2'):
            v = (r.get(f) or '').strip()
            if v.startswith('Q') and v[1:].isdigit():
                ids.add(v)
    ids = sorted(ids, key=lambda q: int(q[1:]))
    wd = {}
    for i in range(0, len(ids), 50):
        q = urllib.parse.urlencode({'action': 'wbgetentities', 'ids': '|'.join(ids[i:i + 50]), 'props': 'labels|descriptions|claims', 'languages': 'fr|en', 'format': 'json'})
        for k, e in json.loads(get(f'{API}?{q}').decode('utf-8'))['entities'].items():
            c = e.get('claims') or {}
            coord = None
            try:
                v = c['P625'][0]['mainsnak']['datavalue']['value']
                coord = [round(v['latitude'], 5), round(v['longitude'], 5)]
            except (KeyError, IndexError, TypeError):
                pass
            lab, des = e.get('labels') or {}, e.get('descriptions') or {}
            wd[k] = {'name': (lab.get('fr') or lab.get('en') or {}).get('value'), 'description': (des.get('fr') or des.get('en') or {}).get('value'), 'coord': coord,
                     'instance_of': [s['mainsnak']['datavalue']['value']['id'] for s in c.get('P31', []) if s['mainsnak'].get('datavalue')]}
        time.sleep(1)
    (out / 'wikidata.json').write_text(json.dumps(wd, ensure_ascii=False, indent=0), encoding='utf-8')
    (out.parent / 'source.json').write_text(json.dumps({'table': url, 'infos': INFOS, 'wikidata': API, 'date': time.strftime('%Y-%m-%d'), 'rows': len(rows), 'identifiers': len(wd)},
                                                       ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(rows), 'rows;', len(wd), 'identifiers checked')


if __name__ == '__main__':
    main()
