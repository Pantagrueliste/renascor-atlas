#!/usr/bin/env python3
"""Which editions of the Renascor catalogue are new or have changed since the atlas last looked?

First step of an atlas update. Reads the catalogue entries (``data/entries/*.json`` of the Renascor repository, at ``origin/main``) and compares them with
``data/atlas_sources.tsv``, the atlas's own list: one line per catalogue entry, with the corpus figures seen at the last check and whether the atlas reads
the edition (a module of ``src/ratlas/collections`` names it in RENASCOR_IDS).

  new        an entry with texts in the corpus that the list does not have
  changed    an entry whose corpus snapshot figures (texts, words) differ from the list
  For each: whether the atlas already reads it, the data format and the document types of the entry (a format other than TEI needs its own reader).

Usage : .venv/bin/python -I scripts/atlas_update_check.py [--catalogue <path of the Renascor repository>] [--ref origin/main] [--accept]
        --accept writes the list with what was seen (after the new and changed editions have been dealt with, or put aside).
Nothing is built and nothing is published by this script.
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
LIST = REPO / 'data' / 'atlas_sources.tsv'
COLS = ['renascor_id', 'in_atlas', 'module', 'snapshot', 'texts', 'words', 'data_format']


def catalogue(repo: Path, ref: str) -> dict:
    git = lambda *a: subprocess.run(['git', '-C', str(repo), *a], check=True, capture_output=True, text=True).stdout
    out = {}
    for name in git('ls-tree', '--name-only', f'{ref}:data/entries').split():
        if name.endswith('.json'):
            out[name[:-5]] = json.loads(git('show', f'{ref}:data/entries/{name}'))
    return out


def modules() -> dict:
    from ratlas.collections import discover
    out = {}
    for slug, col in discover().items():
        for rid in col.module.RENASCOR_IDS:
            out.setdefault(rid, slug)
    return out


def seen(entry: dict, rid: str, mods: dict) -> dict:
    cs = entry.get('corpus_statistics') or {}
    return {'renascor_id': rid, 'in_atlas': 'yes' if rid in mods else 'no', 'module': mods.get(rid, ''), 'snapshot': cs.get('snapshot', ''),
            'texts': str(cs.get('texts', '')), 'words': str(cs.get('words', '')), 'data_format': entry.get('data_format') or entry.get('encoding') or ''}


def compare(now: dict, old: dict) -> dict:
    """{'new': [...], 'changed': [...], 'gone': [...]} of the lines of ``now`` against ``old`` (both {renascor_id: line})."""
    new = [r for k, r in now.items() if k not in old and r['texts']]
    changed = [dict(r, was=f"{old[k]['texts']} texts, {old[k]['words']} words ({old[k]['snapshot']})") for k, r in now.items()
               if k in old and (r['texts'], r['words']) != (old[k]['texts'], old[k]['words'])]
    return {'new': new, 'changed': changed, 'gone': sorted(set(old) - set(now))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--catalogue', type=Path, default=REPO.parent / 'Renascor')
    ap.add_argument('--ref', default='origin/main')
    ap.add_argument('--accept', action='store_true')
    a = ap.parse_args()
    cat, mods = catalogue(a.catalogue, a.ref), modules()
    now = {rid: seen(e, rid, mods) for rid, e in sorted(cat.items())}
    old = {}
    if LIST.exists():
        with LIST.open(encoding='utf-8', newline='') as fh:
            old = {r['renascor_id']: r for r in csv.DictReader(fh, delimiter='\t')}
    rep = compare(now, old) if old else {'new': [], 'changed': [], 'gone': []}
    for kind in ('new', 'changed'):
        for r in rep[kind]:
            e = cat[r['renascor_id']]
            print(f"{kind}\t{r['renascor_id']}\t{r['texts']} texts, {r['words']} words ({r['snapshot']})\t{r.get('was', '')}\t"
                  f"atlas: {r['module'] or 'no reader'}\tformat: {r['data_format']}\t{', '.join(e.get('document_types') or [])}")
    print(json.dumps({'entries': len(now), 'read_by_the_atlas': sum(r['in_atlas'] == 'yes' for r in now.values()), 'new': len(rep['new']), 'changed': len(rep['changed']),
                      'gone': rep['gone'], 'first_run': not old}))
    if a.accept or not old:
        with LIST.open('w', encoding='utf-8', newline='') as fh:
            w = csv.DictWriter(fh, COLS, delimiter='\t', lineterminator='\n')
            w.writeheader()
            w.writerows(now.values())
        print('list written:', LIST.name)


if __name__ == '__main__':
    main()
