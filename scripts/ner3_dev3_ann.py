"""dev3 annotation tools.

view   : print passages for annotation (text only, blind: no model output, no other pass)
parse  : turn a hand-written annotation file into spans (token and character offsets) and validate it against the passages
compare: agreement between two passes, list of disagreements for adjudication
merge  : build gold_dev3.jsonl from pass A, pass B and the adjudication decisions

Annotation file (UTF-8, one block per passage):

    @dev3/es/xxx                         passage id
    L: Roma | <río> Guadalquivir | Francia#2 | Tiro?
    P: <Don> Quijote | Sancho Panza

L = place (LOC), P = person (PER); '-' = none. Items are separated by ' | ' and name a surface string (tokens as in the passage).
  - the item tags EVERY occurrence of that token sequence in the passage, unless '#n' or '#n,m' selects occurrences (1-based, in text order)
  - '<...>' before the name: optional leading tokens (a generic word such as 'río', an honorific such as 'Don'); the core span is the name alone,
    the extended span (alt) includes them; either segmentation is accepted by the score (as for Mildenhall / Mildenhall River in gold v2)
  - trailing '?' : the annotator doubts (certainty 'doubt'); otherwise 'sure'
Lines starting with '#!' are comments.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from ratlas.ner.ner2_passages import fold, tokenize  # noqa: E402


def norm(t: str) -> str:
    return t.replace('ſ', 's')


def load_passages(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def read_ann(path):
    """-> {id: {'LOC': [item,...], 'PER': [item,...]}}; raises on a passage that has no L: and P: line."""
    out = {}
    cur = None
    for ln, line in enumerate(open(path, encoding='utf-8'), 1):
        line = line.rstrip('\n')
        if not line.strip() or line.startswith('#!'):
            continue
        if line.startswith('@'):
            cur = line[1:].strip()
            if cur in out:
                raise ValueError(f'{path}:{ln} duplicate id {cur}')
            out[cur] = {'LOC': None, 'PER': None}
            continue
        m = re.match(r'^([LP]):\s*(.*)$', line)
        if not m or cur is None:
            raise ValueError(f'{path}:{ln} cannot read: {line[:60]}')
        lab = 'LOC' if m.group(1) == 'L' else 'PER'
        body = m.group(2).strip()
        items = [] if body in ('-', '') else [x.strip() for x in body.split(' | ') if x.strip()]
        out[cur][lab] = items
    for k, v in out.items():
        if v['LOC'] is None or v['PER'] is None:
            raise ValueError(f'{path}: passage {k} lacks an L: or P: line')
    return out


ITEM = re.compile(r'^(?:<(?P<opt>[^>]+)>\s*)?(?P<core>.+?)(?:#(?P<occ>[\d,]+))?(?P<doubt>\?)?$')


def find_seq(toks, seq):
    n = len(seq)
    return [i for i in range(len(toks) - n + 1) if toks[i:i + n] == seq]


def spans_of(passage, items, label):
    toks = [norm(t) for t in passage['tokens']]
    out, errs = [], []
    for it in items:
        m = ITEM.match(it)
        if not m:
            errs.append(f'unreadable item {it!r}')
            continue
        core = norm(m.group('core').strip())
        seq = [norm(t) for t in tokenize(core)[0]]
        hits = find_seq(toks, seq)
        if not hits:   # accents / case folded fallback
            fs = [fold(t) for t in seq]
            ft = [fold(t) for t in passage['tokens']]
            hits = [i for i in range(len(ft) - len(fs) + 1) if ft[i:i + len(fs)] == fs]
            if hits:
                errs.append(f'warn: {it!r} matched only after folding')
        if not hits:
            errs.append(f'not found: {it!r}')
            continue
        if m.group('occ'):
            want = [int(x) for x in m.group('occ').split(',')]
            bad = [w for w in want if w < 1 or w > len(hits)]
            if bad:
                errs.append(f'occurrence {bad} of {it!r}: only {len(hits)} found')
            hits = [hits[w - 1] for w in want if 1 <= w <= len(hits)]
        opt = [norm(t) for t in tokenize(m.group('opt'))[0]] if m.group('opt') else []
        for h in hits:
            sp = {'label': label, 'start': h, 'end': h + len(seq), 'certainty': 'doubt' if m.group('doubt') else 'sure'}
            if opt and h - len(opt) >= 0 and toks[h - len(opt):h] == opt:
                sp['alt_start'] = h - len(opt)
            elif opt:
                errs.append(f'warn: optional prefix {opt} not before occurrence at token {h} of {it!r}')
            out.append(sp)
    return out, errs


def finish(passage, sp):
    toks, st = passage['tokens'], passage['token_starts']
    sp['text'] = ' '.join(toks[sp['start']:sp['end']])
    sp['surface'] = passage['text'][st[sp['start']]: st[sp['end'] - 1] + len(toks[sp['end'] - 1])]
    sp['char_start'] = st[sp['start']]
    sp['char_end'] = st[sp['end'] - 1] + len(toks[sp['end'] - 1])
    if 'alt_start' in sp:
        sp['alt_char_start'] = st[sp['alt_start']]
    return sp


def parse(passages, ann):
    byid = {p['id']: p for p in passages}
    res, report = {}, []
    for pid, a in ann.items():
        if pid not in byid:
            report.append((pid, 'unknown passage id'))
            continue
        p = byid[pid]
        spans = []
        for lab in ('LOC', 'PER'):
            sps, errs = spans_of(p, a[lab], lab)
            spans += sps
            report += [(pid, e) for e in errs]
        # exact duplicates (two items that tag the same occurrence)
        seen = {}
        uniq = []
        for s in sorted(spans, key=lambda s: (s['start'], s['end'], s['label'])):
            k = (s['label'], s['start'], s['end'])
            if k in seen:
                report.append((pid, f'warn: duplicate span {s["label"]} at {s["start"]}-{s["end"]}'))
                continue
            seen[k] = 1
            uniq.append(s)
        # overlaps
        for i, s in enumerate(uniq):
            for t in uniq[i + 1:]:
                if t['start'] < s['end'] and s['start'] < t['end']:
                    report.append((pid, f'overlap {s["label"]} {s["start"]}-{s["end"]} / {t["label"]} {t["start"]}-{t["end"]} ({" ".join(p["tokens"][s["start"]:s["end"]])} / {" ".join(p["tokens"][t["start"]:t["end"]])})'))
        res[pid] = [finish(p, s) for s in uniq]
    missing = [p['id'] for p in passages if p['id'] not in ann]
    return res, report, missing


def same(a, b):
    """Two spans are the same entity mention when label and boundaries match; boundaries match if the cores are equal, or one core equals the other's extended span."""
    if a['label'] != b['label']:
        return False
    ra = {(a['start'], a['end'])} | ({(a['alt_start'], a['end'])} if 'alt_start' in a else set())
    rb = {(b['start'], b['end'])} | ({(b['alt_start'], b['end'])} if 'alt_start' in b else set())
    return bool(ra & rb)


def compare(spa, spb):
    """-> matched pairs, only_a, only_b (greedy one-to-one on `same`)."""
    used = set()
    pairs, only_a = [], []
    for a in spa:
        j = next((j for j, b in enumerate(spb) if j not in used and same(a, b)), None)
        if j is None:
            only_a.append(a)
        else:
            used.add(j)
            pairs.append((a, spb[j]))
    only_b = [b for j, b in enumerate(spb) if j not in used]
    return pairs, only_a, only_b


def prf(tp, fa, fb):
    p = tp / (tp + fa) if tp + fa else 1.0
    r = tp / (tp + fb) if tp + fb else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('view')
    v.add_argument('passages')
    v.add_argument('--lang')
    v.add_argument('--start', type=int, default=0)
    v.add_argument('--n', type=int, default=10)
    v.add_argument('--reverse', action='store_true')
    v.add_argument('--ids-only', action='store_true')
    pa = sub.add_parser('parse')
    pa.add_argument('passages')
    pa.add_argument('ann')
    pa.add_argument('--out')
    a = ap.parse_args()
    if a.cmd == 'view':
        ps = load_passages(a.passages)
        if a.lang:
            ps = [p for p in ps if p['lang'] == a.lang]
        if a.reverse:
            ps = ps[::-1]
        for p in ps[a.start:a.start + a.n]:
            print(f'@{p["id"]}   [{p["year"]}]')
            if not a.ids_only:
                print(p['text'])
            print()
    elif a.cmd == 'parse':
        ps = load_passages(a.passages)
        ann = read_ann(a.ann)
        res, report, missing = parse(ps, ann)
        for pid, msg in report:
            print(pid, msg)
        print(f'{len(res)} passages parsed, {sum(len(v) for v in res.values())} spans, {len(missing)} passages without annotation in this file', file=sys.stderr)
        if a.out:
            json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
