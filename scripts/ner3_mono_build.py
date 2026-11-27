"""RenNER v2.2: one-language copies of the sets of MIX_SFULL_LC25 (scripts/ner_mixes.sh), for the monolingual runs. Nothing of the sources is modified.
Lines are copied as they are, in file order, so nothing else in the recipe changes. For modern_silver it only writes the ids of the other languages:
scripts/ner3_noT3_modern_presample.py then draws the seed's sample of the ORIGINAL file and removes them (filtering the file first would change the sample).
Gold v2 and gold v3 are never read.
    python scripts/ner3_mono_build.py --out train_mono/data --ours data_v1 --v21 train_v21 --hist external/aggregate/hist_gold/train.jsonl --modern external/aggregate/modern_silver/train.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

LANGS = ('la', 'es', 'it', 'fr')


def split(src, out, tag):
    outs = {l: open(out / f'{tag}_{l}.jsonl', 'w', encoding='utf-8') for l in LANGS}
    n, w = Counter(), Counter()
    for line in open(src, encoding='utf-8'):
        r = json.loads(line)
        l = r.get('lang')
        n[l] += 1
        if l in outs:
            outs[l].write(line)
            w[l] += len(r.get('tokens') or [])
    for f in outs.values():
        f.close()
    return {'records': dict(n.most_common(12)), 'words_kept': dict(w)}


def main():
    ap = argparse.ArgumentParser()
    for k in ('out', 'ours', 'v21', 'hist', 'modern'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {'ours': split(Path(a.v21) / 'data/train_nomap.jsonl', out, 'ours'),
           'dev': split(Path(a.ours) / 'dev.jsonl', out, 'dev'),
           'hist_gold': split(a.hist, out, 'hist_gold'),
           'aug_lc': split(Path(a.v21) / 'aug/aug_lc25.jsonl', out, 'aug')}
    drops = {l: open(out / f'modern_drop_{l}.jsonl', 'w', encoding='utf-8') for l in LANGS}
    n = Counter()
    for line in open(a.modern, encoding='utf-8'):
        r = json.loads(line)
        n[r.get('lang')] += 1
        row = json.dumps({'file': 'modern_silver', 'id': r['id']}) + '\n'
        for l, f in drops.items():
            if r.get('lang') != l:
                f.write(row)
    for f in drops.values():
        f.close()
    rep['modern_silver'] = dict(n.most_common(16))
    (out / 'build_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == '__main__':
    main()
