"""Build the IAA sample for RenaissanceNER: 10% of the release, stratified.

Stratification: split x language x century (50y buckets) x edition, proportional
allocation, fixed seed (20261024, same as the bootstrap seed in the benchmark spec).
Writes, under benchmark_ren/iaa/:
  sample.jsonl            the sampled records (gold spans included, for scoring only)
  sample_manifest.json    stratum counts, seed, sha256
  view_A.txt / view_B.txt identical blind annotation sheets (no spans), shuffled
"""
from __future__ import annotations

import argparse, hashlib, json, random
from collections import defaultdict
from pathlib import Path

SEED = 20261024
FRAC = 0.10


def century(year):
    if year is None:
        return "unknown"
    return f"{(int(year) // 50) * 50}-{(int(year) // 50) * 50 + 49}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--frac", type=float, default=FRAC)
    ap.add_argument("--target", type=int, default=None,
                    help="cap the total sample size; per-language floors keep every language represented")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    recs = []
    for f in sorted(Path(a.jsonl_dir).glob("*.jsonl")):
        split = f.stem.split("-")[0]  # dev-es.jsonl -> dev, test-la.jsonl -> test
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if not r.get("split"):
                    r["split"] = split
                if not r.get("edition"):
                    r["edition"] = r["id"].split("/")[0]
                if not r.get("lang"):
                    r["lang"] = f.stem.split("-")[1]
                recs.append(r)

    strata = defaultdict(list)
    for r in recs:
        strata[(r["split"], r["lang"], century(r.get("year")), r["edition"])].append(r)

    rng = random.Random(a.seed)
    sample = []
    manifest = {"seed": a.seed, "frac": a.frac, "total_docs": len(recs),
                "sampled": 0, "strata": {}}
    for key, docs in sorted(strata.items()):
        n = round(len(docs) * a.frac)
        if n == 0 and len(docs) >= 10:
            n = 1
        n = min(n, len(docs))
        if n == 0:
            continue
        pick = rng.sample(docs, n)
        sample += pick
        manifest["strata"]["|".join(key)] = {"pool": len(docs), "sampled": n}
    manifest["sampled"] = len(sample)

    if a.target and len(sample) > a.target:
        by_lang = defaultdict(list)
        for r in sample:
            by_lang[r["lang"]].append(r)
        floor = max(6, a.target // (8 * max(1, len(by_lang))))
        keep = []
        for lang, docs in by_lang.items():
            n = max(floor, round(a.target * len(docs) / len(sample)))
            keep += rng.sample(docs, min(n, len(docs)))
        sample = keep
        manifest["target"] = a.target
        manifest["sampled"] = len(sample)
        manifest["strata"] = {}
        for key, docs in strata.items():
            manifest["strata"]["|".join(key)] = {"pool": len(docs), "sampled": 0}
        for r in sample:
            key = "|".join((r["split"], r["lang"], century(r.get("year")), r["edition"]))
            manifest["strata"][key]["sampled"] += 1

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sample.jsonl", "w", encoding="utf-8") as fh:
        for r in sample:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    blob = (out / "sample.jsonl").read_bytes()
    manifest["sha256"] = hashlib.sha256(blob).hexdigest()
    json.dump(manifest, open(out / "sample_manifest.json", "w"), indent=1, ensure_ascii=False)

    # blind sheets, identical order for both annotators, shuffled so the order
    # does not leak any structure; no spans, no model output
    order = list(sample)
    rng.shuffle(order)
    for name in ("view_A.txt", "view_B.txt"):
        with open(out / name, "w", encoding="utf-8") as fh:
            for r in order:
                fh.write(f'@{r["id"]}   [{r.get("year")}]   ({r["lang"]})\n')
                fh.write(r["text"] + "\n\n")
    print(f"{len(recs)} docs -> sample {len(sample)} ({a.frac:.0%}), "
          f"{len(manifest['strata'])} strata, sha256={manifest['sha256'][:12]}")


if __name__ == "__main__":
    main()
