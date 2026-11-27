"""Score the RenaissanceNER IAA: two independent annotation passes over the
10% stratified sample (benchmark_ren/iaa/sample.jsonl).

Usage:
  ner3_iaa_score.py sample.jsonl ann_A.txt ann_B.txt --out-dir DIR
  ner3_iaa_score.py --self-test sample.jsonl --out-dir DIR

Metrics (per language and micro-averaged):
  - span-level P/R/F1 between pass A and pass B (strict boundaries, alt-aware
    via ner3_dev3_ann.same), micro = pooled counts
  - token-level IOB Cohen's kappa (labels O/B-LOC/I-LOC/B-PER/I-PER, core
    boundaries), pooled contingency matrix per group
Outputs in out-dir: iaa_scores.json, iaa_report.md, disagreements.jsonl,
disagreements.md (for adjudication).

Annotation file format (see ner3_dev3_ann.py): one block per passage,
  @<passage id>
  L: name | name#2
  P: -            ('-' when the label is absent)
"""
from __future__ import annotations

import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ner3_dev3_ann import read_ann, parse, compare, prf  # noqa: E402

LABELS = ["O", "B-LOC", "I-LOC", "B-PER", "I-PER"]


def load_passages(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def iob_of(passage, spans):
    arr = ["O"] * len(passage["tokens"])
    for s in spans:
        arr[s["start"]] = "B-" + s["label"]
        for i in range(s["start"] + 1, s["end"]):
            arr[i] = "I-" + s["label"]
    return arr


def cohen_kappa(pairs):
    """pairs: list of (labelA, labelB). Returns kappa over pooled contingency."""
    c = Counter(pairs)
    n = sum(c.values())
    if n == 0:
        return None
    po = sum(c[(l, l)] for l in LABELS) / n
    ra = {l: sum(c[(l, m)] for m in LABELS) / n for l in LABELS}
    rb = {l: sum(c[(m, l)] for m in LABELS) / n for l in LABELS}
    pe = sum(ra[l] * rb[l] for l in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(passages, spa, spb):
    """spa/spb: {pid: [spans]} -> per-lang and micro span F1 + token kappa."""
    byid = {p["id"]: p for p in passages}
    groups = defaultdict(lambda: {"tp": 0, "fa": 0, "fb": 0, "kappas": []})
    disagreements = []
    for pid, a in spa.items():
        p = byid.get(pid)
        if p is None:
            continue
        b = spb.get(pid, [])
        pairs, only_a, only_b = compare(a, b)
        tp, fa, fb = len(pairs), len(only_a), len(only_b)
        g = groups[p["lang"]]
        g["tp"] += tp; g["fa"] += fa; g["fb"] += fb
        g["kappas"].append((iob_of(p, a), iob_of(p, b)))
        if only_a or only_b:
            disagreements.append({
                "id": pid, "lang": p["lang"], "year": p.get("year"),
                "only_A": [{"label": s["label"], "text": s["text"]} for s in only_a],
                "only_B": [{"label": s["label"], "text": s["text"]} for s in only_b],
            })
    out = {}
    allk = []
    for lang, g in sorted(groups.items()):
        p, r, f1 = prf(g["tp"], g["fa"], g["fb"])
        kpairs = [(x, y) for aa, bb in g["kappas"] for x, y in zip(aa, bb)]
        kap = cohen_kappa(kpairs)
        allk += kpairs
        out[lang] = {"spans_A": g["tp"] + g["fa"], "spans_B": g["tp"] + g["fb"],
                     "matched": g["tp"], "precision": round(p, 4), "recall": round(r, 4),
                     "f1": round(f1, 4), "token_kappa": None if kap is None else round(kap, 4)}
    tp = sum(g["tp"] for g in groups.values()); fa = sum(g["fa"] for g in groups.values()); fb = sum(g["fb"] for g in groups.values())
    p, r, f1 = prf(tp, fa, fb)
    out["micro"] = {"spans_A": tp + fa, "spans_B": tp + fb, "matched": tp,
                    "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                    "token_kappa": round(cohen_kappa(allk), 4)}
    return out, disagreements


def ann_from_gold(passages):
    """Self-test helper: render gold spans as a hand-written annotation file."""
    lines = []
    for p in passages:
        lines.append(f'@{p["id"]}')
        for tag, lab in (("L", "LOC"), ("P", "PER")):
            items = []
            for s in sorted((s for s in p.get("spans", []) if s["label"] == lab),
                            key=lambda s: s["start"]):
                seq = p["tokens"][s["start"]:s["end"]]
                starts = [i for i in range(len(p["tokens"]) - len(seq) + 1)
                          if p["tokens"][i:i + len(seq)] == seq]
                n = starts.index(s["start"]) + 1 if s["start"] in starts else 1
                surf = " ".join(seq)
                items.append(surf if len(starts) == 1 else f"{surf}#{n}")
            lines.append(f"{tag}: " + (" | ".join(items) if items else "-"))
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("ann_A", nargs="?")
    ap.add_argument("ann_B", nargs="?")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    passages = load_passages(a.sample)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if a.self_test:
        gold = {p["id"]: p.get("spans", []) for p in passages}
        ann = ann_from_gold(passages)
        ann_path = out / "_selftest_ann.txt"
        ann_path.write_text(ann, encoding="utf-8")
        spa, rep, miss = parse(passages, read_ann(ann_path))
        # pass B = gold parsed the same way: expect perfect agreement
        spb, _, _ = parse(passages, read_ann(ann_path))
        res, dis = score(passages, spa, spb)
        print("SELF-TEST (A vs A from gold):", json.dumps(res["micro"]))
        assert res["micro"]["f1"] == 1.0 and res["micro"]["token_kappa"] == 1.0, res["micro"]
        # perturbed pass: drop every 7th span of A -> must show disagreement
        spc = {pid: sps[:max(0, len(sps) - (1 if i % 7 == 0 and sps else 0))]
               for i, (pid, sps) in enumerate(spa.items())}
        res2, dis2 = score(passages, spa, spc)
        print("SELF-TEST (A vs perturbed):", json.dumps(res2["micro"]),
              f"disagreements={len(dis2)}")
        assert res2["micro"]["f1"] < 1.0 and len(dis2) > 0
        print("SELF-TEST OK")
        return

    spa, rep_a, miss_a = parse(passages, read_ann(a.ann_A))
    spb, rep_b, miss_b = parse(passages, read_ann(a.ann_B))
    for pid, msg in rep_a + rep_b:
        print("WARN", pid, msg, file=sys.stderr)
    print(f"pass A: {len(spa)} passages, {len(miss_a)} missing; "
          f"pass B: {len(spb)} passages, {len(miss_b)} missing", file=sys.stderr)
    res, dis = score(passages, spa, spb)
    json.dump({"pass_A": a.ann_A, "pass_B": a.ann_B, "results": res},
              open(out / "iaa_scores.json", "w"), indent=1, ensure_ascii=False)
    with open(out / "disagreements.jsonl", "w", encoding="utf-8") as fh:
        for d in dis:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(out / "disagreements.md", "w", encoding="utf-8") as fh:
        fh.write("# IAA disagreements (A vs B) — for adjudication\n\n")
        for d in dis:
            fh.write(f'## {d["id"]} [{d["lang"]}, {d["year"]}]\n')
            fh.write(f'- only A: {", ".join(x["label"] + ":" + x["text"] for x in d["only_A"]) or "-"}\n')
            fh.write(f'- only B: {", ".join(x["label"] + ":" + x["text"] for x in d["only_B"]) or "-"}\n\n')
    md = ["# RenaissanceNER IAA (double annotation, 10% stratified sample)", ""]
    md.append("| group | spans A | spans B | matched | P | R | F1 | token kappa |")
    md.append("|---|---|---|---|---|---|---|---|")
    for lang, r in res.items():
        md.append(f'| {lang} | {r["spans_A"]} | {r["spans_B"]} | {r["matched"]} | '
                  f'{r["precision"]} | {r["recall"]} | {r["f1"]} | {r["token_kappa"]} |')
    md += ["", f'Disagreements: {len(dis)} passages (see disagreements.md).', ""]
    (out / "iaa_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
