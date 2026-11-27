"""Error analysis of RenNER predictions on a gold set (dev3): FN/FP decomposition.

    python -I scripts/ner3_err_analysis.py --gold v3/dev3/gold_dev3.jsonl \
        --pred v22_rembert=train_mono/eval/pred_dev3/v22_rembert.jsonl.gz ... --out report

Per model: strict TP/FP/FN; FN split into "boundary" (a predicted span overlaps the gold span
but boundaries differ) vs "missed" (no overlap); FP split into "boundary" (overlaps a gold span,
wrong edges or wrong type) vs "spurious" (no overlap at all) and "type_confusion" (overlaps a gold
span of the other label). Breakdowns by language, label, gold fine tag, span length, century.
Examples (gold text with the span marked) are printed for each bucket. Output: <out>.json + <out>.md
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict


def opn(p):
    return gzip.open(p, "rt", encoding="utf-8") if str(p).endswith(".gz") else open(p, encoding="utf-8")


def norm_pred(d):
    if "LOC" in d:
        return {"LOC": {(s["s"], s["e"]) for s in d["LOC"]}, "PER": {(s["s"], s["e"]) for s in d["PER"]}}
    sp = d.get("spans", [])
    return {"LOC": {(s["start"], s["end"]) for s in sp if s.get("label") == "LOC"},
            "PER": {(s["start"], s["end"]) for s in sp if s.get("label") == "PER"}}


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    gold = {}
    for l in opn(a.gold):
        d = json.loads(l)
        gold[d["id"]] = d

    report = {}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        preds = {json.loads(l)["id"]: norm_pred(json.loads(l)) for l in opn(path)}
        stats = defaultdict(Counter)
        examples = defaultdict(list)
        for gid, g in gold.items():
            if gid not in preds:
                continue
            p = preds[gid]
            toks = g["tokens"]
            year = g.get("year")
            cent = f"{(int(year)//100)*100}s" if year else "?"
            lang = str(g.get("lang", "?"))
            gspans = [s for s in g.get("spans", []) if s.get("label") in ("LOC", "PER")]
            for lab in ("LOC", "PER"):
                gs = {(s["start"], s["end"]): s for s in gspans if s.get("label") == lab and g.get(lab.lower() + "_valid", True)}
                ps = p[lab]
                for (a0, b0), s in gs.items():
                    hit = [q for q in ps if q == (a0, b0)]
                    if hit:
                        stats["strict_tp"]["all"] += 1
                        continue
                    overlap = [q for q in ps if ov((a0, b0), q)]
                    other = [q for q in p["PER" if lab == "LOC" else "LOC"] if ov((a0, b0), q)]
                    bucket = "type_confusion" if other else ("boundary" if overlap else "missed")
                    stats[f"fn_{bucket}"]["all"] += 1
                    key = (lang, s.get("tag", "?"), bucket)
                    stats[f"fn_{bucket}"][f"lang={lang}"] += 1
                    stats[f"fn_{bucket}"][f"tag={s.get('tag','?')}"] += 1
                    stats[f"fn_{bucket}"][f"len={b0-a0}"] += 1
                    stats[f"fn_{bucket}"][f"cent={cent}"] += 1
                    if len(examples[f"fn_{bucket}"]) < 8:
                        txt = " ".join(toks[max(0, a0-3):min(len(toks), b0+3)])
                        examples[f"fn_{bucket}"].append(f"[{lang}/{cent}] …{txt}… (gold '{' '.join(toks[a0:b0])}')")
                for q in ps:
                    if q in gs:
                        continue
                    overlap_g = [s for (a1, b1), s in gs.items() if ov(q, (a1, b1))]
                    overlap_other = [s for s in gspans if s.get("label") != lab and ov(q, (s["start"], s["end"]))]
                    if overlap_other:
                        bucket = "type_confusion"
                    elif overlap_g:
                        bucket = "boundary"
                    else:
                        bucket = "spurious"
                    stats[f"fp_{bucket}"]["all"] += 1
                    stats[f"fp_{bucket}"][f"lang={lang}"] += 1
                    stats[f"fp_{bucket}"][f"len={q[1]-q[0]}"] += 1
                    stats[f"fp_{bucket}"][f"cent={cent}"] += 1
                    if len(examples[f"fp_{bucket}"]) < 8:
                        txt = " ".join(toks[max(0, q[0]-3):min(len(toks), q[1]+3)])
                        examples[f"fp_{bucket}"].append(f"[{lang}/{cent}] …{txt}… (pred '{' '.join(toks[q[0]:q[1]])}')")
        report[name] = {"stats": {k: dict(v) for k, v in stats.items()}, "examples": dict(examples)}

    with open(a.out + ".json", "w") as f:
        json.dump(report, f, indent=1)
    with open(a.out + ".md", "w") as f:
        for name, r in report.items():
            f.write(f"\n# {name}\n\n")
            f.write("| bucket | count | top lang | top tag | top len |\n|---|---|---|---|---|\n")
            for bucket, c in sorted(r["stats"].items()):
                if c.get("all", 0) == 0:
                    continue
                langs = [k for k in c if k.startswith("lang=")]
                tags = [k for k in c if k.startswith("tag=")]
                lens = [k for k in c if k.startswith("len=")]
                top = lambda keys: max(keys, key=lambda k: c[k]) if keys else "-"
                f.write(f"| {bucket} | {c['all']} | {top(langs)} | {top(tags)} | {top(lens)} |\n")
            for bucket, exs in r["examples"].items():
                if exs:
                    f.write(f"\n**{bucket}** examples:\n")
                    for e in exs:
                        f.write(f"- {e}\n")
    print("wrote", a.out + ".json", a.out + ".md")
    for name, r in report.items():
        s = r["stats"]
        print(name, "TP", s.get("strict_tp", {}).get("all", 0),
              "FN", sum(s.get(f"fn_{b}", {}).get("all", 0) for b in ("boundary", "missed", "type_confusion")),
              "FP", sum(s.get(f"fp_{b}", {}).get("all", 0) for b in ("boundary", "spurious", "type_confusion")))


if __name__ == "__main__":
    main()
