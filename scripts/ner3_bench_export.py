"""RenaissanceNER benchmark export: internal gold jsonl -> HIPE v2.1-style IOB TSV + jsonl + manifest.

    python -I scripts/ner3_bench_export.py --in benchmark_ren/pub/pub_all.jsonl --out benchmark_ren/release \
        --name RenaissanceNER --version v1.0 --year-min 1400 --year-max 1650 [--exclude-nc]

Reads only the jsonl gold (tokens, spans, metadata). Emits, per split (subset field: dev3/testv2) and language:
  <out>/data/<version>/<lang>/<name>-<version>-<split>-<lang>.tsv   (IOB, HIPE v2.1 header + metadata blocks)
  <out>/data/<version>/jsonl/<split>-<lang>.jsonl                   (internal format, unchanged records)
  <out>/manifest.json
Coarse labels are exported HIPE-style lowercase (pers/loc). Fine tags go to NE-FINE-LIT. MISC carries
NoSpaceAfter when token_starts show no gap. NC-SA records go to a separate nc_sa/ tree unless --exclude-nc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

COARSE = {"PER": "pers", "LOC": "loc"}
HEADER = ["TOKEN", "NE-COARSE-LIT", "NE-COARSE-METO", "NE-FINE-LIT", "NE-FINE-METO",
          "NE-FINE-COMP", "NE-NESTED", "NEL-LIT", "NEL-METO", "MISC"]


def is_punct(t: str) -> bool:
    return all(unicodedata.category(ch).startswith("P") for ch in t) and t.strip() != ""


def spans_to_iob(tokens, spans, label_idx):
    tags = ["O"] * len(tokens)
    for s in spans:
        lab = s.get("label")
        if lab not in COARSE:
            continue
        a, b = int(s["start"]), int(s["end"])
        for i in range(a, min(b, len(tokens))):
            tags[i] = ("B-" if i == a else "I-") + COARSE[lab]
    return tags


def fine_to_iob(tokens, spans):
    tags = ["O"] * len(tokens)
    for s in spans:
        tag = s.get("tag")
        if not tag:
            continue
        a, b = int(s["start"]), int(s["end"])
        for i in range(a, min(b, len(tokens))):
            tags[i] = ("B-" if i == a else "I-") + str(tag)
    return tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inpath", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="RenaissanceNER")
    ap.add_argument("--version", default="v1.0")
    ap.add_argument("--year-min", type=int, default=1400)
    ap.add_argument("--year-max", type=int, default=1650)
    ap.add_argument("--exclude-nc", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    groups = defaultdict(list)          # (split, lang) -> records
    manifest = {"name": a.name, "version": a.version, "year_range": [a.year_min, a.year_max],
                "splits": {}, "files": {}, "licences": Counter(), "notes": []}
    skipped = Counter()
    for line in open(a.inpath):
        d = json.loads(line)
        y = d.get("year")
        if y is None or not (a.year_min <= int(y) <= a.year_max):
            skipped["out_of_range"] += 1
            continue
        lang = str(d.get("lang") or "und")
        split = {"dev3": "dev", "testv2": "test"}.get(str(d.get("subset")), str(d.get("subset") or "test"))
        groups[(split, lang)].append(d)

    for (split, lang), recs in sorted(groups.items()):
        tsv_dir = out / "data" / a.version / lang
        js_dir = out / "data" / a.version / "jsonl"
        ncs_dir = out / "nc_sa" / a.version / lang
        for dd in (tsv_dir, js_dir, ncs_dir):
            dd.mkdir(parents=True, exist_ok=True)
        tsv_path = tsv_dir / f"{a.name}-{a.version}-{split}-{lang}.tsv"
        js_path = js_dir / f"{split}-{lang}.jsonl"
        nc_path = ncs_dir / f"{a.name}-{a.version}-{split}-{lang}.tsv"
        is_nc = "NC" in str(recs[0].get("licence", "")).upper()
        target = nc_path if (is_nc and not a.exclude_nc) else tsv_path
        if is_nc and a.exclude_nc:
            skipped["nc_excluded"] += len(recs)
            continue
        with open(target, "w", encoding="utf-8") as f, open(js_path if not is_nc else ncs_dir / f"{split}-{lang}.jsonl", "w", encoding="utf-8") as jf:
            f.write("\t".join(HEADER) + "\n")
            for d in recs:
                toks = d["tokens"]
                starts = d.get("token_starts") or []
                coarse = spans_to_iob(toks, d.get("spans", []), None)
                fine = fine_to_iob(toks, d.get("spans", []))
                f.write(f"# hipe2022:document_id = {d['id']}\n")
                f.write(f"# hipe2022:date = {d.get('year', '')}\n")
                f.write(f"# hipe2022:language = {lang}\n")
                f.write(f"# hipe2022:document_type = {d.get('edition', '')}\n")
                f.write(f"# hipe2022:dataset = {a.name.lower()}\n")
                f.write(f"# hipe2022:original_license = {d.get('licence', '')}\n")
                for i, t in enumerate(toks):
                    misc = []
                    if starts and i + 1 < len(starts) and starts[i + 1] - starts[i] == len(str(t)):
                        misc.append("NoSpaceAfter")
                    f.write("\t".join([str(t), coarse[i], "O", fine[i], "O", "O", "O", "_", "_",
                                       " ".join(misc) if misc else "_"]) + "\n")
                f.write("\n")
                jf.write(json.dumps(d) + "\n")
                manifest["licences"][str(d.get("licence", "?"))] += 1
        h = hashlib.sha256(target.read_bytes()).hexdigest()
        manifest["files"][str(target.relative_to(out))] = {"sha256": h, "records": len(recs)}
        manifest["splits"].setdefault(split, {}).setdefault(lang, {"records": 0, "spans": 0})
        manifest["splits"][split][lang]["records"] += len(recs)
        manifest["splits"][split][lang]["spans"] += sum(len(r.get("spans", [])) for r in recs)

    manifest["skipped"] = dict(skipped)
    manifest["notes"].append("Coarse labels HIPE-style lowercase (pers/loc); fine tags in NE-FINE-LIT.")
    manifest["notes"].append("NC-SA documents are in nc_sa/ and excluded from the public release by default.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps({"files": len(manifest["files"]), "skipped": dict(skipped),
                      "splits": {s: {l: v["records"] for l, v in d.items()} for s, d in manifest["splits"].items()}}, indent=1))


if __name__ == "__main__":
    main()
