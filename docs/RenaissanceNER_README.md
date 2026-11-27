# RenaissanceNER v1.0

Multilingual named entity recognition benchmark for Renaissance and early-modern documents (1400–1650), built from the Renascor atlas gold annotations. HIPE-compatible (IOB TSV v2.1 + HIPE-scorer), with internal JSONL.

- **Paper/benchmark spec**: `docs/BENCHMARK_RenaissanceNER.md`
- **Annotation guidelines**: `docs/RenaissanceNER_GUIDELINES.md`
- **Manifest** (counts, sha256, licences, leak report): `data/v1.0/../manifest.json`

## Contents

```
release/
  data/v1.0/<lang>/RenaissanceNER-v1.0-<split>-<lang>.tsv   # IOB HIPE v2.1 (TOKEN NE-COARSE-LIT ... MISC)
  data/v1.0/jsonl/<split>-<lang>.jsonl                      # internal format (tokens, spans, metadata)
  nc_sa/                                                    # CC-BY-NC-SA documents (not for free redistribution)
  manifest.json
```

## Splits

| split | records | spans | languages | source |
|---|---|---|---|---|
| dev | 305 | ~1.9k | es, it, la | dev3 gold (1400–1650 filter) |
| test | 7 101 | — | de, fr, it, la (+15 und) | testv2 gold (1400–1650 filter) |

(dev/test counts are per-passage; see manifest.json for exact figures and sha256.)

## Labels

- Coarse (primary task): `pers`, `loc` (BIO, HIPE-style lowercase in TSV).
- Fine (secondary, when present): TEI subtypes in `NE-FINE-LIT` (`persName`, `rs@person*`, `placeName`, `rs@place*`, …).

## Evaluation

- Primary metric: micro F1 **strict** (exact span) on `test`, per type and global; secondary: trim (punctuation-stripped boundaries), overlap; bootstrap CI (1000 draws, seed 20261024).
- Official scorer: `pip install git+https://github.com/hipe-eval/HIPE-scorer.git` → `hipe_evaluation.ner_eval.Evaluator(gold, pred).evaluate(columns=["NE-COARSE-LIT"], eval_type="nerc")` (modes: strict/partial/exact).
- Internal scorer: `scripts/ner3_extcmp_score_pub.py --gold ... --pred ...`.

## Integrity

- **Leak check**: 8-word shingles vs all training mixes (ours/hist_gold/silver/aug): 267 groups, 0 exact duplicates, max mean shingle share 0.8% → `benchmark_ren/leak/leak_ren.json`.
- **IAA**: double annotation on a 10% stratified sample; Cohen's kappa (token IOB) + span-level F1 between annotators → reported in manifest (see spec §4).
- Only the `dev` split was used for model selection; `test` is eval-only.

## Licences

Per-document original licence in the TSV metadata (`# hipe2022:original_license`). Public release: CC-BY / CC-BY-SA / CC-BY-unversioned. CC-BY-NC-SA documents are under `nc_sa/` (non-commercial only).

## Baselines (v1.0 leaderboard)

See `leaderboard/` — fine-tuned encoders (RemBERT, mmBERT, XLM-R-XL, EuroBERT, MediBERTa) and off-the-shelf NER models, scored strict on `test`. Fill at release.

## Citation

TODO at publication (CLEF 2027 HUMANITAS / JOHD data paper).
