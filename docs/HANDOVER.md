# HANDOVER — Renascor NER / RenaissanceNER (2026-11-10, fin de session)

## 0. Objectifs (à retenir absolument)
- **JOHD** (Journal of Open Humanities Data) : data paper du benchmark RenaissanceNER — soumission ouverte en continu.
- **CLEF 2027 — track HUMANITAS** (humaclef.com, conf 14-17/09/2027 Bucarest, CFP labs ~déc 2026-janv 2027) : article principal, modèle = CEUR paper-83 (HIPE-2022 extended overview). Structure visée : intro → related work (survey ACM CSUR 10.1145/3604931 + LLM 2025) → benchmark RenaissanceNER (stats/leak/IAA/baselines) → sélection modèle (sweep, vote, error analysis) → déploiement réel (atlas + édition Cavriana) → discussion.
- Plan B : LT4HALA (COLING 2027/LREC 2028), version longue LRE/JDMDH/DSH.

## 1. Infrastructure hypatia
- SSH : `ssh hypatia` (host hypatia.st-andrews.ac.uk). **VPN saute par intermittence** — si timeout/DNS, c'est local, réessayer. Sur hypatia : `bash -lc "module load slurm; squeue ..."` (squeue pas dans le PATH non-login).
- slurmdbd (wlm01:6819) était DOWN le 9-10/11 → `sacct`/`sacctmgr` indisponibles (classements historiques indispos là-bas). squeue/scontrol OK.
- Règle maison : max 2 jobs GPU simultanés. Partitions : gpu.L40S (8/node, gpu01-03), gpu.A100 (4/node, gpu04-06, 80 Go), gpu.A30. xlmr_xl (3,5 Md) **OOM sur L40S → A100 obligatoire** (52 Gio). ECC errors transitoires → relancer le run.
- Jobs longs = blocs de 8 h avec `--time-limit-min` et reprise depuis `ckpt.pt` (exit 3 = time limit, normal).
- Cron watch actif toutes les 30 min (id `6ae5a335`) : resubmit auto des blocs, scoring, extcmp-best quand tout est done.
- Données : `~/renascor-atlas-data/ner/` ; repo : `~/renascor-atlas/` (scripts/, docs/, src/ratlas/). Modèles HF offline : `HF_HUB_CACHE=$D/hf_cache`, tout y est en cache.

## 2. État pipeline (TERMINÉ, 2026-11-10 13:28)
- **36 runs v22+v23+v24, tous `done.json` + `metrics_eval_final.json`.** Plus aucun job en cours côté NER.
- Soumissions : `scripts/ner3_v22_submit.sh`, `ner3_v23_submit.sh`, `ner3_v23_xl_submit.sh` (A100), `ner3_v24_submit.sh`, `ner3_v24_xl_submit.sh`; scoring : `~/score_v22.sbatch`, `~/score_v23.sbatch` (glob v2[34]); externe : `scripts/ner3_extcmp_best.sbatch` (glob v2[234], 4 GPU L40S).
- **Tableau final** : `train_mono/eval/FINAL_TABLE.md` + `.json` (interne dev3/testv2 mean±sd + externe + Cavriana + vote).
- Résultats clés : rembert@3e-5 = record dev3 LOC 0.9159±0.0048, testv2 LOC 0.6226±0.0049 ; xlmr_xl = record dev3 PER 0.9300, record testv2 LOC 0.6258±0.0069 (3 seeds) ; mmbert@3e-5 = meilleur PER testv2 0.5245±0.0058, coût inférence 0,53x rembert, tourne sur M5 Pro ; **vote 7 modèles = dev3 LOC 0.931 (record)** ; eurobert-2.1B overfitte (dev ok, testv2 0.58).
- Externe (strict LOC F1) : hipe2022/all 0.61-0.62 (vs 0.53 off-the-shelf), evalatin2026 0.80-0.88, charters 0.95, grandtour 0.69-0.73, reichsanzeiger 0.89-0.90, neolatiner 0.64-0.69 → SOTA vraisemblable sur Renaissance/latin, PAS sur presse XIXe HIPE.
- **Cavriana (édition réelle, bench éditeur 323 passages/62 lettres)** : `cav_transfer/final/cav_final_scores.{json,md}` + samples/. rembert@3e-5 s2 = **LOC R 97.8% [96.4-99.0], PER R 78.6%** ; mmBERT = PER R 79.0% [73.6-83.7]. 55/115 lettres sont metadata-only → le bench couvre toute l'édition textuelle. Job : `scripts/ner3_cav_final_job.sh` (bench) — le "full" ne marche pas (input gz, record géant) : ne pas utiliser.
- Error analysis : `train_mono/eval/err_dev3.{md,json}` via `scripts/ner3_err_analysis.py` — ~150 erreurs de frontières (surtout es), ratés complets surtout la, FP spurious = périmètre (éditeurs/apparat/c capitales).

## 3. Benchmark RenaissanceNER (état)
- Spec : `~/renascor-atlas/docs/BENCHMARK_RenaissanceNER.md` ; README : `docs/RenaissanceNER_README.md` ; guidelines : `docs/RenaissanceNER_GUIDELINES.md`.
- Export : `scripts/ner3_bench_export.py` → `ner/benchmark_ren/release/` (8 TSV IOB HIPE v2.1 dev/test × de/fr/it/la/es/und + jsonl + manifest.json). **Validé par le vrai HIPE-scorer** (`venv_hipe`, `hipe_evaluation.ner_eval.Evaluator(g,g).evaluate(columns=["NE-COARSE-LIT"], eval_type="nerc")` → F1=1.0 gold/gold).
- Leak check CLEAN : `benchmark_ren/leak/leak_ren.json` — 267 groupes, 0 fuite, max shingle share 0,8% (script `scripts/ner3_extcmp_leak.py`).
- Couverture : testv2 gold 15 234 passages, 58% dans 1400-1650 ; dev3 358 passages (it/la/es). Licences : CC-BY/CC-BY-SA majoritaires, 1 877 CC-BY-NC-SA → arbre `nc_sa/` séparé.
- **Restant** : IAA (double annotation 10%, kappa+F1, §4 spec), leaderboard v1.0, data paper JOHD.

## 4. Idées ouvertes / leviers restants
- Levier 4 : post-traitement frontières (trim/particules/apostrophes) + gazetteer Renaissance (`src/ratlas/ner/gazetteer.py`, `scripts/ner3_v21_pp_tune.py`).
- Levier 5 : silver refresh avec teacher xlmr_xl (`scripts/ner3_silver_*`) + distillation → mmBERT-base.
- **MCP** : idée validée — serveur MCP "RenasNER" (modèle mmBERT@2e-5, 1,2 Go, tourne en local sur M5 Pro via MPS ; tools `ner_detect(text)->spans`) + MCP TEI existant (persNames.xml/placeNames.xml VIAF/TGN refs, ODD CavrianaCorr.xml) → LLM généraliste annote TEI automatiquement. Éval vs bench Cavriana. (skill vibe:create-plugin dispo pour scaffolder le plugin.)
- Optim A100 (non fait, optionnel) : `--attn flash_attention_2`, retirer `--grad-ckpt` (52→~70 Gio), `--max-tokens 24000`.

## 5. Gotchas
- Entrée gz → `ner_audit_predict.py` plante (UnicodeDecodeError) : décompresser d'abord.
- `train.py` : bf16 autocast déjà actif ; `--attn` défaut sdpa ; `--trust-remote-code` pour EuroBERT + `--force-bos` ; `--head-norm` pour XLM-R XL ; `--fold-long-s` ; `--keep-last --final-dev-only` pour les runs mono.
- Coûts inférence mesurés (L40S, fen/s) : rembert 217, mmbert 390, mmbert_s 420, eb610 242, 2p1b 42, xl 58 (A100 140). Tailles : rembert 2,3 Go, mmbert 1,2 Go, xl 13,9 Go.
- Modèles sur Apple Silicon : mmBERT-base OK (MPS, ~50-100 fen/s sur M5 Pro estimé), rembert OK, xl non.

## 6. Prochaines actions concrètes
1. IAA double annotation 10% sur RenaissanceNER (protocole spec §4) → manifest.
2. Leaderboard v1.0 (baselines = FINAL_TABLE.md) → release JOHD.
3. Rédiger article CLEF 2027 HUMANITAS (structure §0) ; surveiller CFP ~janv 2027.
4. Optionnel : leviers 4/5, MCP RenasNER.
5. Si besoin de classements historiques hypatia : attendre que slurmdbd (wlm01:6819) revienne, puis `sacct --allusers` agrégé par user/account en GPU-h.
