#!/bin/bash
# Cavriana "real-world" evaluation for the CLEF/JOHD papers: predict the finalist models on the
# Cavriana editor bench (eb/bench.jsonl, 323 passages with editor gold) AND on the full Cavriana
# edition text (layer_tei/work/texts/cavriana.00.jsonl.gz), then score the editor bench and
# produce production coverage stats.
#   sbatch -J cav-final -p gpu.L40S -N 1 --ntasks-per-node=2 --gres=gpu:2 -c 8 --mem=64G -t 04:00:00 scripts/ner3_cav_final_job.sh
#SBATCH -o /home/cag30/renascor-atlas-data/ner/cav_transfer/logs/cav-final-%j.out
set -uo pipefail
D="$HOME/renascor-atlas-data/ner"
C="$D/cav_transfer"
TV="$D/train_mono"
MODELS="v24_rembert_s1_lr3 v24_rembert_s2_lr3 v24_rembert_s3_lr3 v24_mmbert_s3_lr2 v22_mmbert v23_xlmr_xl"
mkdir -p "$C/eb/pred" "$C/final" "$C/logs"
source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# one task per GPU
srun --kill-on-bad-exit=0 bash -c '
set -uo pipefail
D="'$D'"; C="'$C'"; TV="'$TV'"
s=$(printf "%02d" "$SLURM_PROCID")
export CUDA_VISIBLE_DEVICES=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f$((SLURM_LOCALID + 1)))
cd "$HOME/renascor-atlas"
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
i=0
for M in '"$MODELS"'; do
  i=$((i+1)); [ $((i % SLURM_NTASKS)) -ne $SLURM_PROCID ] && continue
  [ -f "$TV/models/$M/model.pt" ] || { echo "skip $M (no model.pt)"; continue; }
  for SET in bench full; do
    case $SET in
      bench) IN="$C/eb/bench.jsonl"; OUT="$C/eb/pred/$M.jsonl.gz" ;;
      full)  IN="$D/layer_tei/work/texts/cavriana.00.jsonl.gz"; OUT="$C/final/pred_full_$M.jsonl.gz" ;;
    esac
    [ -s "$OUT" ] && continue
    echo "[$s] $(date +%T) $M $SET"
    python scripts/ner_audit_predict.py --model-dir "$TV/models/$M" --data "$IN" --out "$OUT.part" --words-from tokens > "$C/logs/$M.$SET.log" 2>&1 && mv "$OUT.part" "$OUT" || echo "[$s] FAILED $M $SET rc=$?"
  done
done
'
# score the editor bench with all finalist predictions
source "$D/venv_eval/bin/activate" 2>/dev/null || true
cd "$HOME/renascor-atlas"
PREDS=$(for f in "$C"/eb/pred/v*.jsonl.gz; do [ -s "$f" ] && echo -n "--pred $(basename "$f" .jsonl.gz)=$f "; done)
echo "[score] $PREDS"
python -I scripts/ner_editor_bench_score.py --bench "$C/eb/bench.jsonl" --editions "$C/eb/editions.json" $PREDS \
  --ref v22_mmbert --boot 2000 --out "$C/final/cav_final_scores.json" --md "$C/final/cav_final_scores.md" --samples-dir "$C/final/samples" --sample-n 100
# production coverage stats on the full edition
python3 - "$C/final" <<'PY'
import gzip, json, sys, glob, os
out = sys.argv[1]
print("=== Cavriana full-edition production stats ===")
for f in sorted(glob.glob(out + "/pred_full_*.jsonl.gz")):
    n = os.path.basename(f).replace("pred_full_", "").replace(".jsonl.gz", "")
    recs = loc = per = 0
    for l in gzip.open(f, "rt"):
        d = json.loads(l); recs += 1
        loc += len(d.get("LOC", [])); per += len(d.get("PER", []))
    print(f"{n:24s} passages={recs:5d} LOC_spans={loc:6d} PER_spans={per:6d}")
PY
echo "done $(date +%T)"
