#!/bin/bash
# Cavriana full-edition production predictions (plain jsonl input) + span counts.
#   sbatch -J cav-full -p gpu.L40S -N 1 --ntasks-per-node=2 --gres=gpu:2 -c 8 --mem=64G -t 02:00:00 scripts/ner3_cav_full_job.sh
#SBATCH -o /home/cag30/renascor-atlas-data/ner/cav_transfer/logs/cav-full-%j.out
set -uo pipefail
D="$HOME/renascor-atlas-data/ner"
C="$D/cav_transfer"; TV="$D/train_mono"
MODELS="v24_rembert_s1_lr3 v24_rembert_s2_lr3 v24_rembert_s3_lr3 v24_mmbert_s3_lr2 v22_mmbert v23_xlmr_xl"
mkdir -p "$C/final" "$C/logs"
FULL="$C/final/cavriana_full.jsonl"
[ -s "$FULL" ] || zcat "$D/layer_tei/work/texts/cavriana.00.jsonl.gz" > "$FULL"
wc -l "$FULL"
source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
srun --kill-on-bad-exit=0 bash -c '
set -uo pipefail
D="'$D'"; C="'$C'"; TV="'$TV'"; FULL="'$FULL'"
s=$(printf "%02d" "$SLURM_PROCID")
export CUDA_VISIBLE_DEVICES=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f$((SLURM_LOCALID + 1)))
cd "$HOME/renascor-atlas"
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
i=0
for M in '"$MODELS"'; do
  i=$((i+1)); [ $((i % SLURM_NTASKS)) -ne $SLURM_PROCID ] && continue
  [ -f "$TV/models/$M/model.pt" ] || continue
  OUT="$C/final/pred_full_$M.jsonl.gz"; [ -s "$OUT" ] && continue
  echo "[$s] $(date +%T) $M full"
  python scripts/ner_audit_predict.py --model-dir "$TV/models/$M" --data "$FULL" --out "$OUT.part" --words-from tokens > "$C/logs/$M.full.log" 2>&1 && mv "$OUT.part" "$OUT" || echo "[$s] FAILED $M rc=$?"
done
'
python3 - "$C/final" <<'PY'
import gzip, json, sys, glob, os
out = sys.argv[1]
print("=== Cavriana full-edition production stats (118 letters) ===")
for f in sorted(glob.glob(out + "/pred_full_*.jsonl.gz")):
    n = os.path.basename(f).replace("pred_full_", "").replace(".jsonl.gz", "")
    recs = loc = per = 0
    for l in gzip.open(f, "rt"):
        d = json.loads(l); recs += 1
        loc += len(d.get("LOC", [])); per += len(d.get("PER", []))
    print(f"{n:24s} passages={recs:5d} LOC_spans={loc:6d} PER_spans={per:6d}")
PY
echo "done $(date +%T)"
