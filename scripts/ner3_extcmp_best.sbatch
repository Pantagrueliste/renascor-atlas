#!/bin/bash
# External SOTA comparison for the train_mono runs (v22/v23): predict every FINISHED run on one combined public gold
# (Latin pub sets + the open historical test sets: hipe2022, europeana, globalise, reichsanzeiger, sdhk, medieval_charters),
# plus three off-the-shelf HIPE-benchmark models, then score everything with ner3_extcmp_score_pub.py.
# Resumable: existing predictions are skipped; runs without done.json are skipped (resubmit after the next training block).
#   sbatch --dependency=afterany:<train job ids> -J extcmp-best -p gpu.L40S --exclude=gpu03 -N 1 --ntasks-per-node=4 --gres=gpu:4 -c 8 --mem=200G -t 10:00:00 scripts/ner3_extcmp_best.sbatch
#SBATCH -o /home/cag30/renascor-atlas-data/ner/train_mono/logs/%x-%j.out
set -uo pipefail
D="$HOME/renascor-atlas-data/ner"
TV="$D/train_mono"
X="$TV/eval/ext"
JD="$X/jobs/$SLURM_JOB_ID"
GOLD="$X/data/best_gold.jsonl"
mkdir -p "$X/pred" "$X/logs" "$X/data" "$X/tmp" "$JD/claims"
if [ ! -s "$GOLD" ]; then
  python3 - "$GOLD" "$D/v2/extcmp/data/pub.jsonl" "$D/v2/extcmp/data/pub_new.jsonl" $D/external/aggregate/hist_open/test/*.jsonl <<'PY'
import json, sys
out, seen = sys.argv[1], set()
with open(out, "w") as w:
    for p in sys.argv[2:]:
        for l in open(p):
            d = json.loads(l)
            if d["id"] in seen:
                continue
            seen.add(d["id"]); w.write(l)
print("gold records:", len(seen))
PY
fi
: > "$JD/units.txt"
for rd in "$TV"/runs/v22_* "$TV"/runs/v2[34]_**; do
  n=$(basename "$rd")
  if [ -f "$rd/done.json" ] && [ -f "$TV/models/$n/model.pt" ]; then
    echo "$n|open|venv_train|enc|" >> "$JD/units.txt"
  else
    echo "skip $n (not done)"
  fi
done
cat >> "$JD/units.txt" <<'EOF'
zs_hmbench_hipe2020_fr|open|venv_flair|zs|--backend flair --model hmbert-64k/flair-hipe-2022-hipe2020-fr --map loc=LOC,per=PER,pers=PER
zs_hmbench_hipe2020_de|open|venv_flair|zs|--backend flair --model hmbert-64k/flair-hipe-2022-hipe2020-de --map loc=LOC,per=PER,pers=PER
zs_impresso_mmbert|open|venv_train|zs|--backend hf --model impresso-project/ner-hipe2020-mmbert-base-final --map loc=LOC,pers=PER
EOF
echo "[extcmp-best] $(date +%T) job $SLURM_JOB_ID units:"; cat "$JD/units.txt"
export D TV X JD GOLD
srun --kill-on-bad-exit=0 bash -c '
set -uo pipefail
s=$(printf "%02d" "$SLURM_PROCID"); LOG="$JD/task$s.log"
export CUDA_VISIBLE_DEVICES=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f$((SLURM_LOCALID + 1)))
cd "$HOME/renascor-atlas"
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
while IFS="|" read -r NAME SET VENV KIND ARGS; do
  [ -n "$NAME" ] || continue
  mkdir "$JD/claims/$NAME.$SET" 2>/dev/null || continue
  OUT="$X/pred/$NAME.jsonl.gz"; [ -s "$OUT" ] && continue
  t0=$(date +%s)
  if [ "$KIND" = enc ]; then
    timeout 90m "$D/venv_train/bin/python" scripts/ner_audit_predict.py --model-dir "$TV/models/$NAME" --data "$GOLD" --out "$OUT.part" --words-from tokens > "$X/logs/$NAME.log" 2>&1
  else
    timeout 90m "$D/$VENV/bin/python" scripts/ner3_extcmp_zs.py $ARGS --data "$GOLD" --out "$OUT.part" --tmp "$X/tmp" > "$X/logs/$NAME.log" 2>&1
  fi
  rc=$?; [ $rc -eq 0 ] && mv "$OUT.part" "$OUT"
  echo "[task $s] $(date "+%F %T") $NAME rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$LOG"
done < "$JD/units.txt"
'
source "$D/venv_eval/bin/activate" 2>/dev/null || source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
PREDS=$(for f in "$X"/pred/*.jsonl.gz; do [ -s "$f" ] && echo -n "--pred $(basename "$f" .jsonl.gz)=$f "; done)
echo "[extcmp-best] $(date +%T) scoring: $PREDS"
python scripts/ner3_extcmp_score_pub.py --gold "$GOLD" $PREDS --out "$X/ext_scores.json" --md "$X/ext_scores.md"
echo "done $(date +%T)"
