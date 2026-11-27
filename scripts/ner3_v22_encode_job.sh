#!/bin/bash
# RenNER v2.2: tokenise every (tokenizer, mix) of the run table into the shared cache, on CPU, with the training arguments, so that GPU time is not spent on it.
#   sbatch -p debug -c 24 --mem=160G -t 02:00:00 -J r9-encode -o ~/renascor-atlas-data/ner/train_mono/logs/%x-%j.out scripts/ner3_v22_encode_job.sh
set -u
set -f
D="$HOME/renascor-atlas-data/ner"
source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
source scripts/ner_sets.sh; source scripts/ner_mixes.sh; source scripts/ner_mixes_mono.sh
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=6 RAYON_NUM_THREADS=6 PYTHONUNBUFFERED=1
TV="$D/train_mono"; mkdir -p "$TV/encode"
n=0
while IFS='|' read -r name mixv model lr minstart gpu extra extra_small seed; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue ;; esac
  dv="DEV_$mixv"; rdev="${!dv:-$OURS/dev.jsonl}"
  ( python -m ratlas.ner.train --name "enc_$name" --model "$model" $extra ${!mixv} --dev "$rdev" --out "$TV/encode" --cache "$ND/cache" --max-len 256 --seed "$seed" --encode-only > "$TV/encode/$name.log" 2>&1
    echo "[encode $name] exit $?" ) &
  n=$((n+1)); [ $((n % 4)) = 0 ] && wait
done < scripts/ner3_v22_runs.tsv
wait
