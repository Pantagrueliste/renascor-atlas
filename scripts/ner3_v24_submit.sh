#!/bin/bash
# RenNER v2.4: seed x LR sweep (L40S). Runs resume from their checkpoint in the next block.
#   bash scripts/ner3_v24_submit.sh NGPUS [HOURS]
set -eu
N="${1:-6}"; H="${2:-12}"
export TV_DIR="$HOME/renascor-atlas-data/ner/train_mono" R6_MIXES=scripts/ner_mixes_mono.sh R6_PRED="dev3 bench_dev bench_dev_lc"
cd "$HOME/renascor-atlas"
sbatch --parsable --export=ALL -J r9-v24 -t "$H:00:00" -o "$TV_DIR/logs/%x-%j.out" -p gpu.L40S --exclude="${EXCLUDE:-gpu01,gpu03}" -N 1 --ntasks-per-node="$N" --gres=gpu:"$N" -c 4 --mem=$((N * 32))G \
  scripts/ner3_seeds_train_multi.sh scripts/ner3_v24_runs.tsv
