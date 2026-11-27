#!/bin/bash
# RenNER v2.3: 2025-2026 encoders (mmBERT-small, EuroBERT-610m/2.1B, XLM-R XL) in ONE Slurm job. Runs resume from their checkpoint in the next block.
#   bash scripts/ner3_v23_submit.sh NGPUS [HOURS]
set -eu
N="${1:-4}"; H="${2:-8}"
export TV_DIR="$HOME/renascor-atlas-data/ner/train_mono" R6_MIXES=scripts/ner_mixes_mono.sh R6_PRED="dev3 bench_dev bench_dev_lc"
cd "$HOME/renascor-atlas"
sbatch --parsable --export=ALL -J r9-v23 -t "0$H:00:00" -o "$TV_DIR/logs/%x-%j.out" -p gpu.L40S --exclude="${EXCLUDE:-gpu01,gpu03}" -N 1 --ntasks-per-node="$N" --gres=gpu:"$N" -c 4 --mem=$((N * 32))G \
  scripts/ner3_seeds_train_multi.sh scripts/ner3_v23_runs.tsv
