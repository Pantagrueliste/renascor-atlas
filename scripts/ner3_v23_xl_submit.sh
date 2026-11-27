#!/bin/bash
# RenNER v2.3: XLM-R XL needs an A100 (OOM on L40S at 3.5B params with AdamW). Runs resume from their checkpoint in the next block.
#   bash scripts/ner3_v23_xl_submit.sh [HOURS]
set -eu
H="${1:-8}"
export TV_DIR="$HOME/renascor-atlas-data/ner/train_mono" R6_MIXES=scripts/ner_mixes_mono.sh R6_PRED="dev3 bench_dev bench_dev_lc"
cd "$HOME/renascor-atlas"
sbatch --parsable --export=ALL -J r9-v23xl -t "0$H:00:00" -o "$TV_DIR/logs/%x-%j.out" -p gpu.A100 -N 1 --ntasks-per-node=1 --gres=gpu:1 -c 4 --mem=64G \
  scripts/ner3_seeds_train_multi.sh scripts/ner3_v23_xl_runs.tsv
