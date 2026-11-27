#!/bin/bash
# RenNER v2.2: one-language copies of the mix (CPU). sbatch -p debug -c 4 --mem=32G -t 01:00:00 -J r9-build -o ~/renascor-atlas-data/ner/train_mono/logs/%x-%j.out scripts/ner3_v22_build_job.sh
set -euo pipefail
D="$HOME/renascor-atlas-data/ner"
source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
source scripts/ner_sets.sh
source scripts/ner_mixes.sh
export PYTHONPATH="$HOME/renascor-atlas/src"
O="$D/train_mono/data"
python scripts/ner3_mono_build.py --out "$O" --ours "$OURS" --v21 "$D/train_v21" --hist "$AGG/hist_gold/train.jsonl" --modern "$AGG/modern_silver/train.jsonl"
for l in la es it fr; do
  python scripts/ner3_noT3_modern_presample.py --src "$AGG/modern_silver/train.jsonl" --cap 6000000 --seed 1 --drop "$O/modern_drop_$l.jsonl" --out "$O/modern_${l}_s1.jsonl" --report "$O/modern_${l}_s1.report.json"
done
wc -l "$O"/*.jsonl
