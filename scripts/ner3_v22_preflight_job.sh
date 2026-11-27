#!/bin/bash
# RenNER v2.2 preflight, CPU, offline. sbatch -p debug -c 8 --mem=48G -t 01:00:00 -J r9-pre -o ~/renascor-atlas-data/ner/train_mono/logs/%x-%j.out scripts/ner3_v22_preflight_job.sh
set -u
D="$HOME/renascor-atlas-data/ner"
source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
python scripts/ner3_v22_preflight.py google/rembert@fold jhu-clsp/mmBERT-base@fold FacebookAI/xlm-roberta-large mschonhardt/MediBerta microsoft/mdeberta-v3-base latincy/latin-bert@fold bowphs/LaBerta@fold comma-project/modernbert@fold \
  pjox/dalembert@fold almanach/camembertav2-base@fold illuin/roberta-large-bne@fold IIC/RigoBERTa-2.0 BSC-LT/MrBERT-es@fold dbmdz/bert-base-italian-xxl-cased@fold DeepMount00/Italian-ModernBERT-base@fold \
  --passages "$D/v3/dev3/passages.jsonl" --out "$D/train_mono/preflight.json"
