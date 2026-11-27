#!/bin/bash
# RenNER v2.2 smoke test: for each row of the run table, 60 steps on the small Italian mix, then a prediction from the SAVED model on the dev3 passages (save, reload,
# long-s folding, special tokens, peak memory). Also compares MediBerta with XLM-R large weight by weight. One GPU.
set -u
set -f
D="$HOME/renascor-atlas-data/ner"
source "$D/venv_train/bin/activate"
cd "$HOME/renascor-atlas"
source scripts/ner_sets.sh; source scripts/ner_mixes.sh; source scripts/ner_mixes_mono.sh
export PYTHONPATH="$HOME/renascor-atlas/src" HF_HUB_CACHE="$D/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S="$D/train_mono/smoke"; mkdir -p "$S/models" "$S/pred"
python - <<'PY'
import torch
from transformers import AutoModel
a = AutoModel.from_pretrained('FacebookAI/xlm-roberta-large').state_dict()
b = AutoModel.from_pretrained('mschonhardt/MediBerta').state_dict()
num = den = 0.0; same = 0; n = 0; worst = []
for k, v in a.items():
    if k not in b or v.dtype.is_floating_point is False: continue
    d = (v.float() - b[k].float()); num += float(d.pow(2).sum()); den += float(v.float().pow(2).sum()); n += 1; same += int(torch.equal(v, b[k]))
print('MEDIBERTA vs XLMR-L: relative L2 diff', (num / den) ** .5, 'identical tensors', same, 'of', n, flush=True)
PY
while IFS='|' read -r name mixv model lr minstart gpu extra extra_small seed; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue ;; esac
  t0=$(date +%s)
  python -m ratlas.ner.train --name "smoke_$name" --model "$model" --lr "$lr" $extra --train it=$MD/ours_it.jsonl --dev "$MD/dev_it.jsonl" --limit-dev 20 --max-steps 60 \
     --out "$S/runs" --models "$S/models" --cache "$S/cache" --max-len 256 --seed 1 > "$S/$name.log" 2>&1
  rc=$?
  python scripts/ner_audit_predict.py --model-dir "$S/models/smoke_$name" --data "$D/v3/dev3/passages.jsonl" --out "$S/pred/$name.jsonl.gz" --words-from tokens > "$S/$name.pred.log" 2>&1
  rp=$?
  peak=$(grep -oE 'peak [0-9.]+ GiB' "$S/$name.log" | tail -1)
  speed=$(grep -oE '[0-9.]+ windows/s' "$S/$name.log" | tail -1)
  pre=$(grep -m1 -oE "prefix \[[^]]*\] suffix \[[^]]*\] pad [0-9]+" "$S/$name.log")
  echo "SMOKE $name train=$rc pred=$rp $(( $(date +%s) - t0 ))s $peak $speed | $pre"
done < scripts/ner3_v22_runs.tsv
python - <<'PY'
import glob, json
from transformers import AutoTokenizer
for d in sorted(glob.glob('/home/cag30/renascor-atlas-data/ner/train_mono/smoke/models/*/tokenizer')):
    try:
        t = AutoTokenizer.from_pretrained(d)
        print('RELOAD', d.split('/')[-2], t.tokenize('Hiſtoria') == t.tokenize('Historia'))
    except Exception as e:
        print('RELOAD', d.split('/')[-2], 'ERR', str(e)[:120])
PY
