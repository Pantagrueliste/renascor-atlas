#!/bin/bash
# RenNER v2.2: fetch the new base encoders into the shared cache, on the login node (compute nodes are offline). No trust_remote_code, no optimizer files.
# Writes the revisions to MODELS_v22.tsv.
set -u
D="$HOME/renascor-atlas-data/ner"
source "$D/venv_train/bin/activate"
export HF_HUB_CACHE="$D/hf_cache"
python - "$D/MODELS_v22.tsv" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
models = ['google/rembert', 'mschonhardt/MediBerta', 'latincy/latin-bert', 'comma-project/modernbert', 'illuin/roberta-large-bne', 'IIC/RigoBERTa-2.0',
          'BSC-LT/MrBERT-es', 'dbmdz/bert-base-italian-xxl-cased', 'DeepMount00/Italian-ModernBERT-base', 'pjox/dalembert', 'almanach/camembertav2-base']
api = HfApi()
with open(sys.argv[1], 'w') as out:
    out.write('id\trole\trevision\n')
    for m in models:
        try:
            info = api.model_info(m)
            names = {s.rfilename for s in info.siblings}
            ign = ['*.h5', '*.msgpack', '*.ot', 'tf_model*', 'flax_model*', 'rust_model*', 'optimizer*', 'scheduler*', 'rng_state*', 'trainer_state*', 'training_args*', 'onnx/*', '*.onnx', 'checkpoint-*/*', 'coreml/*', 'openvino/*']
            if any(n.endswith('.safetensors') for n in names):
                ign.append('*.bin')
            p = snapshot_download(m, revision=info.sha, ignore_patterns=ign)
            # refs/main is what offline loading looks for
            snapshot_download(m, ignore_patterns=ign)
            out.write(f'{m}\tencoder_v22\t{info.sha}\n'); out.flush()
            print('ok', m, info.sha, flush=True)
        except Exception as e:
            print('FAIL', m, type(e).__name__, str(e)[:200], flush=True)
PY
