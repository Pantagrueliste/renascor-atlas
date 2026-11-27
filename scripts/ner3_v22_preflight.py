"""RenNER v2.2 preflight of one base encoder, on CPU, offline: tokenizer, special tokens, pad, case, long s, [UNK] rate and unaligned words per language on the
dev3 PASSAGES (no gold spans are read), weights really loaded, scale of the hidden states.
    python scripts/ner3_v22_preflight.py MODEL [MODEL ...] --passages v3/dev3/passages.jsonl --out preflight.json
"""
import argparse
import json
import logging
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from ratlas.ner import nerdata as nd  # noqa: E402
from ratlas.ner.train import fold_long_s, load_tokenizer, pad_id_of  # noqa: E402


def check(name, passages, fold):
    import torch
    from transformers import AutoConfig, AutoModel
    r = {'model': name, 'fold': fold}
    tok = load_tokenizer(name, False)
    if fold:
        fold_long_s(tok)
    pre, suf = nd.special_tokens(tok)
    cfg = AutoConfig.from_pretrained(name)
    r.update(tok_class=type(tok).__name__, prefix=pre, suffix=suf, tok_pad=tok.pad_token_id, cfg_pad=getattr(cfg, 'pad_token_id', None), pad_used=pad_id_of(tok),
             cfg_type=cfg.model_type, max_pos=getattr(cfg, 'max_position_embeddings', None), vocab=tok.vocab_size, cfg_vocab=getattr(cfg, 'vocab_size', None))
    r['case_kept'] = tok('Roma', add_special_tokens=False)['input_ids'] != tok('roma', add_special_tokens=False)['input_ids']
    r['long_s'] = tok.convert_ids_to_tokens(tok('Sereniſſimo Hiſtoria', add_special_tokens=False)['input_ids'])
    unk, tot, sub, words = Counter(), Counter(), Counter(), Counter()
    for p in passages:
        enc = tok(' '.join(p['tokens']), add_special_tokens=False)['input_ids']
        l = p['lang']
        sub[l] += len(enc)
        words[l] += len(p['tokens'])
        unk[l] += sum(1 for i in enc if i == tok.unk_token_id)
        tot[l] += len(enc)
    r['subwords_per_word'] = {l: round(sub[l] / words[l], 3) for l in words}
    r['unk_rate'] = {l: round(unk[l] / max(tot[l], 1), 5) for l in tot}
    recs = [{'id': p['id'], 'tokens': p['tokens']} for p in passages[:60]]
    buf = []
    class H(logging.Handler):
        def emit(self, rec):
            buf.append(rec.getMessage())
    logging.getLogger('transformers.modeling_utils').addHandler(H())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model, info = AutoModel.from_pretrained(name, output_loading_info=True)
    r['class'] = type(model).__name__
    r['params_m'] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    r['missing'] = [k for k in info['missing_keys']][:12]
    r['n_missing'] = len(info['missing_keys'])
    r['n_unexpected'] = len(info['unexpected_keys'])
    r['warn'] = [b[:160] for b in buf][:3]
    model.eval()
    with torch.no_grad():
        x = tok(' '.join(recs[0]['tokens'][:120]), return_tensors='pt', truncation=True, max_length=256)
        x = {k: v for k, v in x.items() if k in ('input_ids', 'attention_mask')}
        h = model(**x).last_hidden_state
    r['hidden_std'] = round(float(h.std()), 4)
    r['hidden_absmax'] = round(float(h.abs().max()), 2)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+', help='MODEL or MODEL@fold')
    ap.add_argument('--passages', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ps = [json.loads(l) for l in open(a.passages, encoding='utf-8')]
    res = []
    for m in a.models:
        name, _, f = m.partition('@')
        try:
            r = check(name, ps, f == 'fold')
        except Exception as e:
            r = {'model': name, 'ERROR': f'{type(e).__name__}: {e}'[:400]}
        print(json.dumps(r, ensure_ascii=False), flush=True)
        res.append(r)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
