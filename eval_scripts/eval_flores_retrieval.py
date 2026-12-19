#!/usr/bin/env python3
"""FLORES-200 cross-lingual bitext retrieval (en <-> am/ta/kk/tl) across layers.

Extracts mean-pooled hidden states at layers [8, 10, 12, 14, 16] on devtest
(1,012 parallel sentences per language) and computes Top-1 / Top-5 cosine
retrieval accuracy in both directions (en->xx and xx->en).
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ["HF_HOME"] = "/workspace/huggingface"
os.environ["HF_DATASETS_CACHE"] = "/workspace/huggingface/datasets"
if os.path.exists("/workspace/huggingface/token"):
    os.environ["HF_TOKEN"] = open("/workspace/huggingface/token").read().strip()

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/workspace/lm-evaluation-harness/results_flores_retrieval")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "retrieval_results.json"

MODELS = {
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "cpt_final": "/workspace/ugrip-kd/research/results/embedding_init/gemma_mapping_byteify_warmup_2e3_cpt_seq2048_flex_mixed_lang/checkpoint-final",
    "dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/cpt_matched_t1_bos/dynamic/checkpoint-final",
    "sft_cpt_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft/cpt_final/checkpoint-final",
    "sft_dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft_t1_bos/dyn_t1_bos_final/checkpoint-final",
}

LANGS = {
    "en": "eng_Latn",
    "am": "amh_Ethi",
    "ta": "tam_Taml",
    "kk": "kaz_Cyrl",
    "tl": "tgl_Latn",
}

LAYERS = [8, 10, 12, 14, 16]
BATCH_SIZE = 32


@torch.no_grad()
def encode_texts(model, tok, texts: list[str], layers: list[int]) -> dict[int, torch.Tensor]:
    outs = {l: [] for l in layers}
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(model.device)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        mask = enc["attention_mask"].unsqueeze(-1).to(torch.float32)  # [B, L, 1]
        denom = mask.sum(dim=1).clamp_min(1.0)
        for l in layers:
            hs = res.hidden_states[l].to(torch.float32)  # [B, L, D]
            pooled = (hs * mask).sum(dim=1) / denom
            pooled = F.normalize(pooled, p=2, dim=-1)
            outs[l].append(pooled.cpu())
    return {l: torch.cat(outs[l], dim=0) for l in layers}


def retrieval_metrics(emb_a: torch.Tensor, emb_b: torch.Tensor) -> dict[str, float]:
    # emb_a, emb_b: [N, D] normalized
    sim = emb_a @ emb_b.T  # [N, N]
    n = sim.size(0)
    targets = torch.arange(n)

    def _dir(mat: torch.Tensor) -> tuple[float, float]:
        top5 = mat.topk(5, dim=-1).indices
        t1 = (top5[:, 0] == targets).float().mean().item() * 100.0
        t5 = (top5 == targets.unsqueeze(1)).any(dim=-1).float().mean().item() * 100.0
        return round(t1, 2), round(t5, 2)

    a2b_1, a2b_5 = _dir(sim)
    b2a_1, b2a_5 = _dir(sim.T)
    return {
        "en_to_xx_top1": a2b_1,
        "xx_to_en_top1": b2a_1,
        "mean_top1": round((a2b_1 + b2a_1) / 2.0, 2),
        "mean_top5": round((a2b_5 + b2a_5) / 2.0, 2),
    }


def main():
    print("Loading FLORES-200 devtest sentences...", flush=True)
    texts = {}
    for short, code in LANGS.items():
        ds = load_dataset("facebook/flores", code, split="devtest")
        texts[short] = list(ds["sentence"])
        print(f"  {short} ({code}): {len(texts[short])} sentences", flush=True)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    for mname, mpath in MODELS.items():
        if mname in results:
            print(f"Skip (already done): {mname}", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== Encoding {mname} ({mpath}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            mpath, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        model.eval()

        embs = {}
        for short in LANGS:
            embs[short] = encode_texts(model, tok, texts[short], LAYERS)

        mres = {}
        for short in ["am", "ta", "kk", "tl"]:
            mres[short] = {}
            best_l, best_v = None, -1.0
            for l in LAYERS:
                met = retrieval_metrics(embs["en"][l], embs[short][l])
                mres[short][f"layer_{l}"] = met
                if met["mean_top1"] > best_v:
                    best_v = met["mean_top1"]
                    best_l = l
            mres[short]["best_layer"] = best_l
            mres[short]["best_top1"] = best_v
            print(
                f"  {mname:<22} | {short} | best=L{best_l} top1={best_v:5.2f}% "
                f"(L12={mres[short]['layer_12']['mean_top1']:5.2f}%, L16={mres[short]['layer_16']['mean_top1']:5.2f}%)",
                flush=True,
            )

        results[mname] = mres
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"Finished {mname} in {time.time() - t0:.1f}s", flush=True)

        del model, tok, embs
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL DONE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
