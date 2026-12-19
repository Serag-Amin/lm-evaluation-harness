#!/usr/bin/env python3
"""NTREX-128 evaluation across all 4 target languages (am, ta, kk, fil/tl):
  Part A: Cross-lingual bitext retrieval (1,997 parallel news sentences, en <-> xx)
  Part B: 0-shot bidirectional machine translation (chrF++ via sacrebleu)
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

import sacrebleu
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/workspace/lm-evaluation-harness/results_ntrex128")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RET_JSON = OUT_DIR / "ntrex_retrieval.json"
MT_JSON = OUT_DIR / "ntrex_mt_0shot.json"

MODELS = {
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "cpt_final": "/workspace/ugrip-kd/research/results/embedding_init/gemma_mapping_byteify_warmup_2e3_cpt_seq2048_flex_mixed_lang/checkpoint-final",
    "dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/cpt_matched_t1_bos/dynamic/checkpoint-final",
    "sft_cpt_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft/cpt_final/checkpoint-final",
    "sft_dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft_t1_bos/dyn_t1_bos_final/checkpoint-final",
}

LANGS = {
    "en": ("eng_Latn", "English"),
    "am": ("amh_Ethi", "Amharic"),
    "ta": ("tam_Taml", "Tamil"),
    "kk": ("kaz_Cyrl", "Kazakh"),
    "tl": ("fil_Latn", "Tagalog"),
}

LAYERS = [8, 10, 12, 14, 16]


@torch.no_grad()
def encode_texts(model, tok, texts: list[str], layers: list[int], bs: int = 32) -> dict[int, torch.Tensor]:
    outs = {l: [] for l in layers}
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        mask = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
        denom = mask.sum(dim=1).clamp_min(1.0)
        for l in layers:
            hs = res.hidden_states[l].to(torch.float32)
            pooled = F.normalize((hs * mask).sum(dim=1) / denom, p=2, dim=-1)
            outs[l].append(pooled.cpu())
    return {l: torch.cat(outs[l], dim=0) for l in layers}


def retrieval_metrics(emb_a: torch.Tensor, emb_b: torch.Tensor) -> dict[str, float]:
    sim = emb_a @ emb_b.T
    targets = torch.arange(sim.size(0))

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


@torch.no_grad()
def translate_batch(model, tok, src_texts: list[str], src_name: str, tgt_name: str, bs: int = 32) -> list[str]:
    prompts = [f"Translate the following sentence from {src_name} to {tgt_name}.\n{src_name}: {s}\n{tgt_name}:" for s in src_texts]
    tok.padding_side = "left"
    hyps = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        in_len = enc["input_ids"].size(1)
        gen = model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for row in gen[:, in_len:]:
            txt = tok.decode(row, skip_special_tokens=True).strip()
            txt = txt.split("\n")[0].strip()
            hyps.append(txt)
    tok.padding_side = "right"
    return hyps


def main():
    print("Loading NTREX-128 (davidstap/NTREX)...", flush=True)
    texts = {}
    for short, (code, _) in LANGS.items():
        ds = load_dataset("davidstap/NTREX", code, split="test")
        texts[short] = list(ds["text"])
        print(f"  {short} ({code}): {len(texts[short])} sentences", flush=True)

    ret_res = json.loads(RET_JSON.read_text()) if RET_JSON.exists() else {}
    mt_res = json.loads(MT_JSON.read_text()) if MT_JSON.exists() else {}

    # Part A: Bitext Retrieval (fast, ~3 min total)
    print("\n==== PART A: NTREX-128 BITEXT RETRIEVAL ====", flush=True)
    for mname, mpath in MODELS.items():
        if mname in ret_res:
            print(f"Skip retrieval (done): {mname}", flush=True)
            continue
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        embs = {short: encode_texts(model, tok, texts[short], LAYERS) for short in LANGS}
        mres = {}
        for short in ["am", "ta", "kk", "tl"]:
            mres[short] = {}
            best_l, best_v = None, -1.0
            for l in LAYERS:
                met = retrieval_metrics(embs["en"][l], embs[short][l])
                mres[short][f"layer_{l}"] = met
                if met["mean_top1"] > best_v:
                    best_v, best_l = met["mean_top1"], l
            mres[short]["best_layer"] = best_l
            mres[short]["best_top1"] = best_v
            print(f"  {mname:<22} | {short} | best=L{best_l} top1={best_v:5.2f}%", flush=True)
        ret_res[mname] = mres
        RET_JSON.write_text(json.dumps(ret_res, indent=2))
        print(f"Retrieval done {mname} in {time.time()-t0:.1f}s", flush=True)
        del model, tok, embs
        gc.collect()
        torch.cuda.empty_cache()

    # Part B: 0-Shot Translation (500-sentence deterministic prefix of NTREX-128 for fast turnaround)
    N_MT = 500
    print(f"\n==== PART B: NTREX-128 0-SHOT MT (first {N_MT} sentences, chrF++) ====", flush=True)
    for mname, mpath in MODELS.items():
        if mname in mt_res:
            print(f"Skip MT (done): {mname}", flush=True)
            continue
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        mres = {}
        for short in ["am", "ta", "kk", "tl"]:
            _, lname = LANGS[short]
            hyps_to_en = translate_batch(model, tok, texts[short][:N_MT], lname, "English")
            s_to_en = sacrebleu.corpus_chrf(hyps_to_en, [texts["en"][:N_MT]], word_order=2).score
            hyps_from_en = translate_batch(model, tok, texts["en"][:N_MT], "English", lname)
            s_from_en = sacrebleu.corpus_chrf(hyps_from_en, [texts[short][:N_MT]], word_order=2).score
            mean_s = (s_to_en + s_from_en) / 2.0
            mres[short] = {
                "xx_to_en": round(s_to_en, 2),
                "en_to_xx": round(s_from_en, 2),
                "mean_chrfpp": round(mean_s, 2),
            }
            print(f"  {mname:<22} | {short} | xx->en={s_to_en:5.2f} en->xx={s_from_en:5.2f} mean={mean_s:5.2f}", flush=True)
        mt_res[mname] = mres
        MT_JSON.write_text(json.dumps(mt_res, indent=2))
        print(f"MT done {mname} in {time.time()-t0:.1f}s", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL NTREX-128 EVALS DONE!", flush=True)


if __name__ == "__main__":
    main()
