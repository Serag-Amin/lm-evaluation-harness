#!/usr/bin/env python3
"""Frozen hidden-state linear probes on:
  1. WikiANN NER (am, ta, kk, tl, en) — token-level entity Macro-F1 (7 BIO tags)
  2. MASSIVE Intent Classification (am, ta, tl, en) — 60-class test accuracy & Macro-F1

Evaluates layers 12 and 16 (reporting best) across the 5 core 1B models.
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
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/workspace/lm-evaluation-harness/results_probes")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "probes_results.json"

MODELS = {
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "cpt_final": "/workspace/ugrip-kd/research/results/embedding_init/gemma_mapping_byteify_warmup_2e3_cpt_seq2048_flex_mixed_lang/checkpoint-final",
    "dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/cpt_matched_t1_bos/dynamic/checkpoint-final",
    "sft_cpt_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft/cpt_final/checkpoint-final",
    "sft_dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft_t1_bos/dyn_t1_bos_final/checkpoint-final",
}

WIKIANN_LANGS = ["am", "ta", "kk", "tl", "en"]
MASSIVE_LANGS = ["am", "ta", "tl", "en"]
LAYERS = [12, 16]


def fit_linear_probe(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    n_classes: int,
    steps: int = 250,
    lr: float = 0.05,
    wd: float = 1e-3,
) -> tuple[float, float]:
    """Train L2-regularized multinomial logistic regression on GPU; return (acc%, macro_f1%)."""
    torch.manual_seed(42)
    X_tr = F.normalize(X_tr.cuda(), p=2, dim=-1)
    X_te = F.normalize(X_te.cuda(), p=2, dim=-1)
    y_tr = y_tr.cuda()
    y_te = y_te.cuda()

    clf = nn.Linear(X_tr.size(1), n_classes).cuda()
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)

    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(clf(X_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = clf(X_te).argmax(dim=-1)
        acc = (preds == y_te).float().mean().item() * 100.0
        f1s = []
        for c in range(n_classes):
            tp = ((preds == c) & (y_te == c)).sum().item()
            fp = ((preds == c) & (y_te != c)).sum().item()
            fn = ((preds != c) & (y_te == c)).sum().item()
            if tp + fp + fn == 0:
                continue
            f1s.append(2 * tp / (2 * tp + fp + fn))
        macro_f1 = (sum(f1s) / max(len(f1s), 1)) * 100.0
    return round(acc, 2), round(macro_f1, 2)


@torch.no_grad()
def extract_sentence_embs(model, tok, texts: list[str], layers: list[int], bs: int = 64) -> dict[int, torch.Tensor]:
    outs = {l: [] for l in layers}
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
        res = model(**enc, output_hidden_states=True, use_cache=False)
        mask = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
        denom = mask.sum(dim=1).clamp_min(1.0)
        for l in layers:
            hs = res.hidden_states[l].to(torch.float32)
            outs[l].append(((hs * mask).sum(dim=1) / denom).cpu())
    return {l: torch.cat(outs[l], dim=0) for l in layers}


@torch.no_grad()
def extract_word_embs(model, tok, word_lists: list[list[str]], tag_lists: list[list[int]], layers: list[int]) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Extract mean-pooled hidden state per word via character offsets."""
    outs = {l: [] for l in layers}
    labels = []
    for words, tags in zip(word_lists, tag_lists):
        if not words:
            continue
        text = " ".join(words)
        # build char spans for each word
        spans = []
        pos = 0
        for w in words:
            spans.append((pos, pos + len(w)))
            pos += len(w) + 1
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(model.device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=True, use_cache=False)

        for (ws, we), tag in zip(spans, tags):
            tok_idxs = [idx for idx, (s, e) in enumerate(offsets) if e > ws and s < we and e > s]
            if not tok_idxs:
                continue
            for l in layers:
                hs = res.hidden_states[l][0, tok_idxs].to(torch.float32).mean(dim=0)
                outs[l].append(hs.cpu())
            labels.append(tag)
    return {l: torch.stack(outs[l], dim=0) for l in layers}, torch.tensor(labels, dtype=torch.long)


def main():
    print("Loading WikiANN & MASSIVE datasets...", flush=True)
    wiki_data = {}
    for lang in WIKIANN_LANGS:
        ds = load_dataset("unimelb-nlp/wikiann", lang)
        tr = ds["train"].select(range(min(len(ds["train"]), 1000)))
        te = ds["test"].select(range(min(len(ds["test"]), 1000)))
        wiki_data[lang] = (list(tr["tokens"]), list(tr["ner_tags"]), list(te["tokens"]), list(te["ner_tags"]))
        print(f"  wikiann/{lang}: train={len(tr)}, test={len(te)}", flush=True)

    mass_data = {}
    for lang in MASSIVE_LANGS:
        ds = load_dataset("mteb/MassiveIntentClassification", lang)
        tr = ds["train"].select(range(min(len(ds["train"]), 3000)))
        te = ds["test"]
        uniq = sorted(set(tr["label"]) | set(te["label"]))
        l2i = {lbl: i for i, lbl in enumerate(uniq)}
        y_tr = torch.tensor([l2i[x] for x in tr["label"]], dtype=torch.long)
        y_te = torch.tensor([l2i[x] for x in te["label"]], dtype=torch.long)
        mass_data[lang] = (list(tr["text"]), y_tr, list(te["text"]), y_te, len(uniq))
        print(f"  massive/{lang}: train={len(tr)}, test={len(te)}, classes={len(uniq)}", flush=True)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"wikiann": {}, "massive": {}}

    for mname, mpath in MODELS.items():
        if mname in results["wikiann"] and mname in results["massive"]:
            print(f"Skip (done): {mname}", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== Probing {mname} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, device_map="cuda")
        model.eval()

        # 1. WikiANN NER
        wres = {}
        for lang in WIKIANN_LANGS:
            w_tr, t_tr, w_te, t_te = wiki_data[lang]
            X_tr_d, y_tr = extract_word_embs(model, tok, w_tr, t_tr, LAYERS)
            X_te_d, y_te = extract_word_embs(model, tok, w_te, t_te, LAYERS)
            best_f1, best_acc, best_l = -1.0, -1.0, None
            per_l = {}
            for l in LAYERS:
                acc, f1 = fit_linear_probe(X_tr_d[l], y_tr, X_te_d[l], y_te, n_classes=7)
                per_l[f"L{l}"] = {"acc": acc, "macro_f1": f1}
                if f1 > best_f1:
                    best_f1, best_acc, best_l = f1, acc, l
            wres[lang] = {"best_layer": best_l, "best_macro_f1": best_f1, "best_acc": best_acc, **per_l}
            print(f"  WikiANN | {mname:<22} | {lang} | best=L{best_l} macro_f1={best_f1:5.2f}% acc={best_acc:5.2f}%", flush=True)
        results["wikiann"][mname] = wres

        # 2. MASSIVE Intent
        mres = {}
        for lang in MASSIVE_LANGS:
            txt_tr, y_tr, txt_te, y_te, n_cls = mass_data[lang]
            X_tr_d = extract_sentence_embs(model, tok, txt_tr, LAYERS)
            X_te_d = extract_sentence_embs(model, tok, txt_te, LAYERS)
            best_acc, best_f1, best_l = -1.0, -1.0, None
            per_l = {}
            for l in LAYERS:
                acc, f1 = fit_linear_probe(X_tr_d[l], y_tr, X_te_d[l], y_te, n_classes=n_cls)
                per_l[f"L{l}"] = {"acc": acc, "macro_f1": f1}
                if acc > best_acc:
                    best_acc, best_f1, best_l = acc, f1, l
            mres[lang] = {"best_layer": best_l, "best_acc": best_acc, "best_macro_f1": best_f1, **per_l}
            print(f"  MASSIVE | {mname:<22} | {lang} | best=L{best_l} acc={best_acc:5.2f}% macro_f1={best_f1:5.2f}%", flush=True)
        results["massive"][mname] = mres

        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"Finished {mname} in {time.time()-t0:.1f}s", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL PROBES DONE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
