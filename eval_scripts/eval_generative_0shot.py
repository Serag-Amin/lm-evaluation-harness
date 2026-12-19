#!/usr/bin/env python3
"""Standalone 0-shot generative evaluation + answer extraction (no log-likelihood).

Evaluates Base OLMo, CPT Pre, Dyn Pre, CPT SFT, and Dyn SFT on:
  - SIB-200      (en, tl, kk, ta, am) — weighted F1, acc, parse_rate
  - Belebele     (en, tl, kk, ta, am) — acc, parse_rate
  - INCLUDE      (tl, kk, ta)         — acc, parse_rate
  - Global-PIQA  (en, tl, kk, ta, am) — acc, parse_rate
  - MMLU         (en, ta, am, fil)    — acc, parse_rate

Saves incremental metrics to:
  /workspace/lm-evaluation-harness/results_generative_0shot/generative_0shot_results.json
and raw generated samples to:
  /workspace/lm-evaluation-harness/results_generative_0shot/samples/<model>__<task>__<lang>.jsonl
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path

os.environ["HF_HOME"] = "/workspace/huggingface"
os.environ["HF_DATASETS_CACHE"] = "/workspace/huggingface/datasets"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if os.path.exists("/workspace/huggingface/token"):
    os.environ["HF_TOKEN"] = open("/workspace/huggingface/token").read().strip()

import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/workspace/lm-evaluation-harness/results_generative_0shot")
SAMPLES_DIR = OUT_DIR / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "generative_0shot_results.json"

MODELS = {
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "cpt_final": "/workspace/ugrip-kd/research/results/embedding_init/gemma_mapping_byteify_warmup_2e3_cpt_seq2048_flex_mixed_lang/checkpoint-final",
    "dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/cpt_matched_t1_bos/dynamic/checkpoint-final",
    "sft_cpt_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft/cpt_final/checkpoint-final",
    "sft_dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft_t1_bos/dyn_t1_bos_final/checkpoint-final",
}

# One extra model, separate JSON, so a new SFT run does not skip or overwrite
# the five models above. Unset, this file behaves as before.
if os.environ.get("GEN_EVAL_MODEL_PATH"):
    MODELS = {
        os.environ.get("GEN_EVAL_MODEL_NAME", "gen_eval_model"): os.environ["GEN_EVAL_MODEL_PATH"]
    }
    OUT_JSON = Path(os.environ["GEN_EVAL_OUT"])
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR = OUT_JSON.parent / "samples"
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

SIB_CATEGORIES = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]

BATCH_SIZE = 32
MAX_INPUT_LEN = 1536
MAX_NEW_TOKENS = 16


# ------------------------------------------------------------------ Answer Extraction
def extract_sib_category(gen: str) -> str | None:
    first_line = gen.strip().splitlines()[0].strip().lower() if gen.strip() else ""
    if not first_line:
        return None
    # Exact or prefix match first
    cleaned = re.sub(r"^[\-\*\d\.\)\s:]+", "", first_line).strip(" .,:;\"'")
    for cat in SIB_CATEGORIES:
        if cleaned == cat or cleaned.startswith(cat):
            return cat
    # Substring match across full generation
    low = gen.lower()
    best_pos = None
    best_cat = None
    for cat in SIB_CATEGORIES:
        pos = low.find(cat)
        if pos != -1 and (best_pos is None or pos < best_pos):
            best_pos = pos
            best_cat = cat
    if best_cat is not None:
        return best_cat
    # Handle "science" or "technology" alone
    if re.search(r"\b(science|technology|tech)\b", low):
        return "science/technology"
    return None


def extract_mc_letter(gen: str, letters: list[str], option_texts: list[str]) -> str | None:
    text = gen.strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    pat = "|".join(letters)
    # 1. Leading letter like "A", "A.", "(A)", "A)", "A:"
    m = re.match(rf"^\s*[\(\[]?({pat})[\)\]\.:\s]?(?:\s|$|[^\w])", first_line, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # 2. Explicit "Answer: B" or "Option C"
    m = re.search(rf"(?:answer|option|choice)\s*(?:is|:)?\s*[\(\[]?({pat})\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # 3. Standalone letter anywhere on first line
    m = re.search(rf"\b({pat})\b", first_line)
    if m:
        return m.group(1).upper()
    # 4. For 2-way PIQA allow 1/2 -> A/B
    if letters == ["A", "B"]:
        m = re.match(r"^\s*[\(\[]?([12])[\)\]\.:\s]?", first_line)
        if m:
            return "A" if m.group(1) == "1" else "B"
    # 5. Fallback: match option text (longest first to avoid trivial prefix collisions)
    low = first_line.lower()
    indexed = sorted(
        [(len(opt.strip()), letters[i], opt.strip().lower()) for i, opt in enumerate(option_texts) if opt.strip()],
        reverse=True,
    )
    for _, let, opt_low in indexed:
        if len(opt_low) >= 3 and (low == opt_low or low.startswith(opt_low) or opt_low in low):
            return let
    return None


# ------------------------------------------------------------------ Dataset Loaders
def load_all_benchmarks() -> dict[str, dict[str, list[dict]]]:
    """Return {task: {lang: [{prompt, gold, choices, letters}, ...]}}."""
    data: dict[str, dict[str, list[dict]]] = {}

    # 1. SIB-200
    sib_langs = {"en": "eng_Latn", "tl": "tgl_Latn", "kk": "kaz_Cyrl", "ta": "tam_Taml", "am": "amh_Ethi"}
    data["sib200"] = {}
    for lang, cfg in sib_langs.items():
        ds = load_dataset("Davlan/sib200", cfg, split="test")
        rows = []
        for ex in ds:
            prompt = (
                "Classify the following text into one of these 7 categories: "
                "science/technology, travel, politics, sports, health, entertainment, or geography.\n"
                f"Text: {ex['text'].strip()}\n"
                "Category:"
            )
            rows.append({"prompt": prompt, "gold": ex["category"].strip().lower()})
        data["sib200"][lang] = rows

    # 2. Belebele
    bel_langs = {"en": "eng_Latn", "tl": "tgl_Latn", "kk": "kaz_Cyrl", "ta": "tam_Taml", "am": "amh_Ethi"}
    data["belebele"] = {}
    for lang, cfg in bel_langs.items():
        ds = load_dataset("facebook/belebele", cfg, split="test")
        rows = []
        for ex in ds:
            opts = [ex["mc_answer1"], ex["mc_answer2"], ex["mc_answer3"], ex["mc_answer4"]]
            gold = ["A", "B", "C", "D"][int(ex["correct_answer_num"]) - 1]
            prompt = (
                "Read the passage and answer the multiple-choice question. Reply with only the letter (A, B, C, or D).\n"
                f"Passage: {ex['flores_passage'].strip()}\n"
                f"Question: {ex['question'].strip()}\n"
                f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
                "Answer:"
            )
            rows.append({"prompt": prompt, "gold": gold, "choices": opts, "letters": ["A", "B", "C", "D"]})
        data["belebele"][lang] = rows

    # 3. INCLUDE
    inc_langs = {"tl": "Tagalog", "kk": "Kazakh", "ta": "Tamil"}
    data["include"] = {}
    for lang, cfg in inc_langs.items():
        ds = load_dataset("CohereForAI/include-base-44", cfg, split="test")
        rows = []
        for ex in ds:
            opts = [ex["option_a"], ex["option_b"], ex["option_c"], ex["option_d"]]
            ans = ex["answer"]
            gold = ["A", "B", "C", "D"][ans] if isinstance(ans, int) else str(ans).strip().upper()
            prompt = (
                "Answer the multiple-choice question. Reply with only the letter (A, B, C, or D).\n"
                f"Question: {ex['question'].strip()}\n"
                f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
                "Answer:"
            )
            rows.append({"prompt": prompt, "gold": gold, "choices": opts, "letters": ["A", "B", "C", "D"]})
        data["include"][lang] = rows

    # 4. Global-PIQA
    piqa_langs = {"en": "eng_latn", "tl": "tgl_latn", "kk": "kaz_cyrl", "ta": "tam_taml", "am": "amh_ethi"}
    data["global_piqa"] = {}
    for lang, cfg in piqa_langs.items():
        ds = load_dataset("mrlbenchmarks/global-piqa-nonparallel", cfg, split="test")
        rows = []
        for ex in ds:
            opts = [ex["solution0"], ex["solution1"]]
            gold = "A" if int(ex["label"]) == 0 else "B"
            prompt = (
                "Choose the more plausible continuation. Reply with only the letter (A or B).\n"
                f"Prompt: {ex['prompt'].strip()}\n"
                f"A. {opts[0]}\nB. {opts[1]}\n"
                "Answer:"
            )
            rows.append({"prompt": prompt, "gold": gold, "choices": opts, "letters": ["A", "B"]})
        data["global_piqa"][lang] = rows

    # 5. MMLU (exact same 4 splits as log-likelihood suite)
    data["mmlu"] = {}
    for lang, repo, cfg, q_col in [
        ("en", "alexandrainst/m_mmlu", "en", "instruction"),
        ("ta", "alexandrainst/m_mmlu", "ta", "instruction"),
        ("am", "CohereForAI/global-mmlu", "am", "question"),
        ("fil", "CohereForAI/global-mmlu", "fil", "question"),
    ]:
        ds = load_dataset(repo, cfg, split="test")
        rows = []
        for ex in ds:
            opts = [ex["option_a"], ex["option_b"], ex["option_c"], ex["option_d"]]
            ans = ex["answer"]
            gold = ["A", "B", "C", "D"][ans] if isinstance(ans, int) else str(ans).strip().upper()
            prompt = (
                "Answer the multiple-choice question. Reply with only the letter (A, B, C, or D).\n"
                f"Question: {ex[q_col].strip()}\n"
                f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
                "Answer:"
            )
            rows.append({"prompt": prompt, "gold": gold, "choices": opts, "letters": ["A", "B", "C", "D"]})
        data["mmlu"][lang] = rows

    return data


# ------------------------------------------------------------------ Batched Generation
@torch.no_grad()
def generate_batch(model, tok, prompts: list[str], batch_size: int = BATCH_SIZE) -> list[str]:
    outputs: list[str] = []
    # Sort by prompt length to minimize padding waste, then unsort
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    sorted_prompts = [prompts[i] for i in order]
    sorted_gens: list[str] = []

    i = 0
    bs = batch_size
    while i < len(sorted_prompts):
        batch = sorted_prompts[i : i + bs]
        try:
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_LEN,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen_ids = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            new_tokens = gen_ids[:, in_len:]
            decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)
            sorted_gens.extend(decoded)
            i += bs
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM] reducing batch_size -> {bs}", flush=True)

    outputs = [""] * len(prompts)
    for pos, orig_idx in enumerate(order):
        outputs[orig_idx] = sorted_gens[pos]
    return outputs


def load_results() -> dict:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text())
    return {}


def save_results(res: dict) -> None:
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    tmp.replace(OUT_JSON)


def main() -> None:
    t0_all = time.time()
    print("Loading datasets from local HF cache...", flush=True)
    benchmarks = load_all_benchmarks()
    for task, lang_map in benchmarks.items():
        summary = ", ".join(f"{l}={len(r)}" for l, r in lang_map.items())
        print(f"  {task:12s}: {summary}", flush=True)

    results = load_results()

    for model_name, model_path in MODELS.items():
        results.setdefault(model_name, {})
        # Check if all task/lang pairs for this model are already done
        pending = [
            (task, lang)
            for task, lang_map in benchmarks.items()
            for lang in lang_map
            if lang not in results[model_name].get(task, {})
        ]
        if not pending:
            print(f"[SKIP] {model_name} — all tasks already completed.", flush=True)
            continue

        print(f"\n=== Loading {model_name} ({model_path}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            local_files_only=True,
        )
        model.eval()

        for task, lang_map in benchmarks.items():
            results[model_name].setdefault(task, {})
            for lang, rows in lang_map.items():
                if lang in results[model_name][task]:
                    continue
                t0 = time.time()
                prompts = [r["prompt"] for r in rows]
                gens = generate_batch(model, tok, prompts, batch_size=BATCH_SIZE)

                sample_path = SAMPLES_DIR / f"{model_name}__{task}__{lang}.jsonl"
                preds = []
                golds = []
                parsed = 0
                correct = 0

                with sample_path.open("w", encoding="utf-8") as sf:
                    for r, g in zip(rows, gens):
                        if task == "sib200":
                            ext = extract_sib_category(g)
                        else:
                            ext = extract_mc_letter(g, r["letters"], r["choices"])
                        is_parsed = ext is not None
                        is_correct = (ext == r["gold"])
                        if is_parsed:
                            parsed += 1
                        if is_correct:
                            correct += 1
                        preds.append(ext if ext is not None else "__UNPARSED__")
                        golds.append(r["gold"])
                        sf.write(json.dumps({
                            "gold": r["gold"],
                            "extracted": ext,
                            "correct": is_correct,
                            "generation": g,
                        }, ensure_ascii=False) + "\n")

                n = len(rows)
                acc = 100.0 * correct / n
                parse_rate = 100.0 * parsed / n
                entry = {
                    "acc": round(acc, 2),
                    "parse_rate": round(parse_rate, 2),
                    "n": n,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                if task == "sib200":
                    f1 = 100.0 * f1_score(golds, preds, labels=SIB_CATEGORIES, average="weighted", zero_division=0)
                    entry["f1_weighted"] = round(f1, 2)
                    metric_str = f"F1={entry['f1_weighted']:.2f}%  acc={acc:.2f}%  parse={parse_rate:.1f}%"
                else:
                    metric_str = f"acc={acc:.2f}%  parse={parse_rate:.1f}%"

                results[model_name][task][lang] = entry
                save_results(results)
                print(
                    f"  {model_name:22s} | {task:11s} | {lang:3s} | {metric_str}  ({entry['elapsed_s']}s)",
                    flush=True,
                )

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nALL DONE in {(time.time() - t0_all)/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
