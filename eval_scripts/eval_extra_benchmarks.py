#!/usr/bin/env python3
"""Run additional out-of-the-box lm-eval benchmarks across the 5 core models:
  - XCOPA Tamil (xcopa_ta): 0-shot & 3-shot
  - Okapi ARC Tamil (arc_ta): 0-shot & 3-shot
  - AfriXNLI Amharic (afrixnli_en_direct_amh): 0-shot & 3-shot
  - MasakhaNEWS Amharic (masakhanews_amh_prompt_1): 0-shot & 3-shot
  - AfriSenti Amharic (afrisenti_amh_prompt_1): 0-shot & 3-shot
  - NTREX-128 Amharic & Tamil (both directions, prompt_1): 0-shot
"""

from __future__ import annotations

import gc
import os
import time
from glob import glob

os.environ["HF_HOME"] = "/workspace/huggingface"
os.environ["HF_DATASETS_CACHE"] = "/workspace/huggingface/datasets"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if os.path.exists("/workspace/huggingface/token"):
    os.environ["HF_TOKEN"] = open("/workspace/huggingface/token").read().strip()

import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.tasks import TaskManager

os.chdir("/workspace/lm-evaluation-harness")

MODELS = {
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "cpt_final": "/workspace/ugrip-kd/research/results/embedding_init/gemma_mapping_byteify_warmup_2e3_cpt_seq2048_flex_mixed_lang/checkpoint-final",
    "dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/cpt_matched_t1_bos/dynamic/checkpoint-final",
    "sft_cpt_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft/cpt_final/checkpoint-final",
    "sft_dyn_t1_bos_final": "/workspace/ugrip-kd/research/results/ctd_xtoken/sft_t1_bos/dyn_t1_bos_final/checkpoint-final",
}

MC_TASKS = [
    ("xcopa_ta", ["lm_eval/tasks/xcopa"], [0, 3], "32"),
    ("arc_ta", ["lm_eval/tasks/okapi/arc_multilingual"], [0, 3], "32"),
    ("afrixnli_en_direct_amh", ["lm_eval/tasks/afrixnli/anli prompt/en-direct"], [0, 3], "32"),
    ("masakhanews_amh_prompt_1", ["lm_eval/tasks/afrobench/masakhanews/prompt_1"], [0, 3], "16"),
    ("afrisenti_amh_prompt_1", ["lm_eval/tasks/afrobench/afrisenti/prompt_1"], [0, 3], "32"),
]

GEN_TASKS = [
    ("ntrex_amh_Ethi-eng_Latn_prompt_1", ["lm_eval/tasks/afrobench/ntrex/prompt_1/african-english"], [0], "16"),
    ("ntrex_eng_Latn-amh_Ethi_prompt_1", ["lm_eval/tasks/afrobench/ntrex/prompt_1/english-african"], [0], "16"),
    ("ntrex_tam_Taml-eng_Latn_prompt_1", ["lm_eval/tasks/afrobench/ntrex/prompt_1/african-english"], [0], "16"),
    ("ntrex_eng_Latn-tam_Taml_prompt_1", ["lm_eval/tasks/afrobench/ntrex/prompt_1/english-african"], [0], "16"),
]


def run_group(task_name: str, include_paths: list[str], shots: list[int], batch_size: str):
    for mname, mpath in MODELS.items():
        for k in shots:
            out_dir = f"results_extra/{task_name}/{mname}/{k}shot"
            os.makedirs(out_dir, exist_ok=True)
            if glob(f"{out_dir}/**/results_*.json", recursive=True):
                print(f"Skip (exists): {task_name} | {mname} | {k}-shot", flush=True)
                continue
            t0 = time.time()
            print(f"\n>>> Running {task_name} | {mname} | {k}-shot (bs={batch_size})", flush=True)
            try:
                tm = TaskManager(include_path=include_paths, include_defaults=False)
                tracker = EvaluationTracker(output_path=out_dir)
                res = simple_evaluate(
                    model="hf",
                    model_args=f"pretrained={mpath},dtype=bfloat16",
                    tasks=[task_name],
                    num_fewshot=k,
                    batch_size=batch_size,
                    device="cuda",
                    task_manager=tm,
                    evaluation_tracker=tracker,
                )
                tracker.save_results_aggregated(results=res, samples=res.get("samples"))
                print(f"<<< Done {task_name} | {mname} | {k}-shot in {time.time()-t0:.1f}s -> {res.get('results', {})}", flush=True)
            except Exception as e:
                print(f"!!! FAILED {task_name} | {mname} | {k}-shot: {type(e).__name__}: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


def main():
    print("==== Extra MC benchmarks ====", flush=True)
    for spec in MC_TASKS:
        run_group(*spec)
    print("==== Extra Generation benchmarks (NTREX-128) ====", flush=True)
    for spec in GEN_TASKS:
        run_group(*spec)
    print("==== ALL EXTRA BENCHMARKS COMPLETE ====", flush=True)


if __name__ == "__main__":
    main()
