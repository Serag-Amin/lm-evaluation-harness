"""Loglikelihood suite for the four mini-2×2 CPT finals (skip FLORES; that is separate)."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
from glob import glob
from pathlib import Path

import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import evaluate_safe, setup_env
from models_config import (
    BATCH_INCLUDE,
    BATCH_LL,
    BATCH_LL_MMLU,
    BATCH_MULTIBLIMP,
    BATCH_PIQA_INCLUDE,
    cpt_models_only,
)

setup_env()
MODELS = cpt_models_only()

SHOTS = {
    "zeroshot": 0,
    "oneshot": 1,
    "fewshot_3": 3,
    "fewshot_5": 5,
}


def _is_oom(exc):
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg


def _malloc_trim():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def run_sib():
    prompts = [1, 2, 3, 4, 5]
    langs = ["eng", "kaz", "tam", "tgl", "amh"]
    for model_name, model_path in MODELS.items():
        for shot_label, num_fewshot in SHOTS.items():
            for prompt_num in prompts:
                tasks = [f"sib_{lang}_prompt_{prompt_num}" for lang in langs]
                output_path = f"results_sib200/{model_name}/{shot_label}/prompt_{prompt_num}"
                evaluate_safe(
                    model_path=model_path,
                    tasks=tasks,
                    include_path=f"lm_eval/tasks/afrobench/sib/prompt_{prompt_num}",
                    output_path=output_path,
                    batch_size=BATCH_LL[model_name],
                    num_fewshot=num_fewshot,
                    label=f"{model_name} | SIB p{prompt_num} | {shot_label}",
                )


def run_multiblimp():
    tasks = ["multiblimp_eng", "multiblimp_kaz", "multiblimp_tam", "multiblimp_amh"]
    for model_name, model_path in MODELS.items():
        evaluate_safe(
            model_path=model_path,
            tasks=tasks,
            include_path="lm_eval/tasks/multiblimp",
            output_path=f"results_multiblimp/{model_name}/zeroshot",
            batch_size=BATCH_MULTIBLIMP[model_name],
            num_fewshot=0,
            label=f"{model_name} | MultiBLiMP | zeroshot",
        )


def run_belebele():
    tasks = [
        "belebele_eng_Latn",
        "belebele_kaz_Cyrl",
        "belebele_tam_Taml",
        "belebele_tgl_Latn",
        "belebele_amh_Ethi",
    ]
    for model_name, model_path in MODELS.items():
        for shot_label, num_fewshot in SHOTS.items():
            evaluate_safe(
                model_path=model_path,
                tasks=tasks,
                include_path="lm_eval/tasks/belebele",
                output_path=f"results_belebele/{model_name}/{shot_label}",
                batch_size=BATCH_LL[model_name],
                num_fewshot=num_fewshot,
                label=f"{model_name} | Belebele | {shot_label}",
            )


def run_global_piqa():
    tasks = [
        "global_piqa_nonparallel_cloze_eng_latn",
        "global_piqa_nonparallel_cloze_kaz_cyrl",
        "global_piqa_nonparallel_cloze_tam_taml",
        "global_piqa_nonparallel_cloze_tgl_latn",
        "global_piqa_nonparallel_cloze_amh_ethi",
    ]
    for model_name, model_path in MODELS.items():
        for shot_label, num_fewshot in SHOTS.items():
            evaluate_safe(
                model_path=model_path,
                tasks=tasks,
                include_path="lm_eval/tasks/global_piqa/nonparallel_cloze",
                output_path=f"results_global_piqa/{model_name}/{shot_label}",
                batch_size=BATCH_PIQA_INCLUDE[model_name],
                num_fewshot=num_fewshot,
                label=f"{model_name} | Global PIQA | {shot_label}",
            )


def run_include():
    tasks = [
        "include_base_44_kazakh",
        "include_base_44_tamil",
        "include_base_44_tagalog",
    ]
    include_path = [
        "lm_eval/tasks/include/default/Kazakh",
        "lm_eval/tasks/include/default/Tamil",
        "lm_eval/tasks/include/default/Tagalog",
    ]
    for model_name, model_path in MODELS.items():
        for shot_label, num_fewshot in SHOTS.items():
            evaluate_safe(
                model_path=model_path,
                tasks=tasks,
                include_path=include_path,
                output_path=f"results_include/{model_name}/{shot_label}",
                batch_size=BATCH_INCLUDE[model_name],
                num_fewshot=num_fewshot,
                label=f"{model_name} | INCLUDE | {shot_label}",
            )


def run_mmlu():
    """Per-task MMLU with no sample logging (same recipe as eval_mmlu.py)."""
    tasks = ["m_mmlu_en", "global_mmlu_full_am", "global_mmlu_full_fil", "m_mmlu_ta"]
    include_path = [
        "lm_eval/tasks/okapi/mmlu_multilingual",
        "lm_eval/tasks/global_mmlu/full/am",
        "lm_eval/tasks/global_mmlu/full/fil",
    ]

    def done(output_dir, task):
        if os.path.exists(f"{output_dir}/{task}.done"):
            return True
        return bool(glob(f"{output_dir}/**/samples_{task}_*.jsonl", recursive=True)) or bool(
            glob(f"{output_dir}/**/results_*.json", recursive=True)
            and any(
                task in Path(p).read_text(errors="ignore")
                for p in Path(output_dir).rglob("results_*.json")
            )
        )

    for model_name, model_path in MODELS.items():
        pending = []
        for shot_label, num_fewshot in SHOTS.items():
            output_dir = f"results_mmlu/{model_name}/{shot_label}"
            os.makedirs(output_dir, exist_ok=True)
            for task in tasks:
                # Prefer .done; also skip if results json already lists the task.
                results_files = list(Path(output_dir).rglob("results_*.json"))
                have_task = False
                if os.path.exists(f"{output_dir}/{task}.done"):
                    have_task = True
                else:
                    import json

                    for rf in results_files:
                        try:
                            if task in (json.loads(rf.read_text()).get("results") or {}):
                                have_task = True
                                Path(f"{output_dir}/{task}.done").write_text("ok\n")
                                break
                        except Exception:
                            pass
                if have_task:
                    print(f"Skip (exists): {model_name} | {task} | {shot_label}", flush=True)
                else:
                    pending.append((shot_label, num_fewshot, task, output_dir))
        if not pending:
            continue

        lm = None
        try:
            for shot_label, num_fewshot, task, output_dir in pending:
                print(f"\nEvaluating {model_name} | {task} | {shot_label}", flush=True)
                batch = BATCH_LL_MMLU[model_name]
                if num_fewshot >= 5:
                    batch = max(1, batch // 2)
                finished = False
                while batch >= 1:
                    try:
                        if lm is None:
                            print(f"Loading {model_path} batch={batch}", flush=True)
                            lm = HFLM(
                                pretrained=model_path,
                                dtype="bfloat16",
                                attn_implementation="sdpa",
                                trust_remote_code=True,
                                device="cuda:0",
                                batch_size=batch,
                                max_cpu_memory="4GiB",
                            )
                        lm.batch_size_per_gpu = batch
                        tm = TaskManager(include_path=include_path, include_defaults=False)
                        tracker = EvaluationTracker(output_path=output_dir)
                        results = simple_evaluate(
                            model=lm,
                            tasks=[task],
                            task_manager=tm,
                            device="cuda:0",
                            batch_size=str(batch),
                            num_fewshot=num_fewshot if num_fewshot > 0 else None,
                            log_samples=False,
                            bootstrap_iters=0,
                            apply_chat_template=False,
                            fewshot_as_multiturn=False,
                            evaluation_tracker=tracker,
                        )
                        if results is not None:
                            results.pop("samples", None)
                            tracker.save_results_aggregated(results=results, samples=None)
                            del results
                        Path(f"{output_dir}/{task}.done").write_text("ok\n")
                        print(
                            f"Done: {model_name} | {task} | {shot_label} | batch={batch}",
                            flush=True,
                        )
                        finished = True
                        break
                    except Exception as exc:
                        if not _is_oom(exc):
                            raise
                        print(
                            f"OOM batch={batch}: {model_name} | {task} | {shot_label}",
                            flush=True,
                        )
                        _malloc_trim()
                        batch = batch // 2
                if not finished:
                    print(f"Skip (OOM): {model_name} | {task} | {shot_label}", flush=True)
                _malloc_trim()
        finally:
            if lm is not None:
                try:
                    del lm.model
                except Exception:
                    pass
                del lm
                _malloc_trim()


if __name__ == "__main__":
    print("==== CPT suite: MultiBLiMP ====", flush=True)
    run_multiblimp()
    print("==== CPT suite: Belebele ====", flush=True)
    run_belebele()
    print("==== CPT suite: Global PIQA ====", flush=True)
    run_global_piqa()
    print("==== CPT suite: INCLUDE ====", flush=True)
    run_include()
    print("==== CPT suite: SIB-200 ====", flush=True)
    run_sib()
    print("==== CPT suite: MMLU ====", flush=True)
    run_mmlu()
    print("==== CPT suite finished ====", flush=True)
