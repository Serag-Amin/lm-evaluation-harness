import gc
import os
import sys
from glob import glob

# vLLM workers must spawn (not fork) once CUDA/torch has been imported.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.tasks import TaskManager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import setup_env
from models_config import all_models

PROMPTS = [1, 2, 3]
FLORES_LANGS = [
    "amh_Ethi",
    "kaz_Cyrl",
    "tam_Taml",
    "tgl_Latn",
]
# 5-shot dropped — too expensive for generate_until MT.
SHOTS = {
    "zeroshot": 0,
    "oneshot": 1,
    "fewshot_3": 3,
}

TASK_ROOTS = {
    n: [
        f"lm_eval/tasks/afrobench/flores/prompt_{n}/african-english",
        f"lm_eval/tasks/afrobench/flores/prompt_{n}/english-african",
    ]
    for n in PROMPTS
}

GPU_MEM = {
    "smolLM2_1.7B": 0.90,
    "gemma1b": 0.90,
    "OLMo_1B": 0.90,
    "gemma4b": 0.85,
    "gemma12b": 0.90,
    "gemma_map_cpt": 0.90,
    "gemma_map_warmup_cpt": 0.90,
    "hewitt_cpt": 0.90,
    "hewitt_warmup_cpt": 0.90,
}


def flores_tasks(prompt_num):
    mode = f"prompt_{prompt_num}"
    tasks = []
    for lang in FLORES_LANGS:
        tasks.append(f"flores_{lang}-eng_Latn_{mode}")
        tasks.append(f"flores_eng_Latn-{lang}_{mode}")
    return tasks


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg or "kv cache" in msg


def evaluate_vllm(
    *,
    model_name: str,
    model_path: str,
    tasks: list[str],
    include_path,
    output_path: str,
    num_fewshot,
    label: str,
):
    skip_marker = os.path.join(output_path, "SKIP_OOM.txt")
    if glob(f"{output_path}/**/results_*.json", recursive=True):
        print(f"Skip (exists): {label}", flush=True)
        return
    if os.path.exists(skip_marker):
        print(f"Skip (OOM): {label}", flush=True)
        return

    os.makedirs(output_path, exist_ok=True)
    mem = GPU_MEM.get(model_name, 0.90)
    mem_tries = [mem, max(0.5, mem - 0.15), 0.55]
    last_err = None
    for gpu_mem in mem_tries:
        print(f"\nEvaluating {label} | vllm gpu_mem={gpu_mem}", flush=True)
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tm = TaskManager(include_path=include_path, include_defaults=False)
            tracker = EvaluationTracker(output_path=output_path)
            model_args = (
                f"pretrained={model_path},"
                f"dtype=bfloat16,"
                f"trust_remote_code=True,"
                f"tensor_parallel_size=1,"
                f"gpu_memory_utilization={gpu_mem},"
                f"max_model_len=4096,"
                f"max_gen_toks=256,"
                f"seed=42"
            )
            kwargs = dict(
                model="vllm",
                model_args=model_args,
                tasks=tasks,
                task_manager=tm,
                batch_size="auto",
                log_samples=True,
                apply_chat_template=False,
                fewshot_as_multiturn=False,
                evaluation_tracker=tracker,
            )
            if num_fewshot is not None and num_fewshot > 0:
                kwargs["num_fewshot"] = num_fewshot
            results = simple_evaluate(**kwargs)
            if results is not None:
                samples = results.pop("samples", None)
                tracker.save_results_aggregated(results=results, samples=samples)
                if samples:
                    for task_name in results.get("configs", samples):
                        if task_name in samples:
                            tracker.save_results_samples(
                                task_name=task_name, samples=samples[task_name]
                            )
            print(f"Done: {label}", flush=True)
            return
        except Exception as exc:
            last_err = exc
            if not _is_oom(exc):
                raise
            print(f"OOM at gpu_mem={gpu_mem} for {label}: {exc}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    os.makedirs(output_path, exist_ok=True)
    with open(skip_marker, "w") as f:
        f.write(f"{label}\n{last_err}\n")
    print(f"Skip (OOM unrecoverable): {label}", flush=True)


def main():
    setup_env()
    models = all_models(include_cpt=True)
    for model_name, model_path in models.items():
        for shot_label, num_fewshot in SHOTS.items():
            for prompt_num in PROMPTS:
                tasks = flores_tasks(prompt_num)
                output_dir = f"results_flores/{model_name}/{shot_label}"
                os.makedirs(output_dir, exist_ok=True)
                output_path = f"{output_dir}/prompt_{prompt_num}"
                label = f"{model_name} | FLORES p{prompt_num} | {shot_label}"
                evaluate_vllm(
                    model_name=model_name,
                    model_path=model_path,
                    tasks=tasks,
                    include_path=TASK_ROOTS[prompt_num],
                    output_path=output_path,
                    num_fewshot=num_fewshot,
                    label=label,
                )


if __name__ == "__main__":
    main()
