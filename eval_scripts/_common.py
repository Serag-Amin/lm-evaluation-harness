import gc
import os
from glob import glob

import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.tasks import TaskManager


def setup_env():
    os.environ["HF_HOME"] = "/workspace/huggingface"
    os.environ["HF_DATASETS_CACHE"] = "/workspace/huggingface/datasets"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if os.path.exists("/workspace/huggingface/token"):
        os.environ["HF_TOKEN"] = open("/workspace/huggingface/token").read().strip()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def results_exist(output_path: str) -> bool:
    return bool(glob(f"{output_path}/**/results_*.json", recursive=True))


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg


def evaluate_safe(
    *,
    model_path: str,
    tasks: list[str],
    include_path,
    output_path: str,
    batch_size: str,
    num_fewshot,
    label: str,
):
    skip_marker = os.path.join(output_path, "SKIP_OOM.txt")
    if results_exist(output_path):
        print(f"Skip (exists): {label}", flush=True)
        return
    if os.path.exists(skip_marker):
        print(f"Skip (OOM): {label}", flush=True)
        return

    os.makedirs(output_path, exist_ok=True)
    batch = int(batch_size)
    last_err = None
    while batch >= 1:
        print(f"\nEvaluating {label} | batch={batch}", flush=True)
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tm = TaskManager(include_path=include_path, include_defaults=False)
            tracker = EvaluationTracker(output_path=output_path)
            kwargs = dict(
                model="hf",
                model_args=(
                    f"pretrained={model_path},dtype=bfloat16,"
                    "attn_implementation=sdpa,trust_remote_code=True"
                ),
                tasks=tasks,
                task_manager=tm,
                device="cuda:0",
                batch_size=str(batch),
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
            print(f"OOM at batch={batch} for {label}: {exc}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch = batch // 2
            if batch < 1:
                break
            print(f"Retry {label} at batch={batch}", flush=True)

    os.makedirs(output_path, exist_ok=True)
    with open(skip_marker, "w") as f:
        f.write(f"{label}\n{last_err}\n")
    print(f"Skip (OOM unrecoverable): {label}", flush=True)
