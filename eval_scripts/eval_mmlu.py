import ctypes
import gc
import os
from glob import glob
from pathlib import Path

import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

os.environ["HF_HOME"] = "/workspace/huggingface"
os.environ["HF_DATASETS_CACHE"] = "/workspace/huggingface/datasets"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if os.path.exists("/workspace/huggingface/token"):
    os.environ["HF_TOKEN"] = open("/workspace/huggingface/token").read().strip()

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS = {
    "smolLM2_1.7B": "HuggingFaceTB/SmolLM2-1.7B",
    #"curriculum_perplexity": "Research-colab/curr_final",
    #"random_distil": "Research-colab/Random_final_model",
    #"curriculum_CTPT": "Research-colab/Curr_CTPT_final_model",
    #"random_CTPT": "Research-colab/Random_CTPT_final_model",
    #"embed_CTPT": "Research-colab/Curr_CTPT_embeddings_final_model",
    "gemma1b": "google/gemma-3-1b-pt",
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "gemma12b": "google/gemma-3-12b-pt",
    "gemma4b": "google/gemma-3-4b-pt",
}

# Conservative starts. 5-shot global_mmlu CUDA-OOMed at 16/8 (1B) and 4 (12B).
BATCH = {
    "smolLM2_1.7B": 8,
    "gemma1b": 4,
    "OLMo_1B": 8,
    "gemma12b": 2,
    "gemma4b": 4,
}

TASKS = ["m_mmlu_en", "global_mmlu_full_am", "global_mmlu_full_fil", "m_mmlu_ta"]
SHOTS = {
    "zeroshot": 0,
    "oneshot": 1,
    "fewshot_3": 3,
    "fewshot_5": 5,
}

INCLUDE_PATH = [
    "lm_eval/tasks/okapi/mmlu_multilingual",
    "lm_eval/tasks/global_mmlu/full/am",
    "lm_eval/tasks/global_mmlu/full/fil",
]


def _is_oom(exc):
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg


def _done(output_dir, task):
    if os.path.exists(f"{output_dir}/{task}.done"):
        return True
    return bool(glob(f"{output_dir}/**/samples_{task}_*.jsonl", recursive=True))


def _cgroup_gb():
    for path in (
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory.current",
    ):
        try:
            return int(Path(path).read_text().strip()) / (1024**3)
        except OSError:
            continue
    return None


def _malloc_trim():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def evict_model_files(model_path: str):
    """Drop page cache for this model's shards only.

    Do not walk the whole Hub: opening every safetensor on this filesystem
    pulls ~50GiB into the 51GiB cgroup and the pod OOM-kills.
    """
    slug = "models--" + model_path.replace("/", "--")
    roots = [
        Path("/workspace/huggingface/hub") / slug,
        Path("/workspace/huggingface") / slug,
    ]
    n = 0
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
                if st.st_size < 1_000_000 or st.st_ino in seen:
                    continue
                seen.add(st.st_ino)
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                n += 1
            except OSError:
                continue
    print(f"evicted {n} shards for {model_path}", flush=True)


def _start_batch(model_name, num_fewshot):
    batch = BATCH[model_name]
    if num_fewshot >= 5:
        batch = max(1, batch // 2)
    return batch


def _load_lm(model_path, batch_size):
    print(f"Loading model {model_path} (batch={batch_size})", flush=True)
    lm = HFLM(
        pretrained=model_path,
        dtype="bfloat16",
        attn_implementation="sdpa",
        trust_remote_code=True,
        device="cuda:0",
        batch_size=batch_size,
        max_cpu_memory="4GiB",
    )
    evict_model_files(model_path)
    used = _cgroup_gb()
    if used is not None:
        print(f"cgroup RSS+cache {used:.1f} GiB after load", flush=True)
    return lm


def _release_lm(lm, model_path: str | None = None):
    if lm is None:
        return
    try:
        del lm.model
    except Exception:
        pass
    del lm
    _malloc_trim()
    if model_path:
        evict_model_files(model_path)


for model_name, model_path in MODELS.items():
    pending = []
    for shot_label, num_fewshot in SHOTS.items():
        output_dir = f"results_mmlu/{model_name}/{shot_label}"
        os.makedirs(output_dir, exist_ok=True)
        for task in TASKS:
            if _done(output_dir, task):
                print(f"Skip (exists): {model_name} | {task} | {shot_label}", flush=True)
            else:
                pending.append((shot_label, num_fewshot, task, output_dir))
    if not pending:
        continue

    lm = None
    try:
        for shot_label, num_fewshot, task, output_dir in pending:
            print(f"\nEvaluating {model_name} | {task} | Shots: {shot_label}", flush=True)
            batch = _start_batch(model_name, num_fewshot)
            finished = False
            while batch >= 1:
                try:
                    if lm is None:
                        lm = _load_lm(model_path, batch)
                    lm.batch_size_per_gpu = batch
                    tm = TaskManager(include_path=INCLUDE_PATH, include_defaults=False)
                    tracker = EvaluationTracker(output_path=output_dir)
                    # log_samples=False: 14k 5-shot docs in RAM + 12B page cache
                    # blew the 51GiB cgroup (pod OOM kill, no traceback).
                    # bootstrap_iters=0 skips the default 100k stderr bootstrap.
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
                    print(f"Done: {model_name} | {task} | {shot_label} | batch={batch}", flush=True)
                    used = _cgroup_gb()
                    if used is not None:
                        print(f"cgroup RSS+cache {used:.1f} GiB", flush=True)
                    finished = True
                    break
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    print(f"OOM batch={batch}: {model_name} | {task} | {shot_label}", flush=True)
                    _malloc_trim()
                    batch = batch // 2
                    if batch >= 1:
                        print(f"Retry {model_name} | {task} | {shot_label} at batch={batch}", flush=True)
            if not finished:
                print(f"Skip (OOM): {model_name} | {task} | {shot_label}", flush=True)
            _malloc_trim()
    finally:
        _release_lm(lm, model_path)
        lm = None
