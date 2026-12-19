import os
from glob import glob

import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.tasks import TaskManager

os.environ["HF_HOME"] = "/workspace/huggingface"
os.environ["HF_DATASETS_CACHE"] = "/workspace/huggingface/datasets"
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

BATCH = {
    "smolLM2_1.7B": "32",
    "gemma1b": "32",
    "OLMo_1B": "32",
    "gemma12b": "8",
    "gemma4b": "16",
}

TASKS = [
    "global_piqa_nonparallel_cloze_eng_latn",
    "global_piqa_nonparallel_cloze_kaz_cyrl",
    "global_piqa_nonparallel_cloze_tam_taml",
    "global_piqa_nonparallel_cloze_tgl_latn",
    "global_piqa_nonparallel_cloze_amh_ethi",
]
SHOTS = {
    "zeroshot": 0,
    "oneshot": 1,
    "fewshot_3": 3,
    "fewshot_5": 5,
}


def _is_oom(exc):
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


for model_name, model_path in MODELS.items():
    for shot_label, num_fewshot in SHOTS.items():
        output_dir = f"results_global_piqa/{model_name}/{shot_label}"
        os.makedirs(output_dir, exist_ok=True)
        if glob(f"{output_dir}/**/results_*.json", recursive=True):
            print(f"Skip (exists): {model_name} | Global PIQA | Shots: {shot_label}", flush=True)
            continue
        print(f"\nEvaluating {model_name} | Global PIQA | Shots: {shot_label}", flush=True)
        batches = [BATCH[model_name], str(max(1, int(BATCH[model_name]) // 2))]
        for attempt, batch_size in enumerate(batches):
            try:
                tm = TaskManager(include_path="lm_eval/tasks/global_piqa/nonparallel_cloze", include_defaults=False)
                tracker = EvaluationTracker(output_path=output_dir)
                results = simple_evaluate(
                    model="hf",
                    model_args=f"pretrained={model_path},dtype=bfloat16,attn_implementation=sdpa,trust_remote_code=True",
                    tasks=TASKS,
                    task_manager=tm,
                    device="cuda:0",
                    batch_size=batch_size,
                    num_fewshot=num_fewshot if num_fewshot > 0 else None,
                    log_samples=True,
                    apply_chat_template=False,
                    fewshot_as_multiturn=False,
                    evaluation_tracker=tracker,
                )
                if results is not None:
                    samples = results.pop("samples", None)
                    tracker.save_results_aggregated(results=results, samples=samples)
                    if samples:
                        for task_name in results.get("configs", samples):
                            if task_name in samples:
                                tracker.save_results_samples(task_name=task_name, samples=samples[task_name])
                print(f"Done: {model_name} | Global PIQA | Shots: {shot_label}", flush=True)
                break
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                print(f"OOM batch={batch_size}: {model_name} | Global PIQA | Shots: {shot_label}", flush=True)
                torch.cuda.empty_cache()
                if attempt + 1 >= len(batches):
                    print(f"Skip (OOM): {model_name} | Global PIQA | Shots: {shot_label}", flush=True)
