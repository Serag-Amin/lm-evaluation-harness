import os
from glob import glob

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

# A40 46GB. Eager attn OOMed at 64 on 1-shot; sdpa + smaller batches for few-shot length.
BATCH = {
    "smolLM2_1.7B": "16",
    "gemma1b": "16",
    "OLMo_1B": "16",
    "gemma12b": "4",
    "gemma4b": "8",
}

PROMPTS = [1, 2, 3, 4, 5]
LANG_CODES = ["eng", "kaz", "tam", "tgl", "amh"]
SHOTS = {
    "zeroshot": 0,
    "oneshot": 1,
    "fewshot_3": 3,
    "fewshot_5": 5,
}

# Load only this prompt folder, not the full harness task tree (avoids 15min registry scan)
TASK_ROOTS = {
    n: f"lm_eval/tasks/afrobench/sib/prompt_{n}" for n in PROMPTS
}

for model_name, model_path in MODELS.items():
    for shot_label, num_fewshot in SHOTS.items():
        for prompt_num in PROMPTS:
            tasks = [f"sib_{lang}_prompt_{prompt_num}" for lang in LANG_CODES]
            output_dir = f"results_sib200/{model_name}/{shot_label}"
            os.makedirs(output_dir, exist_ok=True)
            output_path = f"{output_dir}/prompt_{prompt_num}"
            if glob(f"{output_path}/**/results_*.json", recursive=True):
                print(f"Skip (exists): {model_name} | Prompt {prompt_num} | Shots: {shot_label}", flush=True)
                continue
            print(f"\nEvaluating {model_name} | Prompt {prompt_num} | Shots: {shot_label}", flush=True)
            tm = TaskManager(include_path=TASK_ROOTS[prompt_num], include_defaults=False)
            tracker = EvaluationTracker(output_path=output_path)
            results = simple_evaluate(
                model="hf",
                model_args=f"pretrained={model_path},dtype=bfloat16,attn_implementation=sdpa,trust_remote_code=True",
                tasks=tasks,
                task_manager=tm,
                device="cuda:0",
                batch_size=BATCH[model_name],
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
            print(f"Done: {model_name} | Prompt {prompt_num} | Shots: {shot_label}", flush=True)
