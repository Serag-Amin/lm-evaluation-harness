"""Post-SFT suite on the repaired Peng const-α=0.9 SFT finals.

Result keys are ``sft_peng_t1_bos_*`` so this does not overwrite the collapsed
November ``results_*/sft_peng_*`` scores. An arm whose SFT final is absent is
skipped; the run fails if neither final exists.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import models_config

models_config.ensure_cpt_models = lambda: {}

import eval_cpt_suite as suite
import eval_flores as flores
from models_config import (
    BATCH_INCLUDE,
    BATCH_LL,
    BATCH_LL_MMLU,
    BATCH_MULTIBLIMP,
    BATCH_PIQA_INCLUDE,
)

SFT = "/workspace/ugrip-kd/research/results/ctd_xtoken/sft_t1_bos"

CANDIDATES = {
    "sft_peng_t1_bos_final": f"{SFT}/peng_t1_bos_final/checkpoint-final",
    "sft_peng_t1_bos_3000": f"{SFT}/peng_t1_bos_3000/checkpoint-final",
}

MODELS = {
    name: path
    for name, path in CANDIDATES.items()
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "model.safetensors"))
}

for table, template in (
    (BATCH_LL, "gemma_map_cpt"),
    (BATCH_LL_MMLU, "gemma_map_cpt"),
    (BATCH_PIQA_INCLUDE, "gemma_map_cpt"),
    (BATCH_INCLUDE, "gemma_map_cpt"),
    (BATCH_MULTIBLIMP, "gemma_map_cpt"),
):
    for name in MODELS:
        table[name] = table[template]

for name in MODELS:
    flores.GPU_MEM[name] = 0.90

suite.MODELS = MODELS


def run_flores():
    flores.setup_env()
    for model_name, model_path in MODELS.items():
        for shot_label, num_fewshot in flores.SHOTS.items():
            for prompt_num in flores.PROMPTS:
                output_dir = f"results_flores/{model_name}/{shot_label}"
                os.makedirs(output_dir, exist_ok=True)
                flores.evaluate_vllm(
                    model_name=model_name,
                    model_path=model_path,
                    tasks=flores.flores_tasks(prompt_num),
                    include_path=flores.TASK_ROOTS[prompt_num],
                    output_path=f"{output_dir}/prompt_{prompt_num}",
                    num_fewshot=num_fewshot,
                    label=f"{model_name} | FLORES p{prompt_num} | {shot_label}",
                )


if __name__ == "__main__":
    skipped = [name for name in CANDIDATES if name not in MODELS]
    if skipped:
        print("skipping SFT arms with no final: " + ", ".join(skipped), flush=True)
    if not MODELS:
        raise SystemExit("no Peng SFT finals to evaluate")
    print("==== t1-bos Peng SFT: MultiBLiMP ====", flush=True)
    suite.run_multiblimp()
    print("==== t1-bos Peng SFT: Belebele ====", flush=True)
    suite.run_belebele()
    print("==== t1-bos Peng SFT: Global PIQA ====", flush=True)
    suite.run_global_piqa()
    print("==== t1-bos Peng SFT: INCLUDE ====", flush=True)
    suite.run_include()
    print("==== t1-bos Peng SFT: SIB-200 ====", flush=True)
    suite.run_sib()
    print("==== t1-bos Peng SFT: MMLU ====", flush=True)
    suite.run_mmlu()
    print("==== t1-bos Peng SFT: FLORES ====", flush=True)
    run_flores()
    print("==== t1-bos Peng SFT finished ====", flush=True)
