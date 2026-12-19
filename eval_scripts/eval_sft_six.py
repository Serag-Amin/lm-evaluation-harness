"""Same suite as the six CPT-matched evals, on the six SFT finals.

Model names are prefixed with ``sft_`` so this run does not overwrite
``results_*/cpt_final`` and the other pre-SFT scores.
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

SFT = "/workspace/ugrip-kd/research/results/ctd_xtoken/sft"
STARTS = (
    "cpt_final",
    "cpt_3000",
    "dynamic_final",
    "dynamic_3000",
    "peng_final",
    "peng_3000",
)
MODELS = {f"sft_{name}": f"{SFT}/{name}/checkpoint-final" for name in STARTS}

for table, template in (
    (BATCH_LL, "gemma_map_cpt"),
    (BATCH_LL_MMLU, "gemma_map_cpt"),
    (BATCH_PIQA_INCLUDE, "gemma_map_cpt"),
    (BATCH_INCLUDE, "gemma_map_cpt"),
    (BATCH_MULTIBLIMP, "gemma_map_cpt"),
):
    for name in MODELS:
        table[name] = table[template]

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
    missing = [f"{name} -> {path}" for name, path in MODELS.items() if not os.path.isdir(path)]
    if missing:
        raise SystemExit("missing checkpoints:\n" + "\n".join(missing))
    print("==== six SFT finals: MultiBLiMP ====", flush=True)
    suite.run_multiblimp()
    print("==== six SFT finals: Belebele ====", flush=True)
    suite.run_belebele()
    print("==== six SFT finals: Global PIQA ====", flush=True)
    suite.run_global_piqa()
    print("==== six SFT finals: INCLUDE ====", flush=True)
    suite.run_include()
    print("==== six SFT finals: SIB-200 ====", flush=True)
    suite.run_sib()
    print("==== six SFT finals: MMLU ====", flush=True)
    suite.run_mmlu()
    print("==== six SFT finals: FLORES ====", flush=True)
    run_flores()
    print("==== six SFT finals finished ====", flush=True)
