"""Pre-SFT suite on the repaired X-Token Dynamic (t1 + BOS, no-renorm) checkpoints.

New result keys so this does not overwrite the broken-run
``results_*/dynamic_final`` and ``results_*/dynamic_3000``. CPT and Peng are
not in this list: CPT is already scored; Peng is not trained yet.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import models_config

# eval_cpt_suite calls cpt_models_only() at import, which would download the
# four mini CPT finals. Those are not part of this run.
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

ROOT = "/workspace/ugrip-kd/research/results"
DYN = f"{ROOT}/ctd_xtoken/cpt_matched_t1_bos/dynamic"

MODELS = {
    "dyn_t1_bos_final": f"{DYN}/checkpoint-final",
    "dyn_t1_bos_3000": f"{DYN}/checkpoint-3000",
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
    missing = [f"{name} -> {path}" for name, path in MODELS.items() if not os.path.isdir(path)]
    if missing:
        raise SystemExit("missing checkpoints:\n" + "\n".join(missing))
    print("==== t1-bos Dynamic: MultiBLiMP ====", flush=True)
    suite.run_multiblimp()
    print("==== t1-bos Dynamic: Belebele ====", flush=True)
    suite.run_belebele()
    print("==== t1-bos Dynamic: Global PIQA ====", flush=True)
    suite.run_global_piqa()
    print("==== t1-bos Dynamic: INCLUDE ====", flush=True)
    suite.run_include()
    print("==== t1-bos Dynamic: SIB-200 ====", flush=True)
    suite.run_sib()
    print("==== t1-bos Dynamic: MMLU ====", flush=True)
    suite.run_mmlu()
    print("==== t1-bos Dynamic: FLORES ====", flush=True)
    run_flores()
    print("==== t1-bos Dynamic finished ====", flush=True)
