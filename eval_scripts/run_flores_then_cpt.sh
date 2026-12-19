#!/usr/bin/env bash
# FLORES (baselines + CPT finals, both directions) then LL suite for CPT only.
# XL-Sum intentionally not run.
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME=/workspace/huggingface
export HF_DATASETS_CACHE=/workspace/huggingface/datasets
# flashinfer JIT needs ninja from the venv
export PATH="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin:${PATH}"
if [[ -f /workspace/huggingface/token ]]; then
  export HF_TOKEN="$(tr -d '[:space:]' </workspace/huggingface/token)"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

PY=/workspace/lm-evaluation-harness/.venv/bin/python
LOG=results_rest/flores_then_cpt.log
mkdir -p results_rest results_flores

echo "==== flores_then_cpt start $(date -Is) ====" | tee -a "$LOG"

echo "==== eval_flores.py $(date -Is) ====" | tee -a "$LOG"
"$PY" eval_scripts/eval_flores.py >>"$LOG" 2>&1
echo "==== eval_flores.py exit=$? $(date -Is) ====" | tee -a "$LOG"

echo "==== eval_cpt_suite.py $(date -Is) ====" | tee -a "$LOG"
"$PY" eval_scripts/eval_cpt_suite.py >>"$LOG" 2>&1
echo "==== eval_cpt_suite.py exit=$? $(date -Is) ====" | tee -a "$LOG"

echo "==== flores_then_cpt finished $(date -Is) ====" | tee -a "$LOG"
