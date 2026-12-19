#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG=results_rest/eval_rest.log
mkdir -p results_rest
echo "==== rest evals start $(date -Is) ====" | tee -a "$LOG"

evict_hf_cache() {
  python - <<'PY'
import os
from pathlib import Path
root = Path("/workspace/huggingface")
n = 0
if root.exists():
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            if p.stat().st_size < 1_000_000:
                continue
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            n += 1
        except OSError:
            pass
print(f"evicted hf file cache ({n} files)", flush=True)
PY
}

# Smaller benches first; MMLU last (global_mmlu_full is huge).
# Run later (generation, not this pass):
#   eval_flores.py   # FLORES-200 eng↔amh/kaz/tam/tgl, prompts 1–3
#   eval_xlsum.py    # XL-Sum amharic/tamil/english, prompts 1–3
for script in eval_multiblimp.py eval_belebele.py eval_global_piqa.py eval_include.py eval_mmlu.py; do
  echo "==== $script $(date -Is) ====" | tee -a "$LOG"
  python "eval_scripts/$script" >> "$LOG" 2>&1
  echo "==== $script exit=$? $(date -Is) ====" | tee -a "$LOG"
  evict_hf_cache | tee -a "$LOG"
done

echo "==== rest evals finished $(date -Is) ====" | tee -a "$LOG"
