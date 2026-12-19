"""Rescore FLORES results: replace chrF (word_order=0) with chrF++ (word_order=2).

Uses saved samples_*.jsonl (ref/pred pairs in the per-sample ``chrf`` field).
Does not regenerate model outputs. Updates results_*.json in place and writes
a sidecar ``.chrf_was_pp`` marker next to each updated results file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import sacrebleu

ROOTS = [
    Path("results_flores"),
    Path("results_flores_egy_temp"),
]


def _pairs_from_samples(samples_path: Path) -> list[tuple[str, str]]:
    pairs = []
    with samples_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            item = row.get("chrf")
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                ref, pred = item[0], item[1]
            else:
                ref = row.get("target")
                pred = row.get("filtered_resps")
                if isinstance(pred, list):
                    pred = pred[0] if pred else ""
            if ref is None or pred is None:
                continue
            pairs.append((str(ref), str(pred)))
    return pairs


def _corpus_chrfpp(pairs: list[tuple[str, str]]) -> float:
    # Match lm_eval _sacreformat + corpus_chrf(word_order=2)
    preds = [p[1] for p in pairs]
    ref_streams = list(zip(*[[p[0]] for p in pairs]))
    refs_fmt = [list(stream) for stream in ref_streams]
    return float(sacrebleu.corpus_chrf(preds, refs_fmt, word_order=2).score)


def _match_samples(results_path: Path, task: str) -> Path | None:
    parent = results_path.parent
    # samples_{task}_{timestamp}.jsonl
    cands = sorted(parent.glob(f"samples_{task}_*.jsonl"))
    if cands:
        return cands[-1]
    # fallback: any samples for this task
    cands = sorted(parent.glob(f"samples_{task}*.jsonl"))
    return cands[-1] if cands else None


def rescore_results_file(results_path: Path) -> int:
    marker = results_path.with_suffix(results_path.suffix + ".chrf_was_pp")
    if marker.exists():
        return 0
    data = json.loads(results_path.read_text())
    results = data.get("results") or {}
    updated = 0
    for task, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        key = None
        for k in metrics:
            if k.startswith("chrf") and "stderr" not in k:
                key = k
                break
        if key is None:
            continue
        samples = _match_samples(results_path, task)
        if samples is None:
            print(f"WARN: no samples for {results_path} task={task}", flush=True)
            continue
        pairs = _pairs_from_samples(samples)
        if not pairs:
            print(f"WARN: empty pairs {samples}", flush=True)
            continue
        old = metrics[key]
        new = _corpus_chrfpp(pairs)
        metrics[key] = new
        # stderr was for old metric; drop rather than misreport
        stderr_key = key.replace("chrf", "chrf_stderr") if "chrf_stderr" not in key else None
        # actual key is like chrf_stderr,none
        for sk in list(metrics):
            if "chrf" in sk and "stderr" in sk:
                metrics[sk] = None
        print(
            f"{results_path.parent.parent.parent.name}/{results_path.parent.parent.name}/"
            f"{results_path.parent.name} | {task}: chrf {old:.4f} -> chrF++ {new:.4f} (n={len(pairs)})",
            flush=True,
        )
        updated += 1
    if updated:
        results_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        marker.write_text("chrf rescored with sacrebleu word_order=2 (chrF++)\n")
    return updated


def main():
    root = Path(__file__).resolve().parents[1]
    os_chdir = root
    import os

    os.chdir(os_chdir)
    total_files = 0
    total_tasks = 0
    for base in ROOTS:
        if not base.exists():
            continue
        for results_path in sorted(base.rglob("results_*.json")):
            if results_path.name.endswith(".chrf_was_pp"):
                continue
            total_files += 1
            total_tasks += rescore_results_file(results_path)
    print(f"==== done files_seen={total_files} tasks_updated={total_tasks} ====", flush=True)


if __name__ == "__main__":
    main()
