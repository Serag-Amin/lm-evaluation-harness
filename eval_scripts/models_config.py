"""Shared model lists for baseline + mini-2×2 CPT evals."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download

BASELINE_MODELS = {
    "smolLM2_1.7B": "HuggingFaceTB/SmolLM2-1.7B",
    "gemma1b": "google/gemma-3-1b-pt",
    "OLMo_1B": "allenai/OLMo-2-0425-1B",
    "gemma12b": "google/gemma-3-12b-pt",
    "gemma4b": "google/gemma-3-4b-pt",
}

# Expanded OLMo ~1.5B: same layout as OLMo_1B for loglikelihood; gen is smaller.
BATCH_LL = {
    "smolLM2_1.7B": "16",
    "gemma1b": "16",
    "OLMo_1B": "16",
    "gemma12b": "4",
    "gemma4b": "8",
    "gemma_map_cpt": "16",
    "gemma_map_warmup_cpt": "16",
    "hewitt_cpt": "16",
    "hewitt_warmup_cpt": "16",
}

BATCH_LL_MMLU = {
    "smolLM2_1.7B": 8,
    "gemma1b": 4,
    "OLMo_1B": 8,
    "gemma12b": 2,
    "gemma4b": 4,
    "gemma_map_cpt": 8,
    "gemma_map_warmup_cpt": 8,
    "hewitt_cpt": 8,
    "hewitt_warmup_cpt": 8,
}

BATCH_PIQA_INCLUDE = {
    "smolLM2_1.7B": "32",
    "gemma1b": "32",
    "OLMo_1B": "32",
    "gemma12b": "8",
    "gemma4b": "16",
    "gemma_map_cpt": "32",
    "gemma_map_warmup_cpt": "32",
    "hewitt_cpt": "32",
    "hewitt_warmup_cpt": "32",
}

BATCH_INCLUDE = {
    **BATCH_PIQA_INCLUDE,
    "gemma12b": "4",
    "gemma4b": "8",
}

BATCH_MULTIBLIMP = {
    "smolLM2_1.7B": "64",
    "gemma1b": "64",
    "OLMo_1B": "64",
    "gemma12b": "8",
    "gemma4b": "16",
    "gemma_map_cpt": "64",
    "gemma_map_warmup_cpt": "64",
    "hewitt_cpt": "64",
    "hewitt_warmup_cpt": "64",
}

BATCH_FLORES = {
    "smolLM2_1.7B": "4",
    "gemma1b": "4",
    "OLMo_1B": "4",
    "gemma12b": "1",
    "gemma4b": "2",
    "gemma_map_cpt": "4",
    "gemma_map_warmup_cpt": "4",
    "hewitt_cpt": "4",
    "hewitt_warmup_cpt": "4",
}

_EMBED_INIT = Path("/workspace/ugrip-kd/research/results/embedding_init")

# alias -> (local_dir, hf_repo). Prefer local checkpoint-final; else download model-final.
_CPT_SPECS = {
    "gemma_map_cpt": (
        _EMBED_INIT / "gemma_mapping_byteify_cpt_seq1024" / "checkpoint-final",
        "SeragAmin/gemma_mapping_byteify_cpt_seq1024",
    ),
    "gemma_map_warmup_cpt": (
        _EMBED_INIT / "gemma_mapping_byteify_warmup_cpt_seq1024" / "checkpoint-final",
        "SeragAmin/gemma_mapping_byteify_warmup_cpt_seq1024",
    ),
    "hewitt_cpt": (
        _EMBED_INIT / "hewitt_multivariate_cpt_seq1024" / "checkpoint-final",
        "SeragAmin/hewitt_multivariate_cpt_seq1024",
    ),
    "hewitt_warmup_cpt": (
        _EMBED_INIT / "hewitt_multivariate_warmup_cpt_seq1024" / "checkpoint-final",
        "SeragAmin/hewitt_multivariate_warmup_cpt_seq1024",
    ),
}


def _has_weights(path: Path) -> bool:
    return path.is_dir() and (
        (path / "model.safetensors").exists()
        or (path / "pytorch_model.bin").exists()
        or any(path.glob("model-*.safetensors"))
    )


def ensure_cpt_models() -> dict[str, str]:
    """Return alias -> local pretrained path for the four mini-2×2 CPT finals."""
    token = None
    tok_path = Path("/workspace/huggingface/token")
    if tok_path.exists():
        token = tok_path.read_text().strip()

    out: dict[str, str] = {}
    for alias, (local, repo) in _CPT_SPECS.items():
        if _has_weights(local):
            out[alias] = str(local)
            print(f"CPT model {alias}: local {local}", flush=True)
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        print(f"CPT model {alias}: downloading {repo}/model-final -> {local}", flush=True)
        snapshot_download(
            repo_id=repo,
            allow_patterns=["model-final/*"],
            local_dir=str(local.parent),
            token=token,
        )
        downloaded = local.parent / "model-final"
        if downloaded.exists() and not local.exists():
            downloaded.rename(local)
        if not _has_weights(local):
            raise FileNotFoundError(f"missing weights after download: {local}")
        out[alias] = str(local)
        print(f"CPT model {alias}: ready at {local}", flush=True)
    return out


def all_models(*, include_cpt: bool = True) -> dict[str, str]:
    models = dict(BASELINE_MODELS)
    if include_cpt:
        models.update(ensure_cpt_models())
    return models


def cpt_models_only() -> dict[str, str]:
    return ensure_cpt_models()
