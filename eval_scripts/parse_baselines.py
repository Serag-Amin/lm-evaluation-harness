#!/usr/bin/env python3
"""Parse harness baseline + mini-2×2 CPT JSONs to tidy CSVs and paper-style figures."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path("/workspace/lm-evaluation-harness")
OUT = Path("/workspace/ugrip-kd/research/results/baselines")

# Fair 2×2 comparison: OLMo-2-1B baseline + four mini-2×2 CPT finals.
# (Full 5-baseline set still parseable via ALL_MODELS if needed.)
ALL_MODELS = [
    "gemma1b",
    "OLMo_1B",
    "smolLM2_1.7B",
    "gemma4b",
    "gemma12b",
    "gemma_map_cpt",
    "gemma_map_warmup_cpt",
    "hewitt_cpt",
    "hewitt_warmup_cpt",
]
MODELS = [
    "OLMo_1B",
    "gemma_map_cpt",
    "gemma_map_warmup_cpt",
    "hewitt_cpt",
    "hewitt_warmup_cpt",
]
MODEL_LABEL = {
    "gemma1b": "Gemma-3-1B",
    "OLMo_1B": "OLMo-2-1B",
    "smolLM2_1.7B": "SmolLM2-1.7B",
    "gemma4b": "Gemma-3-4B",
    "gemma12b": "Gemma-3-12B",
    "gemma_map_cpt": "Map CPT",
    "gemma_map_warmup_cpt": "Map+warm CPT",
    "hewitt_cpt": "Hewitt CPT",
    "hewitt_warmup_cpt": "Hewitt+warm CPT",
}
MODEL_COLOR = {
    "gemma1b": "#8dd3c7",
    "OLMo_1B": "#d95f02",
    "smolLM2_1.7B": "#7570b3",
    "gemma4b": "#1b9e77",
    "gemma12b": "#1f4e79",
    "gemma_map_cpt": "#e7298a",
    "gemma_map_warmup_cpt": "#f781bf",
    "hewitt_cpt": "#66a61e",
    "hewitt_warmup_cpt": "#a6d854",
}

SHOT_DIR = {"zeroshot": 0, "oneshot": 1, "fewshot_3": 3, "fewshot_5": 5}
SHOTS_PLOT = (0, 3, 5)
SHOTS_FLORES = (0, 1, 3)
LANG_ORDER = ["eng", "kaz", "tam", "tgl", "amh"]
LANG_LABEL = {
    "eng": "English",
    "kaz": "Kazakh",
    "tam": "Tamil",
    "tgl": "Tagalog",
    "amh": "Amharic",
    "fil": "Filipino",
}
FLORES_LANG_ORDER = ["amh", "kaz", "tam", "tgl"]
TASK_KIND = {
    "sib200": "SIB-200  ·  7-way topic classification  ·  weighted F1",
    "belebele": "Belebele  ·  4-way reading comprehension",
    "global_piqa": "Global PIQA  ·  2-way physical/cultural commonsense (cloze)",
    "include": "INCLUDE  ·  4-way regional knowledge exam",
    "multiblimp": "MultiBLiMP  ·  grammatical minimal pairs (2-way, 0-shot)",
    "mmlu": "MMLU  ·  4-way academic knowledge  ·  group accuracy",
    "flores": "FLORES-200  ·  eng ↔ {amh,kaz,tam,tgl}  ·  chrF++ (mean over directions)",
}

TASK_LANG = {
    "sib_eng_prompt_1": ("eng", 1),
    "sib_kaz_prompt_1": ("kaz", 1),
    "sib_tam_prompt_1": ("tam", 1),
    "sib_tgl_prompt_1": ("tgl", 1),
    "sib_amh_prompt_1": ("amh", 1),
    "sib_eng_prompt_2": ("eng", 2),
    "sib_kaz_prompt_2": ("kaz", 2),
    "sib_tam_prompt_2": ("tam", 2),
    "sib_tgl_prompt_2": ("tgl", 2),
    "sib_amh_prompt_2": ("amh", 2),
    "sib_eng_prompt_3": ("eng", 3),
    "sib_kaz_prompt_3": ("kaz", 3),
    "sib_tam_prompt_3": ("tam", 3),
    "sib_tgl_prompt_3": ("tgl", 3),
    "sib_amh_prompt_3": ("amh", 3),
    "sib_eng_prompt_4": ("eng", 4),
    "sib_kaz_prompt_4": ("kaz", 4),
    "sib_tam_prompt_4": ("tam", 4),
    "sib_tgl_prompt_4": ("tgl", 4),
    "sib_amh_prompt_4": ("amh", 4),
    "sib_eng_prompt_5": ("eng", 5),
    "sib_kaz_prompt_5": ("kaz", 5),
    "sib_tam_prompt_5": ("tam", 5),
    "sib_tgl_prompt_5": ("tgl", 5),
    "sib_amh_prompt_5": ("amh", 5),
    "belebele_eng_Latn": ("eng", None),
    "belebele_kaz_Cyrl": ("kaz", None),
    "belebele_tam_Taml": ("tam", None),
    "belebele_tgl_Latn": ("tgl", None),
    "belebele_amh_Ethi": ("amh", None),
    "global_piqa_nonparallel_cloze_eng_latn": ("eng", None),
    "global_piqa_nonparallel_cloze_kaz_cyrl": ("kaz", None),
    "global_piqa_nonparallel_cloze_tam_taml": ("tam", None),
    "global_piqa_nonparallel_cloze_tgl_latn": ("tgl", None),
    "global_piqa_nonparallel_cloze_amh_ethi": ("amh", None),
    "include_base_44_kazakh": ("kaz", None),
    "include_base_44_tamil": ("tam", None),
    "include_base_44_tagalog": ("tgl", None),
    "multiblimp_eng": ("eng", None),
    "multiblimp_kaz": ("kaz", None),
    "multiblimp_tam": ("tam", None),
    "multiblimp_amh": ("amh", None),
    "m_mmlu_en": ("eng", None),
    "global_mmlu_full_am": ("amh", None),
    "global_mmlu_full_fil": ("fil", None),
    "m_mmlu_ta": ("tam", None),
}

KEEP_TASKS = set(TASK_LANG)
FLORES_RE = re.compile(
    r"^flores_(?:(?P<a>[a-z]{3})_[A-Za-z]+-eng_Latn|eng_Latn-(?P<b>[a-z]{3})_[A-Za-z]+)_prompt_(?P<p>\d+)$"
)

PRIMARY_METRIC = {
    "sib200": "f1",
    "belebele": "acc",
    "global_piqa": "acc",
    "include": "acc",
    "multiblimp": "acc",
    "mmlu": "acc",
    "flores": "chrf",  # rescored to chrF++ (word_order=2)
}
METRIC_LABEL = {
    "f1": "Weighted F1",
    "acc": "Accuracy",
    "acc_norm": "Length-norm. acc",
    "chrf": "chrF++",
    "bleu": "SacreBLEU",
}


def _num(v):
    if v is None or v == "N/A":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _metric_pairs(blob: dict, bench: str):
    n = blob.get("sample_len")
    names = ("acc", "f1", "acc_norm", "acc_bytes", "bleu", "chrf")
    out = []
    for name in names:
        val = _num(blob.get(f"{name},none"))
        if val is None:
            continue
        # FLORES metrics are 0–100; keep as-is. Acc/F1 are 0–1.
        out.append((name, val, _num(blob.get(f"{name}_stderr,none")), n))
    return out


def _parse_flores_task(task: str):
    m = FLORES_RE.match(task)
    if not m:
        return None
    lang = m.group("a") or m.group("b")
    prompt = int(m.group("p"))
    direction = "xx-en" if m.group("a") else "en-xx"
    return lang, prompt, direction


def _rows_from_json(path: Path, bench: str, model: str, n_shot: int, prompt: int | None):
    data = json.loads(path.read_text())
    blobs = dict(data.get("results") or {})
    for k, v in (data.get("groups") or {}).items():
        blobs[k] = v
    rows = []
    for task, blob in blobs.items():
        if not isinstance(blob, dict):
            continue
        if bench == "flores":
            parsed = _parse_flores_task(task)
            if parsed is None:
                continue
            lang, prompt_from_task, direction = parsed
            pr = prompt_from_task
        else:
            if task not in KEEP_TASKS:
                continue
            lang, prompt_from_task = TASK_LANG[task]
            pr = prompt_from_task if prompt_from_task is not None else prompt
            direction = None
        for metric, value, stderr, n in _metric_pairs(blob, bench):
            rows.append(
                {
                    "bench": bench,
                    "model": model,
                    "model_label": MODEL_LABEL[model],
                    "n_shot": n_shot,
                    "prompt": pr,
                    "language": lang,
                    "direction": direction,
                    "task": task,
                    "metric": metric,
                    "value": value,
                    "stderr": stderr,
                    "n_samples": n,
                    "source": str(path.relative_to(ROOT)),
                }
            )
    return rows


def collect() -> pd.DataFrame:
    rows = []
    specs = [
        ("sib200", ROOT / "results_sib200", True),
        ("belebele", ROOT / "results_belebele", False),
        ("global_piqa", ROOT / "results_global_piqa", False),
        ("include", ROOT / "results_include", False),
        ("multiblimp", ROOT / "results_multiblimp", False),
        ("mmlu", ROOT / "results_mmlu", False),
        ("flores", ROOT / "results_flores", True),
    ]
    for bench, base, has_prompt in specs:
        for model in ALL_MODELS:
            mdir = base / model
            if not mdir.exists():
                continue
            for shot_name, n_shot in SHOT_DIR.items():
                sdir = mdir / shot_name
                if not sdir.exists():
                    continue
                if has_prompt:
                    # SIB prompts 1–5; FLORES prompts 1–3
                    prompts = range(1, 4) if bench == "flores" else range(1, 6)
                    for prompt in prompts:
                        pdir = sdir / f"prompt_{prompt}"
                        if not pdir.exists():
                            continue
                        for path in sorted(pdir.rglob("results_*.json")):
                            rows.extend(_rows_from_json(path, bench, model, n_shot, prompt))
                else:
                    for path in sorted(sdir.rglob("results_*.json")):
                        rows.extend(_rows_from_json(path, bench, model, n_shot, None))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(
        subset=[
            "bench",
            "model",
            "n_shot",
            "prompt",
            "language",
            "direction",
            "task",
            "metric",
        ],
        keep="last",
    )
    return df.sort_values(
        ["bench", "model", "n_shot", "prompt", "language", "direction", "metric"]
    ).reset_index(drop=True)


def _langs_for(sub: pd.DataFrame) -> list[str]:
    present = set(sub["language"])
    ordered = [x for x in LANG_ORDER if x in present]
    extra = [x for x in sub["language"].unique() if x not in LANG_ORDER]
    return ordered + extra


def _plot_df(df: pd.DataFrame, bench: str) -> pd.DataFrame:
    metric = PRIMARY_METRIC[bench]
    return df[(df["bench"] == bench) & (df["metric"] == metric)].copy()


def _style_ax(ax, ymax: float = 1.0):
    ax.set_ylim(0, ymax)
    if ymax <= 1.0:
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    else:
        ax.set_yticks(np.linspace(0, ymax, 5))
    ax.yaxis.grid(True, ls=":", lw=0.5, color="#cccccc", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _bar_group(ax, x_keys, models, lookup, ymax: float = 1.0):
    x = np.arange(len(x_keys))
    n_m = max(len(models), 1)
    width = min(0.84 / n_m, 0.12)
    offsets = (np.arange(n_m) - (n_m - 1) / 2) * width
    for i, model in enumerate(models):
        ys, es = [], []
        for key in x_keys:
            hit = lookup(model, key)
            ys.append(float(hit["value"].iloc[0]) if len(hit) else np.nan)
            se = hit["stderr"].iloc[0] if len(hit) else np.nan
            es.append(float(se) if pd.notna(se) else np.nan)
        kwargs = dict(
            width=width * 0.95,
            color=MODEL_COLOR[model],
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
        )
        if np.isfinite(es).any():
            es = [0.0 if not np.isfinite(e) else e for e in es]
            kwargs["yerr"] = es
            kwargs["error_kw"] = {"elinewidth": 0.5, "capsize": 1.0, "ecolor": "#333333"}
        ax.bar(x + offsets[i], ys, **kwargs)
    ax.set_xticks(x)
    _style_ax(ax, ymax=ymax)


def _grouped_bars_langs(ax, sub: pd.DataFrame, langs: list[str], ymax: float = 1.0):
    models = [m for m in MODELS if m in set(sub["model"])]

    def lookup(model, lang):
        return sub[(sub["model"] == model) & (sub["language"] == lang)]

    _bar_group(ax, langs, models, lookup, ymax=ymax)
    ax.set_xticklabels([LANG_LABEL.get(l, l) for l in langs], fontsize=8)


def _legend(fig, ncol=5, y=1.02):
    present = MODELS
    handles = [Patch(facecolor=MODEL_COLOR[m], label=MODEL_LABEL[m]) for m in present]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, y),
        fontsize=8,
    )


def plot_sib(df: pd.DataFrame):
    sub = _plot_df(df, "sib200")
    sub = sub[sub["n_shot"].isin(SHOTS_PLOT)]
    fig, axes = plt.subplots(3, 5, figsize=(18.5, 9.2), sharey=True, sharex=True)
    langs = _langs_for(sub)
    ylab = METRIC_LABEL[PRIMARY_METRIC["sib200"]]
    for r, shot in enumerate(SHOTS_PLOT):
        for c, prompt in enumerate(range(1, 6)):
            ax = axes[r, c]
            cell = sub[(sub["n_shot"] == shot) & (sub["prompt"] == prompt)]
            _grouped_bars_langs(ax, cell, langs)
            if r == 0:
                ax.set_title(f"prompt {prompt}", fontsize=11, pad=6)
            if c == 0:
                ax.set_ylabel(f"{shot}-shot\n{ylab}", fontsize=9)
            if r == 2:
                ax.set_xlabel("Language", fontsize=8)
    _legend(fig, ncol=5, y=1.04)
    fig.suptitle(
        TASK_KIND["sib200"] + "  ·  columns = prompts  ·  rows = shots",
        fontsize=12,
        y=1.07,
    )
    fig.tight_layout(h_pad=1.5, w_pad=0.5)
    return fig


def plot_shot_columns(df: pd.DataFrame, bench: str, langs: list[str] | None = None):
    sub = _plot_df(df, bench)
    sub = sub[sub["n_shot"].isin(SHOTS_PLOT)]
    if langs is None:
        langs = _langs_for(sub)
    shots = [s for s in SHOTS_PLOT if s in set(sub["n_shot"])]
    ylab = METRIC_LABEL[PRIMARY_METRIC[bench]]
    fig, axes = plt.subplots(1, len(shots), figsize=(5.2 * len(shots), 4.2), sharey=True)
    if len(shots) == 1:
        axes = [axes]
    for ax, shot in zip(axes, shots):
        _grouped_bars_langs(ax, sub[sub["n_shot"] == shot], langs)
        ax.set_title(f"{shot}-shot", fontsize=11)
        ax.set_xlabel("Language", fontsize=10)
    axes[0].set_ylabel(ylab, fontsize=10)
    _legend(fig, y=1.12)
    fig.suptitle(TASK_KIND[bench] + "  ·  columns = shots", fontsize=12, y=1.20)
    fig.tight_layout()
    return fig


def plot_multiblimp(df: pd.DataFrame):
    sub = _plot_df(df, "multiblimp")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    _grouped_bars_langs(ax, sub, _langs_for(sub))
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Language")
    ax.set_title(TASK_KIND["multiblimp"])
    _legend(fig, y=1.14)
    fig.tight_layout()
    return fig


def plot_mmlu(df: pd.DataFrame):
    return plot_shot_columns(df, "mmlu", langs=["eng", "tam", "fil", "amh"])


def _flores_lang_mean(sub: pd.DataFrame) -> pd.DataFrame:
    """Average chrF++/BLEU over eng↔xx directions (and keep prompt/shot/model/lang)."""
    g = (
        sub.groupby(["model", "model_label", "n_shot", "prompt", "language", "metric"], as_index=False)
        .agg(value=("value", "mean"), stderr=("stderr", "mean"), n_samples=("n_samples", "sum"))
    )
    return g


def plot_flores(df: pd.DataFrame):
    sub = _plot_df(df, "flores")
    sub = sub[sub["n_shot"].isin(SHOTS_FLORES)]
    sub = _flores_lang_mean(sub)
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.0), sharey=True, sharex=True)
    langs = [l for l in FLORES_LANG_ORDER if l in set(sub["language"])]
    ylab = METRIC_LABEL["chrf"]
    # chrF++ typically < 50 for these models
    ymax = max(40.0, float(np.nanmax(sub["value"].values)) * 1.08) if len(sub) else 50.0
    for r, shot in enumerate(SHOTS_FLORES):
        for c, prompt in enumerate(range(1, 4)):
            ax = axes[r, c]
            cell = sub[(sub["n_shot"] == shot) & (sub["prompt"] == prompt)]
            _grouped_bars_langs(ax, cell, langs, ymax=ymax)
            if r == 0:
                ax.set_title(f"prompt {prompt}", fontsize=11, pad=6)
            if c == 0:
                ax.set_ylabel(f"{shot}-shot\n{ylab}", fontsize=9)
            if r == 2:
                ax.set_xlabel("Language (mean eng↔xx)", fontsize=8)
    _legend(fig, ncol=5, y=1.04)
    fig.suptitle(
        TASK_KIND["flores"] + "  ·  columns = prompts  ·  rows = shots",
        fontsize=12,
        y=1.07,
    )
    fig.tight_layout(h_pad=1.4, w_pad=0.5)
    return fig


def plot_summary(df: pd.DataFrame):
    """One panel per bench: mean primary metric over lang/prompt/shot (0/3/5 or FLORES shots)."""
    benches = ["sib200", "belebele", "global_piqa", "include", "multiblimp", "mmlu", "flores"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    axes = axes.ravel()
    for i, bench in enumerate(benches):
        ax = axes[i]
        sub = _plot_df(df, bench)
        if bench == "flores":
            sub = sub[sub["n_shot"].isin(SHOTS_FLORES)]
            sub = _flores_lang_mean(sub)
            ymax = 50.0
        else:
            sub = sub[sub["n_shot"].isin(SHOTS_PLOT if bench != "multiblimp" else [0])]
            ymax = 1.0
        models = [m for m in MODELS if m in set(sub["model"])]
        means = []
        for m in models:
            means.append(float(sub.loc[sub["model"] == m, "value"].mean()))
        x = np.arange(len(models))
        ax.bar(x, means, color=[MODEL_COLOR[m] for m in models], edgecolor="white", width=0.75)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m] for m in models], rotation=55, ha="right", fontsize=7)
        _style_ax(ax, ymax=ymax)
        ax.set_title(bench, fontsize=11)
        ax.set_ylabel(METRIC_LABEL[PRIMARY_METRIC[bench]], fontsize=8)
    axes[-1].axis("off")
    fig.suptitle(
        "OLMo-2-1B vs mini-2×2 CPT  ·  mean primary metric over languages / prompts / shots",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return fig


def save_fig(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    csv_path = OUT / "baselines.csv"
    df.to_csv(csv_path, index=False)
    primary = df[df.apply(lambda r: r["metric"] == PRIMARY_METRIC[r["bench"]], axis=1)].copy()
    primary_path = OUT / "baselines_primary.csv"
    primary.to_csv(primary_path, index=False)
    print(f"wrote {csv_path}  rows={len(df)}")
    print(f"wrote {primary_path}  rows={len(primary)}  (plotted metric only)")
    print(df.groupby(["bench", "metric"]).size().to_string())
    print("\nmodels present:", sorted(df["model"].unique().tolist()))

    save_fig(plot_summary(df), "summary_all")
    save_fig(plot_sib(df), "sib200")
    save_fig(plot_shot_columns(df, "belebele"), "belebele")
    save_fig(plot_shot_columns(df, "global_piqa"), "global_piqa")
    save_fig(plot_shot_columns(df, "include"), "include")
    save_fig(plot_multiblimp(df), "multiblimp")
    save_fig(plot_mmlu(df), "mmlu")
    save_fig(plot_flores(df), "flores")
    print(f"\nfigures in {OUT}")


if __name__ == "__main__":
    main()
