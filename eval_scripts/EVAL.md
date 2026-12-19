# Evaluation notes

Harness: EleutherAI `lm-evaluation-harness` (this repo). Scripts live in `eval_scripts/`. Run from the harness root.

Language subset: **English (eng), Kazakh (kaz), Tamil (tam), Tagalog (tgl), Amharic (amh)**.

Few-shot: **leave each task’s default sampler**. Do not set `fewshot_config.sampler: stratified` yet. Stratified / class-balanced few-shot was implemented manually in the old fork (results went to `results_balance_sampler`). Revisit later; do not bake it into the official SIB templates for this run.

`--batch_size auto` is unreliable here. Scripts use fixed per-model sizes for an A40 (46GB). Use `attn_implementation=sdpa` (eager materializes full attention and OOMed at batch 64 on SIB 1-shot).

CLI: `python -m lm_eval run ...` (new subcommand; legacy `python -m lm_eval --model hf ...` still works). Model args: `dtype=bfloat16`, `attn_implementation=eager`, `trust_remote_code=True` (needed for OLMo).

---

## Models

Uncommented set (same as the old `eval_py.py`):

| Alias | HuggingFace id |
|---|---|
| `smolLM2_1.7B` | `HuggingFaceTB/SmolLM2-1.7B` |
| `gemma1b` | `google/gemma-3-1b-pt` |
| `OLMo_1B` | `allenai/OLMo-2-0425-1B` |
| `gemma12b` | `google/gemma-3-12b-pt` |
| `gemma4b` | `google/gemma-3-4b-pt` (after 12B) |

Commented (old curriculum / CTPT runs): `Research-colab/curr_final`, `Random_final_model`, `Curr_CTPT_final_model`, `Random_CTPT_final_model`, `Curr_CTPT_embeddings_final_model`.

Shot grid unless a task says otherwise: 0 / 1 / 3 / 5.

---

## Planned evals (scripts)

| Script | Output dir | Tasks | Batch 1–2B / 12B |
|---|---|---|---|
| `eval_sib200.py` | `results_sib200/` | `sib_{eng,kaz,tam,tgl,amh}_prompt_{1–5}` | 16 / 4 |
| `eval_mmlu.py` | `results_mmlu/` | `m_mmlu_en`, `global_mmlu_full_am`, `global_mmlu_full_fil`, `m_mmlu_ta` | 32 / 4 |
| `eval_belebele.py` | `results_belebele/` | `belebele_{eng_Latn,kaz_Cyrl,tam_Taml,tgl_Latn,amh_Ethi}` | 16 / 4 |
| `eval_global_piqa.py` | `results_global_piqa/` | `global_piqa_nonparallel_cloze_{eng_latn,kaz_cyrl,tam_taml,tgl_latn,amh_ethi}` | 32 / 8 |
| `eval_include.py` | `results_include/` | `include_base_44_{kazakh,tamil,tagalog}` | 32 / 4 |
| `eval_multiblimp.py` | `results_multiblimp/` | `multiblimp_{eng,kaz,tam,amh}` (0-shot only) | 64 / 8 |
| `eval_flores.py` | `results_flores/` | FLORES-200 `eng ↔ {amh,kaz,tam,tgl}` prompts 1–3 (both directions); **vLLM**; shots **0/1/3** (no 5) | auto |
| `eval_xlsum.py` | `results_xlsum/` | **hold** — XL-Sum `{amharic,tamil,english}` prompts 1–3 | 2 / 1 |
| `eval_cpt_suite.py` | same `results_*` | mini-2×2 CPT finals (SIB / Belebele / PIQA / INCLUDE / MultiBLiMP / MMLU) | OLMo-sized |
| `run_flores_then_cpt.sh` | logs → `results_rest/flores_then_cpt.log` | FLORES (baselines+CPT) then CPT LL suite | — |

```bash
cd /workspace/lm-evaluation-harness
python eval_scripts/eval_sib200.py
python eval_scripts/eval_mmlu.py
python eval_scripts/eval_belebele.py
```

---

## SIB-200

Dataset: `Davlan/sib200`. AfroBench wraps it as 7-way topic classification (science/technology, travel, politics, sports, health, entertainment, geography). Metrics: weighted F1 + accuracy. Few-shot split: `validation` (harness default sampler).

**Official AfroBench SIB** only ships African langs + English. Our extra langs were generated with `prompt_py.py` (copied here from the old repo). That script writes `sib_{tam,kaz,mar,tgl}.yaml` under `lm_eval/tasks/afrobench/sib/prompt_{1–5}/`, using the same 5 prompt templates as AfroBench `utils.py` and `include: sib`.

```bash
# from harness root
python eval_scripts/prompt_py.py
```

Eval currently uses **eng, kaz, tam, tgl, amh**. Marathi (`mar`) is produced by `prompt_py.py` but is not in the eval language set. English and Amharic YAMLs already exist in AfroBench; they were not regenerated.

Task names: `sib_{lang}_prompt_{n}`. Dataset codes: `eng_Latn`, `kaz_Cyrl`, `tam_Taml`, `tgl_Latn`, `amh_Ethi`.

---

## FLORES-200 (run later)

Generation MT, `facebook/flores`, BLEU + chrF. Prompts copied from AfroBench `flores/gen_utils.py` (not SIB).

Stock AfroBench only has eng ↔ amh. Extra langs from:

```bash
python eval_scripts/prompt_flores_xlsum.py
```

That writes kaz/tam/tgl YAMLs under `lm_eval/tasks/afrobench/flores/prompt_{1–3}/{english-african,african-english}/`. Amharic files are not overwritten.

Tasks (both directions, prompts 1–3): `flores_{amh_Ethi,kaz_Cyrl,tam_Taml,tgl_Latn}-eng_Latn_prompt_{n}` and `flores_eng_Latn-{lang}_prompt_{n}`.

Launch: uncomment the loop in `eval_scripts/eval_flores.py`.

---

## XL-Sum (run later)

Generation summarization, `csebuetnlp/xlsum`, ROUGE-L. Prompts copied from AfroBench `xlsum/utils.py` prompts 1–3.

Stock AfroBench has Amharic (and other African langs). Extra langs from the same `prompt_flores_xlsum.py` (tamil, english). **No Kazakh or Tagalog split.**

Tasks: `xlsum_{amharic,tamil,english}_prompt_{n}`.

Launch: uncomment the loop in `eval_scripts/eval_xlsum.py`.

---

## MMLU (stitched)

There is no single MMLU covering all five langs. Same mix as the old `eval_mmlu_py.py`:

| Lang | Task | Source |
|---|---|---|
| English | `m_mmlu_en` | Okapi `alexandrainst/m_mmlu` (MT) |
| Amharic | `global_mmlu_full_am` | Global-MMLU full (57 subjects) |
| Tagalog / Filipino | `global_mmlu_full_fil` | Global-MMLU full |
| Tamil | `m_mmlu_ta` | Okapi `m_mmlu` (MT) |
| Kazakh | — | **no MMLU in this harness** |

`global_mmlu_full_*` is large. INCLUDE is the closest knowledge exam for Kazakh (and also Tamil / Tagalog).

---

## Belebele

Official parallel MRC (`facebook/belebele`), not `afrobench_belebele`. All five langs exist. Default is loglikelihood MC with English-instruction-style prompts.

---

## Other tasks that hit this subset

Not necessarily every language. Defaults left as the task YAML defines them.

| Family | Coverage | Notes |
|---|---|---|
| **Global PIQA** cloze | all 5 in **nonparallel**; kazakh missing from parallel | Cloze/loglikelihood is the right format for these base (pt) models. Generation variant is for chat/instruct. |
| **INCLUDE** | kaz, tam, tgl | No English, no Amharic. Groups: `include_base_44_{kazakh,tamil,tagalog}`. |
| **MultiBLiMP** | eng, kaz, tam, amh | No Tagalog. Grammatical minimal pairs; 0-shot is the natural setting. |
| **XCOPA** | Tamil | `xcopa_ta` |
| **Okapi MT** | Tamil | `arc_ta`, `hellaswag_ta`, `truthfulqa_ta_mc1`, `truthfulqa_ta_mc2` |
| **AfroBench FLORES** | eng ↔ amh stock; kaz/tam/tgl via `prompt_flores_xlsum.py` | Generation MT (BLEU/chrF). Eval script commented; **run later**. |
| **AfroBench XL-Sum** | amh stock; ta+en via `prompt_flores_xlsum.py` | No kaz/tgl split. Generation summarization (ROUGE-L). **Run later**. |

No coverage of kaz/tam/tgl/amh in MMLU-ProX, OpenAI MMMLU, XNLI, XQuAD, MGSM.

---

## Later / not this run

- Stratified few-shot for SIB (old fork `sib` templates had `sampler: stratified`). Keep harness default until we decide to re-enable it on purpose.
- Curriculum / CTPT checkpoints (commented in scripts).
- Harness cold start: `lm-eval` indexes the full task registry before a run; more installed tasks means a slower start. Ignore until we actually launch evals.
- `--batch_size auto` — skip; use the fixed sizes in each script.
- **FLORES / XL-Sum generation evals.** YAMLs: `python eval_scripts/prompt_flores_xlsum.py`. Launch later by uncommenting the loops in `eval_flores.py` / `eval_xlsum.py`. Not in `run_rest.sh` this pass.
