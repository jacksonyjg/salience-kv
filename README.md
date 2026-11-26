# SalienceKV: KV-Cache Compression and Generation Robustness

Research code and experimental artifacts for the article
**"An Empirical Study of KV Cache Compression in Small Language Models: Signal Composition, Repetition Collapse, and Early-Position Retention,"**
published in *IEEE Access* (Early Access), DOI: [10.1109/ACCESS.2026.3754122](https://doi.org/10.1109/ACCESS.2026.3754122).

> **Published article** — the article cites the [`v1.1.0`](https://github.com/jacksonyjg/salience-kv/releases/tag/v1.1.0) tag,
> which is the repository state for the published version.

> **Submission snapshot — [`v1.0.0`](https://github.com/jacksonyjg/salience-kv/releases/tag/v1.0.0) (2026-08-31)**
> Tagged at commit [`2d2c482`](https://github.com/jacksonyjg/salience-kv/commit/2d2c4823267fdd474bc3d48fd2f680d9c5aeb255).
> This tag is the exact repository state corresponding to the manuscript under review.
> To reproduce the reported values, check out the tag rather than `main`:
>
> ```bash
> git clone --branch v1.0.0 https://github.com/jacksonyjg/salience-kv.git
> ```
>
> `main` may receive later corrections that do not correspond to the reviewed manuscript.
>
> **Revision snapshot — [`v1.1.0`](https://github.com/jacksonyjg/salience-kv/releases/tag/v1.1.0)**
> Corresponds to the revised manuscript (resubmission). It adds the TABLE 6 significance analysis
> (`experiments/exp_table5_significance.py`) and updates table and appendix numbers to the revised
> manuscript, in which the notation table moved forward (submitted TABLEs 2–13 are now TABLEs 3–14;
> Appendix B/C/D are now A/B/C). No experimental result changed.
>
> ```bash
> git clone --branch v1.1.0 https://github.com/jacksonyjg/salience-kv.git
> ```

---

## Overview

This project studies how KV-cache compression affects both **task quality** and **generation stability** under aggressive memory budgets.

The study addresses three research questions:

1. At the SLM scale, how do the composition and weighting of the importance signal affect task quality and generation stability, and are these two affected in the same way?
2. Can aggregate task scores mask repetition instability in compressed generation, and under what evaluated conditions does that instability emerge or diminish?
3. What role does early-position retention play in generation stability, and what does a controlled removal-and-rescue intervention on that retention show?

The main evaluation uses **Qwen3-4B**, with cross-architecture validation on **Phi-3-mini**.

---

## Scope of the Study

### Models

- **Qwen3-4B** — primary model
- **Phi-3-mini-128k** — cross-architecture validation

Gemma-2-2b was explored during development but is **not** included in the final quantitative comparison: the evaluation harness does not implement the `HybridCache` semantics required by its mixed sliding-window/global-attention design. This reflects a limitation of the harness, not of the architecture.

### Long-context tasks

Seven LongBench tasks: NarrativeQA, Qasper, MultiFieldQA-en, HotpotQA, 2WikiMQA, GovReport, QMSum.

The LongBench dataset revision is pinned in `core/dataset_loader.py`.

---

## Evaluated Configurations

FullKV · StreamingLLM · H2O-adapted · SnapKV-adapted · PyramidKV-adapted · AdaKV-adapted · SalienceKV (w/o sink) · SalienceKV-Sink-4

### Important note on adapted baselines

H2O, SnapKV, PyramidKV, and AdaKV are implemented as **adapted proxy baselines under a unified cache-compression interface**, not as exact reproductions of the published algorithms.

Under this interface all four replace attention-based importance computation with a common key-norm proxy, and all operate under a uniform per-layer cache length. Results characterize **these adapted configurations**, not the original published methods.

---

## Implementation Notes

### 1. Key-norm direction

Every reported result prioritizes **low L2-norm keys**, following the inverse
norm–attention relationship reported by Devoto et al. (EMNLP 2024):

```text
invert_norm=True
```

This has been the **default since 2026-08-28**. Between 2026-08-18 and that date the
flag existed but defaulted to `False`, so the canonical runs passed `--invert_norm`
explicitly; the setting is recorded per method in every result JSON.

`invert_norm=False` inverts the selection policy entirely and **does not reproduce
the reported numbers.** It is retained for ablation only and is selected with
`--no_invert_norm`.

### 2. Selection rule and fixed KV-cache budget

`core/kv_cache_hook.py::_select_with_sink()` is shared by all five score-based
configurations. It reserves positions at **both** ends of the sequence and runs
top-k selection only over the region in between:

```text
sink m  |  score-based top-k over the middle  |  recent w
```

All reserved positions are counted **inside** the fixed per-layer budget `B_l`, not
added on top of it, so every configuration operates at the same retention ratio.
Under a 20% budget, reserving four early positions reduces the score-selected
budget accordingly.

Per-configuration values of the recency window `w`:

| Configuration | `w` expression | value under the evaluated conditions |
|---|---|---|
| H2O-adapted | `min(16, seq_len//4, budget//4)` | 16 |
| SnapKV-adapted | `window_size` | 32 |
| PyramidKV-adapted | `min(32, seq_len//4)` | 32 |
| AdaKV-adapted | `min(32, seq_len//4, budget//2)` | 32 |
| SalienceKV | `min(32, seq_len//4, budget//2)` | 32 |

`StreamingLLM` does not use this routine: it takes a fixed initial sink plus the
contiguous tail specified by its algorithm definition.

Changing `w` will not reproduce the reported numbers. This corresponds to
Eq. (7)–(9) and §IV-E of the manuscript.

### 3. Prompt templates

| Task | Template |
|---|---|
| QMSum | **Official LongBench** query-focused instruction (Transcript/Query/Answer) within the model-specific chat wrapper |
| GovReport | Separate query-free summarization instruction written for this study |
| QA tasks (5) | Common reading-comprehension instruction written for this study |

⚠️ Because only QMSum uses the official LongBench instruction, and because F1/ROUGE-L are computed by `core/metrics.py` rather than the official LongBench evaluator, **absolute scores are not directly comparable to published LongBench results.** All comparisons in the manuscript are within this evaluation setting, where every configuration sees identical prompts and scoring.

### 4. Generation settings

```text
seed              42
do_sample         False   (deterministic)
enable_thinking   False   (Qwen3)
max_new_tokens    512
input cap         16,000 tokens (head+tail truncation: first 500 tokens + tail)
```

Generation termination honours **all** end-of-sequence identifiers declared in each model's generation configuration.

### 5. Repetition-collapse criterion

Implemented in `core/collapse_metrics.py`:

```text
collapse  =  word 3-gram repetition ratio > 0.3
          OR char 5-gram repetition ratio > 0.7
```

The ratio follows the sequence-level repetition measure `rep-n = 1 − U_n/T_n` used in the neural text degeneration literature. **The two cutoffs are study-specific operational thresholds**, not externally validated boundaries.

---

## Environment

```text
Python:          3.12.3
PyTorch:         2.8.0 (CUDA 12.8)
Transformers:    5.0.0
Datasets:        2.21.0
Primary GPU:     NVIDIA A40 (46 GB), RunPod
Seed:            42
LongBench rev.:  5e628be450b7e67fb7ae6e201bd6d8f7056f7672
```

Install:

```bash
pip install -r requirements.txt
```

⚠️ `transformers==5.0.0` is required. The cache implementation relies on the
`cache.layers[i].keys / .values` structure introduced in Transformers 5.x and
will not run on 4.x.

### Model revisions are not pinned

Model checkpoints are loaded with `from_pretrained(model_name)` without a pinned
revision. Re-running with a later checkpoint published under the same model name
may not reproduce the reported values exactly. This limitation is stated in the
manuscript (Appendix A).

---

## Quick Start

```bash
git clone --branch v1.0.0 https://github.com/jacksonyjg/salience-kv.git
cd salience-kv
pip install -r requirements.txt

# environment check
python3 experiments/sanity_check.py --model qwen3-4b --full_check
```

---

## Default Run Configuration

Every canonical script defaults to the configuration used in the manuscript, so the
commands below reproduce the reported conditions without extra flags:

| Setting | Default |
|---|---|
| `--num_samples` | 30 per task |
| `--seed` | 42 |
| key-norm direction | `invert_norm=True` (low-norm first) |

The legacy high-norm direction is available with `--no_invert_norm` for ablation only;
it does **not** reproduce the reported numbers.

---

## Example Reproduction Commands

```bash
# Main comparison (TABLE 6 / TABLE 7)
python3 -u experiments/exp1_main_results.py \
  --model qwen3-4b --mode full --budget 0.20 \
  --num_samples 30 --seed 42 --invert_norm

# Sink-size intervention at 20% retention (TABLE 8)
python3 -u experiments/exp_table6_sink_intervention.py \
  --model qwen3-4b --budget 0.20 --tasks qmsum gov_report \
  --num_samples 30 --seed 42 --invert_norm

# Sink-size intervention at 80% retention (TABLE 8)
python3 -u experiments/exp_table6_sink_intervention.py \
  --model qwen3-4b --budget 0.80 --tasks qmsum gov_report \
  --num_samples 30 --seed 42 --invert_norm

# Paired significance tests for TABLE 6 (no model run; reads results/final)
python3 experiments/exp_table5_significance.py \
  --results_dir results/final --out results/final/table5_significance.json
```

Long runs are best executed under `tmux` or with `nohup ... &`.

---

## Manuscript-to-Code Mapping

Experiment script filenames reflect development history and **do not match the
final manuscript table numbers.** Use this table, not the internal number printed
by a script. `PAPER_TABLE_MAPPING.md` gives the full artifact-level detail
including SHA-256 digests.

| Manuscript | Experiment | Script | Canonical artifact(s) in `results/final/` |
|---|---|---|---|
| **TABLE 6** | Main task results | `experiments/exp1_main_results.py` | `exp1_qwen3-4b_full_20260820_112755.json` (6 tasks) + `exp1_qwen3-4b_full_20260822_220917.json` (QMSum) |
| **TABLE 7** | Repetition-collapse survey | same run as TABLE 6 | same as above |
| **TABLE 6** (paired tests) | Δ vs FullKV and pairwise significance | `experiments/exp_table5_significance.py` | `table5_significance.json` |
| **TABLE 8** | Sink-size intervention (20% / 80%) | `experiments/exp_table6_sink_intervention.py` | `exp6_sink_intervention_qwen3-4b_budget20_20260820_143453.json` · `..._budget80_20260820_200418.json` + QMSum `..._budget20_20260822_224940.json` · `..._budget80_20260823_011727.json` |
| **TABLE 9** | Signal ablation (a)(b) | `experiments/exp_table7_signal_ablation.py` + `exp_table7_extra_signals.py` | `exp7_signal_ablation_qwen3-4b_sink0_20260819_130428.json` · `..._sink4_20260819_202543.json` · `exp7_extra_signals_qwen3-4b_20260819_151144.json` · `..._20260819_223806.json` + QMSum `..._20260823_043358 / 050944 / 054206 / 055407.json` |
| **TABLE 10** | Position/content controlled validation | `experiments/exp_table9_position_content.py` | `table13_position_content_20260821_152211_merged_v2.json` + QMSum `table13_position_content_20260823_101113.json` |
| **TABLE 11(a)** | Phi-3 compression results | `experiments/exp_table10_cross_arch_sink.py` | `exp10_crossarch_phi3_20260822_055401.json` + QMSum `..._20260823_111747.json` |
| **TABLE 11(b)** | Phi-3 removal-and-rescue intervention | `experiments/exp_table10b_removal_rescue.py` | `phi3_h2o_causal_test.json` |
| **TABLE 12** | Weight sensitivity | `experiments/exp_table12_weight_sensitivity.py` | `exp12_weight_sensitivity_qwen3-4b_20260822_015451.json` + QMSum `..._20260823_092617.json` |
| **TABLE 13** | Budget sensitivity | `experiments/exp_table8_budget_sensitivity.py` | `exp8_budget_sensitivity_qwen3-4b_20260821_152826.json` + QMSum `..._20260823_060549.json` |
| **TABLE 14** | Efficiency benchmark | `experiments/exp_table7_efficiency_v2.py` | `table7_v2_efficiency_20260822_141505.json` |
| **TABLE 15** | 16k-cap sensitivity check (Appendix C) | `experiments/development/analysis/verify_truncation_impact.py` | `truncation_verify_CAPPED.json` (16k) · `truncation_verify_EXPANDED.json` (31,768) |

### Note on the two-file composition

Most tables combine a **base run** (six or seven tasks) with a **corrected QMSum
rerun**. The QMSum prompt originally dropped the query for this query-focused
task; after the fix, QMSum alone was re-run and merged with the earlier results
for the remaining tasks. Both files are listed above; the merge is arithmetic
(per-task substitution of the QMSum column).

---

## Artifact Hierarchy

| Path | Status |
|---|---|
| `results/final/`, `logs/final/` | **Canonical.** Only the files listed in the Manuscript-to-Code Mapping back reported values; the directory also holds intermediate verified runs |
| `results/superseded/`, `logs/superseded/` | Earlier verified runs, replaced by `final/` |
| `results/pre_correction/`, `logs/pre_correction/` | Produced **before** the evaluation-pipeline correction described in Appendix A of the manuscript. Retained for traceability. **These do not correspond to any reported value** |
| `experiments/development/` | Verification and superseded scripts. **Not manuscript results**, with one exception noted in `experiments/development/README.md` |
| `legacy/` | Historical V1 pipeline and superseded experiment scripts. See `legacy/README.md` |

Internal script table numbers (e.g. "Table VI" in a log line) are **development-era
numbers** and must not be used to infer the final manuscript table.

## Repository Structure

```text
salience-kv/
├── core/
│   ├── model_loader.py          # model loading, prompt construction, tokenization
│   ├── dataset_loader.py        # LongBench loading, pinned dataset revision
│   ├── evaluator_v2.py          # evaluation and generation pipeline
│   ├── kv_cache_hook.py         # KV-cache selection / compression
│   ├── collapse_metrics.py      # repetition-collapse criterion
│   ├── metrics.py               # F1 / ROUGE-L
│   └── results_manager.py       # CSV / JSON serialization
│
├── experiments/                 # canonical per-table scripts
│   └── development/             # verification & superseded scripts (not canonical)
│
├── scripts/                     # run_baselines.sh (TABLE 6/7 wrapper)
├── results/                     # final/ · superseded/ · pre_correction/
├── logs/                        # final/ · superseded/ · pre_correction/
├── legacy/                      # historical V1 pipeline
│
├── setup.sh
├── requirements.txt
├── PAPER_TABLE_MAPPING.md
├── LICENSE
└── README.md
```

---

## Deprecated — Do Not Use for Reproduction

| Script | Reason |
|---|---|
| `experiments/development/superseded/exp_table7_efficiency_v1.py` | Repeated a single prompt; superseded by `exp_table7_efficiency_v2.py` (30 distinct prompts) |
| `experiments/development/superseded/exp_table9_efficiency_UNUSED.py` | No `torch.cuda.synchronize()`, no real generation |
| `experiments/development/superseded/exp6_overhead.py` | Does not pass `invert_norm` / `sink_size`, no real generation, no CUDA sync |
| `experiments/development/verification_architecture/table10_cross_arch_check.py`, `table10_gemma_eos_fix_check.py` | N=2 diagnostics, no `invert_norm` support |

---

## Efficiency Benchmark Design

Context lengths 2,048 / 4,096 / 8,192 tokens. **30 distinct long-context prompts**
(10 each from GovReport, QMSum, NarrativeQA), reused across lengths for paired
scaling comparison. Method order is rotated across prompts; CUDA synchronization
is applied around each timed region.

---

## Citation

If you use this code, please cite:

```bibtex
@article{yi2026saliencekv,
  title   = {An Empirical Study of KV Cache Compression in Small Language
             Models: Signal Composition, Repetition Collapse, and
             Early-Position Retention},
  author  = {Yi, Jaegyun and Chang, Joongho},
  journal = {IEEE Access},
  volume  = {14},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3754122},
  note    = {Early Access}
}
```

Page numbers will be added when the final issue version is available.

## License

MIT — see [LICENSE](LICENSE).

This license applies to the code in this repository. Pretrained models, datasets, and
other third-party resources used by these experiments are subject to their own licenses
and terms of use.
