# NiftyGEX: Long Attention, Short Gamma

CS 7150 Deep Learning term project by Bhalchandra Shinde and Asad Mulani.

Traders compress the NIFTY option chain into one number, gamma exposure (GEX). We ask whether a model that reads every contract (self-attention over about 70 option contracts per snapshot, plus a GRU over the last hour of snapshots) forecasts next-day volatility better than the GEX approach and a tuned tree model. Our final model builds that network on top of HAR, the standard volatility model, and learns HAR's errors.

## Research questions

| | Question | Test (pre-registered in `configs/eval.yaml`) |
|---|---|---|
| RQ1 | Does reading every contract predict better? | Attention + GRU against every classical model, on the same 26 walk-forward test periods |
| RQ2 | Which part matters? | Switch off cross-contract attention (DeepSets) and history (single snapshot); Holm correction |
| RQ3 | Does it survive rule changes? | Gain before vs after the November 2024 weekly-expiry rationalisation (Welch t) |

Follow-up experiments E1–E3 and checks A1–A4 are exploratory, registered separately in `configs/eval_exploratory_v2.yaml` and `configs/eval_exploratory_v3.yaml` before their runs.

## Data and methods

- **Data:** a private archive of 5-minute NIFTY index options, futures, index and India VIX bars (1,824 trading days, 2018–2026), plus daily participant positions. Every row records when it became known, so features use only data available at the snapshot; gaps are flagged, never filled.
- **Target:** y = log(next-day realized volatility ÷ its trailing 20-day mean), forecast at 15:15 each day. Realized volatility comes from 5-minute front-month futures returns.
- **Testing:** walk-forward on weekly expiry cycles: at least 52 cycles of training, a 1-cycle gap, then 13 test cycles, giving 26 test periods (1,556 days). Tuning and early stopping use only a validation slice inside each training window; rows are never shuffled.
- **Scores:** IC (Spearman rank correlation within each test period: are calm and wild days in the right order?), RMSE and QLIKE (the standard volatility loss). Models are compared with paired per-period tests and Diebold–Mariano tests on daily losses; Holm correction within each registered family.

## Models

| Role | Model | What it does |
|---|---|---|
| Traditional method | **HAR + GEX** | HAR (recent volatility at 1, 5 and 20 days plus today so far) plus the GEX number in three sign conventions; ridge regression |
| Baseline | **Tuned LightGBM** | Gradient-boosted trees on 40 summary numbers of the chain and volatility, tuned inside each training window |
| Final model | **Attention + GRU built on HAR** | Reads every contract of the last hour and learns a correction to HAR's forecast |

The final model, in five steps:

1. Each contract at each of the last 12 snapshots (5 minutes apart, about 71 contracts each) becomes 15 numbers, embedded to 64.
2. Self-attention (2 layers × 4 heads) lets contracts exchange information, with no position encoding.
3. Attention pooling summarises each snapshot into one 64-number vector.
4. A GRU reads the 12 summaries in time order.
5. A small head combines the GRU memory, a 14-number volatility state and **HAR's forecast**, and predicts HAR's error; the forecast is HAR's forecast plus that correction.

Trained with the Huber loss, AdamW and early stopping; three seeds averaged (112,289 parameters).

Models explored on the way (in the report): persistence, HAR, DeepSets, self-attention and plain attention + GRU (the pre-registered ladder), plus HAR corrections, a state-only control and forecast averages (exploratory E1), longer history (E2) and a 1–2 hour horizon (E3).

## Findings

Next-day scores, mean over the 26 test periods (IC: higher is better; RMSE and QLIKE: lower is better):

| Model | IC | RMSE | QLIKE |
|---|---|---|---|
| HAR + GEX | 0.445 | 0.289 | 0.232 |
| Tuned LightGBM | 0.448 | 0.299 | 0.225 |
| **Attention + GRU built on HAR** | 0.492 | 0.277 | 0.188 |

- **The final model is best on every score.** Against LightGBM it gains +0.044 IC (Holm p 0.0087, better in 20 of 26 periods), with 7.4% lower RMSE (p 0.0011) and 16.3% lower QLIKE (p 0.052, not significant). Against HAR + GEX it gains +0.047 IC (Holm p 0.0087), with 4.2% lower RMSE and 18.8% lower QLIKE (both significant).
- **How we got there (pre-registered RQ1–RQ3).** Plain attention + GRU had the lowest error of eight models but ranked days only on par with HAR, HAR + GEX and LightGBM (IC 0.447), so the pre-registered win rule was not met. Switching off contract interactions or history changed nothing detectable, and there was no sign of a break at the November 2024 rule change (Welch p 0.74).
- **Follow-ups (exploratory, registered before running).** E1: building on HAR helps; the final design beat plain attention + GRU by +0.047 IC (Holm p 0.037) and HAR by +0.057 (Holm p 0.012). E2: more history did not help. E3: over 1–2 hours, simple intraday models win.
- **Reading.** GEX is not wrong but incomplete: HAR captures the persistent part of risk, and the full option chain carries a smaller, predictable correction to it. Attention pooling stays close to a plain average, so the network behaves like a learned sum over contracts.
- **Caveat.** The final model was chosen after the exploratory E1 results. Its comparisons with LightGBM and HAR + GEX were added afterwards and are labelled exploratory (Holm across the two); they should be confirmed on new data.

The full analysis is in the final report, [`docs/submission/NiftyGEX_Final_Report_3models.pdf`](docs/submission/NiftyGEX_Final_Report_3models.pdf). Data validation: [`docs/validation_report.md`](docs/validation_report.md); design and terms: [`docs/evaluation.md`](docs/evaluation.md), [`docs/glossary.md`](docs/glossary.md). A rerun from a clean commit reproduces every data file and prediction.

## Repository layout

```text
src/niftygex/        data layer: cleaning, pricing, GEX, features, tokens, targets (no modelling)
src/niftygex_eval/   evaluation layer: walk-forward harness, classical and neural models, statistics, results store
scripts/             one entry point per data stage or model run
configs/             data, regimes, evaluation and exploratory configs; path profiles
hpc/                 job scripts for the exploratory GPU runs (Northeastern Explorer; see docs/hpc.md)
tests/               unit, leakage and stage-contract tests
docs/                schema, pricing, evaluation design, glossary, project status; submission/ holds the final report
notebooks/           walk-through notebooks (read only)
```

The evaluation layer reads only the data layer's Parquet outputs and manifests. Every stage manifest and model run records its config hash, git commit and whether the working tree was clean.

## Setup

```bash
conda env create -f env/environment.yml
conda activate niftygex
```

The market data are private and not included. Paths come from `configs/paths.local.yaml` (override with `NIFTYGEX_PROFILE` or `NIFTYGEX_DATA_ROOT`).

## Running

From the repository root, with `PYTHONPATH=src`:

```bash
# 1. Import the raw archive once (copy-only; data/raw/ is never modified afterwards)
python scripts/import_raw.py --source-root /path/to/archive --copy

# 2. Data pipeline (about 3 minutes)
python scripts/clean_chain.py
python scripts/compute_basis.py
python scripts/compute_forward.py
python scripts/compute_greeks.py
python scripts/compute_gex.py
python scripts/compute_features.py
python scripts/compute_tokens.py
python scripts/compute_targets.py
python scripts/validate_data.py          # fails on any timestamp or leakage violation

# 3. Models and pre-registered tests
python scripts/run_forecast.py           # classical models
python scripts/run_neural.py --save-attention   # DeepSets, self-attention, attention + GRU
python scripts/run_rq_tests.py           # outputs/results/rq_tests.json

# 4. Exploratory tests, from the stored runs
python scripts/run_exploratory_e1.py --parts tests
python scripts/run_exploratory_e2.py --tests
python scripts/run_intraday.py --horizon 1 --tests && python scripts/run_intraday.py --horizon 2 --tests
python scripts/run_exploratory_v3.py --parts tests
```

Each stage refuses to run if an upstream stage was built under a different config. `docs/evaluation.md` describes the harness and tests. The exploratory model runs (intraday data, CPU models, and GPU jobs on the cluster with seeds merged by `scripts/merge_seeds.py`) are described in `docs/hpc.md`.

## Tests

```bash
PYTHONPATH=src pytest -q
```

Stage-contract tests are skipped when `data/` has not been built.

## Code reuse

The data-pipeline code builds on pre-existing code from an earlier personal project co-developed by one of the authors, adapted for this study. The adapted files are listed in [`PROVENANCE.md`](PROVENANCE.md).

## Neural models

`src/niftygex_eval/nn/models.py` holds the three networks of the ladder (steps 4 to 6): DeepSets, self-attention and attention + GRU, built with `build_model(name, n_token_features, n_state_features, config)`. The design, the edge cases (empty snapshots, padding, contract order) and the parameter counts are described in [`docs/model_architecture.md`](docs/model_architecture.md). Acceptance tests: `tests/test_nn_models.py`; extra checks: `tests/test_nn_models_extra.py`.
