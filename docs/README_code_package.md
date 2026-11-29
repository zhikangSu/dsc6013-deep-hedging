# Deep Hedging: replication code (DSC 6013 final project, Group 8)

This folder holds the code that produces the results of the report *Deep Hedging: Replication and Evidence from Bitcoin Options* (Group 8: Su Zhikang, Luo Yincheng). It replicates the five main
experiments of Buehler, Gonon, Teichmann and Wood, *Deep Hedging* (Quantitative Finance, 2019), compares the learned
policies with tuned rule-based hedges in simulation, and tests the method on Deribit Bitcoin options against
Kumar (2026). Appendix B of the report lists the same source files, each with a one-line description (Table B1).

The submission has two archives that together form this folder: the code (this file, `deephedge/`, `experiments/`,
`scripts/`, `tests/`) and the results (`results/`). Extract both into the same directory.

The data are not part of the submission. The Deribit option chains are free downloads from Tardis.dev (first day of
each month) and the S&P 500 prices come from Yahoo Finance. The processed files (`data/`, described in `data/README.md`)
are in the public project repository, https://github.com/zhikangSu/dsc6013-deep-hedging: copy its `data/` folder into
this one, or simply work in a clone of the repository, which holds the code, the data and the results together.
To rebuild them from the raw files instead: `bash scripts/tardis_download.sh` (daily download quota, 0.4 to 5.7 GB per
day) and `python scripts/build_btc_episodes.py --watch`.

## Contents

```
deephedge/            the Python package
  sim/                Heston model with exact sampling of the variance; Bates model (Heston with jumps)
  pricing/            Black-Scholes formulas; Heston prices and deltas from the characteristic function
  instruments/        payoffs of the hedged options; the variance swap (second hedging instrument)
  risk/               expected shortfall (CVaR) and entropic risk, the training objectives
  hedgers/            the paper's network (one per hedging date), the no-transaction band network,
                      rule-based hedges (deltas, Whalley-Wilmott band, fixed intervals, minimum-variance delta),
                      shared-weight networks for the real-data episodes, Sepp (2013) analytic framework
  train/              training and evaluation on simulated paths (with re-estimation of batch-norm statistics)
  eval/               evaluation metrics
  data/               hourly snapshots from the Tardis.dev files, hedging episodes, episode P&L
  run.py              command line: train and evaluate one configuration for one seed
experiments/          configuration files of the simulation experiments
scripts/              simulation experiments: make_jobs.py, launch.py (runs a job list on several GPUs),
                      analyze_replication.py, analyze_callspread.py, bn_check.py, benchmark_sim.py,
                      sepp_tables.py, spx_experiment.py
                      real data: tardis_download.sh, build_btc_episodes.py, build_episodes_kumar.py,
                      btc_classical_baselines.py, btc_sim_pretrain.py, btc_train.py and the btc_*.sh drivers
scripts/diagnostics/  the analyses behind the differences from the paper and from Kumar (2026)
tests/                checks against closed forms and published tables (Table A1 of the report)
data/                 (from the repository) hourly Deribit option snapshots of 75 days, hedging episodes, S&P 500 prices
results/              (results archive) one folder per experiment: configuration, metrics, trained weights, summaries
```

## Where the results of the report are

| Report | Result folder | Produced by |
|---|---|---|
| Table 1, Table A2, Figures A1, A2, A4 (replication) | `results/W2_W3_replication` | runs listed by `scripts/make_jobs.py`, then `scripts/analyze_replication.py` |
| Table A1 (implementation checks) | `tests/`, `results/W4_sepp` | `pytest`, `scripts/sepp_tables.py` |
| Table A3 (training setting, batch norm) | `results/W8_batch256` | runs listed by `scripts/make_jobs.py --w8-only`, `scripts/bn_check.py` |
| Figure 1, Tables A5 to A7 (benchmark) | `results/W8_benchmark_heston`, `results/W8_benchmark_bates`, `results/W8_mismatch_*` | `scripts/benchmark_sim.py` |
| Appendix A.4 (call spread, five markets, S&P 500) | `results/W3_R6_callspread`, `results/W3_R7_multiasset`, `results/W3_R8_spx` | `scripts/analyze_callspread.py`, `deephedge.run`, `scripts/spx_experiment.py` |
| Figure 2, Table A8 (real data, four windows) | `results/W6_btc_kumar`, `results/W6_btc_prelim2`, `results/W6_btc_rolling` | `scripts/btc_train.py`, re-evaluated by `scripts/btc_recheck.sh` |
| Table A9 (sensitivity) | `results/W8_btc_sensitivity` | `scripts/btc_sensitivity.sh` |
| Figure 3, Table A11 (training days) | `results/W9_learning_curve` | `scripts/btc_learning_curve.sh` |
| Appendix A.5, further checks | `results/W10_btc_checks` | `scripts/btc_checks.sh`, `scripts/diagnostics/kumar_episode_count.py` |
| Tables A12, A13 (Kumar's episode construction) | `results/W10_btc_checks/kumar_episodes` | `scripts/btc_checks_kumar_episodes.sh`, `scripts/diagnostics/kumar_episodes_subsets.py` |
| Table A14 (experiments 1, 3, 4 by training setting) | `results/W10_exp4_constlr`, `results/W10_evalmode` | `scripts/diagnostics/exp4_constant_lr.py`, `exp4_summary.py`, `evalmode_summary.py` |
| Table A15 (experiment 5) | `results/W10_exp5_reference`, `results/W10_exp5_constlr` | `scripts/diagnostics/exp5_reference_price.py`, `exp5_training_setup.py`, `exp5_band_rule.py` |
| Table A17 (variance swap in its natural unit) | `results/W11_natural_scale` | `scripts/diagnostics/natural_scale_runs.py`, `natural_scale_summary.py` |

## How to reproduce

Everything runs from this folder, with `data/` in place (see above). The results of every run are included, so each level can be done on its
own.

| Level | What it checks | Needs | Time |
|---|---|---|---|
| 0 | the environment and the tests | laptop | 5 minutes to install, 30 seconds for the 40 tests |
| A | the real-data experiments, from the included data | laptop CPU | 1.5 minutes to re-evaluate the saved models, 20 minutes to retrain the main experiment |
| B | the simulation experiments | one run: laptop CPU; all runs: GPU | one run: 30 minutes; the 110 main runs: about 1.5 hours on four RTX 4090 |

### 0. Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m pytest -q
```

Without `uv`: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt && .venv/bin/pip install --no-deps -e .`
The commands below assume the environment is active (`source .venv/bin/activate`).

### A. Real Bitcoin options

The split follows Kumar (2026): training up to 2022-07, validation 2023-05 to 2023-08, test 2023-09 to 2024-12, and the
held-out days of 2025-01 to 2026-07.

```bash
# A1. Re-evaluate the saved models (Table A8), 1.5 minutes. The comparison files results/W6_*/btc_paired*_recheck.csv
#     come out identical; btc_results*.csv differ only in a timing column
bash scripts/btc_recheck.sh

# A2. Retrain the main experiment into a new folder (five networks; real data only, pretrained and fine-tuned,
#     pretrained without fine-tuning); prints the differences to the delta hedge at the end. About 20 minutes.
#     Three of the shipped networks were trained on a GPU and the shipped pretraining is another run, so single
#     rows differ (up to 20 points for a network trained on 27 days of real data); the pattern is the same:
#     +22% to +71% real data only, +8% to +18% fine-tuned, -5% to -2% without fine-tuning in Kumar's window.
bash scripts/btc_rerun.sh results/rerun

# A3. The other real-data results
bash scripts/btc_sensitivity.sh                      # Kumar's architectures and cost convention, dropping wide quotes (Table A9)
bash scripts/btc_learning_curve.sh .venv/bin/python cpu   # 6 to 52 training days (Figure 3, Table A11), about 10 minutes
bash scripts/btc_checks.sh                           # early stopping that may keep the start; 32 and 36 training days (Appendix A.5)
python scripts/diagnostics/kumar_episode_count.py    # episode counts under 17 constructions (11,509 against Kumar's 11,546), 2 minutes
bash scripts/btc_checks_kumar_episodes.sh            # the experiment on episodes built as in Kumar's paper (Table A12), about 10 minutes
python scripts/diagnostics/kumar_episodes_subsets.py # pretrained networks inside and outside the entry filters (Table A13)

# A4. Rebuild the episode files from the hourly snapshots (optional, 10 seconds; the result equals data/episodes
#     up to the last floating-point digit)
python scripts/build_btc_episodes.py --tardis-dir /nonexistent --hourly-dir data/hourly --episodes-dir /tmp/episodes --log /tmp/episodes.log
python scripts/build_episodes_kumar.py               # the variant without entry filters -> data/episodes_nofilter
```

The raw exchange files are not needed. To start from them: `bash scripts/tardis_download.sh` (free first-of-month files of
Tardis.dev, daily quota, 0.4 to 5.7 GB per day) and `python scripts/build_btc_episodes.py --watch`.

### B. Simulation experiments

```bash
# B1. One run of the paper's first experiment (Heston, stock and variance swap, ES 0.5, no cost). On a laptop CPU:
#     15 minutes of training and 15 minutes to evaluate the network and the benchmarks on 200,000 test paths.
#     It prints the prices: we obtained 1.9469 for the deep hedge and 1.9483 for the model hedge
#     (shipped run of the same seed, trained on a GPU: 1.9445 and 1.9466; the paper: 1.94)
python -m deephedge.run --config experiments/base_heston.yaml --seed 0 --device cpu --set train.n_iter=8000 --out results/rerun_R1/seed0
# other experiments are the same file with overrides, e.g. experiment 3:  --set loss.alpha=0.99
#                                                           experiment 4:  --set loss.alpha=0.99 --set cost_eps=0.01 [--set model.use_prev=false]

# B2. All runs of the replication, the diagnosis and the benchmark (GPU)
python scripts/make_jobs.py --out jobs.txt --seeds 5 --diag-seeds 3
python scripts/make_jobs.py --out jobs_ntb.txt --diag-seeds 3 --ntb-only && cat jobs_ntb.txt >> jobs.txt
python scripts/launch.py jobs.txt --gpus 0,1,2,3 --per-gpu 5
python scripts/analyze_replication.py --results results --out results/W2_W3_replication
python scripts/benchmark_sim.py --models results/W4_I1_diagnosis --ntb results/W4_I1_ntb --out results/W4_I2_benchmark
python scripts/sepp_tables.py

# B3. Why our prices differ from the paper's in experiments 3 to 5 (laptop CPU)
python scripts/diagnostics/exp5_reference_price.py
python scripts/diagnostics/exp4_constant_lr.py --use_prev true --batch 256 --seed 0 --out results/rerun_constlr/b256_prev_true_seed0.json   # 5 minutes
python scripts/diagnostics/exp4_summary.py
python scripts/diagnostics/natural_scale_runs.py && python scripts/diagnostics/natural_scale_summary.py                                     # 2 h 20 min
```

A run directory holds `config.yaml`, `metrics.json` (the price of the deep hedge and of the benchmarks on the test paths),
`train.log` and `model.pt`. The ablations of November (batch size, swap formula, band reference) are listed by
`python scripts/make_jobs.py --w8-only`.
