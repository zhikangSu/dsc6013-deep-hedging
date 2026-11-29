# Deep Hedging Revisited (DSC 6013 final project)

Replication of Buehler, Gonon, Teichmann & Wood, *Deep Hedging* (Quantitative Finance, 2019),
plus a diagnosis of Kumar (2026)'s negative real-data result and a test on Deribit Bitcoin options.
Stage-by-stage notes (what was done, what matched the paper, what did not) are in `PROGRESS.md`.

## Deliverables

| What | File | How to open |
|---|---|---|
| Presentation (Chinese and English, switch with the language button) | `slides/deck.html` | download and open in a browser; arrow keys to step, `0` for the backup slides |
| Presentation as PDF | `slides/deck_en_main.pdf`, `slides/deck_zh_main.pdf` (as given, 15 pages; the English one is submitted); `slides/deck_en.pdf`, `slides/deck_zh.pdf` (with the 9 backup slides, 24 pages) | animations in their final state; CityU logo from `slides/deck/cityu_logo.svg` |
| Speaker script | `slides/讲稿.md`, `slides/讲稿.html` | the Markdown renders on GitHub; the HTML is the same text for offline reading |
| Speaker script, Chinese and English side by side | `slides/讲稿_中英对照.md`, `slides/讲稿_中英对照.html` | one table per slide, one row per click, with the estimated speaking time of each slide |
| Data | `data/` | hourly snapshots and hedging episodes of 75 days of Deribit Bitcoin options, S&P 500 daily prices; described in `data/README.md` |
| Report, English (the version to submit) | `report/report.pdf`, `report/report.docx` (source `report/report.md`) | cover page with group members and abstract; abstract and main body 1,996 words counting headings, tables and captions (our own check with `scripts/count_words.py`, not printed in the report); appendix A with tables A1 to A17; appendix B lists the code that produces the results (62 files in six groups, the core implementation first, index in Table B1, defined in `scripts/appendix_code.py`; highlighted listings with line numbers). The PDF is the reference layout |
| Report, Chinese | `report/report_zh.pdf`, `report/report_zh.md`, `report/report_zh.html` | paragraph-by-paragraph counterpart of the English report |
| Report in plain language (Chinese) | `report/report_zh_plain.md`, `report/report_zh_plain.html` | the same content explained step by step |
| Study handbook (Chinese, 14 chapters with a question bank) | `docs/study_guide/ch00` to `ch13`, `docs/study_guide/handbook.html` | the HTML is one self-contained page |
| What changed and why | `docs/changes_2026-11-11.md`, `docs/changes_2026-11-12.md`, `docs/changes_2026-11-14.md` | section 7 of the second file is the current wording of every conclusion; the third explains the episode count against Kumar (2026) and, in its section 5, compares experiments 3 to 5 with an independent reproduction and with training in the swap's natural unit |

The HTML files are self-contained; GitHub shows their source, so download them to view. Section D of *How to reproduce* regenerates them.

## Layout

```
deephedge/
  sim/          heston.py (exact CIR + Broadie-Kaya), bates.py (SVJ), gbm
  pricing/      bs.py, heston_cf.py (characteristic-function price, delta, dC/dv; GPU vectorised)
  instruments/  payoffs.py, variance_swap.py
  hedgers/      deep.py (paper's semi-recurrent policy), ntb.py (no-transaction band network),
                classical.py (model delta, BS delta, Leland, Whalley-Wilmott, time-based),
                sepp.py (Sepp 2013 analytic Sharpe-optimal hedging frequency + Monte Carlo),
                shared.py (shared-weight policies and P&L for variable-length real episodes)
  risk/         measures.py (CVaR in OCE form, entropic, quadratic)
  train/        loop.py (worlds, objectives, training, BN recalibration, evaluation)
  eval/         metrics.py, tables.py
  data/         tardis.py (streaming hourly snapshots), episodes.py (Kumar-style episodes, numpy P&L),
                episodes_torch.py (padded tensors, feature standardisation)
  run.py        CLI: one configuration, one seed
experiments/    base_heston.yaml (paper Section 5.2), base_bs.yaml (Figure 10 world)
scripts/        make_jobs.py, launch.py (multi-GPU queue), analyze_replication.py, benchmark_sim.py,
                sepp_tables.py, tardis_download.sh, build_btc_episodes.py, btc_classical_baselines.py,
                btc_sim_pretrain.py, btc_train.py, make_figures_btc.py, build_report_docx.py, build_slides.py
tests/          ground-truth checks (pricing, sampling, martingale property, Sepp tables, data pipeline, P&L)
results/        one directory per stage/experiment: config.yaml, metrics.json, pnl.pt, figures, csv
data/           hourly snapshots and episodes of the Deribit Bitcoin options, S&P 500 daily prices (data/README.md)
report/ slides/ report.md (main body <= 2000 words + appendices); deck/ (sources of the HTML presentation)
docs/           change notes, audit, study handbook
```

## How to reproduce

Everything below runs from the repository root. The data are in `data/` (see `data/README.md`) and the results of every
run are in `results/`, so each level can be done on its own.

| Level | What it checks | Needs | Time |
|---|---|---|---|
| 0 | the environment and the ground-truth tests | laptop | 5 minutes to install, 30 seconds for the 40 tests |
| A | the numbers in the report and the slides come from the saved results | laptop | 10 seconds |
| B | the real-data experiments, from the included data | laptop CPU | 1.5 minutes to re-evaluate the saved models, 20 minutes to retrain the main experiment |
| C | the simulation experiments | one run: laptop CPU; all runs: GPU | one run: 30 minutes; the 110 main runs: about 1.5 hours on four RTX 4090 |
| D | the documents: figures, slides, PDFs, Word and HTML files | laptop, Google Chrome for the PDFs | 5 minutes, of which 2 for each PDF |

### 0. Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m pytest -q
```

Without `uv`: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt && .venv/bin/pip install --no-deps -e .`
The commands below assume the environment is active (`source .venv/bin/activate`). The tests check the simulators and the
pricing formulas against closed forms, the martingale property of the instruments, Sepp's tables, the data pipeline and the P&L.

### A. From the saved results to the reported numbers

```bash
python scripts/deck/collect_data.py     # results/ and data/ -> slides/deck/data.json (every number on the slides)
python scripts/fill_report.py           # rewrites the tables marked AUTO in report/report.md and report/report_zh.md
git diff --stat report/ slides/deck/data.json    # prints nothing: the documents match the results
python scripts/count_words.py           # abstract and main body of the English report: 1,996 words counting headings, tables and captions
```

### B. Real Bitcoin options

The split follows Kumar (2026): training up to 2022-07, validation 2023-05 to 2023-08, test 2023-09 to 2024-12, and the
held-out days of 2025-01 to 2026-07. Everything runs on a laptop CPU.

```bash
# B1. Re-evaluate the saved models (Table 3 and Table A8 of the report), 1.5 minutes. The comparison files
#     results/W6_*/btc_paired*_recheck.csv come out identical; btc_results*.csv differ only in a timing column
bash scripts/btc_recheck.sh

# B2. Retrain the main experiment into a new folder (five networks; real data only, pretrained and fine-tuned,
#     pretrained without fine-tuning); prints the differences to the delta hedge at the end. About 20 minutes.
#     Three of the shipped networks were trained on a GPU and the shipped pretraining is another run, so single
#     rows differ (up to 20 points for a network trained on 27 days of real data); the pattern is the same:
#     +22% to +71% real data only, +8% to +18% fine-tuned, -5% to -2% without fine-tuning in Kumar's window.
bash scripts/btc_rerun.sh results/rerun

# B3. The other real-data results of the report
bash scripts/btc_sensitivity.sh                      # Kumar's architectures, his cost convention, dropping wide quotes (Table A9)
bash scripts/btc_learning_curve.sh .venv/bin/python cpu   # 6 to 52 training days (Figure 3, Table A11), about 10 minutes
bash scripts/btc_checks.sh                           # early stopping that may keep the start; 32 and 36 training days (Appendix A.5)
python scripts/diagnostics/kumar_episode_count.py    # episode counts under 17 constructions (11,509 against Kumar's 11,546), 2 minutes
bash scripts/btc_checks_kumar_episodes.sh            # the experiment on episodes built as in Kumar's paper (Table A14), about 10 minutes
python scripts/diagnostics/kumar_episodes_subsets.py # pretrained networks inside and outside the entry filters (Table A15)

# B4. Rebuild the episode files from the hourly snapshots (optional, 10 seconds; the result equals data/episodes
#     up to the last floating-point digit)
python scripts/build_btc_episodes.py --tardis-dir /nonexistent --hourly-dir data/hourly --episodes-dir /tmp/episodes --log /tmp/episodes.log
python scripts/build_episodes_kumar.py               # the variant without entry filters -> data/episodes_nofilter
```

The raw exchange files are not needed. To start from them: `bash scripts/tardis_download.sh` (free first-of-month files of
Tardis.dev, daily quota, 0.4 to 5.7 GB per day) and `python scripts/build_btc_episodes.py --watch`.

### C. Simulation experiments

```bash
# C1. One run of the paper's first experiment (Heston, stock and variance swap, ES 0.5, no cost). On a laptop CPU:
#     15 minutes of training and 15 minutes to evaluate the network and the benchmarks on 200,000 test paths.
#     It prints the prices: we obtained 1.9469 for the deep hedge and 1.9483 for the model hedge
#     (shipped run of the same seed, trained on a GPU: 1.9445 and 1.9466; the paper: 1.94)
python -m deephedge.run --config experiments/base_heston.yaml --seed 0 --device cpu --set train.n_iter=8000 --out results/rerun_R1/seed0
# other experiments are the same file with overrides, e.g. experiment 3:  --set loss.alpha=0.99
#                                                           experiment 4:  --set loss.alpha=0.99 --set cost_eps=0.01 [--set model.use_prev=false]

# C2. All runs of the replication, the diagnosis and the benchmark (GPU)
python scripts/make_jobs.py --out jobs.txt --seeds 5 --diag-seeds 3
python scripts/make_jobs.py --out jobs_ntb.txt --diag-seeds 3 --ntb-only && cat jobs_ntb.txt >> jobs.txt
python scripts/launch.py jobs.txt --gpus 0,1,2,3 --per-gpu 5
python scripts/analyze_replication.py --results results --out results/W2_W3_replication
python scripts/benchmark_sim.py --models results/W4_I1_diagnosis --ntb results/W4_I1_ntb --out results/W4_I2_benchmark
python scripts/sepp_tables.py

# C3. Why our prices differ from the paper's in experiments 3 to 5 (laptop CPU; see the list below for what each one does)
python scripts/diagnostics/exp5_reference_price.py
python scripts/diagnostics/exp4_constant_lr.py --use_prev true --batch 256 --seed 0 --out results/rerun_constlr/b256_prev_true_seed0.json   # 5 minutes
python scripts/diagnostics/exp4_summary.py
python scripts/diagnostics/natural_scale_runs.py && python scripts/diagnostics/natural_scale_summary.py                                     # 2 h 20 min
```

A run directory holds `config.yaml`, `metrics.json` (the price of the deep hedge and of the benchmarks on the test paths),
`train.log` and `model.pt`. The ablations of November are listed by `python scripts/make_jobs.py --w8-only`.

### D. Documents

```bash
python scripts/make_figures_w8.py                                  # figures of the report -> results/W8_figures
python scripts/deck/collect_data.py && python scripts/deck/build_deck.py   # slides/deck.html, slides/讲稿.md, slides/讲稿_中英对照.md
python scripts/deck/export_pdf.py --lang zh && python scripts/deck/export_pdf.py --lang en   # slides/deck_zh.pdf, slides/deck_en.pdf (Google Chrome)
python scripts/deck/export_pdf.py --lang en --no_backup --out slides/deck_en_main.pdf   # the submitted version, without the backup slides
python scripts/fill_report.py && python scripts/count_words.py --write
python scripts/build_report_pdf.py --md report/report.md --out report/report.pdf
python scripts/build_report_pdf.py --md report/report_zh.md --out report/report_zh.pdf --lang zh
python scripts/build_report_docx.py --md report/report.md --out report/report.docx
python scripts/build_review_html.py --md report/report_zh.md --title 深度对冲复现报告 --out report/report_zh.html
python scripts/build_review_html.py --md report/report_zh_plain.md --title 深度对冲讲清楚版 --out report/report_zh_plain.html
python scripts/build_review_html.py --md slides/讲稿.md --title 汇报讲稿 --out slides/讲稿.html
python scripts/build_review_html.py --md slides/讲稿_中英对照.md --title "汇报讲稿（中英对照）" --bilingual --out slides/讲稿_中英对照.html
python scripts/build_study_guide.py --out docs/study_guide/handbook.html --standalone
```

## What each later script does (November 2026)

After a project audit (`docs/audit_2026-11-10.md`) the benchmarks were extended and every document was revised; `docs/changes_2026-11-11.md` lists what changed and why. `docs/changes_2026-11-12.md` explains why our values differ from the paper's in experiments 3 to 5 (reference price of the cost exponent; convergence of the ES 0.99 networks).

- `scripts/benchmark_sim.py` now includes the closed-form minimum-variance delta (Heston and jump-aware Bates), bands and scalings around it, and paired bootstrap intervals on 500,000 common test paths (`results/W8_benchmark_*`, `results/W8_mismatch_*`).
- `scripts/btc_recheck.sh` re-evaluates the saved real-data models with paired day-cluster intervals and on the 2025-26 days nobody had touched; `scripts/btc_sensitivity.sh` adds evaluation without fine-tuning, Kumar's architectures and cost convention, and the drop-quote spread rule (`results/W8_btc_sensitivity`).
- `scripts/make_jobs.py --w8-only` lists the batch-size, swap-formula and band-reference ablations (`results/W8_batch256`, `results/W8_varswap_continuous`, `results/W8_ntb_mv`).
- `bash scripts/btc_learning_curve.sh .venv/bin/python cpu` trains on the 6, 12, 24, 36 and 52 most recent snapshot days before 2024-09 and tests on 2025-26 (`results/W9_learning_curve`, about 10 minutes on a laptop CPU).
- `python scripts/diagnostics/exp5_reference_price.py` recomputes the cost exponent of experiment 5 with the paper's reference price (the risk-neutral price) and compares our prices with the points of the paper's Figures 10 and 11 (`results/W10_exp5_reference`).
- `python scripts/diagnostics/exp4_constant_lr.py --use_prev true --batch 256 --seed 0 --out results/W10_exp4_constlr/b256_prev_true_seed0.json` trains experiment 4 (or 3, or 5, see its options) with the paper's stated setup, a constant learning rate, and prices every checkpoint under three batch-norm evaluation modes; `python scripts/diagnostics/exp4_summary.py` summarises all runs (`results/W10_exp4_constlr/summary.md`). About 5 minutes per run on a laptop CPU.
- `python scripts/diagnostics/exp5_training_setup.py` and `python scripts/diagnostics/exp5_band_rule.py` compare experiment 5 at all five cost levels with the paper's stated training setup and with tuned band rules (`results/W10_exp5_constlr`, `results/W10_exp5_reference/band_rule.md`).
- `bash scripts/btc_checks.sh` runs the real-data checks prompted by the audit of 2026-11-12: fine-tuning whose early stopping may keep the pretrained start (`btc_train.py --score_init`), and Kumar's split with the training set extended to 32 and 36 days (`results/W10_btc_checks`).
- `python scripts/diagnostics/natural_scale_runs.py` trains experiments 1, 3, 4 and the two extreme cost levels of experiment 5 (Heston) with the variance swap in its natural unit (`experiments/diag_heston_natural.yaml`, no x1000 quoting) and the paper's stated setup for 200,000 steps, pricing the current weights every 2,500 steps; `python scripts/diagnostics/natural_scale_summary.py` compares every checkpoint with all the numbers the paper reports (`results/W11_natural_scale/summary.md`). Ten runs in parallel take about 2 h 20 min on a 10-core laptop. The comparison with the independent reproduction github.com/lozlrc/deep-hedging is Table A16 of the report (its numbers are constants in `scripts/fill_report.py`).
- `python scripts/diagnostics/kumar_episode_count.py` counts the test episodes of Kumar's 16 days under 17 ways of building episodes (`results/W10_btc_checks/episode_count.txt`): without our entry filters and with wide quotes dropped there are 11,509 against his 11,546. `python scripts/build_episodes_kumar.py` rebuilds all episodes that way (needs `data/hourly`), `bash scripts/btc_checks_kumar_episodes.sh` reruns the real-data experiment on them under both cost conventions, and `python scripts/diagnostics/kumar_episodes_subsets.py` evaluates the pretrained networks separately inside and outside the original entry filters (`results/W10_btc_checks/kumar_episodes`). About 15 minutes on a laptop CPU. See `docs/changes_2026-11-14.md`.
- `python scripts/count_words.py` counts the main body of `report/report.md` (prose, and prose plus captions); `python scripts/deck/script_length.py` estimates the speaking time of the deck's notes.
- The presentation is a single HTML file: `python scripts/deck/collect_data.py && python scripts/deck/build_deck.py` writes `slides/deck.html` (arrow keys to advance, N notes, L language, D skin, O overview and backup slides) and `slides/讲稿.md`; `python scripts/deck/export_pdf.py --lang en` writes the PDF for submission.
- `python scripts/fill_report.py` regenerates the report tables marked AUTO from the result files; `python scripts/make_figures_w8.py` draws the report figures.
