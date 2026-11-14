# Deep Hedging Revisited (DSC 6013 final project)

Replication of Buehler, Gonon, Teichmann & Wood, *Deep Hedging* (Quantitative Finance, 2019),
plus a diagnosis of Kumar (2026)'s negative real-data result and a test on Deribit Bitcoin options.
Stage-by-stage notes (what was done, what matched the paper, what did not) are in `PROGRESS.md`.

## Deliverables

| What | File | How to open |
|---|---|---|
| Presentation (Chinese and English, switch with the language button) | `slides/deck.html` | download and open in a browser; arrow keys to step, `0` for the backup slides |
| Presentation as PDF | `slides/deck_zh.pdf`, `slides/deck_en.pdf` | 23 pages each, animations in their final state |
| Speaker script | `slides/讲稿.md`, `slides/讲稿.html` | the Markdown renders on GitHub; the HTML is the same text for offline reading |
| Report, English (the version to submit) | `report/report.md`, `report/report.docx` | main body under 2,000 words, appendix with tables A1 to A17 |
| Report, Chinese | `report/report_zh.md`, `report/report_zh.html` | paragraph-by-paragraph counterpart of the English report |
| Report in plain language (Chinese) | `report/report_zh_plain.md`, `report/report_zh_plain.html` | the same content explained step by step |
| Study handbook (Chinese, 14 chapters with a question bank) | `docs/study_guide/ch00` to `ch13`, `docs/study_guide/handbook.html` | the HTML is one self-contained page |
| What changed and why | `docs/changes_2026-11-11.md`, `docs/changes_2026-11-12.md`, `docs/changes_2026-11-14.md` | section 7 of the second file is the current wording of every conclusion; the third explains the episode count against Kumar (2026) and, in its section 5, compares experiments 3 to 5 with an independent reproduction and with training in the swap's natural unit |

The HTML files are self-contained; GitHub shows their source, so download them to view. Regenerate them after editing the Markdown:

```bash
python scripts/build_review_html.py --md report/report_zh.md --title 深度对冲复现报告 --out report/report_zh.html
python scripts/build_review_html.py --md report/report_zh_plain.md --title 深度对冲讲清楚版 --out report/report_zh_plain.html
python scripts/build_review_html.py --md slides/讲稿.md --title 汇报讲稿 --out slides/讲稿.html
python scripts/build_study_guide.py --out docs/study_guide/handbook.html --standalone
```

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
report/ slides/ report.md (main body <= 2000 words + appendices), content.yaml -> deck.pptx
```

## Environment

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]' python-docx python-pptx
.venv/bin/python -m pytest -q            # about one minute on a laptop
```

## Reproduce

```bash
# W1 ground truths
.venv/bin/python -m pytest -q tests/test_sim_pricing.py tests/test_sepp.py
# W2-W4 simulation experiments (GPU recommended; 110 runs take about 1.5 h on four RTX 4090)
python scripts/make_jobs.py --out jobs.txt --seeds 5 --diag-seeds 3
python scripts/make_jobs.py --out jobs_ntb.txt --diag-seeds 3 --ntb-only && cat jobs_ntb.txt >> jobs.txt
python scripts/launch.py jobs.txt --gpus 0,1,2,3 --per-gpu 5
python scripts/analyze_replication.py --results results --out results/W2_W3_replication
python scripts/benchmark_sim.py --models results/W4_I1_diagnosis --ntb results/W4_I1_ntb --out results/W4_I2_benchmark
python scripts/sepp_tables.py
# W5 real data (Tardis free first-of-month snapshots; the endpoint has a daily quota)
bash scripts/tardis_download.sh            # on the data machine, writes to ~/dh-data/tardis
python scripts/build_btc_episodes.py --watch
python scripts/btc_classical_baselines.py --by-day
# W6 learned hedgers on real data (+ simulation pretraining)
python scripts/btc_sim_pretrain.py --out results/W6_btc_pretrain
python scripts/btc_train.py --episodes ~/dh-data/episodes --out results/W6_btc --init_dir results/W6_btc_pretrain --tag _pretrained
python scripts/btc_train.py --episodes ~/dh-data/episodes --out results/W6_btc
# W7 deliverables
python scripts/build_report_docx.py --md report/report.md --out report/report.docx
python scripts/build_slides.py --spec slides/content.yaml --out slides/deck.pptx
```

## November 2026 revision (W8)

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
- `requirements.lock.txt` pins the environment (`uv pip install -r requirements.lock.txt`).
