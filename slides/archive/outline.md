# Slides outline (7 minutes + 3–5 minutes Q&A)

Narrative in one sentence: with transaction costs a hedging policy must learn *when not to trade*; we first verified how Buehler et al. achieve this, then showed why a recent real-data study did not, and finally tested the corrected design on real Bitcoin options.

| # | Slide | Time | Content |
|---|---|---|---|
| 1 | Title | 0:10 | Deep Hedging Revisited: replication and a real-data test on Bitcoin options. Group members. |
| 2 | Why hedging is hard | 0:45 | Short option → delta hedge; discrete time + costs break Black–Scholes; Whalley–Wilmott band intuition (one picture). |
| 3 | Deep hedging in one picture | 0:50 | Simulator → per-step networks with (log S, V, previous position) → terminal P&L → convex risk measure. Why the previous position matters. |
| 4 | Replication I: no cost | 0:50 | Fig 2/4 histogram: deep hedge ≈ Heston model hedge; price 1.95 vs paper 1.94. Table 1 ground truths. |
| 5 | Replication II: risk aversion and costs | 0:50 | Fig 6/7 trade-off (0.5 vs 0.99); Fig 5 with/without previous position (prices); Fig 10/11 slope ≈ 2/3. Two implementation lessons (variance-swap scale, batch-norm recalibration). |
| 6 | The puzzle | 0:40 | Kumar 2026 on real BTC options: all deep hedgers lose, 20.4 trades per 24-step episode; his networks lack the previous-position input. |
| 7 | Diagnosis in simulation | 0:45 | I1 figure: trades vs cost with/without the input; I2 benchmark table vs WW / Sepp / Leland. |
| 8 | Real Bitcoin data | 1:00 | Data pipeline (free Tardis snapshots, hourly episodes); results table with cluster-by-day CIs; pretraining ablation. |
| 9 | What we learned | 0:40 | Three takeaways + limitations (one day per month, preprint baseline, unit of risk aversion). |
| 10 | Backup slides | — | Sepp Table 2 reproduction; convergence study; WW tuning curve; data-quality notes; full result tables. |

Anticipated questions are listed in the project plan page (section 展示准备).
