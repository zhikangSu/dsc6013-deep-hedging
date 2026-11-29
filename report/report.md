**Group 8**

Group members:
Su Zhikang (59844749)
Luo Yincheng (60735364)

# Deep Hedging: Replication and Evidence from Bitcoin Options

November 29, 2026

DSC 6013 Final Project, Option A: replication of Buehler, Gonon, Teichmann and Wood, *Deep Hedging* (Quantitative Finance, 2019), with an extension to real Bitcoin options.

### Abstract

We replicate the five main experiments of Deep Hedging (Buehler et al., 2019) and repeat Kumar's (2026) test on Deribit Bitcoin options. Three experiments match the paper; at ES 0.99 our prices are lower, as in an independent reproduction. Replication depends on three details the paper omits. In simulation a closed-form rule explains most of the network's gain, and on real data no network beats the delta hedge significantly.

### Article Info

Keywords: deep hedging; transaction costs; expected shortfall; Heston model; replication; Bitcoin options

Code and data: [https://github.com/zhikangSu/dsc6013-deep-hedging](https://github.com/zhikangSu/dsc6013-deep-hedging)


<!-- Condensed translation of report/report_zh.md (the Chinese is slightly fuller). Word budget for the abstract and the main body together: 2000 words (references and appendices excluded); python scripts/count_words.py checks it (the count is for our own check and is not printed in the report). Blocks between AUTO markers are written by scripts/fill_report.py from the result files. -->

## 1. Background and Introduction

A bank that sells an option has to hedge it. In the Black–Scholes model (Black and Scholes, 1973) the hedge is the delta, the option's sensitivity to the underlying price, held in the underlying and rebalanced continuously at no cost; the rate at which delta changes with the price is the gamma. Neutralising gamma as well requires trading another option, which none of our hedges does. Real markets trade discretely and charge for each trade, and with proportional costs the optimal policy keeps the position inside a *no-trade band* around the delta that widens with gamma (Whalley and Wilmott, 1997).

Buehler et al. (2019) proposed to learn the hedge instead. A neural network maps the market state and the previous position to a new position and is trained on simulated paths to minimise a convex risk measure of the terminal P&L. Kumar (2026) applied deep hedging to Deribit Bitcoin options; his two LSTMs and one feed-forward network, none of which saw the previous position, did not beat classical baselines and traded almost every hour.

We replicate the five main experiments of Buehler et al., compare learned policies with tuned rules in simulation and repeat Kumar's test.

## 2. Research Questions

* **RQ0 (replication).** Can we reproduce the paper's five main experiments, and which implementation details decide success?
* **RQ1 (diagnosis).** Does removing the previous-position input reproduce, in simulation, the hourly trading Kumar reports?
* **RQ2 (benchmark).** With the stock as the only hedge, how much do learned policies gain over tuned rules, and does the gain require learning?
* **RQ3 (real data).** Does Kumar's negative result reproduce on Deribit data, and what do band structure, pretraining and more training days change?

## 3. Methodology

### 3.1 Market simulation

The replication uses the Heston (1993) model with the paper's parameters (ρ = −0.7; Appendix A.1) and thirty daily hedging dates. The liability is a short European at-the-money call (risk-neutral price 1.69), hedged with the stock and an idealised variance swap. Components were checked against closed forms (Table A1). Robustness experiments add jumps (Bates, 1996).

### 3.2 Policies and objectives

The deep hedge follows the paper: one network per hedging date with inputs (log S_k, V_k, δ_{k−1}), two hidden layers and batch normalisation. A trade costs ε|δ_k − δ_{k−1}|S_k. The objective is the expected shortfall (ES, or CVaR) at level α or the entropic risk. We train with Adam on 4,096 fresh paths per step (the paper uses 256) and a decaying learning rate.

Three details the paper does not mention decide whether the replication works. First, we quote the variance swap at 1000 times its natural unit, so that the optimal position is of order one instead of about 360. Second, we re-estimate the batch-norm statistics after training, which brings the ES 0.5 prices of five seeds from 2.00–165 to 1.95–1.96 (Table A3). Third, we price the swap by a discrete sum. On a discrete grid the paper's continuous-time formula (31) leaves an arbitrage, which the network exploits; the "price" then falls to between −1.6 and −2.3 (Appendix A.1).

The rule-based hedges target the Black–Scholes delta, the Heston model delta or, with the stock alone, the closed-form minimum-variance delta u_S + ρσu_V/S (plus a jump term in the Bates model). Around each target we tune a Whalley–Wilmott band, a rebalancing interval or a constant scaling on 200,000 validation paths. All strategies share 500,000 test paths, and differences carry paired bootstrap intervals.

### 3.3 Real Bitcoin data

We use the full Deribit option order book on the first day of each month from January 2020 to July 2026 (75 days; Tardis.dev, 2026). An episode is the hourly path of one contract within a day (4 to 24 steps, cut where the relative spread first exceeds 50%); there are 24,674. We keep contracts that start with moneyness 0.5–2 and 1–180 days to expiry, whereas Kumar applies no filter. The options are European calls and puts, quoted and settled in Bitcoin; each short position is valued at the USD mid price and hedged with the same-expiry future at 5 basis points per trade, including entry and liquidation.

Five policies use one network shared across steps: feed-forward networks without and with the previous position, Kumar's two architectures (a feed-forward network on the last four steps and a 32-unit LSTM), and a band network around the Black–Scholes delta (Imaki et al., 2021). Each is trained on real data only, pretrained on a simulator and fine-tuned for at least one epoch, or pretrained without fine-tuning. The simulator values options with the Black–Scholes formula at a fixed implied volatility, so the delta is close to optimal in it. Episodes of one day share one price path, so intervals are paired and clustered by day.

The split follows Kumar: 27 days up to July 2022 for training (4,650 episodes), four days in 2023 for validation and 16 days from September 2023 to December 2024 for testing (8,064 episodes). The 19 days of 2025–2026 (8,772 episodes), first evaluated after all modelling and tuning, form the held-out window.

## 4. Results Analysis and Discussion

### 4.1 Replication (RQ0)

**Table 1. Replication of the paper's five experiments (ours at convergence; 5 seeds, 3 for experiment 5).**

| Experiment | Paper | This project | Verdict |
|---|---|---|---|
| 1. Price, ES 0.5, no cost | 1.94 | 1.954 ± 0.006 | matches |
| 2. Position minus model delta, day 15 | within ±0.05 | mean 0.013, max 0.021 | matches |
| 3. Price, ES 0.99, no cost | 3.49 | 2.637 ± 0.006 (model hedge 3.37) | ours lower |
| 4. Cost 1%, ES 0.99: with / without previous position | 5.51 / 6.74 | 4.20 ± 0.02 / 4.23 ± 0.01 | ours lower |
| 5. Cost exponent, Black–Scholes / Heston | 0.69 / 0.71 | 0.70 ± 0.02 / 0.63 ± 0.004 | matches / lower at high cost |

Without costs our numbers match the paper (Table 1; Figure A1). In experiment 5, measured against the risk-neutral price as in the paper's Section 5.3.1, the Black–Scholes cost exponent is 0.70 against 0.69, with prices within 1% at every cost level (Table A15). In the Heston model they agree at low costs, but at high costs ours are lower (3.11 against 3.47). At ES 0.99 our prices are also lower, and at convergence removing the position input raises the price by 0.7%, against 22% in the paper.

The paper's ES 0.99 prices are not optimal, because feasible strategies do better. The untrained model hedge prices experiment 3 at 3.37, and an independent reproduction (lozlrc, n.d.) obtains 2.86 there and 4.61 with against 4.64 without the position input in experiment 4, close to our values under the paper's stated setup (Table A16). The paper's code is not public, and no training length, evaluation mode or swap unit reproduces all of its numbers, so the state of its networks remains unknown (Tables A14, A17).

### 4.2 Diagnosis in simulation (RQ1)

Removing the input does not explain the hourly trading. With the stock as the only hedge, ES 0.95 and Kumar's cost of 5 basis points, networks with and without the input reach practically the same price (4.648 against 4.652) and both rebalance at almost every step (Table A4). Under an expected-shortfall objective, frequent rebalancing is optimal at realistic costs and does not indicate a failed network.

### 4.3 Benchmark (RQ2)

The learned policies beat every rule at every cost level, but most of the gain does not require learning (Figure 1; Table A5). Without costs the network is 14.1% below the Black–Scholes delta (39.3% with jumps), and the closed-form minimum-variance delta is already 10.6% below it (37.4% with a jump term); in the Heston model the network is a further 4.0% lower. The reason is ρ = −0.7: variance tends to rise when the price falls, so fewer shares are needed. With costs the network is 3.0% to 4.5% below the tuned rule around the minimum-variance delta, and every paired interval excludes zero. In these models deep hedging mainly serves to reach a near-optimal strategy without a closed form, and learning adds 2.5% to 4.5%.

![Figure 1. ES 0.95 against cost in the Heston model (left); decomposition without costs in both models (right).](../results/W8_figures/benchmark_en.png)

### 4.4 Real Bitcoin options (RQ3)

Kumar's negative result reproduces (Figure 2; Table A8). Free-form networks (the four without a band) trained on real data alone are 22–71% worse than the hourly delta hedge, and his λ = 60 band does not differ significantly from it (−2.3%, interval −10% to +10%).

Pretrained networks without fine-tuning do not differ significantly from it either (−3.8% to +2.1%), but in the simulator their positions correlate 0.9999 with the delta. They have learned the delta, so this does not show that the simulator adds information. Fine-tuning does not help. All 15 fine-tuned models score worse on validation than their starting point, and the free-form ones are 7.8–10.5% worse than the delta hedge. The held-out window and four sensitivity checks agree (Tables A8, A9; Appendix A.5).

A likely cause is the small sample. The 4,650 training episodes come from only 27 days, and the networks fit the market direction of that period. Across 15 models the mean absolute deviation from the delta is almost proportional to the tail loss, about 6 percentage points per 0.01 shares (Figure 2).

![Figure 2. ES 0.95 relative to the hourly delta hedge with 95% day-clustered paired intervals: Kumar's window (top left), held-out window (top right), deviation from the delta against tail loss (bottom).](../results/W8_figures/btc_forest_en.png)

If sample size is the cause, more days should narrow the gap. We therefore train on the 6 to 52 most recent days before September 2024 and test on the held-out window (Figure 3; Table A11). The four free-form networks improve from 49–69% worse than the delta hedge with 6 days to 8–11% worse with 52, although differences between 12 and 36 days are within seed noise.

![Figure 3. Difference to the delta hedge by number of training days, held-out window; at right, 95% intervals at 52 days.](../results/W8_figures/lcurve_en.png)

### 4.5 Limitations

With one snapshot day per month, tail losses concentrate on a few days (in Kumar's window four days account for 90% of the worst 5%), so day-clustered intervals are rough and borderline ones change with the bootstrap seed. The direction of the results survives dropping any single day. Each architecture was pretrained once, trades are at mid, and the training-days experiment changes the number and age of days together. With his episode construction the findings hold, but pretrained free-form networks are 11–33% worse than the delta hedge on contracts outside the simulator's range (Tables A12, A13).

## 5. Conclusion

Three of the five replicated experiments match the paper; at ES 0.99 and at high costs in the Heston model our prices are lower, as in an independent reproduction.

First, the replication is sensitive to the quoting unit of the variance swap, the batch-norm statistics and the consistency between pricing and simulation; when one is wrong, the network fails to converge or exploits an arbitrage. Second, in simulation most of the network's gain over the Black–Scholes delta comes from the closed-form minimum-variance delta, and learning adds 2.5% to 4.5%. Third, on real Bitcoin options, networks trained directly are worse than the delta hedge (22–71% with 27 training days, 8–11% with 52), consistent with too little data. Networks pretrained on a simulator without fine-tuning have learned the delta and do not differ significantly from it within the simulator's contract range. No strategy is significantly better than the delta hedge.

In each case the network exploited every regularity in its training environment, including simulator inconsistencies and chance moves in a small sample, so the results depend mainly on the quality of that environment.

## References

* Bates, D. S. (1996). Jumps and stochastic volatility: exchange rate processes implicit in Deutsche mark options. *Review of Financial Studies* 9(1), 69–107.
* Black, F., Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy* 81(3), 637–654.
* Broadie, M., Kaya, Ö. (2006). Exact simulation of stochastic volatility and other affine jump diffusion processes. *Operations Research* 54(2), 217–231.
* Buehler, H., Gonon, L., Teichmann, J., Wood, B. (2019). Deep hedging. *Quantitative Finance* 19(8), 1271–1291.
* Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *Review of Financial Studies* 6(2), 327–343.
* Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.
* Kumar, S. (2026). Deep hedging under realistic market frictions: a regime-conditional empirical study of dynamic option hedging on Bitcoin options. arXiv:2608.29025.
* Leland, H. E. (1985). Option pricing and replication with transactions costs. *Journal of Finance* 40(5), 1283–1301.
* lozlrc (n.d.). deep-hedging: reproduction of the Deep Hedging papers. GitHub repository, https://github.com/lozlrc/deep-hedging (accessed 14 November 2026).
* Sepp, A. (2013). When you hedge discretely: optimization of Sharpe ratio for delta-hedging strategy under discrete hedging and transaction costs. *Journal of Investment Strategies* 3(1), 19–59.
* Tardis.dev (2026). Downloadable CSV files: Deribit options chain, free first day of each month. https://docs.tardis.dev/downloadable-csv-files (accessed October 2026).
* Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. *Mathematical Finance* 7(3), 307–324.
* Yahoo Finance (2026). S&P 500 index (^GSPC), daily prices, downloaded with the yfinance package. https://finance.yahoo.com (accessed October 2026).

## Appendix A. Supplementary tables and figures

### A.1 Implementation checks and replication details

Heston parameters as in the paper: κ = 1, θ = 0.04, σ = 2, ρ = −0.7, V₀ = 0.04, S₀ = 100, T = 30/365. They violate the Feller condition, so the variance is sampled from its exact transition law and the log-price follows the simplified Broadie–Kaya scheme, as in the paper. The Bates model adds Merton jumps (5 per year, mean −5%).

Training: Adam with a learning rate of 0.005 for the first 60% of the steps, then an exponential decay to 0.0003; 8,000 steps for the expected-shortfall experiments and 6,000 for the entropic ones, each on 4,096 fresh paths. The paper states the learning rate (0.005) and the batch size (256) and mentions neither a decay nor the number of steps. As in the paper's numerical examples (its Section 2.3), liquidation at maturity is free.

**Table A1. Reference values used to validate the implementation.**

| Check | Expected | Obtained |
|---|---|---|
| ATM call price under the paper's Heston parameters | 1.69 (paper) | characteristic-function price 1.692; simulated mean payoff 1.708, about 1% higher because the paper's scheme integrates the variance with the left-point rule |
| Conditional mean / variance of the exact CIR sampler | closed form | within 1% / 3% |
| Variance swap is a martingale | E[S²_T] = S²_0 | within 2% |
| Deep-hedge price, ES 0.5, no cost | 1.94 (paper) | 1.954 ± 0.006 (5 seeds) |
| Model-hedge price, ES 0.5, no cost | — | 1.948 ± 0.001 |
| Entropic price of the BS delta hedge, no cost (Black–Scholes model) | — | 2.354; deep hedge 2.358 (mean of 3 seeds) |
| Bates call price (Poisson mixture of Heston prices) | — | 2.567; simulation 2.564 ± 0.002 |
| Sepp Table 2, diffusion case I (u, c, p, f, N\*, Sharpe) | 0.5692%, 0.0151%, 0.2461%, 0.0004%, 239, 0.89 | 0.5692%, 0.0151%, 0.2461%, 0.0004%, 241, 0.88 |

Sepp's N\* differs by two units because of a misprint in the paper's cubic equation (3.14) (the coefficient 1/3 should be 8/27; the printed coefficient gives exactly 239); the Sharpe ratio differs by 0.01 because the paper uses rounded coefficients. In the jump-diffusion column u, c, p and f agree to two decimals; N\* and the C(N\*) computed from it differ slightly (case I: 139 vs 138 and 0.170% vs 0.163%; case II: C(N\*) 0.466% vs 0.438%) for reasons we did not identify. The analytic columns of Sepp's Tables 3, 5, 7 and 9 agree (results/W4_sepp/).

![Figure A1. Terminal hedging error of the deep hedge and the Heston model hedge without costs (ES 0.5), 200,000 test paths.](../results/W2_W3_replication/fig2_4_hist_nocost.png)

![Figure A2. Hedging-error densities of the strategies trained with ES 0.5 and ES 0.99 (log scale).](../results/W2_W3_replication/fig6_7_cvar_levels.png)

![Figure A3. Left: price of the two architectures at a 1% cost and ES 0.99, by training setting and evaluation mode (Table A14). Right: price increment (risk-neutral price q subtracted) against proportional cost under the entropic risk; hollow markers are the points of the paper's Figures 10 and 11 (Table A15).](../results/W8_figures/replication_gaps_en.png)

![Figure A4. Network delta minus model delta on day 15, on the grid of the paper's Figure 3.](../results/W2_W3_replication/fig3_delta_diff_k15.png)

**Table A2. The table under the paper's Figure 7: hedging error when both strategies charge the risk-neutral price q. "Mean loss part" is E[max(−X, 0)].**

| | Paper: mean loss part / ES 0.5 / ES 0.99 | This project |
|---|---|---|
| Strategy trained with ES 0.99 | 0.264 / 0.527 / 1.80 | 0.255 / 0.476 / 0.946 |
| Strategy trained with ES 0.5 | 0.151 / 0.253 / 2.36 | 0.131 / 0.263 / 1.74 |

**Table A3. Effect of the training setting on the price (means of 3 to 5 seeds; minimum and maximum across seeds in brackets). "Running averages" evaluates on the validation set with the batch-norm running statistics as left by training; "re-estimated" after re-estimating them on 200 fresh batches.**

<!-- AUTO:TABLE_A3 -->
| Training setting | Objective | Running averages (validation) | Re-estimated (validation) | Re-estimated (200k test paths) | Seeds |
|---|---|---|---|---|---|
| batch 4096, 8,000 steps (our setting) | ES 0.5 | 34.81 (2.00–165.03) | 1.955 ± 0.006 | 1.954 | 5 |
| batch 256, 30,000 steps | ES 0.5 | 1.96 (1.95–1.98) | 1.951 ± 0.003 | 1.951 | 3 |
| batch 4096, 8,000 steps (our setting) | ES 0.99 | 2.75 (2.66–2.90) | 2.642 ± 0.021 | 2.637 | 5 |
| batch 256, 8,000 steps | ES 0.99 | 2.97 (2.82–3.11) | 2.793 ± 0.038 | 2.796 | 3 |
| batch 256, 30,000 steps, decaying learning rate | ES 0.99 | 2.70 (2.69–2.71) | 2.684 ± 0.017 | 2.684 | 3 |
| batch 256, 30,000 steps, constant learning rate (the paper's setting) | ES 0.99 | 3.13 (2.95–3.33) | 2.873 ± 0.051 | 2.868 | 3 |
| reported in the paper | ES 0.5 / ES 0.99 | 1.94 / 3.49 | — | — | — |
<!-- /AUTO:TABLE_A3 -->

The running-average column of Table A3 is the value at the end of training. Under running averages the price fluctuates between checkpoints; Table A14 reports medians over the checkpoints during training.

The paper's variance-swap price (31) is a continuous-time formula. Used directly on the left-point grid, the last increment of the swap price is a deterministic function of the current variance, which is a riskless arbitrage; the network exploits it (over three seeds the ES 0.5 "price" becomes −1.6 to −2.3, with a mean P&L of +2.3) and the experiment is meaningless. We therefore price the swap with the discrete sum consistent with the simulator, an exact martingale on the grid. In this discrete scheme the last increment of the swap price is exactly zero and the network's swap position at that step is unconstrained.

### A.2 Diagnosis

**Table A4. Heston model, stock-only hedging, ES 0.95, 3 seeds: price / mean cost / number of the 30 steps on which the position changes by more than 0.01. Each configuration is evaluated on its own 200,000 test paths, hence differences of 0.01 to 0.04 from Table A5 (500,000 common paths).**

| Cost ε | With previous position | Without | Heston delta | BS delta |
|---|---|---|---|---|
| 0 | 4.57 / 0 / 27.1 | 4.57 / 0 / 27.3 | 5.89 | 5.31 |
| 0.05% | 4.67 / 0.13 / 26.2 | 4.68 / 0.11 / 26.3 | 6.03 | 5.42 |
| 0.2% | 4.93 / 0.35 / 24.8 | 4.96 / 0.26 / 23.8 | 6.46 | 5.76 |
| 0.5% | 5.32 / 0.58 / 20.9 | 5.42 / 0.51 / 22.5 | 7.36 | 6.47 |
| 1% | 5.82 / 0.91 / 18.3 | 6.01 / 0.82 / 21.1 | 8.95 | 7.75 |

The Heston delta is worse than the Black–Scholes delta because u_S is the stock leg of a two-instrument hedge with the variance swap; used alone it ignores the part of the variance risk that the correlation hedges, and the minimum-variance delta is the correct single-instrument target. The benefit of the position input does not come from trading less: the network with the input pays more in costs (0.91 vs 0.82) and has the thinner tail.

### A.3 Full benchmark

**Table A5. Benchmark summary: ES 0.95, stock-only hedging, 500,000 common test paths (standard error about 0.01). Last column: network with position input against the best rule, 95% paired interval.**

| Model, cost | BS delta | Best rule around BS delta | Min-variance delta | Best rule around it | Band network | Deep, no position | Deep, position | Network vs best rule |
|---|---|---|---|---|---|---|---|---|
| Heston, 0 | 5.29 | 4.96 | 4.73 | 4.73 | 4.99 | 4.55 | 4.54 | −4.0% [−4.1, −3.8] |
| Heston, 0.05% | 5.40 | 5.05 | 4.85 | 4.83 | 5.14 | 4.65 | 4.65 | −3.7% [−3.8, −3.6] |
| Heston, 0.2% | 5.73 | 5.32 | 5.21 | 5.07 | 5.49 | 4.93 | 4.91 | −3.2% [−3.3, −3.0] |
| Heston, 0.5% | 6.44 | 5.91 | 5.97 | 5.46 | 5.90 | 5.39 | 5.29 | −3.0% [−3.1, −2.9] |
| Heston, 1% | 7.71 | 6.45 | 7.29 | 6.05 | 6.57 | 5.96 | 5.78 | −4.5% [−4.7, −4.4] |
| Bates, 0 | 9.34 | 6.97 | 5.85 | 5.84 | 6.06 | 5.68 | 5.67 | −2.9% [−3.0, −2.7] |
| Bates, 1% | 11.74 | 8.23 | 7.83 | 7.04 | 7.52 | 6.98 | 6.80 | −3.4% [−3.6, −3.3] |

The band network is 4–9% worse than the rules around the minimum-variance delta (Tables A5, A6). Networks trained in the Heston model lose 9–29% against the best rule when evaluated in the Bates model, while the reverse costs 0.1% (Table A7). "Best rule" means the best within the three rule families of Section 3.2.

**Table A6. All cost levels and rules (ES 0.95; Heston model above, Bates model below).**

<!-- AUTO:TABLE_A6 -->
| Model, cost | No hedge | BS delta | Leland | WW band | Every m days | c × BS delta | Heston delta | Min-variance delta | Band (min-variance) | Band network | Band network (min-variance reference) | Deep, no position | Deep, position | Trades: band (min-var) / band network / deep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Heston, 0% | 8.43 | 5.29 | 5.29 | 5.29 | 5.29 | 4.96 (c=0.8) | 5.87 | 4.73 | 4.73 | 4.99 | 5.04 | 4.55 | 4.54 | 28 / 8 / 30 |
| Heston, 0.05% | 8.43 | 5.40 | 5.41 | 5.40 (λ=10000) | 5.40 (m=1) | 5.05 (c=0.8) | 6.01 | 4.85 | 4.83 (λ=10) | 5.14 | 5.12 | 4.65 | 4.65 | 23 / 5 / 30 |
| Heston, 0.1% | 8.43 | 5.51 | 5.53 | 5.50 (λ=0.02) | 5.51 (m=1) | 5.14 (c=0.8) | 6.15 | 4.97 | 4.91 (λ=5) | 5.32 | 5.17 | 4.75 | 4.74 | 22 / 4 / 30 |
| Heston, 0.2% | 8.43 | 5.73 | 5.76 | 5.59 (λ=0.05) | 5.73 (m=1) | 5.32 (c=0.8) | 6.44 | 5.21 | 5.07 (λ=2) | 5.49 | 5.45 | 4.93 | 4.91 | 20 / 4 / 30 |
| Heston, 0.5% | 8.43 | 6.44 | 6.41 | 5.91 (λ=0.1) | 6.44 (m=1) | 5.89 (c=0.75) | 7.33 | 5.97 | 5.46 (λ=2) | 5.90 | 5.99 | 5.39 | 5.29 | 19 / 4 / 30 |
| Heston, 1% | 8.43 | 7.71 | 7.43 | 6.45 (λ=0.2) | 7.33 (m=3) | 6.80 (c=0.7) | 8.91 | 7.29 | 6.06 (λ=2) | 6.57 | 7.07 | 5.96 | 5.78 | 18 / 2 / 30 |
| Bates, 0% | 10.55 | 9.34 | 9.34 | 9.34 | 9.34 | 6.97 (c=0.6) | 9.60 | 5.85 | 5.85 | 6.06 | — | 5.68 | 5.67 | 28 / 6 / 30 |
| Bates, 0.05% | 10.55 | 9.45 | 9.42 | 9.41 (λ=2) | 9.45 (m=1) | 7.03 (c=0.6) | 9.72 | 5.94 | 5.91 (λ=2) | 6.17 | — | 5.75 | 5.75 | 21 / 6 / 30 |
| Bates, 0.1% | 10.55 | 9.57 | 9.51 | 9.51 (λ=2) | 9.57 (m=1) | 7.10 (c=0.6) | 9.84 | 6.03 | 5.97 (λ=5) | 6.23 | — | 5.83 | 5.82 | 21 / 5 / 30 |
| Bates, 0.2% | 10.55 | 9.80 | 9.70 | 9.71 (λ=5) | 9.80 (m=2) | 7.24 (c=0.6) | 10.08 | 6.22 | 6.10 (λ=5) | 6.46 | — | 5.98 | 5.95 | 20 / 5 / 30 |
| Bates, 0.5% | 10.55 | 10.51 | 10.31 | 10.29 (λ=5) | 10.39 (m=5) | 7.65 (c=0.6) | 10.84 | 6.80 | 6.47 (λ=5) | 6.96 | — | 6.39 | 6.30 | 20 / 4 / 30 |
| Bates, 1% | 10.55 | 11.74 | 11.39 | 11.26 (λ=5) | 10.88 (m=15) | 8.23 (c=0.5) | 12.15 | 7.83 | 7.06 (λ=5) | 7.52 | — | 6.98 | 6.80 | 19 / 3 / 30 |
<!-- /AUTO:TABLE_A6 -->

The best rule around the Black–Scholes delta is the delta scaled by 0.8 for costs up to 0.2% and the Whalley–Wilmott band above; the tuned parameters lie inside their grids, except two in the row for the Bates model at a 1% cost (the scaled delta selects c = 0.5 and the rebalancing interval m = 15, both at the edge), so the value of the best rule around the Black–Scholes delta in that row (8.23) may be too high. A trade is counted when the position changes by more than 1e-4.

**Table A7. Model misspecification: policies trained in one model and evaluated in the other (ES 0.95; in brackets the difference to the best rule of the evaluation model).**

<!-- AUTO:TABLE_A7 -->
| Cost | Bates model: best rule | network trained in Bates | network trained in Heston | Heston model: best rule | network trained in Heston | network trained in Bates |
|---|---|---|---|---|---|---|
| 0% | 5.84 | 5.67 | 7.54 (+29.1%) | 4.73 | 4.54 | 4.73 (+0.1%) |
| 0.05% | 5.91 | 5.75 | 7.30 (+23.6%) | 4.83 | 4.65 | 4.82 (−0.1%) |
| 0.1% | 5.97 | 5.82 | 7.22 (+20.9%) | 4.91 | 4.74 | 4.90 (−0.2%) |
| 0.2% | 6.11 | 5.95 | 7.21 (+18.2%) | 5.07 | 4.91 | 5.05 (−0.3%) |
| 0.5% | 6.47 | 6.30 | 7.02 (+8.5%) | 5.46 | 5.29 | 5.42 (−0.6%) |
| 1% | 7.04 | 6.80 | 7.67 (+8.9%) | 6.05 | 5.78 | 5.92 (−2.2%) |
<!-- /AUTO:TABLE_A7 -->

With jumps the Black–Scholes delta improves the tail only slightly (no hedge 10.55, delta hedge 9.34): on a downward jump the short call gains, but the shares held as a hedge lose more and cannot be rebalanced in time. Holding fewer shares (0.35 initially rather than 0.51) removes most of that risk.

### A.4 Further replication

**Call spread K1 = 100, K2 = 101 (paper Figures 8–9), 5 seeds.** Without costs (ES 0.5) the deep hedge prices the spread at 0.721 ± 0.002 against 0.714 for the model hedge, and its position is a smoothed version of the spike in the model delta. At a 1% cost (ES 0.99) the model delta hedge trades back and forth around the strikes and costs push its price to 4.26; the network holds an almost flat position near 0.02 and prices the spread at 1.03 ± 0.05 (seeds 1.00 to 1.12). The payoff is capped at 1, so not hedging costs exactly 1.00: at this cost the network's conclusion is to hedge almost nothing.

![Figure A5. Call spread at a 1% cost: network position and Heston model delta on days 10 and 25.](../results/W3_R6_callspread/figures/callspread_cost1pct_cvar99.png)

**Five independent Heston markets hedged jointly (paper Section 5.4), quadratic loss, p0 = 5q, width 60, 3 seeds.** With one asset the network reaches within 1% to 8% of the model hedge's mean squared error in 8,000 steps (0.143–0.153 vs 0.141–0.143); with five assets the same budget gives 1.2 to 1.4 times the model hedge (0.86–1.03 vs 0.71), and 24,000 steps narrow the gap to 10% (0.782 vs 0.712) with the same 99% tail (11.49 vs 11.47). The method scales, but higher dimension needs more iterations (the paper uses 200,000).

**S&P 500 experiment (paper Section 5.5, simplified).** We use daily S&P 500 index levels from Yahoo Finance (2026). From January 2018 to July 2026 we take a 30-day window every ten trading days (216 overlapping windows), fit a GJR-GARCH(1,1)-t to the five preceding years of daily returns, train a deep hedge on paths of the fitted model (ES 0.75, no costs), and compare it on the realised path with a Black–Scholes delta hedge that uses the GARCH volatility forecast. On realised paths the ES 0.95 is 5.50 for the deep hedge and 5.90 for the delta hedge (7% lower), with similar mean P&L (−2.29 vs −2.21). This ES is the average of the 11 worst windows, the five worst of which all fall in January to March 2020; without early 2020 the gap shrinks to about 4%, and there are no interval estimates. The direction agrees with the small improvement the paper reports; no more can be said.

### A.5 Full real-data results

**Table A8. Four test windows: ES 0.95 relative to the hourly delta hedge (%), with 95% paired bootstrap intervals clustered by day.**

<!-- AUTO:TABLE_A8 -->
| Strategy | Kumar window, 2023-09 to 2024-12 | Held-out window, 2025-01 to 2026-07 | Rolling window, 2024-05 to 2024-11 | 2021-10 to 2021-12 |
|---|---|---|---|---|
| delta hedge ES 0.95 (USD) / test episodes / days | 396 / 8064 / 16 | 681 / 8772 / 19 | 442 / 4008 / 7 | 377 / 544 / 3 |
| *Rule* |  |  |  |  |
| Band rule, λ=60 (Kumar's) | −2.3 [−10, +10] | +5.1 [−0.5, +12] | −2.8 [−11, +8] | +30.3 [−7, +40] |
| Band rule (tuned) | −0.2 [−5, +4] | −0.2 [−3, +1] | −0.5 [−6, +5] | +7.7 [−0.5, +8] |
| *Trained on real data only* |  |  |  |  |
| Feed-forward | +31.6 [+4, +53] | +14.2 [+5, +21] | +64.5 [+19, +87] | −13.3 [−24, +16] |
| Feed-forward + previous position | +46.3 [+4, +79] | +24.5 [+7, +37] | +55.7 [+14, +77] | +8.0 [+2, +14] |
| Feed-forward, 4-step look-back | +21.7 [−0.6, +41] | +14.5 [+6, +24] | — | — |
| LSTM | +71.0 [+37, +100] | +40.2 [+19, +58] | — | — |
| Band network | +5.1 [−4, +16] | +1.4 [−0.5, +3] | +21.9 [+3, +37] | +9.5 [−7, +10] |
| *Simulator-pretrained, fine-tuned on real data (at least one epoch)* |  |  |  |  |
| Feed-forward | +8.6 [+1, +15] | +0.7 [−4, +5] | +35.4 [+14, +47] | −17.9 [−24, +3] |
| Feed-forward + previous position | +10.5 [+2, +17] | +0.3 [−5, +5] | +40.5 [+16, +53] | −26.0 [−34, +4] |
| Feed-forward, 4-step look-back | +8.5 [+0.2, +14] | +3.0 [+1, +4] | — | — |
| LSTM | +7.8 [+0.6, +13] | −0.8 [−4, +2] | — | — |
| Band network | −0.6 [−3, +2] | +0.4 [−1, +2] | −0.9 [−3, +1] | −0.1 [−2, +2] |
| *Simulator-pretrained, not fine-tuned* |  |  |  |  |
| Feed-forward | +2.1 [−0.6, +5] | +0.3 [−0.6, +1] | +2.9 [−0.7, +5] | −9.2 [−11, +1] |
| Feed-forward + previous position | +1.9 [−0.2, +4] | +0.1 [−0.9, +0.9] | +2.2 [−0.2, +4] | −6.9 [−9, +2] |
| Feed-forward, 4-step look-back | −3.8 [−10, +4] | +2.0 [−2, +5] | — | — |
| LSTM | −3.0 [−7, +2] | +2.9 [−2, +7] | — | — |
| Band network | −0.8 [−3, +2] | +0.6 [−2, +2] | −1.1 [−4, +2] | +4.3 [−0.6, +5] |
<!-- /AUTO:TABLE_A8 -->

The rolling 2024 window trains on the months just before the test period together with 2020–2021 (26 days) and validates on March–April 2024; trained on the six most recent days alone, the three networks trained from scratch are 117% to 154% worse than the delta hedge. The 2021 window has three test days and very wide intervals; training and test share a regime there, and the feed-forward network trained from scratch holds 0.07 shares more than delta and earns about 70 USD more per episode, with a lower point estimate of the tail loss (−13%, interval including zero). Once the regime changes, the same deviation becomes tail loss. In Kumar's window early stopping halts 12 of 15 fine-tuning runs after the first epoch, which already makes the free-form networks worse. In all four windows the validation set drives the Whalley–Wilmott risk aversion to the top of its grid (2000), a band of almost zero width: validation prefers no band.

**Table A9. Sensitivity in Kumar's window: Kumar's cost convention (2.5 basis points per trade, no liquidation charge, band width computed from k = 5 basis points), and in addition dropping wide-spread quotes instead of truncating episodes. Entries are differences to the delta hedge in %, with 95% intervals.**

<!-- AUTO:TABLE_A9 -->
| Strategy | Main: 5 bps, liquidation charged, truncation | Kumar's cost convention, truncation | Kumar's cost convention, wide quotes dropped | Kumar's cost convention, 2025–2026 days |
|---|---|---|---|---|
| delta hedge ES 0.95 (USD) / test episodes / days | 396 / 8064 / 16 | 364 / 8064 / 16 | 371 / 8507 / 16 | 622 / 8772 / 19 |
| *Rule* |  |  |  |  |
| Band rule, λ=60 (Kumar's) | −2.3 [−10, +10] | −1.6 [−9, +11] | −3.0 [−12, +11] | +6.1 [+0.3, +13] |
| Band rule (tuned) | −0.2 [−5, +4] | +0.5 [−4, +6] | −0.2 [−5, +5] | +0.2 [−2, +1] |
| *Trained on real data only* |  |  |  |  |
| Feed-forward | +31.6 [+4, +53] | +34.2 [+5, +56] | +27.8 [+4, +47] | +18.9 [+8, +26] |
| Feed-forward + previous position | +46.3 [+4, +79] | +27.7 [+4, +48] | +28.3 [+3, +50] | +18.9 [+8, +29] |
| Feed-forward, 4-step look-back | +21.7 [−0.6, +41] | +21.3 [−0.8, +40] | +22.5 [+0.3, +41] | +26.8 [+9, +40] |
| LSTM | +71.0 [+37, +100] | +78.4 [+42, +110] | +89.0 [+45, +126] | +45.9 [+23, +65] |
| Band network | +5.1 [−4, +16] | +5.0 [−4, +16] | +4.2 [−5, +17] | +2.0 [−0.1, +4] |
| *Simulator-pretrained, fine-tuned on real data (at least one epoch)* |  |  |  |  |
| Feed-forward | +8.6 [+1, +15] | +9.3 [+1, +15] | +9.4 [+0.8, +15] | +0.8 [−3, +5] |
| Feed-forward + previous position | +10.5 [+2, +17] | +12.9 [+2, +20] | +11.1 [+0.7, +18] | +0.8 [−4, +5] |
| Feed-forward, 4-step look-back | +8.5 [+0.2, +14] | +10.9 [+2, +18] | +10.5 [+0.5, +16] | +1.6 [+0.2, +3] |
| LSTM | +7.8 [+0.6, +13] | +8.6 [+0.9, +14] | +8.0 [+0.3, +13] | −0.1 [−3, +3] |
| Band network | −0.6 [−3, +2] | −0.3 [−2, +2] | −0.4 [−2, +2] | +0.5 [−0.9, +2] |
| *Simulator-pretrained, not fine-tuned* |  |  |  |  |
| Feed-forward | +2.1 [−0.6, +5] | −2.1 [−4, +0.5] | — | +2.6 [−0.5, +6] |
| Feed-forward + previous position | +1.9 [−0.2, +4] | −5.2 [−10, +1] | — | +6.5 [−1, +12] |
| Feed-forward, 4-step look-back | −3.8 [−10, +4] | −2.7 [−8, +4] | — | +2.6 [−1, +6] |
| LSTM | −3.0 [−7, +2] | −3.0 [−7, +2] | — | +3.8 [−0.8, +8] |
| Band network | −0.8 [−3, +2] | −0.5 [−2, +2] | — | +0.7 [−1, +2] |
<!-- /AUTO:TABLE_A9 -->

**Table A10. Differences from the setting of Kumar (2026).**

| Item | Kumar (2026) | Our main result |
|---|---|---|
| Trading cost | \|Δδ\|·S·k/2 per trade with k = 5 basis points; no liquidation cost described | 5 basis points per trade, entry and liquidation charged |
| Mean cost of the delta hedge | 9.70 USD | 32.6 USD; 9.19 USD under his convention, 8.77 USD with his episode construction as well |
| Entry filters | none described | at the first step: moneyness 0.5 to 2, 1 to 180 days to expiry, implied volatility 5% to 300% |
| Wide spreads | quotes with a spread above 50% are dropped | the episode is truncated at the first such quote |
| Test episodes | 11,546 | 8,064; 8,507 with dropping; 11,509 with dropping and no entry filters |
| Networks | two LSTMs (32 units), one feed-forward network on the last four steps | five (Section 3.3) |
| Tail metric | negative in his table (−885), opposite in sign to his equation (9) | losses positive (396 USD; 407 USD with his episode construction and cost convention) |

Under his cost convention our delta hedge costs 9.19 USD on average against the 9.70 USD he reports, so we read his cost definition as he intends. The difference in the episode count comes from our entry filters: without them and with wide quotes dropped we obtain 11,509 episodes against his 11,546 (0.3% apart); the filters that matter are maturity (1,958 more episodes without it) and moneyness (969 more). The magnitude of his tail metric is not reproduced. The metric is very sensitive to how wide quotes are handled: across the 17 episode constructions we tried (`results/W10_btc_checks/episode_count.txt`), the ES 0.95 of the delta hedge under his cost convention is 364 to 407 USD with a 50% spread cap and 750 to 1,012 USD without one. His 885 lies in the second range, although his paper says such quotes are dropped; no construction matches his episode count, tail metric and mean cost together, so we could not confirm which step differs. His limitations and future work list architectures with gating or thresholds, validated simulation pretraining and several test windows, and he states that the tail advantage of the Whalley–Wilmott band is not significant at his sample size.

**Table A11. Training-days experiment: ES 0.95 relative to the hourly delta hedge (%), with 95% paired bootstrap intervals clustered by day. The test set is the held-out window (19 days, 8,772 episodes, delta-hedge ES 0.95 of 681 USD); five seeds per architecture.**

<!-- AUTO:TABLE_A11 -->
| Strategy | 6 days (3,512 episodes) | 12 days (5,867 episodes) | 24 days (8,815 episodes) | 36 days (10,948 episodes) | 52 days (13,705 episodes) |
|---|---|---|---|---|---|
| *Trained on real data only* |  |  |  |  |  |
| Feed-forward | +49.3 [+13, +85] | +21.5 [+7, +36] | +19.2 [+7, +31] | +16.8 [+4, +33] | +10.6 [+2, +21] |
| Feed-forward + previous position | +51.2 [+14, +84] | +18.3 [+6, +29] | +17.7 [+5, +30] | +13.8 [+2, +27] | +10.3 [+2, +19] |
| Feed-forward, 4-step look-back | +58.3 [+18, +96] | +16.6 [+5, +26] | +14.1 [+4, +22] | +11.0 [+2, +23] | +9.7 [+1, +20] |
| LSTM | +68.7 [+33, +99] | +63.7 [+32, +93] | +26.2 [+12, +37] | +17.9 [+8, +27] | +7.7 [+3, +12] |
| Band network | +19.1 [+3, +32] | +2.3 [−1, +5] | +1.8 [−2, +5] | +1.4 [−2, +4] | +1.6 [−2, +4] |
| *Simulator-pretrained, fine-tuned on real data (at least one epoch)* |  |  |  |  |  |
| Feed-forward | +34.0 [+6, +53] | +5.5 [−1, +13] | +4.7 [−0.9, +12] | +4.1 [−0.7, +10] | +4.4 [+1, +8] |
| Feed-forward + previous position | +34.6 [+6, +52] | +5.0 [−1, +11] | +3.6 [−1, +9] | +2.3 [−0.8, +6] | +2.0 [−0.1, +4] |
| Feed-forward, 4-step look-back | +27.2 [+4, +43] | +5.4 [−2, +13] | +4.1 [−3, +10] | +3.0 [−2, +7] | +1.7 [−0.5, +4] |
| LSTM | +27.2 [+8, +43] | +4.1 [+0.9, +7] | +3.6 [−2, +9] | +2.1 [−0.4, +4] | +2.7 [−0.8, +6] |
| Band network | +34.7 [+6, +64] | +0.5 [−1, +2] | +0.8 [−1, +3] | +0.4 [−1, +2] | +0.2 [−1, +1] |
| *Simulator-pretrained, not fine-tuned* |  |  |  |  |  |
| Feed-forward | +0.3 [−0.6, +1] | 〃 | 〃 | 〃 | 〃 |
| Feed-forward + previous position | +0.1 [−0.9, +0.9] | 〃 | 〃 | 〃 | 〃 |
| Feed-forward, 4-step look-back | +2.0 [−2, +5] | 〃 | 〃 | 〃 | 〃 |
| LSTM | +2.9 [−2, +7] | 〃 | 〃 | 〃 | 〃 |
| Band network | +0.6 [−2, +2] | 〃 | 〃 | 〃 | 〃 |
<!-- /AUTO:TABLE_A11 -->

The training set is the k most recent snapshot days before September 2024 and the validation set the four days of September to December 2024. Networks without fine-tuning do not use the training set and are listed once. The split differs from that of Table A8 (27 training days up to July 2022), so the two tables cannot be compared entry by entry; taking the most recent k days changes the number of days and their age together. The held-out window serves only as the test set here; no model was selected on it. From 12 training days on, fine-tuned networks are 0% to +6% from the delta hedge and networks without fine-tuning 0% to +3%.

**Further checks (`results/W10_btc_checks/`).** (1) If early stopping in fine-tuning is allowed to keep the starting weights, all 15 fine-tuned models of Kumar's window keep them, and the result is identical to the row without fine-tuning. (2) Adding the days that had not been downloaded in time: trained up to December 2022 (32 days, 5,653 episodes), the four free-form networks are 19% to 70% worse than the delta hedge in Kumar's window and 21% to 38% worse in the held-out window; trained up to April 2023 (36 days), 23% to 99% and 13% to 43%. The band network is at +2% (Kumar's window) and +1% (held-out window) in both cases, with intervals that include zero. (3) Concentration of the tail: in Kumar's window, 36% of the worst 5% of the delta hedge's outcomes (403 episodes) come from the single day 1 May 2024 and 90% from four days; ten of the 16 days contribute less than 1% each. In the held-out window the five most affected days contribute 61%.

**Rerun with Kumar's episode construction (`scripts/btc_checks_kumar_episodes.sh`).** All episodes were rebuilt without the three entry filters and with quotes above a 50% spread dropped: 7,083 training episodes on 27 days, 11,509 episodes in Kumar's window (16 days) and 13,399 in the held-out window (19 days). The versions trained on real data only and pretrained without fine-tuning were rerun under both cost conventions (Table A12). The four free-form networks trained directly remain worse than the delta hedge, the band network and Kumar's λ = 60 band do not differ significantly from it, and no strategy is better than the delta hedge. The four pretrained free-form networks without fine-tuning are worse than in the main result (+5% to +9% against −3.8% to +2.1%). Splitting the test episodes by whether the contract starts inside the original entry filters (Table A13) shows that the difference comes entirely from the episodes outside: inside, the networks do not differ significantly from the delta hedge; outside they are 11% to 33% worse, and 54% to 149% worse on the 746 episodes with moneyness outside 0.5 to 2. The pretraining simulator draws maturities of 1.5 to 120 days and moneyness of 0.6 to 1.8, so the networks never saw such contracts. Outside the filters the band network sets its band width to zero and holds the delta.

**Table A12. Rerun with Kumar's episode construction: difference in ES 0.95 to the hourly delta hedge (%), with 95% paired bootstrap intervals clustered by day. Networks trained on real data only are averages over 3 seeds; pretrained networks without fine-tuning are single models.**

<!-- AUTO:TABLE_A12 -->
| Strategy | Our cost convention: Kumar's window | Our cost convention: held-out window | Kumar's cost convention: Kumar's window | Kumar's cost convention: held-out window |
|---|---|---|---|---|
| delta hedge ES 0.95 (USD) / test episodes / days | 439 / 11509 / 16 | 1105 / 13399 / 19 | 407 / 11509 / 16 | 1045 / 13399 / 19 |
| *Rule* |  |  |  |  |
| Band rule, λ=60 (Kumar's) | −2.3 [−9, +7] | +1.8 [−0.2, +4] | −1.7 [−9, +8] | +2.1 [0, +4] |
| Band rule (tuned) | −0.5 [−3, +3] | −0.2 [−0.7, +0.2] | −0.1 [−3, +4] | 0.0 [−0.5, +0.3] |
| *Trained on real data only* |  |  |  |  |
| Feed-forward | +20.8 [+3, +34] | +6.4 [+1, +10] | +20.6 [+6, +32] | +7.2 [+2, +11] |
| Feed-forward + previous position | +27.3 [+4, +46] | +11.4 [+3, +18] | +26.7 [+5, +45] | +12.0 [+3, +18] |
| Feed-forward, 4-step look-back | +14.6 [+2, +25] | +7.2 [+2, +12] | +13.9 [+3, +23] | +8.2 [+2, +14] |
| LSTM | +36.6 [+18, +52] | +8.2 [+0.8, +15] | +42.0 [+19, +60] | +8.9 [+0.7, +16] |
| Band network | +2.5 [−4, +10] | +0.3 [−0.6, +1] | +3.4 [−3, +12] | +0.6 [−0.4, +2] |
| *Simulator-pretrained, not fine-tuned* |  |  |  |  |
| Feed-forward | +7.7 [+0.7, +14] | +0.9 [−1, +3] | +2.2 [−0.7, +8] | +2.0 [+0.6, +4] |
| Feed-forward + previous position | +4.6 [+2, +9] | +2.1 [+0.3, +4] | +4.9 [−7, +20] | +9.8 [+3, +17] |
| Feed-forward, 4-step look-back | +9.2 [+0.4, +19] | +2.8 [+1, +5] | +17.2 [+3, +31] | +5.7 [+2, +9] |
| LSTM | +5.7 [−1, +15] | +4.1 [+1, +8] | +7.0 [−1, +18] | +6.0 [+2, +11] |
| Band network | −0.8 [−2, +1] | +0.1 [−0.4, +0.6] | −0.4 [−2, +1] | +0.1 [−0.3, +0.6] |
<!-- /AUTO:TABLE_A12 -->

**Table A13. Pretrained networks without fine-tuning, split by whether the contract starts inside the original entry filters (moneyness 0.5 to 2, 1 to 180 days to expiry). The ES 0.95 of each column is computed on that subset alone.**

<!-- AUTO:TABLE_A13 -->
| Strategy (pretrained, not fine-tuned) | Kumar's window, our cost, inside | Kumar's window, our cost, outside | Kumar's window, Kumar's cost, inside | Kumar's window, Kumar's cost, outside | held-out window, our cost, inside | held-out window, our cost, outside |
|---|---|---|---|---|---|---|
| Episodes / delta hedge ES 0.95 (USD) | 8507 / 404 | 3002 / 536 | 8507 / 371 | 3002 / 508 | 9566 / 833 | 3833 / 1781 |
| Feed-forward | +1.7 [−0.8, +4] | +19.4 [+2, +30] | −2.2 [−4, +0.5] | +10.3 [+6, +16] | +0.2 [−0.3, +0.8] | +1.0 [−2, +4] |
| Feed-forward + previous position | +1.4 [−0.5, +3] | +10.6 [+5, +16] | −5.0 [−10, +2] | +16.3 [−7, +30] | −0.1 [−0.6, +0.6] | +2.3 [−0.3, +5] |
| Feed-forward, 4-step look-back | −4.0 [−11, +4] | +32.6 [+6, +52] | −3.1 [−8, +4] | +46.1 [+11, +67] | +0.8 [−1, +3] | +3.4 [+0.6, +7] |
| LSTM | −3.1 [−8, +2] | +19.7 [+8, +33] | −3.1 [−7, +2] | +21.7 [+6, +38] | +1.3 [−1, +4] | +5.0 [+1, +9] |
| Band network | −1.1 [−3, +2] | 0.0 [−0.1, +0.1] | −0.5 [−2, +2] | 0.0 [0, +0.1] | +0.3 [−0.7, +1] | 0.0 [−0.1, 0] |
<!-- /AUTO:TABLE_A13 -->

### A.6 Differences from the paper's values in experiments 3 to 5

**Table A14. The three expected-shortfall experiments: price by training setting and evaluation mode. The three constant-learning-rate rows are medians over checkpoints, with interquartile ranges in brackets (experiment 4: 5 seeds, steps 10,000 to 30,000; experiment 3: 3 seeds, steps 7,500 to 20,000; experiment 1: 3 seeds, steps 5,000 to 12,500, with minimum and maximum in brackets in the two running-average cells); the last column is the median, over pairs with the same seed and step, of the ratio of the two architectures' prices in experiment 4. The two decaying-rate rows are means at the end of training.**

<!-- AUTO:TABLE_A14 -->
| Training setting; evaluation | Experiment 1: ES 0.5, no cost | Experiment 3: ES 0.99, no cost | Experiment 4: position input | Experiment 4: no position input | no input / input |
|---|---|---|---|---|---|
| Reported in the paper | 1.94 | 3.49 | 5.51 | 6.74 | 1.22 |
| Batch 256, constant learning rate; running averages, momentum 0.1 | 13 (2.4–212) | 3.48 (3.36–3.85) | 5.21 (5.06–5.72) | 6.98 (6.52–8.04) | 1.28 |
| Same; running averages, momentum 0.01 | 70 (3.5–5719) | 6.91 (5.37–8.32) | 7.93 (7.06–12.72) | 10.68 (10.01–12.54) | 1.33 |
| Same; statistics re-estimated | 2.00 (1.99–2.02) | 2.93 (2.91–2.96) | 4.58 (4.55–4.63) | 4.62 (4.59–4.64) | 1.01 |
| Batch 256, decaying learning rate; re-estimated | 1.95 | 2.68 | 4.23 ± 0.01 | 4.27 ± 0.01 | 1.01 |
| Batch 4096, decaying learning rate; re-estimated (our setting) | 1.95 | 2.64 | 4.20 | 4.23 | 1.01 |
<!-- /AUTO:TABLE_A14 -->

Table A14 shows three things. First, without learning-rate decay the weights themselves price 9% to 11% above the converged value (2.93 against 2.64, 4.58 against 4.20), still below the paper. Second, evaluating these networks with running averages raises the prices of experiments 3 and 4 to 3.48 and to 5.21 against 6.98, close to the paper; the network without the position input rises more, being priced above the other in 80% of 45 pairs with the same seed and step, with a median ratio of 1.28 (1.22 in the paper). When the running averages disagree with the current weights, the positions fluctuate from step to step, and the mean transaction cost rises from 1.30 to 1.73 with the position input and from 1.44 to 2.86 without it. Third, with re-estimated statistics the ratio is 1.01, and it is still 1.01 after the learning rate has decayed.

We do not conclude that the paper evaluated its networks in this way. The same evaluation gives 13 in experiment 1 (between 2.4 and 212 across checkpoints), where the paper reports 1.94, and 5.4 in the Black–Scholes cost experiment, where the paper has 4.09 (Table A15). With TensorFlow's default momentum (0.01) the two prices of experiment 4 are 7.93 and 10.68, above the paper's. Leaving batch normalisation in training mode at evaluation (each batch of 256 paths normalised with its own statistics) gives almost the same prices as re-estimation (less than 1% higher).

A short training run is the other situation that gives similar values. Under the paper's setting both architectures of experiment 4 price at 7.39 after 1,000 steps and at 6.21 and 6.07 after 1,250, and at a given step seeds differ by up to 1.8; the mean loss (2.65 for both networks), standard deviation (0.88 and 1.23) and mean cost (0.96) read off the histogram in the paper's Figure 5 are close to those of our networks at 1,000 to 1,250 steps (mean loss 2.65 to 2.71, standard deviation 0.96 to 1.20, mean cost 0.95 to 1.01). Experiment 3 prices at 3.44 to 3.54 between steps 3,000 and 3,750. But after so few steps experiment 1 prices at 2.06 to 2.24, against the paper's 1.94. No single training and evaluation procedure that we tried reproduces all of the paper's values.

The paper's network trained with ES 0.5 has the same ES 0.5 as our model hedge (0.253 against 0.254), but its worst-1% loss is 2.36, above our model hedge (1.70, Table A2) and our converged network (1.74). This does not require the two simulations to differ: under the paper's stated setup (no learning-rate decay) our network is between 1.87 and 2.35 across the checkpoints of steps 5,000 to 12,500 (median 2.02), and the independent reproduction reports 2.14. The argument that the model hedge needs only 3.37, so that 3.49 is not optimal, assumes that the paper's simulation is the same as ours; the risk-neutral price, the price and positions of experiment 1 and the five Black–Scholes prices all agree with the paper, and the independent reproduction prices the model hedge at 3.42.

**Table A15. Price against proportional cost under the entropic risk (λ = 1). The paper's values are read off the positions of the points in its Figures 10 and 11, with the vertical axis calibrated on the tick marks (error about 0.01); the caption's ε = 2^(−i+5) disagrees with the horizontal axis of the figures, which shows 2^(−i−5). The row for the paper's training setup is the median over checkpoints at steps 8,500 to 12,500, 3 seeds; the network without the position input has 1 seed; the width of the band rules is tuned on 20,000 validation paths and scored on 40,000 separate paths, with the variance-swap position at the model hedge in the Heston model. Slopes subtract the risk-neutral price q, except in the last row of each group.**

<!-- AUTO:TABLE_A15 -->
| Strategy | ε = 0.10% | ε = 0.20% | ε = 0.39% | ε = 0.78% | ε = 1.56% | Slope |
|---|---|---|---|---|---|---|
| *Black–Scholes model* |  |  |  |  |  |  |
| Paper (read off the figure) | 2.551 | 2.691 | 2.920 | 3.336 | 4.089 | 0.69 (line drawn with slope 2/3) |
| Ours, trained to convergence | 2.539 | 2.689 | 2.916 | 3.317 | 4.049 | 0.70 ± 0.02 |
| Paper's training setup (batch 256, constant learning rate), statistics re-estimated | 2.549 | 2.691 | 2.935 | 3.357 | 4.109 | 0.70 |
| Network without the position input, trained to convergence | 2.556 | 2.737 | 3.058 | 3.602 | 4.492 | 0.76 |
| Band rule around the BS delta, tuned width | 2.530 | 2.673 | 2.918 | 3.346 | 4.127 | 0.73 |
| Ours, converged; the network's zero-cost price subtracted instead |  |  |  |  |  | 0.80 ± 0.02 |
| *Heston model* |  |  |  |  |  |  |
| Paper (read off the figure) | 1.944 | 2.091 | 2.314 | 2.751 | 3.474 | 0.71 |
| Ours, trained to convergence | 1.939 | 2.052 | 2.249 | 2.572 | 3.108 | 0.633 ± 0.004 |
| Paper's training setup (batch 256, constant learning rate), statistics re-estimated | 1.982 | 2.097 | 2.310 | 2.662 | 3.239 | 0.61 |
| Network without the position input, trained to convergence | 1.941 | 2.066 | 2.278 | 2.632 | 3.227 | 0.66 |
| Band rule around the model hedge, tuned width | 1.999 | 2.166 | 2.470 | 3.027 | 4.083 | 0.74 |
| Band rule around c × model delta, tuned c and width | 1.998 | 2.144 | 2.421 | 2.924 | 3.863 | 0.71 |
| Ours, converged; the network's zero-cost price subtracted instead |  |  |  |  |  | 0.81 ± 0.02 |
<!-- /AUTO:TABLE_A15 -->

The risk-neutral price q is 2.287 in the Black–Scholes model and 1.692 in the Heston model; the network's zero-cost prices are 2.358 and 1.799, the excess being the risk of discrete hedging. The paper subtracts the former. Our first analysis subtracted the latter, which gave a slope of 0.80 instead of 0.70.

In the Black–Scholes model the five prices of the paper, of our network, of the paper's training setup and of the band rule lie within 0.1 of each other; the network without the position input is 11% higher at the highest cost. In the Heston model the paper's three lower points agree with ours and its two highest points are 0.18 and 0.37 above ours. The paper's training setup and the removal of the position input each explain about a third of this. Charging liquidation at maturity would also raise the lowest-cost point by 0.05 (re-pricing our saved strategies with this cost gives 1.994, 2.164, 2.448, 2.957 and 3.841), which disagrees with the paper's 1.944 there; the paper's Section 2.3 also states that its numerical examples charge no cost at maturity. The band rules give another reference: in the Heston model a band rule around the model hedge is 0.75 to 0.97 above our network, and the paper lies between the two. At the highest cost our network holds about 40% fewer shares than the model hedge (0.40 against 0.70 on the first day) and changes its position about a seventh as much per day. Why the paper's network stops in between we have not established.

**An independent reproduction.** The GitHub repository lozlrc/deep-hedging trains with the paper's stated setup (Adam, learning rate 0.005 without decay, batch 256) for 30,000 steps with 3 seeds, evaluates on 500,000 held-out paths and re-estimates the batch-norm statistics after training. The values in its README are listed in Table A16. On all nine items they are close to ours under the same setup, and they differ from the paper in the same three places: the ES 0.99 prices, the effect of the position input and the cost exponent in the Heston model. It also reports, independently, two of the three implementation issues of Section 3.2 (the variance swap has to be rescaled by about 1000, and formula (31) creates an arbitrage), and its code likewise re-estimates the batch-norm statistics after training; it further notes that liquidation at maturity must not be charged, as in our implementation. The repository is not peer reviewed; we read its README and two source files and did not run its code.

**Table A16. The paper, the independent reproduction and this project. The reproduction's values are taken from its README (mean ± standard deviation over 3 seeds); the column for the paper's stated setup is the median over checkpoints with batch 256, learning rate 0.005 without decay and re-estimated statistics (as in Tables A14 and A15).**

<!-- AUTO:TABLE_A16 -->
| Item | Paper | Independent reproduction | This project, the paper's stated setup | This project, at convergence |
|---|---|---|---|---|
| Risk-neutral price q | 1.69 | 1.6918 | 1.6918 | 1.6918 |
| Experiment 1: price, ES 0.5, no cost | 1.94 | 1.983 ± 0.002 | 2.00 | 1.954 |
| Experiment 3: price, ES 0.99, no cost | 3.49 | 2.857 ± 0.046 | 2.93 | 2.64 |
| Model hedge, price at ES 0.5 / ES 0.99 (no training) | not reported | 1.946 / 3.418 | 1.948 / 3.370 | 1.948 / 3.370 |
| Figure 7: strategy trained for ES 0.99, realised ES 0.5 (q charged) | 0.527 | 0.558 | 0.612 | 0.476 |
| Figure 7: strategy trained for ES 0.5, realised ES 0.99 (q charged) | 2.363 | 2.135 | 2.02 (1.87–2.35) | 1.74 |
| Experiment 4: price with / without the position input | 5.51 / 6.74 | 4.61 ± 0.04 / 4.64 ± 0.10 | 4.58 / 4.62 | 4.20 / 4.23 |
| Experiment 5: cost exponent, Black–Scholes model | 0.67 (points: 0.69) | 0.698 ± 0.004 | 0.700 | 0.698 ± 0.018 |
| Experiment 5: cost exponent, Heston model | 0.71 | 0.638 ± 0.024 | 0.609 | 0.633 ± 0.004 |
<!-- /AUTO:TABLE_A16 -->

**Training with the variance swap in its natural unit.** The paper does not mention rescaling the variance swap. In its natural unit the model hedge holds several hundred units of the swap, and the network output has to grow to that size from about zero. We trained with the paper's stated setup in the natural unit for 200,000 steps (the only iteration count the paper mentions, in its Section 5.4) and computed, every 2,500 steps on 200,000 validation paths, the quantities the paper reports (Table A17, 10 runs). With the position input, the swap position grows by about 1.2 units per thousand steps, reaches 190 to 240 units after 200,000 steps and is almost the same on every path (standard deviation across paths below 0.2): the network does not learn a state-dependent swap position; the price of experiment 1 stays between 2.2 and 2.5 and never reaches 1.94. The prices of experiment 3, of experiment 4 with the position input and of the Heston model at the highest cost pass near the paper's values between steps 97,500 and 172,500 (3.68, 5.58 and 3.48); at that stage, however, the network without the position input in experiment 4 prices at 4.7 to 4.9, below the network with it, the opposite of the paper, and the lowest cost level in the Heston model gives 2.02 to 2.05 against the paper's 1.94. Training in the natural unit does not reproduce the paper's numbers together either.

**Table A17. Variance swap in its natural unit, the paper's stated setup, 200,000 steps, against the paper's numbers. ES 0.5 and ES 0.99 are losses when the risk-neutral price q is charged (table under the paper's Figure 7); standard deviation and mean cost are read off the histogram in its Figure 5. The step closest to the paper minimises the mean relative deviation over the quantities listed. Two seeds for experiments 1, 3 and 4, one for experiment 5.**

<!-- AUTO:TABLE_A17 -->
| Experiment: quantities listed | Paper | Step closest to the paper | Values at that step | Price, steps 150,000 to 200,000: median (range) | Swap position at step 200,000: mean ± s.d. across paths | Quoted ×1000, same setup: price | At convergence: price |
|---|---|---|---|---|---|---|---|
| Experiment 1: price / ES 0.5 / ES 0.99 | 1.94 / 0.25 / 2.36 | 180,000 | 2.18 / 0.48 / 2.79 | 2.23 (2.18–2.47) | 187 ± 0 | 2.00 | 1.954 |
| Experiment 3: price / ES 0.5 / ES 0.99 | 3.49 / 0.53 / 1.80 | 172,500 | 3.68 / 0.58 / 1.99 | 3.95 (3.68–5.71) | 229 ± 0 | 2.93 | 2.64 |
| Experiment 4, position input: price / s.d. / mean cost | 5.51 / 0.88 / 0.96 | 122,500 | 5.58 / 0.87 / 1.07 | 5.32 (5.23–5.55) | 228 ± 0 | 4.58 | 4.20 |
| Experiment 4, no position input: price / s.d. / mean cost | 6.74 / 1.23 / 0.96 | 2,500 | 7.91 / 1.30 / 1.10 | 4.74 (4.68–4.86) | 587 ± 157 | 4.62 | 4.23 |
| Experiment 5, Heston, ε = 1.56%: price | 3.47 | 97,500 | 3.48 | 3.87 (3.31–5.26) | 235 ± 0 | 3.24 | 3.11 |
| Experiment 5, Heston, ε = 0.10%: price | 1.94 | 200,000 | 2.02 | 2.03 (2.02–2.05) | 236 ± 0 | 1.98 | 1.94 |
<!-- /AUTO:TABLE_A17 -->

In sum, what we can confirm is that the prices the paper reports for the two ES 0.99 experiments are above prices that feasible strategies reach in the same setting (model hedge 3.37; our networks 2.64 and 4.20; the independent reproduction 2.86 and 4.61), so they are not optimal, and that a 22% effect of the position input appears neither with the rescaled swap, nor in its natural unit, nor in the independent reproduction. What we cannot confirm is the state of the paper's networks: the paper states neither the number of training steps, nor the quoting unit of the swap, nor how inputs are treated, and its code is not public.

## Appendix B. Source code

This appendix lists the code that produces the results of this report, in six groups: the core implementation of the paper's method (B.1), the pricing formulas, rule-based hedges and other models used as benchmarks (B.2), the simulation experiments (B.3), the real-data pipeline and experiments (B.4), the diagnostics behind the discussion of differences from the paper (B.5) and the tests behind Table A1 (B.6). Table B1 states what each file does; the listings carry line numbers. Scripts that only typeset this report and the slides or assemble the submission are not listed. The project attachments contain these files, the data (`data/`), every result file (`results/`) and a guide to reproducing each number (`README.md`, section "How to reproduce").

The data come from public sources. The Deribit option chains are free downloads from Tardis.dev (`scripts/tardis_download.sh` fetches them, `scripts/build_btc_episodes.py` turns them into hourly snapshots and hedging episodes), and the S&P 500 prices come from Yahoo Finance. The processed data are also in the public project repository at [https://github.com/zhikangSu/dsc6013-deep-hedging](https://github.com/zhikangSu/dsc6013-deep-hedging), together with the code and the results.

**Table B1. Files listed in this appendix.**

[APPENDIX_CODE_INDEX]

[APPENDIX_CODE B.1]

[APPENDIX_CODE B.2]

[APPENDIX_CODE B.3]

[APPENDIX_CODE B.4]

[APPENDIX_CODE B.5]

[APPENDIX_CODE B.6]
