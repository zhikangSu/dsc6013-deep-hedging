# Deep Hedging Revisited: Replication and a Real-Data Test on Bitcoin Options

DSC 6013 Final Project · Group 8 · Option A (replication of Buehler, Gonon, Teichmann and Wood, *Deep Hedging*, Quantitative Finance 2019) with an extension

<!-- Condensed translation of report/report_zh.md (the Chinese is slightly fuller). Word budget for the main body: 2000 words (references and appendices excluded). Blocks between AUTO markers are written by scripts/fill_report.py from the result files. -->

## 1. Background and Introduction

A bank that sells an option must hedge it. In the Black–Scholes world the hedge is the delta, rebalanced continuously and for free. Real markets trade discretely, charge costs and have changing volatility; Whalley and Wilmott (1997) show that the optimal policy under costs is a *no-trade band* around the delta.

Buehler et al. (2019) replace closed-form rules with a neural network: at each step a small network reads the market state and the previous position and outputs the new position, trained to minimise a convex risk measure of the terminal profit-and-loss over simulated paths.

Kumar (2026) applies deep hedging to Deribit Bitcoin options: two LSTMs and a feed-forward network all fail to beat classical baselines and trade almost every hour. None takes the previous position as an explicit input, which Buehler et al. (Figure 5) find important under costs. We (i) replicate the core results of Buehler et al.; (ii) test in simulation whether the missing input explains Kumar's result and benchmark learned policies against tuned rules; (iii) repeat the real-data test on his data source, adding what he lists as future work: band structures, simulation pretraining and several test windows.

## 2. Research Questions

* **RQ0 (replication).** Can we reproduce (a) the agreement of deep hedge and model hedge without costs, (b) the trade-off between mean and tail loss as risk aversion rises, (c) the role of the previous-position input under costs, (d) the 2/3 power law of price against cost?
* **RQ1 (diagnosis).** Does removing the previous-position input reproduce, in simulation, the hourly trading Kumar reports?
* **RQ2 (benchmark).** With the stock as the only hedge, how large is the edge of learned policies over tuned rules, and how much of it requires learning?
* **RQ3 (real data).** On Deribit episodes, does Kumar's negative result reproduce? What do band structure and simulation pretraining contribute, and does training on real data help or hurt?

## 3. Methodology

### 3.1 Market simulation

Replication uses the paper's Heston model (κ = 1, θ = 0.04, σ = 2, ρ = −0.7, V₀ = 0.04, S₀ = 100) with thirty daily hedging dates; the liability is a short at-the-money call (risk-neutral price 1.69) and the instruments are the stock and an idealised variance swap. As in the paper, the variance is sampled from its exact transition law and the log-price follows the simplified Broadie–Kaya scheme. Every component was checked against a closed form (Table A1). Robustness experiments add Merton jumps (Bates model).

### 3.2 Policies and objectives

The deep hedge follows the paper: one network per step with inputs (log S_k, V_k, δ_{k−1}), two hidden layers, ReLU and batch normalisation; the terminal P&L is −Z + Σ δ_k·(S_{k+1} − S_k) − Σ ε|δ_k − δ_{k−1}| S_k. The objective is the expected shortfall (ES, i.e. CVaR) at level α, or the entropic risk; we train with Adam, the paper's learning rate 0.005 and 4,096 fresh paths per step (the paper uses 256). Two details the paper omits decide whether replication succeeds: the variance swap is quoted at 1000 times its natural unit, so the optimal position is O(1) rather than about 360; and the batch-norm statistics are re-estimated after training, because the running averages lag the moving weights (five networks priced between 2.00 and 165 all price at 1.95 to 1.96 afterwards).

Rule-based hedges use three target deltas: the Black–Scholes delta at the instantaneous volatility; the Heston model delta u_S; and, for the stock alone, the closed-form minimum-variance delta u_S + ρσu_V/S (jump-aware in the Bates world). Around each target we allow a Whalley–Wilmott band, rebalancing every m days, and scaling by a constant, tuned on 200,000 validation paths. The no-transaction band network (Imaki et al., 2021) outputs the half-widths of a band around the Black–Scholes delta. All strategies share 500,000 test paths; differences carry paired-bootstrap intervals.

### 3.3 Real Bitcoin data

Tardis.dev publishes the full Deribit option order book for the first day of each month; we use the 75 days from January 2020 to July 2026. An episode is one contract's hourly trajectory between its first and last two-sided quote of the day (4 to 24 steps, truncated where the relative spread first exceeds 50%), 24,674 in total. Options are valued at the USD mid price and hedged with the future of their own expiry; every trade, including entry and liquidation, costs 5 basis points.

Five policies share one network across steps: a feed-forward network without and with the previous position, a feed-forward network on the last four steps and a 32-unit LSTM (Kumar's two architectures), and a band network. Each comes in three versions: trained on real data only; pretrained on episodes from a parameter-randomised Bates simulator, then fine-tuned on real data with early stopping; and pretrained without fine-tuning. The loss is the ES 0.95 of the normalised P&L. Episodes of one day share one underlying path, so differences carry paired bootstrap intervals clustered by day.

The split follows Kumar: 27 days up to July 2022 for training (4,650 episodes), four days in 2023 for validation, 16 days from September 2023 to December 2024 for testing (8,064 episodes). The 19 days of 2025–2026 (8,772 episodes) were first evaluated after all modelling and tuning was finished.

## 4. Results Analysis and Discussion

### 4.1 Replication (RQ0)

**Table 1. Replication of the paper's Heston experiments (5 seeds; 3 in the last row).**

| Experiment | Paper | This project | Verdict |
|---|---|---|---|
| Price, ES 0.5, no cost | 1.94 | deep 1.954 ± 0.006; model hedge 1.948 | replicated |
| Position minus model delta, day 15 | within ±0.05 | mean 0.013, max 0.021 | replicated |
| Price, ES 0.99, no cost | 3.49 | 2.637 ± 0.006 | same direction, thinner tail |
| Cost 1%, ES 0.99: with vs without previous position | 5.51 vs 6.74 | 4.20 vs 4.23 | same direction; gap 0.7%, not 22% |
| Log–log slope of price increment against cost, BS / Heston | 0.67 / 0.71 | 0.80 / 0.81 | sub-linear, steeper than 2/3 |

Without costs replication is exact: the deep hedge prices the option at 1.954, the model hedge at 1.948, the paper at 1.94, and the hedging-error distributions coincide (Figure A1). As risk aversion rises, mean and tail loss trade off in the paper's direction but with different values: our 0.99 strategy prices at 2.64, the paper's at 3.49. Against the table under the paper's Figure 7, the body of the distribution agrees (mean loss part 0.255 vs 0.264) and only the worst 1% differs (0.95 vs 1.80). The model hedge scores 3.37 on this metric, and a network can copy it, so a converged network should not exceed it. Trained as in the paper (batch 256, constant learning rate) and evaluated with running averages, the price is 3.13 (seeds: 2.95 to 3.33); it is 2.87 after re-estimation and 2.68 with a decaying learning rate (Table A3). Optimisation detail explains most of the gap; 0.36 remains unexplained. Under a 1% cost the previous-position input lowers the price by 0.7%, against 22% in the paper. The price increment grows as ε^0.80 rather than ε^0.67: the network adapts to costs without reaching the Whalley–Wilmott asymptote.

### 4.2 Diagnosis in simulation (RQ1)

This experiment rejects our hypothesis. With the stock alone and ES 0.95, at Kumar's 5 basis points the networks with and without the position input are indistinguishable (4.648 vs 4.652) and both rebalance at almost every step; the input matters only from a cost of 0.5% (3.1% lower price at 1%). Under an expected-shortfall objective frequent rebalancing is optimal at realistic costs; it is not evidence of a broken network (Table A4).

### 4.3 Benchmark (RQ2)

**Table 2. ES 0.95 with the stock as the only hedge, 500,000 common test paths (standard error about 0.01). Last column: network with position input against the best rule, 95% paired interval.**

| World, cost | BS delta | Best rule around BS delta | Min-variance delta | Best rule around it | Band network | Deep, no position | Deep, position | Network vs best rule |
|---|---|---|---|---|---|---|---|---|
| Heston, 0 | 5.29 | 4.96 | 4.73 | 4.73 | 4.99 | 4.55 | 4.54 | −4.0% [−4.1, −3.8] |
| Heston, 0.05% | 5.40 | 5.05 | 4.85 | 4.83 | 5.14 | 4.65 | 4.65 | −3.7% [−3.8, −3.6] |
| Heston, 0.2% | 5.73 | 5.32 | 5.21 | 5.07 | 5.49 | 4.93 | 4.91 | −3.2% [−3.3, −3.0] |
| Heston, 1% | 7.71 | 6.45 | 7.29 | 6.05 | 6.57 | 5.96 | 5.78 | −4.5% [−4.7, −4.4] |
| Bates, 0 | 9.34 | 6.97 | 5.85 | 5.84 | 6.06 | 5.68 | 5.67 | −2.9% [−3.0, −2.7] |
| Bates, 1% | 11.74 | 8.23 | 7.83 | 7.04 | 7.52 | 6.98 | 6.80 | −3.4% [−3.6, −3.3] |

Learned policies beat every rule at every cost level, but most of the edge needs no learning. Without costs the network is 14.1% below the Black–Scholes delta; the closed-form minimum-variance delta is already 10.6% below it, and the network adds 4.0%. The reason is ρ = −0.7: when the price falls the variance rises and the option falls by less, so one should hold fewer shares (initially 0.51 for the Black–Scholes delta, 0.30 for the minimum-variance delta, 0.17 for the network). With costs the network's edge over the tuned rule around the minimum-variance delta is 3.0% to 4.5%, every paired interval excluding zero (Figure 1). With jumps the network is 39.3% below the Black–Scholes delta, the jump-aware minimum-variance delta 37.4%. The network rediscovers minimum-variance hedging and lowers the tail by a further 3% to 5%.

The band network is 4% to 9% worse than rules around the minimum-variance delta, and retraining it around that delta does not help (Table A5): it learns bands that are too wide. Training in the wrong world is costly: networks trained in the Heston world are 9% to 29% worse than the best rule in the Bates world, whereas networks trained in the Bates world tie with the minimum-variance delta in the Heston world (Table A6).

![Figure 1. ES 0.95 against cost in the Heston world (left); decomposition without costs in both worlds (right).](../results/W8_figures/benchmark_en.png)

### 4.4 Real Bitcoin options (RQ3)

**Table 3. Real Deribit episodes. First row: ES 0.95 in USD; other rows: difference to the hourly delta hedge in %, 95% paired intervals. Free-form: the four networks that output the position directly (Table A8).**

<!-- AUTO:TABLE_3 -->
| Strategy | Kumar's test window (16 days) | 2025–2026 (19 days, evaluated afterwards) |
|---|---|---|
| No hedge / hourly Black–Scholes delta (USD) | 1999 / 396 | 2273 / 681 |
| Whalley–Wilmott band, Kumar's λ = 60 | −2.3 [−10, +10] | +5.1 [0, +12] |
| Real data only: free-form, best to worst | +21.7 [−1, +41] to +71.0 [+37, +100] | +14.2 [+5, +21] to +40.2 [+19, +58] |
| Real data only: band network | +5.1 [−4, +16] | +1.4 [0, +3] |
| Pretrained and fine-tuned: free-form, best to worst | +7.8 [+1, +13] to +10.5 [+2, +17] | −0.8 [−4, +2] to +3.0 [+1, +4] |
| Pretrained and fine-tuned: band network | −0.6 [−3, +2] | +0.4 [−1, +2] |
| Pretrained, not fine-tuned: free-form, best to worst | −3.8 [−10, +4] to +2.1 [−1, +5] | +0.1 [−1, +1] to +2.9 [−2, +7] |
| Pretrained, not fine-tuned: band network | −0.8 [−3, +2] | +0.6 [−2, +2] |
<!-- /AUTO:TABLE_3 -->

Kumar's negative result reproduces and is significant in the paired comparison: free-form networks trained on real data alone are 22% to 71% worse than the delta hedge, three of four with intervals excluding zero. His λ = 60 band cannot be distinguished from the delta hedge (−2.3%, interval −10% to +10%).

Pretraining narrows the gap to 8–10%, but the pretraining does the work, not the fine-tuning: without fine-tuning all five networks are indistinguishable from the delta hedge. Early stopping halts 12 of 15 fine-tuning runs after one epoch, which already makes the free-form networks worse. Only the band network ties in all three versions, because its output stays near the delta. The window evaluated afterwards shows the same pattern. The conclusions survive Kumar's cost convention (2.5 basis points, no liquidation charge), dropping wide quotes instead of truncating, and a rolling 2024 window (Tables A8, A9).

Why does real data teach so little? The 4,650 training episodes come from 27 days, and the regime moved: median implied volatility fell from 76% in training to 57% in testing. Across 15 models the mean distance of the position from the Black–Scholes delta is almost proportional to the tail loss, about 6 percentage points per 0.01 shares (Figure 2). In the small 2021 window, where training and test share a regime, the network trained from scratch holds 0.07 shares more than delta and earns 70 USD more per episode; once the regime changes, the same deviation becomes tail loss.

![Figure 2. Differences to the delta hedge for every model (left, centre); distance from delta against tail loss (right).](../results/W8_figures/btc_forest_en.png)

### 4.5 Limitations

The paper reports no iteration counts, seeds or intervals, and our 0.99 price gap is only partly explained. "Best rule" means best within three families. One snapshot day per month gives few independent days and wide intervals, with one underlying and trades at mid. Our setting differs from Kumar's in cost convention, treatment of wide spreads and number of episodes (8,064 vs 11,546; Table A10): we reproduce his qualitative finding, not his numbers.

## 5. Conclusion

We replicated the core of *Deep Hedging*: without costs the learned hedge is the model hedge (1.954 vs 1.948; paper 1.94), the risk-aversion trade-off has the paper's direction, and prices grow sub-linearly in costs. Where values differ, our price is lower, the position input matters less and the slope is steeper.

Our first explanation of Kumar's result, the missing position input, fails a controlled test. A fair benchmark shows that most of the network's edge over textbook rules in simulation (14% to 39%) comes from a closed-form formula; against the minimum-variance delta, learning adds 3% to 5%.

On real Bitcoin options Kumar's finding holds and is stronger: free-form networks trained on 27 days of real data lose significantly to the delta hedge, and the further they move from delta, the more they lose. Networks trained in a simulator and never shown real data tie with the delta hedge, as does the band structure under every training regime; a window opened afterwards confirms this. At this sample size real data should validate a hedging policy, not train it: the bottleneck is the number of independent samples first and network architecture second.

## References

1. Buehler, H., Gonon, L., Teichmann, J., Wood, B. (2019). Deep hedging. *Quantitative Finance* 19(8), 1271–1291.
2. Sepp, A. (2013). When you hedge discretely: optimization of Sharpe ratio for delta-hedging strategy under discrete hedging and transaction costs. *Journal of Investment Strategies* 3(1), 19–59.
3. Kumar, S. (2026). Deep hedging under realistic market frictions: a regime-conditional empirical study of dynamic option hedging on Bitcoin options. arXiv:2608.29025.
4. Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. *Mathematical Finance* 7(3), 307–324.
5. Leland, H. E. (1985). Option pricing and replication with transactions costs. *Journal of Finance* 40(5), 1283–1301.
6. Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.
7. Broadie, M., Kaya, Ö. (2006). Exact simulation of stochastic volatility and other affine jump diffusion processes. *Operations Research* 54(2), 217–231.

## Appendix A. Supplementary tables and figures

### A.1 Implementation checks and replication details

**Table A1. Ground truths used to validate the implementation.**

| Check | Expected | Obtained |
|---|---|---|
| ATM call price under the paper's Heston parameters | 1.69 (paper) | characteristic-function price 1.692; simulated mean payoff 1.708, about 1% higher because the paper's scheme integrates the variance with the left-point rule |
| Conditional mean / variance of the exact CIR sampler | closed form | within 1% / 3% |
| Variance swap is a martingale | E[S²_T] = S²_0 | within 2% |
| Deep-hedge price, ES 0.5, no cost | 1.94 (paper) | 1.954 ± 0.006 (5 seeds) |
| Model-hedge price, ES 0.5, no cost | — | 1.948 ± 0.001 |
| Entropic price of the BS delta hedge, no cost (BS world) | — | 2.354; deep hedge 2.356 |
| Bates call price (Poisson mixture of Heston prices) | — | 2.567; simulation 2.564 ± 0.002 |
| Sepp Table 2, diffusion case I (u, c, p, f, N*, Sharpe) | 0.5692%, 0.0151%, 0.2461%, 0.0004%, 239, 0.89 | 0.5692%, 0.0151%, 0.2461%, 0.0004%, 241, 0.88 |

Sepp's N* differs by two units because of a misprint in the paper's cubic equation (3.14) (the coefficient 1/3 should be 8/27; the printed coefficient gives exactly 239); the Sharpe ratio differs by 0.01 because the paper uses rounded coefficients. In the jump-diffusion column u, c, p and f agree to two decimals; N* and the C(N*) computed from it differ slightly (case I: 139 vs 138 and 0.170% vs 0.163%; case II: C(N*) 0.466% vs 0.438%) for reasons we did not identify. The analytic columns of Tables 3, 5, 7 and 9 agree (results/W4_sepp/).

![Figure A1. Terminal hedging error of the deep hedge and the Heston model hedge without costs (ES 0.5), 200,000 test paths.](../results/W2_W3_replication/fig2_4_hist_nocost.png)

![Figure A2. Hedging-error densities of the strategies trained with ES 0.5 and ES 0.99 (log scale).](../results/W2_W3_replication/fig6_7_cvar_levels.png)

![Figure A3. Price increment against proportional cost under the entropic risk in the Heston world (3 seeds; per-seed slopes 0.79 to 0.83).](../results/W2_W3_replication/fig10_11_slope_heston.png)

![Figure A4. Network delta minus model delta on day 15, on the grid of the paper's Figure 3.](../results/W2_W3_replication/fig3_delta_diff_k15.png)

**Table A2. The table under the paper's Figure 7: hedging error when both strategies charge the risk-neutral price q. "Mean loss part" is E[max(−X, 0)].**

| | Paper: mean loss part / ES 0.5 / ES 0.99 | This project |
|---|---|---|
| Strategy trained with ES 0.99 | 0.264 / 0.527 / 1.80 | 0.255 / 0.476 / 0.946 |
| Strategy trained with ES 0.5 | 0.151 / 0.253 / 2.36 | 0.131 / 0.263 / 1.74 |

**Table A3. Effect of the training recipe on the price (means of 3 to 5 seeds; minimum and maximum across seeds in brackets). "Running averages" evaluates on the validation set with the batch-norm running statistics as left by training; "re-estimated" after re-estimating them on 200 fresh batches.**

<!-- AUTO:TABLE_A3 -->
| Training recipe | Objective | Running averages (validation) | Re-estimated (validation) | Re-estimated (200k test paths) | Seeds |
|---|---|---|---|---|---|
| batch 4096, 8,000 steps (our recipe) | ES 0.5 | 34.81 (2.00–165.03) | 1.955 ± 0.006 | 1.954 | 5 |
| batch 256, 30,000 steps | ES 0.5 | 1.96 (1.95–1.98) | 1.951 ± 0.003 | 1.951 | 3 |
| batch 4096, 8,000 steps (our recipe) | ES 0.99 | 2.75 (2.66–2.90) | 2.642 ± 0.021 | 2.637 | 5 |
| batch 256, 8,000 steps | ES 0.99 | 2.97 (2.82–3.11) | 2.793 ± 0.038 | 2.796 | 3 |
| batch 256, 30,000 steps | ES 0.99 | 2.70 (2.69–2.71) | 2.684 ± 0.017 | 2.684 | 3 |
| batch 256, 30,000 steps, constant learning rate (the paper's setting) | ES 0.99 | 3.13 (2.95–3.33) | 2.873 ± 0.051 | 2.868 | 3 |
| reported in the paper | ES 0.5 / ES 0.99 | 1.94 / 3.49 | — | — | — |
<!-- /AUTO:TABLE_A3 -->

The paper's variance-swap price (31) is a continuous-time formula. Used directly on the left-point grid, the last increment of the swap price is a deterministic function of the current variance, which is a riskless arbitrage; the network finds it (over three seeds the ES 0.5 "price" becomes −1.6 to −2.3, with a mean P&L of +2.3) and the experiment is meaningless. We therefore price the swap with the discrete sum consistent with the simulator, an exact martingale on the grid. In this discrete scheme the last increment of the swap price is exactly zero and the network's swap position at that step is unconstrained.

### A.2 Diagnosis

**Table A4. Heston world, stock-only hedging, ES 0.95, 3 seeds: price / mean cost / number of the 30 steps on which the position changes by more than 0.01. Each configuration is evaluated on its own 200,000 test paths, hence differences of 0.01 to 0.04 from Table 2 (500,000 common paths).**

| Cost ε | With previous position | Without | Heston delta | BS delta |
|---|---|---|---|---|
| 0 | 4.57 / 0 / 27.1 | 4.57 / 0 / 27.3 | 5.89 | 5.31 |
| 0.05% | 4.67 / 0.13 / 26.2 | 4.68 / 0.11 / 26.3 | 6.03 | 5.42 |
| 0.2% | 4.93 / 0.35 / 24.8 | 4.96 / 0.26 / 23.8 | 6.46 | 5.76 |
| 0.5% | 5.32 / 0.58 / 20.9 | 5.42 / 0.51 / 22.5 | 7.36 | 6.47 |
| 1% | 5.82 / 0.91 / 18.3 | 6.01 / 0.82 / 21.1 | 8.95 | 7.75 |

The Heston delta is worse than the Black–Scholes delta because u_S is the stock leg of a two-instrument hedge with the variance swap; used alone it ignores the part of the variance risk that the correlation hedges, and the minimum-variance delta is the correct single-instrument target. The benefit of the position input does not come from trading less: the network with the input pays more in costs (0.91 vs 0.82) and has the thinner tail.

### A.3 Full benchmark

**Table A5. All cost levels and rules of Table 2 (ES 0.95; Heston world above, Bates world below).**

<!-- AUTO:TABLE_A5 -->
| World, cost | No hedge | BS delta | Leland | WW band | Every m days | c × BS delta | Heston delta | Min-variance delta | Band (min-variance) | Band network | Band network (min-variance reference) | Deep, no position | Deep, position | Trades: band (min-var) / band network / deep |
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
<!-- /AUTO:TABLE_A5 -->

The best rule around the Black–Scholes delta is the delta scaled by 0.8 for costs up to 0.2% and the Whalley–Wilmott band above; every tuned parameter lies inside its grid. A trade is counted when the position changes by more than 1e-4.

**Table A6. Misspecification: policies trained in one world and evaluated in the other (ES 0.95; in brackets the difference to the best rule of the evaluation world).**

<!-- AUTO:TABLE_A6 -->
| Cost | Bates world: best rule | network trained in Bates | network trained in Heston | Heston world: best rule | network trained in Heston | network trained in Bates |
|---|---|---|---|---|---|---|
| 0% | 5.84 | 5.67 | 7.54 (+29.1%) | 4.73 | 4.54 | 4.73 (+0.1%) |
| 0.05% | 5.91 | 5.75 | 7.30 (+23.6%) | 4.83 | 4.65 | 4.82 (−0.1%) |
| 0.1% | 5.97 | 5.82 | 7.22 (+20.9%) | 4.91 | 4.74 | 4.90 (−0.2%) |
| 0.2% | 6.11 | 5.95 | 7.21 (+18.2%) | 5.07 | 4.91 | 5.05 (−0.3%) |
| 0.5% | 6.47 | 6.30 | 7.02 (+8.5%) | 5.46 | 5.29 | 5.42 (−0.6%) |
| 1% | 7.04 | 6.80 | 7.67 (+8.9%) | 6.05 | 5.78 | 5.92 (−2.2%) |
<!-- /AUTO:TABLE_A6 -->

With jumps the Black–Scholes delta hardly contains the tail (no hedge 10.55, delta hedge 9.34): on a downward jump the short call gains, but the shares held as a hedge lose more and cannot be rebalanced in time. Holding fewer shares (0.35 initially rather than 0.51) removes most of that risk.

### A.4 Further replication

**Call spread K1 = 100, K2 = 101 (paper Figures 8–9), 5 seeds.** Without costs (ES 0.5) the deep hedge prices the spread at 0.721 ± 0.002 against 0.714 for the model hedge, and its position is a smoothed version of the spike in the model delta. At a 1% cost (ES 0.99) the model delta hedge trades back and forth around the strikes and costs push its price to 4.26; the network holds an almost flat position near 0.02 and prices the spread at 1.03 ± 0.05 (seeds 1.00 to 1.12). The payoff is capped at 1, so not hedging costs exactly 1.00: at this cost the network's conclusion is to hedge almost nothing.

![Figure A5. Call spread at a 1% cost: network position and Heston model delta on days 10 and 25.](../results/W3_R6_callspread/figures/callspread_cost1pct_cvar99.png)

**Five independent Heston markets hedged jointly (paper Section 5.4), quadratic loss, p0 = 5q, width 60, 3 seeds.** With one asset the network reaches within 1% to 8% of the model hedge's mean squared error in 8,000 steps (0.143–0.153 vs 0.141–0.143); with five assets the same budget gives 1.2 to 1.4 times the model hedge (0.86–1.03 vs 0.71), and 24,000 steps narrow the gap to 10% (0.782 vs 0.712) with the same 99% tail (11.49 vs 11.47). The method scales, but higher dimension needs more iterations (the paper uses 200,000).

**S&P 500 experiment (paper Section 5.5, simplified).** From January 2018 to July 2026 we take a 30-day window every ten trading days (216 overlapping windows), fit a GJR-GARCH(1,1)-t to the five preceding years of daily returns, train a deep hedge on paths of the fitted model (ES 0.75, no costs), and compare it on the realised path with a Black–Scholes delta hedge that uses the GARCH volatility forecast. On realised paths the ES 0.95 is 5.50 for the deep hedge and 5.90 for the delta hedge (7% lower), with similar mean P&L (−2.29 vs −2.21). This ES is the average of the 11 worst windows, the five worst of which all fall in January to March 2020; without early 2020 the gap shrinks to about 4%, and there are no interval estimates. The direction agrees with the small improvement the paper reports; no more can be said.

### A.5 Full real-data results

**Table A8. Four test windows: ES 0.95 relative to the hourly delta hedge (%), with 95% paired bootstrap intervals clustered by day.**

<!-- AUTO:TABLE_A8 -->
| Strategy | Kumar window, 2023-09 to 2024-12 | 2025-01 to 2026-07 (evaluated afterwards) | Rolling window, 2024-05 to 2024-11 | 2021-10 to 2021-12 |
|---|---|---|---|---|
| delta hedge ES 0.95 (USD) / test episodes / days | 396 / 8064 / 16 | 681 / 8772 / 19 | 442 / 4008 / 7 | 377 / 544 / 3 |
| *Rule* |  |  |  |  |
| Band rule, λ=60 (Kumar's) | −2.3 [−10, +10] | +5.1 [0, +12] | −2.8 [−11, +8] | +30.3 [−7, +40] |
| Band rule (tuned) | −0.2 [−5, +4] | −0.2 [−3, +1] | −0.5 [−6, +5] | +7.7 [0, +8] |
| *Trained on real data only* |  |  |  |  |
| Feed-forward | +31.6 [+4, +53] | +14.2 [+5, +21] | +64.5 [+19, +87] | −13.3 [−24, +16] |
| Feed-forward + previous position | +46.3 [+4, +79] | +24.5 [+7, +37] | +55.7 [+14, +77] | +8.0 [+2, +14] |
| Feed-forward, 4-step look-back | +21.7 [−1, +41] | +14.5 [+6, +24] | — | — |
| LSTM | +71.0 [+37, +100] | +40.2 [+19, +58] | — | — |
| Band network | +5.1 [−4, +16] | +1.4 [0, +3] | +21.9 [+3, +37] | +9.5 [−7, +10] |
| *Simulator-pretrained, fine-tuned on real data* |  |  |  |  |
| Feed-forward | +8.6 [+1, +15] | +0.7 [−4, +5] | +35.4 [+14, +47] | −17.9 [−24, +3] |
| Feed-forward + previous position | +10.5 [+2, +17] | +0.3 [−5, +5] | +40.5 [+16, +53] | −26.0 [−34, +4] |
| Feed-forward, 4-step look-back | +8.5 [0, +14] | +3.0 [+1, +4] | — | — |
| LSTM | +7.8 [+1, +13] | −0.8 [−4, +2] | — | — |
| Band network | −0.6 [−3, +2] | +0.4 [−1, +2] | −0.9 [−3, +1] | −0.1 [−2, +2] |
| *Simulator-pretrained, not fine-tuned* |  |  |  |  |
| Feed-forward | +2.1 [−1, +5] | +0.3 [−1, +1] | +2.9 [−1, +5] | −9.2 [−11, +1] |
| Feed-forward + previous position | +1.9 [0, +4] | +0.1 [−1, +1] | +2.2 [0, +4] | −6.9 [−9, +2] |
| Feed-forward, 4-step look-back | −3.8 [−10, +4] | +2.0 [−2, +5] | — | — |
| LSTM | −3.0 [−7, +2] | +2.9 [−2, +7] | — | — |
| Band network | −0.8 [−3, +2] | +0.6 [−2, +2] | −1.1 [−4, +2] | +4.3 [−1, +5] |
<!-- /AUTO:TABLE_A8 -->

The rolling 2024 window trains on the months just before the test period together with 2020–2021 (26 days) and validates on March–April 2024; trained on the six most recent days alone, the three networks trained from scratch are 117% to 154% worse than the delta hedge. The 2021 window has three test days and very wide intervals. In all four windows the validation set drives the Whalley–Wilmott risk aversion to the top of its grid (2000), a band of almost zero width: validation prefers no band.

**Table A9. Sensitivity in Kumar's window: Kumar's cost convention (2.5 basis points per trade, no liquidation charge, band width computed from k = 5 basis points), and in addition dropping wide-spread quotes instead of truncating episodes. Entries are differences to the delta hedge in %, with 95% intervals.**

<!-- AUTO:TABLE_A9 -->
| Strategy | Main: 5 bps, liquidation charged, truncation | Kumar's cost convention, truncation | Kumar's cost convention, wide quotes dropped | Kumar's cost convention, 2025–2026 days |
|---|---|---|---|---|
| delta hedge ES 0.95 (USD) / test episodes / days | 396 / 8064 / 16 | 364 / 8064 / 16 | 371 / 8507 / 16 | 622 / 8772 / 19 |
| *Rule* |  |  |  |  |
| Band rule, λ=60 (Kumar's) | −2.3 [−10, +10] | −1.6 [−9, +11] | −3.0 [−12, +11] | +6.1 [0, +13] |
| Band rule (tuned) | −0.2 [−5, +4] | +0.5 [−4, +6] | −0.2 [−5, +5] | +0.2 [−2, +1] |
| *Trained on real data only* |  |  |  |  |
| Feed-forward | +31.6 [+4, +53] | +34.2 [+5, +56] | +27.8 [+4, +47] | +18.9 [+8, +26] |
| Feed-forward + previous position | +46.3 [+4, +79] | +27.7 [+4, +48] | +28.3 [+3, +50] | +18.9 [+8, +29] |
| Feed-forward, 4-step look-back | +21.7 [−1, +41] | +21.3 [−1, +40] | +22.5 [0, +41] | +26.8 [+9, +40] |
| LSTM | +71.0 [+37, +100] | +78.4 [+42, +110] | +89.0 [+45, +126] | +45.9 [+23, +65] |
| Band network | +5.1 [−4, +16] | +5.0 [−4, +16] | +4.2 [−5, +17] | +2.0 [0, +4] |
| *Simulator-pretrained, fine-tuned on real data* |  |  |  |  |
| Feed-forward | +8.6 [+1, +15] | +9.3 [+1, +15] | +9.4 [+1, +15] | +0.8 [−3, +5] |
| Feed-forward + previous position | +10.5 [+2, +17] | +12.9 [+2, +20] | +11.1 [+1, +18] | +0.8 [−4, +5] |
| Feed-forward, 4-step look-back | +8.5 [0, +14] | +10.9 [+2, +18] | +10.5 [0, +16] | +1.6 [0, +3] |
| LSTM | +7.8 [+1, +13] | +8.6 [+1, +14] | +8.0 [0, +13] | −0.1 [−3, +3] |
| Band network | −0.6 [−3, +2] | −0.3 [−2, +2] | −0.4 [−2, +2] | +0.5 [−1, +2] |
| *Simulator-pretrained, not fine-tuned* |  |  |  |  |
| Feed-forward | +2.1 [−1, +5] | −2.1 [−4, 0] | — | +2.6 [0, +6] |
| Feed-forward + previous position | +1.9 [0, +4] | −5.2 [−10, +1] | — | +6.5 [−1, +12] |
| Feed-forward, 4-step look-back | −3.8 [−10, +4] | −2.7 [−8, +4] | — | +2.6 [−1, +6] |
| LSTM | −3.0 [−7, +2] | −3.0 [−7, +2] | — | +3.8 [−1, +8] |
| Band network | −0.8 [−3, +2] | −0.5 [−2, +2] | — | +0.7 [−1, +2] |
<!-- /AUTO:TABLE_A9 -->

**Table A10. Differences from the setting of Kumar (2026).**

| Item | Kumar (2026) | Our main result |
|---|---|---|
| Trading cost | \|Δδ\|·S·k/2 per trade with k = 5 basis points; no liquidation cost described | 5 basis points per trade, entry and liquidation charged |
| Mean cost of the delta hedge | 9.70 USD | 32.6 USD; 9.19 USD under his convention |
| Wide spreads | quotes with a spread above 50% are dropped | the episode is truncated at the first such quote |
| Test episodes | 11,546 | 8,064; 8,507 with dropping |
| Networks | two LSTMs (32 units), one feed-forward network on the last four steps | five (Section 3.3) |
| Tail metric | negative in his table (−885), opposite in sign to his equation (9) | losses positive (396 USD) |

Under his cost convention our delta hedge costs 9.19 USD on average against the 9.70 USD he reports, so we read his cost definition as he intends; the factor of about two in the tail metric cannot be explained from his text. His limitations and future work list architectures with gating or thresholds, validated simulation pretraining and several test windows, and he states that the tail advantage of the Whalley–Wilmott band is not significant at his sample size.

## Appendix B. Source code

[APPENDIX_CODE]
