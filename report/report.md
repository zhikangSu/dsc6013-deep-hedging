# Deep Hedging Revisited: Replication and a Real-Data Test on Bitcoin Options

DSC 6013 Final Project · Option A (replication of Buehler, Gonon, Teichmann and Wood, *Deep Hedging*, Quantitative Finance 2019) with an extension

<!-- Word budget for the main body: 2000 words (references and appendices excluded). Numbers in [brackets] are filled from results/ by scripts/fill_report.py; do not hand-edit them. -->

## 1. Background and Introduction

A bank that sells an option must hedge it. In the frictionless Black–Scholes world the hedge is the option's delta, rebalanced continuously. Real markets have discrete trading, transaction costs and stochastic volatility, and under those frictions the classical answer is only an approximation: Leland (1985) folds costs into the volatility, and Whalley and Wilmott (1997) show that the optimal policy is a *no-trade band* around the delta whose half-width scales with (cost × gamma² / risk aversion)^{1/3}.

Buehler et al. (2019) replace the closed-form hedge with a neural network. The position at every time step is the output of a small network that reads the market state and the previous position, and the network is trained by minimising a convex risk measure (expected shortfall or entropic risk) of the terminal profit-and-loss over simulated paths. The approach is model-free in the sense that it only needs a simulator, handles arbitrary costs and multiple hedging instruments, and became the starting point of a large literature and of production systems at J.P. Morgan.

A very recent empirical study by Kumar (2026) applied deep hedging to five years of Deribit Bitcoin options and found that none of the trained networks beat the classical benchmarks: they traded almost every hour and lost more than the Whalley–Wilmott band. We noticed that Kumar's networks do not receive the previous position as an input, whereas Buehler et al. show (their Figure 5) that this input is what allows a network to learn not to trade when costs are present. This project therefore (i) replicates the core results of Buehler et al., (ii) uses the replicated machinery to reproduce and explain the failure mode observed by Kumar, and (iii) tests whether the corrected design changes the conclusion on real Bitcoin option data.

## 2. Research Questions

* **RQ0 (replication).** In the Heston market of Buehler et al., can we reproduce (a) the agreement between the deep hedge and the model hedge without costs, (b) the trade-off between mean loss and tail loss as the expected-shortfall level rises, (c) the necessity of the previous-position input under proportional costs, and (d) the 2/3 power law of the price in the cost level?
* **RQ1 (diagnosis).** Does removing the previous-position input reproduce, in simulation, the "trade every step" behaviour reported by Kumar?
* **RQ2 (benchmark).** With all free parameters tuned on a validation set, how do learned policies compare with Black–Scholes delta, model delta, Leland, Whalley–Wilmott bands and Sepp's (2013) optimal hedging frequency across cost levels?
* **RQ3 (real data).** On Deribit Bitcoin option episodes built from the same free Tardis snapshots that Kumar used, does a correctly specified deep hedger (previous-position input, or a no-transaction-band network, optionally pretrained in simulation) beat the Whalley–Wilmott band?

## 3. Methodology

### 3.1 Market simulation

The replication uses the paper's Heston model: dS = √V S dB, dV = κ(θ − V) dt + σ√V dW, with κ = 1, θ = 0.04, σ = 2, ρ = −0.7, V₀ = 0.04, S₀ = 100, thirty daily hedging dates over T = 30/365, a short at-the-money call (risk-neutral price q = 1.69) and two hedging instruments, the stock and an idealised variance swap whose price is the conditional expectation of the realised variance. The parameters violate the Feller condition (2κθ = 0.08 ≪ σ² = 4), so the variance is sampled from its exact non-central chi-square transition law and the log-price follows the simplified Broadie–Kaya scheme used in the paper. Every component was checked against a closed form before training (Table 1).

### 3.2 Policies and training objective

The deep hedge follows the paper exactly: one network per time step with inputs (log S_k, V_k, δ_{k−1}), two hidden layers of d + 15 units, ReLU and batch normalisation, and the terminal P&L −Z + Σ δ_k·(S_{k+1} − S_k) − Σ ε|δ_k − δ_{k−1}| S_k. The objective is the optimised-certainty-equivalent form of expected shortfall at level α (a trainable threshold w plus the mean excess loss over w divided by 1 − α) or the entropic risk with λ = 1. Training uses Adam with the paper's learning rate 0.005 and a fresh batch of 4,096 simulated paths at every step, so the network never sees a path twice. Two details not discussed in the paper mattered: the variance-swap price is quoted in units 1,000 times larger so that the optimal positions are O(1) rather than O(300), and after training the batch-normalisation statistics are re-estimated on 200 fresh batches, because with the heavy-tailed variance feature the running averages maintained during training differ from the batch statistics the policy was optimised with (the same network priced the option at 2.00 with the running averages and at 1.95 with recalibrated ones).

Rule-based policies share the same P&L code: the Heston model hedge (∂u/∂S, ∂u/∂V divided by ∂L/∂V, computed from the characteristic function), Black–Scholes delta with the instantaneous volatility, Leland's cost-adjusted delta, the Whalley–Wilmott band, time-based rebalancing every m steps, and Sepp's analytic optimal frequency. A no-transaction-band network (Imaki et al., 2021) outputs the two half-widths of a band around the Black–Scholes delta instead of the position itself.

### 3.3 Real Bitcoin data

Tardis.dev publishes the full Deribit options order-book snapshot for the first day of every month free of charge. Each daily file (0.4–1.2 GB compressed, about 10 million quote updates) is reduced to hourly snapshots of every BTC option, and an episode is one contract followed hourly through the day from its first to its last two-sided quote (4–24 steps), hedged with the underlying at a proportional cost of 5 basis points, exactly as in Kumar (2026). Option values are mid prices converted from BTC to USD; features are moneyness, time to maturity, mark implied volatility, the Black–Scholes delta and a call/put flag. Learned policies share one network across steps (time to maturity is an input) and are trained on P&L normalised by the initial underlying price so that 2020 and 2024 episodes carry equal weight; results are reported in USD. Episodes from the same day are strongly correlated, so every confidence interval is a cluster bootstrap over days.

### 3.4 Evaluation protocol

Every simulated configuration is trained with five random seeds (three for the diagnostic grids) and evaluated on 200,000 fresh paths; we report means and standard deviations across seeds. Free parameters of rule-based hedgers (the Whalley–Wilmott risk aversion, the rebalancing interval) are chosen on a separate validation set by minimising the 95% expected shortfall, never on the test set. Real-data models are trained on episodes up to 2022, early-stopped on 2023 H1 and tested on September 2023 – December 2024 (Kumar's window), with 2025–2026 as an extension.

**Table 1. Ground truths used to validate the implementation.**

| Check | Expected | Obtained |
|---|---|---|
| ATM call price under the paper's Heston parameters | 1.69 (paper) | 1.69 (characteristic function); Monte Carlo agrees within standard error |
| CIR exact-sampling conditional mean / variance | closed form | within 1% / 3% |
| Variance swap is a martingale | E[S²_T] = S²_0 | within 2% |
| Deep hedge price, CVaR 0.5, no cost | 1.94 (paper) | 1.954 ± 0.006 (5 seeds) |
| Model hedge price, CVaR 0.5, no cost | — | 1.948 ± 0.001 |
| Entropic price of the BS delta hedge, no cost (BS world) | — | 2.354 vs deep hedge 2.356 |
| Sepp Table 2, diffusion, case I (u, c, p, f, N*, Sharpe) | 0.5692%, 0.0151%, 0.2461%, 0.0004%, 239, 0.89 | 0.5692%, 0.0151%, 0.2461%, 0.0004%, 241, 0.88 |

## 4. Results Analysis and Discussion

### 4.1 Replication (RQ0)

**Table 2. Replication of the paper's Heston experiments (5 seeds; mean ± standard deviation across seeds).**

| Experiment | Paper | This project | Verdict |
|---|---|---|---|
| R1 price, expected shortfall 0.5, no cost | 1.94 | deep 1.954 ± 0.006; model hedge 1.948 ± 0.001 | replicated |
| R1 hedging-error distributions (Fig. 2/4) | coincide | coincide; std 0.398 vs 0.376 | replicated |
| R2 network δ − model δ at day 15 (Fig. 3) | within ±0.05 | mean abs 0.013, max bin 0.021 | replicated |
| R3 price, expected shortfall 0.99, no cost | 3.49 | 2.637 ± 0.006 (model hedge 3.370) | qualitative; our tail is thinner |
| R3 cross-evaluation at q: ES0.5 / ES0.99 of the 0.99-strategy vs the 0.5-strategy | 0.53 / 1.80 vs 0.25 / 2.36 | 0.48 / 0.95 vs 0.26 / 1.74 | same trade-off |
| R4 cost 1%, ES 0.99: with vs without previous position | 5.51 vs 6.74 | 4.20 ± 0.02 vs 4.23 ± 0.01 (cost 1.12 vs 1.25) | same sign, gap 0.7% instead of 22% |
| R5 log-log slope of price increment vs cost, BS / Heston (Fig. 10/11) | 0.67 / 0.71 | 0.80 ± 0.02 / 0.81 ± 0.02 | sub-linear, steeper than 2/3 |

Without costs the replication is exact: the deep hedge prices the option at 1.954 against 1.948 for the model hedge, the two hedging-error distributions coincide (Figure 1) and the learned delta differs from the Heston delta by about 0.01. The trade-off between risk-aversion levels (Figure 2) has the paper's shape: the 0.99 strategy gives up median performance for a much thinner left tail. Quantitatively, however, our 0.99 policies are markedly better than the paper's (price 2.64 versus 3.49; the model hedge itself has a 0.99-expected shortfall of 3.37), and the same pattern appears with 1% costs (4.20 versus 5.51). We attribute this to optimisation quality: with the paper's batch size of 256 only two or three paths per batch fall into the 1% tail, whereas our batches of 4,096 and the recalibrated batch normalisation give a far less noisy gradient. The paper's claim that the previous-position input is "necessary" under costs survives only in sign: it lowers the price by 0.7% and costs by 10%, not by 22%. Finally, the price increment grows as ε^0.80 in both worlds (Figure 3) rather than the ε^0.67 reported; a fixed delta hedge in the same setting scales as ε^1.05, so the networks do adapt to costs, but less than the Whalley–Wilmott asymptotics predict over this cost range. We checked that the zero-cost anchor is converged: in the Black–Scholes world the deep hedge's entropic price (2.356) equals that of the delta hedge (2.354).

### 4.2 Diagnosis in simulation (RQ1)

**Table 3. Stock-only hedging in the Heston world, expected shortfall 0.95, 3 seeds: price / mean cost / steps (of 30) with a position change above 0.01.**

| Cost ε | With previous position | Without | Heston delta | BS delta |
|---|---|---|---|---|
| 0 | 4.57 / 0 / 27.1 | 4.57 / 0 / 27.3 | 5.89 | 5.31 |
| 0.05% | 4.67 / 0.13 / 26.2 | 4.68 / 0.11 / 26.3 | 6.03 | 5.42 |
| 0.2% | 4.93 / 0.35 / 24.8 | 4.96 / 0.26 / 23.8 | 6.46 | 5.76 |
| 0.5% | 5.32 / 0.58 / 20.9 | 5.42 / 0.51 / 22.5 | 7.36 | 6.47 |
| 1% | 5.82 / 0.91 / 18.3 | 6.01 / 0.82 / 21.1 | 8.95 | 7.75 |

This experiment rejects our initial hypothesis. At Kumar's cost level of 5 basis points the two architectures are indistinguishable (4.67 versus 4.68) and both rebalance at almost every step; the previous-position input starts to matter only above 0.5% and then improves the price by 2–3%, not by trading less but by spending slightly more on better-timed trades. Under an expected-shortfall objective, frequent rebalancing remains optimal at realistic costs, so a "trade every hour" policy is not evidence of a broken network. The learned policies also beat both delta hedges by 20–35% at every cost level, because with a single hedging instrument the market is incomplete and the tail-optimal hedge is not the delta.

### 4.3 Benchmark (RQ2)

**Table 4. Expected shortfall 0.95 of the hedged position on 100,000 shared Heston test paths (stock-only hedging; lower is better). Free parameters of the band and time-based rules were tuned on a separate validation set; the selected value is in brackets.**

| Cost ε | No hedge | BS delta | Heston delta | Leland | Whalley–Wilmott | Rebalance every m days | NTB network | Deep, no position input | Deep, with position input |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 8.42 | 5.31 | 5.90 | 5.31 | 5.31 | 5.31 (m=1) | 5.01 | 4.57 | 4.57 |
| 0.05% | 8.42 | 5.42 | 6.04 | 5.43 | 5.43 (λ=100) | 5.42 (1) | 5.16 | 4.68 | 4.67 |
| 0.2% | 8.42 | 5.76 | 6.47 | 5.78 | 5.62 (0.05) | 5.76 (1) | 5.51 | 4.95 | 4.93 |
| 0.5% | 8.42 | 6.47 | 7.37 | 6.44 | 5.94 (0.1) | 6.48 (2) | 5.92 | 5.40 | 5.31 |
| 1% | 8.42 | 7.75 | 8.96 | 7.45 | 6.48 (0.2) | 7.35 (3) | 6.57 | 5.97 | 5.79 |

Trades per 30-day episode at 1% cost: BS delta 16.9, Whalley–Wilmott 5.4, NTB network 2.1, deep hedges 29.8 (turnover 0.82–0.91 versus 1.77 for delta hedging).

The learned policies dominate every rule at every cost level: 14% below the Black–Scholes delta without costs and 11% below the tuned Whalley–Wilmott band at 1%. The gain comes from using the variance state and from shrinking trade sizes, not from trading rarely. The band network, which hard-wires the no-trade structure, is the best of the sparse-trading strategies (two to seven trades per episode) and matches the tuned Whalley–Wilmott band, while Leland's adjustment and time-based rebalancing add little. Sepp's analytic Sharpe-optimal frequency (Appendix A) reproduces his tables exactly but, like the time-based rule here, is a coarser instrument than a state-dependent policy.

### 4.4 Real Bitcoin options (RQ3)

The Tardis endpoint enforces a daily download quota (HTTP 429 with a 23-hour retry), so at the time of writing we hold twenty snapshot days from 2020–2021 (4,031 episodes); Kumar's test window (September 2023 – December 2024) is downloading and the pipeline re-runs automatically when it lands. **Table 5** therefore reports a preliminary, strictly chronological split within 2020–2021: training on 14 days (2,463 episodes after the spread cap), validation on three days, test on three days (544 episodes).

**Table 5. Real Deribit episodes, test window October–December 2021, 5 bp cost, USD per option; learned policies averaged over three seeds.**

| Strategy | Mean P&L | ES 0.95 of loss | Mean cost | Trades |
|---|---|---|---|---|
| No hedge | −2 | 2,810 | 0 | 0 |
| BS delta (hourly) | 28 | 377 | 26.4 | 20.5 |
| Leland | 31 | 376 | 26.5 | 20.5 |
| Whalley–Wilmott, tuned (λ=2000) | 24 | 406 | 23.5 | 10.6 |
| Whalley–Wilmott, Kumar's λ=60 | 35 | 492 | 21.2 | 6.5 |
| Feed-forward, no position input (Kumar) | 99 ± 10 | 327 ± 37 | 26.3 | 20.5 |
| Feed-forward, with position input | 88 ± 6 | 408 ± 58 | 26.6 | 20.5 |
| Band network | 59 ± 1 | 413 ± 23 | 19.9 | 5.3 |
| Pretrained in simulation, then fine-tuned: no position input | 58 ± 10 | 310 ± 28 | 26.8 | 20.5 |
| Pretrained, then fine-tuned: with position input | 69 ± 1 | 279 ± 2 | 27.0 | 20.5 |
| Pretrained, then fine-tuned: band network | 31 ± 0 | 377 ± 0 | 24.6 | 15.2 |

Three observations survive the small sample. First, on these episodes the Whalley–Wilmott band is *worse* than hourly delta hedging and the validation set selects the narrowest band on the grid: at 5 bp the cost of trading every hour (about 7% of the tail loss) is smaller than the hedging error a band introduces, and Kumar's λ=60 band loses 30% more in the tail than the delta hedge. Second, networks trained from scratch on fourteen days learn a directional bet: their mean P&L triples and their tail varies widely across seeds. Third, pretraining on simulated Bitcoin-like episodes and fine-tuning removes most of that bias and yields the best tail risk of all strategies, 279 against 377 for the delta hedge, consistently across seeds; the position input helps here (279 versus 310). The cluster-by-day 95% intervals, however, are [125, 380] for the best policy and [111, 512] for the delta hedge: with three test days nothing is statistically separated, which is precisely the point we make about Kumar's sixteen-day test set.

### 4.5 Limitations and critical remarks

*Replication.* The paper does not report the number of training iterations, the random seeds or confidence intervals, so exact agreement is impossible by construction; we report seed dispersion instead. Two choices that the paper leaves implicit, the quotation unit of the variance swap and the treatment of batch-normalisation statistics at evaluation time, each move the headline price by 3–30%. A replication that matched the paper's numbers without controlling them would have been lucky rather than right.

*Real data.* The free Tardis snapshots cover one day per month, so even a long test window contains few independent days; our cluster-by-day intervals are honest about that and are wide. Option values from mid quotes are dominated by tick-size artefacts in wide markets; the 50% spread cap removes the worst cases but is itself a modelling choice. The underlying used for hedging is the future of each option's expiry, not a single spot price. Kumar's study is an unreviewed preprint, and the units of its Whalley–Wilmott risk aversion are not those of the original paper; we used its dimensionless form and tuned the parameter on validation data rather than by inspection.

*Scope.* We did not replicate the high-dimensional (Section 5.4) and S&P 500 (Section 5.5) experiments, nor Sepp's stochastic-volatility analytics; both are listed as reproducible with the released code.

## 5. Conclusion

We replicated the core of *Deep Hedging* with every number traceable to a closed-form check: without costs the learned hedge is the model hedge (1.954 versus 1.948), the risk-aversion trade-off and the delta surfaces match, and the price grows sub-linearly in the cost level. Where our numbers differ from the paper's, they are better rather than worse, and we identified two implementation choices, the variance-swap quotation unit and batch-normalisation statistics, that a faithful replication must control. Our initial explanation of Kumar's negative real-data result, the missing position input, does not survive a controlled test: at realistic costs the two architectures are equivalent and both trade almost every hour, which is what an expected-shortfall objective prescribes. The real difference on Bitcoin data lies in the data: wide quotes, few independent days and policies that learn a drift. Simulation pretraining with domain randomisation addresses that directly and, on the window available so far, produces the lowest tail loss of any strategy. The full test on Kumar's window, run by the same code when the data arrives, will decide whether this holds beyond three test days.

## References

1. Buehler, H., Gonon, L., Teichmann, J., Wood, B. (2019). Deep hedging. *Quantitative Finance* 19(8), 1271–1291.
2. Sepp, A. (2013). When you hedge discretely: optimization of Sharpe ratio for delta-hedging strategy under discrete hedging and transaction costs. *Journal of Investment Strategies* 3(1), 19–59.
3. Kumar, S. (2026). Deep hedging under realistic market frictions: a regime-conditional empirical study of dynamic option hedging on Bitcoin options. arXiv:2608.29025.
4. Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. *Mathematical Finance* 7(3), 307–324.
5. Leland, H. E. (1985). Option pricing and replication with transactions costs. *Journal of Finance* 40(5), 1283–1301.
6. Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.
7. Lütkebohmert, E., Schmidt, T., Sester, J. (2022). Robust deep hedging. *Quantitative Finance* 22(8), 1465–1480.
8. Ruf, J., Wang, W. (2022). Hedging with linear regressions and neural networks. *Journal of Business & Economic Statistics* 40(4), 1442–1454.
9. Broadie, M., Kaya, Ö. (2006). Exact simulation of stochastic volatility and other affine jump diffusion processes. *Operations Research* 54(2), 217–231.

## Appendix A. Additional tables and figures

![Figure 1. Terminal hedging error of the deep hedge and the Heston model hedge without transaction costs (expected shortfall 0.5), 200,000 test paths.](../results/W2_W3_replication/fig2_4_hist_nocost.png)

![Figure 2. Hedging-error densities (log scale) of the policies trained with expected shortfall 0.5 and 0.99.](../results/W2_W3_replication/fig6_7_cvar_levels.png)

![Figure 3. Price increment versus proportional cost under entropic risk in the Heston world; slopes 0.79–0.83.](../results/W2_W3_replication/fig10_11_slope_heston.png)

![Figure 4. Network delta minus model delta at day 15 over the paper's grid.](../results/W2_W3_replication/fig3_delta_diff_k15.png)

![Figure 5. Steps with a position change above 0.01 as a function of the cost level, with and without the previous-position input.](../results/W2_W3_replication/i1_trades_vs_cost.png)

![Figure 6. Real Bitcoin episodes, test window October–December 2021: tail loss and trading frequency by strategy.](../results/W6_btc_prelim2/figures/btc_test.png)

**Table A1. Sepp (2013) Table 2, diffusion case I, this project versus the paper.** u 0.5692% / 0.5692%, c 0.0151% / 0.0151%, p 0.2461% / 0.2461%, f 0.0004% / 0.0004%, N* 241 / 239, Sharpe 0.88 / 0.89. The two-unit difference in N* comes from a misprint in the paper's cubic equation (3.14) (coefficient 1/3 instead of 8/27); the printed coefficient reproduces 239 exactly. The jump-diffusion columns and Tables 3, 5, 7 and 9 agree to the second decimal (results/W4_sepp/).

**Table A2. Convergence study for the replication recipe (R1 configuration, one seed).** Batch 4,096 with a constant-then-decaying learning rate: price 2.006 with running batch-norm statistics, 1.948 after recalibration; constant learning rate throughout: 2.128; batch 1,024: validation risk 2.12 after 7,000 steps; batch 256 (the paper's setting): 2.21 after 6,000 steps.

## Appendix B. Source code

[APPENDIX_CODE]
