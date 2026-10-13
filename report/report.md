# Deep Hedging Revisited: Replication and a Real-Data Test on Bitcoin Options

DSC 6013 Final Project · Option A (replication of Buehler, Gonon, Teichmann and Wood, *Deep Hedging*, Quantitative Finance 2019) with an extension

<!-- Word budget for the main body: 2000 words (references and appendices excluded). Numbers in [brackets] are filled from results/ by scripts/fill_report.py; do not hand-edit them. -->

## 1. Background and Introduction

A bank that sells an option must hedge it. In the Black–Scholes world the hedge is the delta, rebalanced continuously and for free. Real markets trade discretely, charge costs and have stochastic volatility; Leland (1985) folds costs into the volatility, and Whalley and Wilmott (1997) show that the optimal policy is a *no-trade band* around the delta with half-width proportional to (cost × gamma² / risk aversion)^{1/3}.

Buehler et al. (2019) replace the closed-form hedge with a neural network that reads the market state and the previous position at each step, trained by minimising a convex risk measure of the terminal profit-and-loss over simulated paths. The method needs only a simulator and is used in production at J.P. Morgan.

Kumar (2026) applied deep hedging to five years of Deribit Bitcoin options: no trained network beat the classical benchmarks and all traded almost every hour. His networks do not receive the previous position, the input Buehler et al. (Figure 5) identify as necessary under costs. This project (i) replicates the core results of Buehler et al., (ii) tests in simulation whether the missing input explains Kumar's failure, and (iii) repeats the real-data test with the corrected design.

## 2. Research Questions

* **RQ0 (replication).** In the Heston market of Buehler et al., can we reproduce (a) the agreement between the deep hedge and the model hedge without costs, (b) the trade-off between mean loss and tail loss as the expected-shortfall level rises, (c) the necessity of the previous-position input under proportional costs, and (d) the 2/3 power law of the price in the cost level?
* **RQ1 (diagnosis).** Does removing the previous-position input reproduce, in simulation, the "trade every step" behaviour reported by Kumar?
* **RQ2 (benchmark).** With free parameters tuned on validation data, how do learned policies compare with delta hedges, Leland, Whalley–Wilmott bands and Sepp's (2013) optimal frequency across cost levels?
* **RQ3 (real data).** On Deribit Bitcoin episodes built from the free Tardis snapshots Kumar used, does a correctly specified deep hedger (position input, band network, simulation pretraining) beat the Whalley–Wilmott band?

## 3. Methodology

### 3.1 Market simulation

The replication uses the paper's Heston model: dS = √V S dB, dV = κ(θ − V) dt + σ√V dW, with κ = 1, θ = 0.04, σ = 2, ρ = −0.7, V₀ = 0.04, S₀ = 100, thirty daily hedging dates over T = 30/365, a short at-the-money call (risk-neutral price q = 1.69) and two hedging instruments, the stock and an idealised variance swap. The parameters violate the Feller condition (2κθ = 0.08 ≪ σ² = 4), so the variance is sampled from its exact non-central chi-square law and the log-price follows the paper's simplified Broadie–Kaya scheme. Every component was checked against a closed form before training (Table 1).

### 3.2 Policies and training objective

The deep hedge follows the paper: one network per step with inputs (log S_k, V_k, δ_{k−1}), two hidden layers of d + 15 units, ReLU and batch normalisation, and terminal P&L −Z + Σ δ_k·(S_{k+1} − S_k) − Σ ε|δ_k − δ_{k−1}| S_k. The objective is the optimised-certainty-equivalent form of expected shortfall at level α or entropic risk with λ = 1; Adam with the paper's learning rate 0.005 trains on a fresh batch of 4,096 paths at every step. Two details the paper does not discuss mattered: the variance swap is quoted in units 1,000 times larger so that optimal positions are O(1) rather than O(300), and after training the batch-normalisation statistics are re-estimated on 200 fresh batches, because with the heavy-tailed variance feature the running averages differ from the batch statistics the policy was optimised with (the same network: 2.00 before, 1.95 after).

Rule-based policies share the same P&L code: the Heston model hedge (∂u/∂S and ∂u/∂V ÷ ∂L/∂V from the characteristic function), Black–Scholes delta at the instantaneous volatility, Leland's delta, the Whalley–Wilmott band, rebalancing every m steps, and Sepp's analytic optimal frequency. A no-transaction-band network (Imaki et al., 2021) outputs the two half-widths of a band around the Black–Scholes delta instead of the position.

### 3.3 Real Bitcoin data

Tardis.dev publishes the full Deribit options order book for the first day of every month free of charge. Each daily file (0.4–5.7 GB, 7–130 million quote updates) is reduced to hourly snapshots, and an episode is one contract followed hourly from its first to its last two-sided quote (4–24 steps, truncated at a 50% relative spread), hedged with the underlying at 5 basis points, as in Kumar (2026). Option values are USD mid prices; features are moneyness, time to maturity, mark implied volatility, Black–Scholes delta and a call/put flag. Learned policies share one network across steps and are trained on P&L normalised by the initial underlying price; results are in USD with cluster-bootstrap intervals over days.

### 3.4 Evaluation protocol

Each simulated configuration is trained with five seeds (three for the diagnostic grids) and evaluated on 200,000 fresh paths. Free parameters of rule-based hedgers are chosen on a separate validation set by minimising the 95% expected shortfall. Real-data models are early-stopped on a validation window that precedes the test window.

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

Without costs the replication is exact: the deep hedge prices the option at 1.954 against 1.948 for the model hedge, the hedging-error distributions coincide (Figure 1) and the learned delta is within 0.01 of the Heston delta. The risk-aversion trade-off (Figure 2) has the paper's shape. Our 0.99 policies are markedly better than the paper's (2.64 versus 3.49; the model hedge scores 3.37), as with 1% costs (4.20 versus 5.51); we attribute this to optimisation, since with the paper's batch size of 256 only two or three paths per batch fall into the 1% tail. The paper's claim that the previous-position input is necessary under costs survives only in sign: it lowers the price by 0.7% and costs by 10%, not by 22%. The price increment grows as ε^0.80 (Figure 3) rather than ε^0.67; a fixed delta hedge scales as ε^1.05, so the networks adapt to costs, but less than the Whalley–Wilmott asymptotics predict over this range. Appendix A adds the near-digital call spread (Fig. 8/9) and the five-asset portfolio (Section 5.4).

### 4.2 Diagnosis in simulation (RQ1)

**Table 3. Stock-only hedging in the Heston world, expected shortfall 0.95, 3 seeds: price / mean cost / steps (of 30) with a position change above 0.01.**

| Cost ε | With previous position | Without | Heston delta | BS delta |
|---|---|---|---|---|
| 0 | 4.57 / 0 / 27.1 | 4.57 / 0 / 27.3 | 5.89 | 5.31 |
| 0.05% | 4.67 / 0.13 / 26.2 | 4.68 / 0.11 / 26.3 | 6.03 | 5.42 |
| 0.2% | 4.93 / 0.35 / 24.8 | 4.96 / 0.26 / 23.8 | 6.46 | 5.76 |
| 0.5% | 5.32 / 0.58 / 20.9 | 5.42 / 0.51 / 22.5 | 7.36 | 6.47 |
| 1% | 5.82 / 0.91 / 18.3 | 6.01 / 0.82 / 21.1 | 8.95 | 7.75 |

This experiment rejects our hypothesis. At Kumar's 5 basis points the two architectures are indistinguishable (4.67 versus 4.68) and both rebalance at almost every step; the position input matters only above 0.5% and then improves the price by 2–3%, by better-timed rather than fewer trades. Under an expected-shortfall objective frequent rebalancing is optimal at realistic costs, so "trading every hour" is not evidence of a broken network. The learned policies also beat both delta hedges by 20–35%: with one instrument the market is incomplete and the tail-optimal hedge is not the delta.

### 4.3 Benchmark (RQ2)

**Table 4. Expected shortfall 0.95 of the hedged position on 100,000 shared Heston test paths (stock-only hedging; lower is better). Free parameters of the band and time-based rules were tuned on a separate validation set; the selected value is in brackets.**

| Cost ε | No hedge | BS delta | Heston delta | Leland | Whalley–Wilmott | Rebalance every m days | NTB network | Deep, no position input | Deep, with position input |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 8.42 | 5.31 | 5.90 | 5.31 | 5.31 | 5.31 (m=1) | 5.01 | 4.57 | 4.57 |
| 0.05% | 8.42 | 5.42 | 6.04 | 5.43 | 5.43 (λ=100) | 5.42 (1) | 5.16 | 4.68 | 4.67 |
| 0.2% | 8.42 | 5.76 | 6.47 | 5.78 | 5.62 (0.05) | 5.76 (1) | 5.51 | 4.95 | 4.93 |
| 0.5% | 8.42 | 6.47 | 7.37 | 6.44 | 5.94 (0.1) | 6.48 (2) | 5.92 | 5.40 | 5.31 |
| 1% | 8.42 | 7.75 | 8.96 | 7.45 | 6.48 (0.2) | 7.35 (3) | 6.57 | 5.97 | 5.79 |

The learned policies dominate every rule at every cost level: 14% below the Black–Scholes delta without costs and 11% below the tuned Whalley–Wilmott band at 1%, by using the variance state and shrinking trade sizes rather than trading rarely. The band network is the best sparse-trading strategy (two to seven trades) and matches the tuned band; Leland and time-based rules, including Sepp's optimal frequency (Appendix A), add little. With jumps (Bates world) the learned policies lead by 39% and transfer across worlds with little loss (Appendix A).

### 4.4 Real Bitcoin options (RQ3)

Training uses the 27 snapshot days up to July 2022 that the Tardis quota delivered (2020, 2021 and January–July 2022), validation the four days of May–August 2023 (1,183 episodes). **Table 5** reports two test windows: a *stationary* window inside the training regime (October–December 2021, 3 days, 544 episodes, trained on the preceding 14 days) and *Kumar's* full window (September 2023 – December 2024, 16 days, 8,064 episodes after the spread cap; Kumar has 11,546 from the same days).

**Table 5. Real Deribit episodes, 5 bp cost, expected shortfall 0.95 of the loss in USD per option; learned policies averaged over three seeds (mean ± std).**

| Strategy | 2021 window: ES 0.95 | trades | Kumar window: ES 0.95 | mean P&L | trades |
|---|---|---|---|---|---|
| No hedge | 2,810 | 0 | 1,999 | −29 | 0 |
| BS delta (hourly) | 377 | 20.5 | 396 | −45 | 18.4 |
| Leland | 376 | 20.5 | 399 | −46 | 18.4 |
| Whalley–Wilmott, tuned on validation | 406 | 10.6 | 396 | −44 | 7.7 |
| Whalley–Wilmott, Kumar's λ=60 | 492 | 6.5 | 387 | −35 | 5.6 |
| Feed-forward, no position input (Kumar) | 327 ± 37 | 20.5 | 521 ± 19 | −50 | 18.4 |
| Feed-forward, with position input | 408 ± 58 | 20.5 | 580 ± 17 | −55 | 18.4 |
| Band network | 413 ± 23 | 5.3 | 417 ± 30 | −40 | 5.3 |
| Pretrained, fine-tuned: no position input | 310 ± 28 | 20.5 | 431 ± 9 | −53 | 18.4 |
| Pretrained, fine-tuned: with position input | 279 ± 2 | 20.5 | 438 ± 7 | −54 | 18.4 |
| Pretrained, fine-tuned: band network | 377 ± 0 | 15.2 | 394 ± 0 | −45 | 11.2 |

**Table 6. Third split: training on recent months (September 2023 – February 2024, alone or together with 2020–2021), validation March–April 2024, test May–November 2024 (7 days, 4,008 episodes); ES 0.95 in USD.**

| Strategy | Trained on recent months only | Recent months + 2020–2021 |
|---|---|---|
| BS delta (hourly) / Leland | 442 / 444 | 442 / 444 |
| Whalley–Wilmott, Kumar's λ=60 / tuned | 430 / 440 | 430 / 440 |
| Feed-forward from scratch (no position / position) | 1,123 / 1,114 | 728 / 689 |
| Feed-forward pretrained (no position / position) | 558 / 542 | 599 / 621 |
| Band network from scratch / pretrained | 959 / 438 | 539 / 439 |

On the small stationary window a pretrained network has the best tail of all strategies (279 against 377 for the delta hedge). On the two larger windows no learned policy beats the classical rules. In Kumar's full window his result reproduces: the free-form networks lose to the delta hedge whether trained from scratch (521–580 against 396) or pretrained (431–438), his λ=60 band is the best strategy (387), and only the pretrained band network reaches parity (394). Median implied volatility fell from 80% in the training years to 59% in the test months (41–77% by day). Training on the months just before the test window (Table 6) does not rescue the free-form networks (542–728 against 442; from scratch on six days, 1,114), while the pretrained band network again matches the best rule (438 against 430). Structure and simulation pretraining remove the variance of learning from a few snapshot days but do not beat regime-free rules out of sample; cluster-by-day intervals overlap throughout (delta hedge [294, 462], pretrained band [288, 462]).

### 4.5 Limitations and critical remarks

*Replication.* The paper reports neither iterations, seeds nor confidence intervals, so exact agreement is impossible by construction. Two implicit choices, the variance-swap unit and batch-normalisation statistics, each move the headline price by 3–30%; a replication that matched the paper without controlling them would be lucky rather than right.

*Real data.* One snapshot day per month leaves few independent days, hence wide intervals, and the training data end fourteen months before Kumar's window. Mid quotes are dominated by tick-size artefacts in wide markets; the 50% spread cap is itself a modelling choice. The hedging instrument is each option's expiry future, not a single spot price. Kumar's study is an unreviewed preprint whose Whalley–Wilmott risk aversion is dimensionless, unlike the original; we used his form and tuned it on validation data.

*Scope.* Sepp's stochastic-volatility analytics were not replicated; the S&P 500 experiment is reduced to one GARCH fit and one network per test window (Appendix A).

## 5. Conclusion

We replicated the core of *Deep Hedging* with every number traceable to a closed-form check: without costs the learned hedge is the model hedge (1.954 versus 1.948), the risk-aversion trade-off and delta surfaces match, and the price grows sub-linearly in the cost. Where our numbers differ from the paper's they are better, and two implementation choices, the variance-swap unit and batch-normalisation statistics, decide whether a replication succeeds. Our explanation of Kumar's negative result, the missing position input, does not survive a controlled test: at realistic costs the architectures are equivalent and both trade almost every hour, as an expected-shortfall objective prescribes. The difference on Bitcoin data lies in the data: wide quotes, few independent days and regimes that drift. On one small stationary window a pretrained network had the lowest tail loss; on the two larger windows no learned policy beat delta hedging or the Whalley–Wilmott band, which are regime-free by construction, and only the band network with simulation pretraining reached parity. Deep hedging on real data is a data problem before it is an architecture problem: structure and pretraining remove the variance of learning, but nothing learned from a few snapshot days beat a regime-free rule out of sample.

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

![Figure 6. Real Bitcoin episodes, stationary test window October–December 2021: tail loss and trading frequency by strategy.](../results/W6_btc_prelim2/figures/btc_test.png)

![Figure 7. Real Bitcoin episodes, Kumar's full window September 2023 – December 2024 (policies trained on 2020 – July 2022): tail loss and trading frequency by strategy.](../results/W6_btc_kumar/figures/btc_test.png)

**Table A1. Sepp (2013) Table 2, diffusion case I, this project versus the paper.** u 0.5692% / 0.5692%, c 0.0151% / 0.0151%, p 0.2461% / 0.2461%, f 0.0004% / 0.0004%, N* 241 / 239, Sharpe 0.88 / 0.89. The two-unit difference in N* comes from a misprint in the paper's cubic equation (3.14) (coefficient 1/3 instead of 8/27); the printed coefficient reproduces 239 exactly. The jump-diffusion columns and Tables 3, 5, 7 and 9 agree to the second decimal (results/W4_sepp/).

**Table A2. Convergence study for the replication recipe (R1 configuration, one seed).** Batch 4,096 with a constant-then-decaying learning rate: price 2.006 with running batch-norm statistics, 1.948 after recalibration; constant learning rate throughout: 2.128; batch 1,024: validation risk 2.12 after 7,000 steps; batch 256 (the paper's setting): 2.21 after 6,000 steps.

### A.2 Additional replications and robustness experiments

**Table A3. Call spread K1 = 100, K2 = 101 (paper Fig. 8/9), 5 seeds.** Without costs (ES 0.5) the deep hedge prices the spread at 0.721 ± 0.002 against 0.714 for the model hedge, and its position is a smoothed version of the model's near-digital delta spike. With 1% costs (ES 0.99) the model delta hedge churns around the strike and costs 4.25, whereas the network holds an almost flat position near 0.02 and prices the spread at 1.03 ± 0.05: with a payoff bounded by one, hedging a digital at this cost is not worth it. The paper describes the milder form of this behaviour as a "barrier shift".

![Figure A1. Call spread with 1% cost: network position versus Heston model delta at days 10 and 25.](../results/W3_R6_callspread/figures/callspread_cost1pct_cvar99.png)

**Table A4. Five independent Heston markets hedged jointly (paper Section 5.4), quadratic loss with p0 = 5q, network width 60, 3 seeds.**

| Setting | Deep hedge MSE | Model hedge MSE | Deep std | Model std | Training time |
|---|---|---|---|---|---|
| 1 asset (p0 = q) | 0.143 / 0.151 / 0.153 | 0.141 / 0.141 / 0.143 | 0.378–0.391 | 0.376 | ≈ 20 min |
| 5 assets, 8,000 steps | 0.862 / 1.003 / 1.028 | 0.712 / 0.713 / 0.718 | 0.926–1.011 | 0.841–0.844 | ≈ 58 min |
| 5 assets, 24,000 steps (1 seed) | 0.782 | 0.712 | 0.882 | 0.841 | ≈ 78 min |

With one asset the network reaches the model hedge within 1–8% in 8,000 steps; with five assets the same budget reaches 1.2–1.4 times the model hedge's error and 24,000 steps bring the gap down to 10% with an identical 99% tail (11.49 versus 11.47), so the method scales but needs more iterations in higher dimension (the paper used 200,000).

**Table A5. Bates world (paper's Heston parameters plus Merton jumps, 5 per year, mean −5%, dispersion 5%), stock-only hedging, ES 0.95 on 100,000 shared paths; last two columns are misspecification tests.**

| Cost | No hedge | BS delta | Heston delta | WW (tuned) | NTB network | Deep (no position) | Deep (position) | Heston-trained deep policies evaluated in Bates | Bates-trained policies evaluated in Heston (Heston-trained: 4.57 … 5.79) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 10.65 | 9.38 | 9.64 | 9.38 | 6.06 | 5.69 | 5.69 | 7.43 / 7.59 | 4.75 |
| 0.05% | 10.65 | 9.50 | 9.76 | 9.46 | 6.17 | 5.77 | 5.77 | 7.18 / 7.33 | 4.84 |
| 0.2% | 10.65 | 9.84 | 10.12 | 9.75 | 6.47 | 6.00 | 5.97 | 6.78 / 7.23 | 5.07 |
| 0.5% | 10.65 | 10.56 | 10.88 | 10.34 | 6.97 | 6.42 | 6.32 | 6.83 / 7.04 | 5.45 |
| 1% | 10.65 | 11.78 | 12.19 | 11.32 | 7.55 | 7.01 | 6.83 | 7.30 / 7.71 | 5.94 |

With jumps, delta hedging barely reduces the tail (10.65 to 9.38): the short call's tail risk comes from the jump, and the long stock of the hedge loses on the same jump. The learned policies cut the tail by 39% and every rule stays above 9.4. Policies trained without jumps still beat delta hedging by 20% under jumps but trail jump-trained policies by 30%; policies trained with jumps lose only 4% when jumps are absent. Training on the richer simulator is the robust default, which is why the real-data pretraining uses a Bates generator.

**Table A6. S&P 500 experiment (paper Section 5.5, reduced).** For every 30-trading-day window starting every ten trading days between January 2018 and July 2026 (216 windows), a GJR-GARCH(1,1)-t model is fitted to the preceding five years of daily log returns, a deep hedger (one network per day, inputs log S and log σ, expected shortfall 0.75, no cost) is trained on paths of the fitted model, and both it and the Black–Scholes delta hedge with the GARCH forecast of the remaining average variance are evaluated on the real path that follows.

| Strategy | Real-path mean P&L | Real-path std | Real-path ES 0.75 | Real-path ES 0.95 | Simulated ES 0.75 (window average) |
|---|---|---|---|---|---|
| Deep hedge | −2.287 | 1.065 | 3.706 | 5.497 | 3.506 |
| BS delta, GARCH-filtered vol | −2.211 | 1.191 | 3.717 | 5.900 | 3.634 |

On the real windows the deep hedge matches the delta hedge on average and has a thinner tail (7% lower ES 0.95, 11% lower dispersion), winning on 44% of individual windows; in simulation the improvement is 3.5%. This agrees qualitatively with the paper's modest gains; we did not reproduce its 300 weekly windows or the 240-day maturity.

## Appendix B. Source code

[APPENDIX_CODE]
