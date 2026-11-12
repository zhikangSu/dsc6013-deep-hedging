# Experiment 5: rule-based hedges under the entropic risk (lambda = 1)

## Black-Scholes: price on 40000 test paths; parameters tuned on 20000 validation paths

| stock position | cost 0.10% | cost 0.20% | cost 0.39% | cost 0.78% | cost 1.56% | slope (q subtracted) |
|---|---|---|---|---|---|---|
| paper (digitised) | 2.551 | 2.691 | 2.920 | 3.336 | 4.089 | 0.69 |
| our network, converged | 2.539 | 2.689 | 2.916 | 3.317 | 4.049 | 0.70 |
| target delta, daily | 2.583 | 2.813 | 3.286 | 4.280 | 6.456 | 0.96 |
| band around the target (tuned width) — 0.5, 0.5, 0.75, 0.75, 0.75 | 2.530 | 2.672 | 2.923 | 3.388 | 4.295 | 0.76 |
| constant band around the target (tuned width) — 0.05, 0.08, 0.08, 0.12, 0.16 | 2.530 | 2.673 | 2.918 | 3.346 | 4.127 | 0.73 |
| band around c x target (tuned c and width) — (1.0, 0.5), (1.0, 0.5), (1.0, 0.75), (1.0, 0.75), (0.9, 0.5) | 2.530 | 2.672 | 2.923 | 3.388 | 4.241 | 0.75 |

## Heston (variance swap at the model hedge): price on 40000 test paths; parameters tuned on 20000 validation paths

| stock position | cost 0.10% | cost 0.20% | cost 0.39% | cost 0.78% | cost 1.56% | slope (q subtracted) |
|---|---|---|---|---|---|---|
| paper (digitised) | 1.944 | 2.091 | 2.314 | 2.750 | 3.474 | 0.71 |
| our network, converged | 1.939 | 2.052 | 2.249 | 2.572 | 3.108 | 0.63 |
| target delta, daily | 2.032 | 2.263 | 2.758 | 3.881 | 6.655 | 0.97 |
| band around the target (tuned width) — 0.5, 0.5, 0.75, 1.0, 1.0 | 2.000 | 2.170 | 2.471 | 3.021 | 4.119 | 0.74 |
| constant band around the target (tuned width) — 0.03, 0.05, 0.08, 0.12, 0.16 | 1.999 | 2.166 | 2.470 | 3.027 | 4.083 | 0.74 |
| band around c x target (tuned c and width) — (0.9, 0.25), (0.9, 0.5), (0.9, 0.75), (0.9, 0.75), (0.9, 1.0) | 1.998 | 2.144 | 2.421 | 2.924 | 3.863 | 0.71 |
