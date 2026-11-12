# Experiment 5: reference price for the cost exponent

## BS world, entropic risk, lambda = 1

risk-neutral price q = 2.2872 (closed form; simulated mean payoff 2.2888); zero-cost price of the network p0 = 2.3582; seeds 3

| cost eps | paper p_eps (digitised) | ours p_eps | ours - paper | log(p - q): paper | ours |
|---|---|---|---|---|---|
| 0.000977 | 2.551 | 2.539 | -0.013 | -1.331 | -1.380 |
| 0.001953 | 2.691 | 2.689 | -0.002 | -0.906 | -0.911 |
| 0.003906 | 2.920 | 2.916 | -0.004 | -0.457 | -0.463 |
| 0.007812 | 3.336 | 3.317 | -0.019 | 0.048 | 0.029 |
| 0.015625 | 4.089 | 4.049 | -0.041 | 0.589 | 0.566 |

| log-log slope | value |
|---|---|
| paper, as printed | line with slope 2/3 imposed |
| paper, regression through the digitised dots | 0.692 |
| ours, p_eps minus q (the paper's definition) | 0.698 ± 0.018 |
| ours, p_eps minus the simulated mean payoff | 0.700 ± 0.018 |
| ours, p_eps minus the network's zero-cost price (first analysis) | 0.799 ± 0.021 |

## HESTON world, entropic risk, lambda = 1

risk-neutral price q = 1.6918 (closed form; simulated mean payoff 1.7034); zero-cost price of the network p0 = 1.7992; seeds 3

| cost eps | paper p_eps (digitised) | ours p_eps | ours - paper | log(p - q): paper | ours |
|---|---|---|---|---|---|
| 0.000977 | 1.944 | 1.939 | -0.005 | -1.379 | -1.399 |
| 0.001953 | 2.091 | 2.052 | -0.039 | -0.919 | -1.021 |
| 0.003906 | 2.314 | 2.249 | -0.066 | -0.474 | -0.586 |
| 0.007812 | 2.750 | 2.572 | -0.178 | 0.057 | -0.127 |
| 0.015625 | 3.474 | 3.108 | -0.366 | 0.578 | 0.348 |

| log-log slope | value |
|---|---|
| paper, as printed | regression, 0.71 |
| paper, regression through the digitised dots | 0.705 |
| ours, p_eps minus q (the paper's definition) | 0.633 ± 0.004 |
| ours, p_eps minus the simulated mean payoff | 0.647 ± 0.004 |
| ours, p_eps minus the network's zero-cost price (first analysis) | 0.808 ± 0.016 |
