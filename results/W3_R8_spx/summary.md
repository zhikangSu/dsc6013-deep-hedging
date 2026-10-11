# R8 S&P 500, 216 out-of-sample 30-day windows 2018-01-02 .. 2026-07-24

| strategy | real mean P&L | real std | real CVaR75 | real CVaR95 | sim mean | sim CVaR75 (avg over windows) |
|---|---|---|---|---|---|---|
| deep | -2.287 | 1.065 | 3.706 | 5.497 | -2.168 | 3.506 |
| bs_garch | -2.211 | 1.191 | 3.717 | 5.900 | -2.180 | 3.634 |

windows where deep beats BS on the real path: 44.0%; mean premium (BS at GARCH vol) 2.625; mean GARCH nu 6.4

