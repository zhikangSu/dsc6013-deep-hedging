# Data

Everything the real-data experiments need is in this folder (116 MB). The raw exchange files are not kept:
they are 0.4 to 5.7 GB per day, and the hourly snapshots below are the source of truth.

| Path | Files | What it is | Built by |
|---|---|---|---|
| `hourly/YYYY-MM-DD.parquet` | 75 | Hourly snapshots of the whole Deribit Bitcoin option chain on the first day of each month, 2020-01 to 2026-07: for every contract and hour, the last quote before the hour. | `deephedge/data/tardis.py` from the Tardis.dev files (see below) |
| `episodes/YYYY-MM-DD.parquet`, `episodes/summary.csv` | 75 + 1 | Hedging episodes of the **main results**: one contract's hourly trajectory within a day, 4 to 24 steps, from its first two-sided quote to the end of the uninterrupted run. Only contracts that start with moneyness 0.5 to 2, 1 to 180 days to expiry and an implied volatility of 5% to 300%. 28,627 episodes; the 50% spread cap applied when the files are loaded leaves the 24,674 the report uses. | `scripts/build_btc_episodes.py` |
| `episodes_nofilter/…` | 75 + 1 | The same without the three entry filters, as in Kumar (2026): 40,497 episodes. Used for the check in Appendix A.5 of the report (Tables A14, A15). | `scripts/build_episodes_kumar.py` |
| `spx_daily.csv` | 1 | S&P 500 daily open, high, low, close and volume, 2007-01-03 to 2026-10-09. Used only by the simplified experiment of the paper's Section 5.5 (`scripts/spx_experiment.py`). | downloaded with `yfinance` (ticker `^GSPC`) |

## Columns

`hourly`: `ts_hour`, `symbol`, `type` (call/put), `strike`, `expiration`, `bid_price_btc`, `ask_price_btc`, `mark_price_btc`,
`bid_iv`, `ask_iv`, `mark_iv` (in %), `underlying_price` (the future of the option's own expiry, USD), `open_interest`, `delta`
(Deribit's), `quote_ts` (time of the quote used).

`episodes`: `episode_id` (day and symbol), `day`, `symbol`, `type`, `strike`, `step` (0, 1, … hours), `ts_hour`, `underlying_price`,
`option_value_usd` (mid price in USD; the value used for P&L), `option_value_mark_usd`, `iv` (as a fraction), `ttm` (years),
`moneyness` (underlying / strike), `bs_delta`, `deribit_delta`, `bid_price_btc`, `ask_price_btc`, `rel_spread`, `mark_iv`, `expiration`.

## Sources

* **Deribit option chain**: Tardis.dev publishes the first day of each month free of charge (`options_chain` data type,
  https://docs.tardis.dev/downloadable-csv-files). `scripts/tardis_download.sh` downloads the raw files (the endpoint has a
  daily quota; 75 of the roughly 83 available days were obtained) and `scripts/build_btc_episodes.py --watch` turns each day into
  an hourly snapshot and an episode file, deleting the raw file afterwards. Nothing in this repository requires the raw files.
* **S&P 500**: Yahoo Finance.

The files here are derived data kept for a course project in a private repository. Check the providers' terms before
redistributing them publicly.
