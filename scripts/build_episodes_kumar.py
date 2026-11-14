"""Rebuild the real-data episodes without our entry filters, to match the episode count of Kumar (2026).

Our main episodes (deephedge.data.episodes.build_episodes) keep a contract only if, at its first step,
0.5 <= moneyness <= 2, 1 day <= time to maturity <= 180 days and 5% <= IV <= 300%.  Kumar's paper states none
of these filters.  Without them, and with quotes above a 50% relative spread dropped (btc_train.py
--spread_mode drop), Kumar's 16 test days give 11,509 episodes against the 11,546 he reports; with our filters
they give 8,064 (truncation) or 8,507 (drop).

    python scripts/build_episodes_kumar.py --hourly data/hourly --out data/episodes_nofilter
"""
import argparse
import glob
import os

import pandas as pd

from deephedge.data.episodes import build_episodes

INF = float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly", default="data/hourly")
    ap.add_argument("--out", default="data/episodes_nofilter")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.hourly, "*.parquet"))):
        day = os.path.basename(f)[:10]
        ep = build_episodes(pd.read_parquet(f), day, moneyness_range=(0.0, INF), ttm_days_range=(0.0, INF), iv_pct_range=(0.0, INF))
        ep.to_parquet(os.path.join(args.out, f"{day}.parquet"), index=False)
        rows.append({"day": day, "n_episodes": ep["episode_id"].nunique(), "n_episode_rows": len(ep)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(len(rows), "days,", sum(r["n_episodes"] for r in rows), "episodes before the spread rule ->", args.out)


if __name__ == "__main__":
    main()
