"""Figures and a compact table for the real-data (W6) results.

    python scripts/make_figures_btc.py --results results/W6_btc_prelim --out results/W6_btc_prelim/figures
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deephedge.eval.tables import df_to_markdown

ORDER = ["no_hedge", "bs_delta", "leland", "ww(lam=60)", "ww", "ffn_noprev", "ffn_prev", "band",
         "ffn_noprev_pretrained", "ffn_prev_pretrained", "band_pretrained"]


def family(s: str) -> str:
    s = pd.Series([s]).str.replace(r"_s\d+$", "", regex=True).iloc[0]
    if s.startswith("ww(lam=") and s != "ww(lam=60)":
        return "ww"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(args.results, "btc_results*.csv"))]
    if not frames:
        raise SystemExit("no btc_results*.csv found")
    df = pd.concat(frames, ignore_index=True)
    df["family"] = df["strategy"].map(family)
    d = df[df["split"] == args.split]
    g = d.groupby("family").agg(n=("n_episodes", "first"), days=("n_days", "first"), mean_pnl=("mean_pnl", "mean"),
                                mean_sd=("mean_pnl", "std"), cvar95=("cvar95", "mean"), cvar95_sd=("cvar95", "std"),
                                cost=("mean_cost", "mean"), trades=("mean_trades", "mean"), seeds=("strategy", "count")).reset_index()
    g["order"] = g["family"].map({k: i for i, k in enumerate(ORDER)}).fillna(99)
    g = g.sort_values("order").drop(columns="order")
    # cluster-bootstrap CI of the first seed (CI columns are stored as strings "[lo, hi]")
    ci = {}
    for fam, sub in d.groupby("family"):
        row = sub.iloc[0]
        try:
            lo, hi = [float(x) for x in str(row["cvar95_ci"]).strip("[]").split(",")]
            ci[fam] = (lo, hi)
        except Exception:
            ci[fam] = (np.nan, np.nan)
    g["cvar95_ci_seed0"] = g["family"].map(lambda f: f"[{ci.get(f, (np.nan, np.nan))[0]:.0f}, {ci.get(f, (np.nan, np.nan))[1]:.0f}]")
    g.to_csv(os.path.join(args.out, f"table_{args.split}.csv"), index=False)
    with open(os.path.join(args.out, f"table_{args.split}.md"), "w") as f:
        f.write(df_to_markdown(g, ".2f"))
    print(g.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(g))
    axes[0].bar(x, g["cvar95"], yerr=g["cvar95_sd"].fillna(0), color="#0f6e66", alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(g["family"], rotation=45, ha="right"); axes[0].set_ylabel("CVaR 95% of loss (USD)")
    axes[0].set_title(f"{args.split}: tail loss per episode")
    axes[1].bar(x, g["trades"], color="#a35a00", alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(g["family"], rotation=45, ha="right"); axes[1].set_ylabel("mean trades per episode")
    axes[1].set_title("trading frequency")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"btc_{args.split}.png"), dpi=150)


if __name__ == "__main__":
    main()
