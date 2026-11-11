"""R6 (paper Fig. 8/9): the learned hedge of a tight call spread (K1=100, K2=101) versus the model delta.

    python scripts/analyze_callspread.py --results results/W3_R6_callspread --out results/W3_R6_callspread/figures

For each configuration the network's stock position at a given day is plotted against the spot
(binned means over the sampled test paths) next to the Heston model delta; with costs the network
smooths and shifts the near-digital delta profile ("barrier shift").
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/W3_R6_callspread")
    ap.add_argument("--out", default="results/W3_R6_callspread/figures")
    ap.add_argument("--days", default="10,25")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    days = [int(x) for x in args.days.split(",")]
    lines = ["# R6 call spread (K1=100, K2=101)\n"]
    for cfg in sorted(os.listdir(args.results)):
        runs = sorted(glob.glob(os.path.join(args.results, cfg, "seed*")))
        runs = [r for r in runs if os.path.exists(os.path.join(r, "sample.pt"))]
        if not runs:
            continue
        prices, model_prices, no_hedge = [], [], []
        for r in runs:
            with open(os.path.join(r, "metrics.json")) as f:
                m = json.load(f)
            prices.append(m["metrics"]["deep"]["price"])
            if "heston_model" in m["metrics"]:
                model_prices.append(m["metrics"]["heston_model"]["price"])   # one test set per seed
        sd = lambda x: np.std(x, ddof=1) if len(x) > 1 else float("nan")
        model_txt = (f"model hedge {np.mean(model_prices):.4f} (range {min(model_prices):.4f}-{max(model_prices):.4f} over the seeds' test sets)"
                     if model_prices else "model hedge not evaluated")
        lines.append(f"## {cfg}: deep price {np.mean(prices):.4f} ± {sd(prices):.4f} (sample s.d., {len(prices)} seeds; range "
                     f"{min(prices):.4f}-{max(prices):.4f}), {model_txt}\n")
        fig, axes = plt.subplots(1, len(days), figsize=(5.5 * len(days), 4))
        for ax, k in zip(np.atleast_1d(axes), days):
            S, dd, dm = [], [], []
            for r in runs:
                s = torch.load(os.path.join(r, "sample.pt"))
                S.append(s["S"][:, k].float().numpy())
                dd.append(s["deltas"]["deep"][:, k, 0].float().numpy())
                if "heston_model" in s["deltas"]:
                    dm.append(s["deltas"]["heston_model"][:, k, 0].float().numpy())
            S = np.concatenate(S); dd = np.concatenate(dd)
            bins = np.linspace(94, 106, 49)
            idx = np.digitize(S, bins)
            xs = 0.5 * (bins[1:] + bins[:-1])
            mean_dd = np.array([dd[idx == i].mean() if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins))])
            ax.plot(xs, mean_dd, "o-", ms=3, label="network position (binned mean)")
            if dm:
                dm = np.concatenate(dm)
                mean_dm = np.array([dm[idx == i].mean() if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins))])
                ax.plot(xs, mean_dm, "s--", ms=3, label="Heston model delta")
            ax.set_xlabel(f"S at day {k}"); ax.set_ylabel("stock position"); ax.set_title(f"{cfg}, day {k}"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, f"callspread_{cfg}.png"), dpi=150); plt.close(fig)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
