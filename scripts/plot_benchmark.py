"""Plot the I2 benchmark: expected shortfall 0.95 versus cost level for every strategy family."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/W4_I2_benchmark/benchmark.csv")
ap.add_argument("--out", default="results/W4_I2_benchmark/benchmark_cvar95.png")
ap.add_argument("--title", default="Heston world, stock-only hedging: learned vs rule-based hedgers")
args = ap.parse_args()
df = pd.read_csv(args.csv)
df["fam"] = df["family"].str.replace(r"\(.*\)$", "", regex=True)
labels = {"deep_prev_true": "deep hedge, with position input", "deep_prev_false": "deep hedge, no position input",
          "ntb": "no-transaction band network", "ww": "Whalley–Wilmott (tuned)", "bs_delta": "BS delta", "leland": "Leland",
          "model_delta": "Heston delta", "time": "rebalance every m days (tuned)"}
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for fam, lab in labels.items():
    d = df[df["fam"] == fam].sort_values("cost_eps")
    if d.empty:
        continue
    ax.plot(d["cost_eps"] * 100, d["cvar95"], marker="o", label=lab, linewidth=2 if fam.startswith("deep") else 1.2)
ax.set_xlabel("proportional transaction cost (%)")
ax.set_ylabel("expected shortfall 0.95 of the hedged position")
ax.set_title(args.title)
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(args.out, dpi=150)
print("wrote", args.out)
