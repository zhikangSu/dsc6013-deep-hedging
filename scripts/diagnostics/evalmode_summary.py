"""Batch norm left in training mode at evaluation (every evaluation batch of 256 paths normalised with its own
statistics) against re-estimated statistics, for runs made with

    python scripts/diagnostics/exp4_constant_lr.py ... --train_mode_eval --out results/W10_evalmode/<name>.json

    python scripts/diagnostics/evalmode_summary.py --dir results/W10_evalmode
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/W10_evalmode")
    args = ap.parse_args()
    rows = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*_prev_*_seed*.json"))):
        m = re.match(r"(.*)_prev_(true|false)_seed(\d+)\.json", os.path.basename(f))
        g = m.group(1) + (", position input" if m.group(2) == "true" else ", no position input")
        r = rows.setdefault(g, {"recal": [], "tm": [], "ratio": [], "final": [], "seeds": 0}); r["seeds"] += 1
        H = json.load(open(f))["history"]; key = [k for k in H[0] if k.startswith("batch")][0]
        for h in H:
            if h["phase"] == "const" and h["iter"] >= 5000:
                r["recal"].append(h["recal"]["price"]); r["tm"].append(h[key]["price"]); r["ratio"].append(h[key]["price"] / h["recal"]["price"])
        if H[-1]["phase"] == "decay":
            r["final"].append((H[-1]["recal"]["price"], H[-1][key]["price"]))
    lines = ["# Batch norm in training mode at evaluation against re-estimated statistics\n",
             "Batch 256, constant learning rate 0.005 for 12,500 steps, then 5,000 steps of decay. Medians over checkpoints at steps 5,000 to 12,500.\n",
             "| run | seeds | re-estimated | training mode, batches of 256 | ratio (median; max) | after decay: re-estimated / training mode |", "|---|---|---|---|---|---|"]
    for g, r in rows.items():
        fin = "; ".join(f"{a:.3f} / {b:.3f}" for a, b in r["final"]) or "—"
        lines.append(f"| {g} | {r['seeds']} | {np.median(r['recal']):.3f} | {np.median(r['tm']):.3f} | {np.median(r['ratio']):.4f}; {max(r['ratio']):.4f} | {fin} |")
    open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
