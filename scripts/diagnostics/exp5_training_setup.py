"""Experiment 5 (paper Figures 10-11) trained with the paper's stated setup: batch 256, constant learning rate.

The runs are produced by scripts/diagnostics/exp4_constant_lr.py with --loss entropic at the five cost levels
2^-10 ... 2^-6, in the Heston world (files h_c{1/cost}_prev_true_seed{s}.json) and the Black-Scholes world
(bs_c...), three seeds each, with a checkpoint every 500 steps.  This script asks whether some training state
reproduces the paper's five plotted points in each world:

  * for every checkpoint and evaluation mode: the five prices (mean over seeds), the log-log slope of the increment
    over the risk-neutral price q, and the distance to the paper's points (root mean square of the differences in
    log(p - q), and the largest price difference);
  * the checkpoint closest to the paper's points, per world and mode;
  * the late constant phase (last third of the steps) and the converged values of the main replication.

    python scripts/diagnostics/exp5_training_setup.py --dir results/W10_exp5_constlr
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp5_reference_price import PAPER_POINTS, COSTS  # noqa: E402

MODES = ["recal", "run0.1", "run0.01"]
MODE_NAME = {"recal": "statistics re-estimated", "run0.1": "running average, momentum 0.1", "run0.01": "running average, momentum 0.01"}
WORLD = {"h": "heston", "bs": "bs"}
Q = {"heston": 1.6918, "bs": 2.2872}


def slope(lx, ly):
    return float(np.polyfit(lx, ly, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/W10_exp5_constlr")
    ap.add_argument("--reference", default="results/W10_exp5_reference/summary.json", help="converged prices from exp5_reference_price.py")
    args = ap.parse_args()
    ref = json.load(open(args.reference)) if os.path.exists(args.reference) else {}
    lx = [math.log(c) for c in COSTS]
    runs: dict = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*_c*_prev_true_seed*.json"))):
        m = re.match(r"(h|bs)_c(\d+)_prev_true_seed(\d+)\.json", os.path.basename(f))
        if m:
            runs.setdefault(WORLD[m.group(1)], {}).setdefault(1.0 / int(m.group(2)), {})[int(m.group(3))] = json.load(open(f))["history"]

    lines = ["# Experiment 5 under the paper's stated training setup (batch 256, constant learning rate 0.005)\n"]
    out = {}
    for world in ("bs", "heston"):
        if world not in runs or any(c not in runs[world] for c in COSTS):
            continue
        q = Q[world]; paper = [q + math.exp(y) for y in PAPER_POINTS[world]]
        conv = ref.get(world, {}).get("ours")
        steps = sorted({h["iter"] for c in COSTS for hs in runs[world][c].values() for h in hs})
        n_seeds = min(len(runs[world][c]) for c in COSTS)
        table = {}
        for mode in MODES:
            rows = []
            for it in steps:
                prices = []
                for c in COSTS:
                    v = [h[mode]["price"] for hs in runs[world][c].values() for h in hs if h["iter"] == it]
                    prices.append(float(np.median(v)) if mode != "recal" else float(np.mean(v)))
                if min(prices) <= q:
                    continue
                ly = [math.log(p - q) for p in prices]
                rows.append({"iter": it, "prices": prices, "slope": slope(lx, ly),
                             "rms_log": float(np.sqrt(np.mean([(a - b) ** 2 for a, b in zip(ly, PAPER_POINTS[world])]))),
                             "max_abs": float(max(abs(a - b) for a, b in zip(prices, paper)))})
            table[mode] = rows
        out[world] = {"q": q, "paper": paper, "converged": conv, "seeds": n_seeds, "modes": {}}
        name = "Black-Scholes" if world == "bs" else "Heston"
        lines.append(f"## {name} world ({n_seeds} seeds; re-estimated: mean over seeds, running averages: median over seeds)\n")
        lines.append("| | " + " | ".join(f"cost {c * 100:.2f}%" for c in COSTS) + " | slope (q subtracted) | rms distance to the paper in log(p - q) | largest price difference |")
        lines.append("|---|" + "---|" * (len(COSTS) + 3))
        lines.append("| paper (digitised) | " + " | ".join(f"{p:.3f}" for p in paper) + f" | {slope(lx, PAPER_POINTS[world]):.3f} | | |")
        if conv:
            lyc = [math.log(p - q) for p in conv]
            lines.append("| ours, converged (decaying learning rate) | " + " | ".join(f"{p:.3f}" for p in conv) + f" | {slope(lx, lyc):.3f} | "
                         f"{np.sqrt(np.mean([(a - b) ** 2 for a, b in zip(lyc, PAPER_POINTS[world])])):.3f} | {max(abs(a - b) for a, b in zip(conv, paper)):.3f} |")
        for mode in MODES:
            rows = table[mode]
            if not rows:
                continue
            late = [r for r in rows if r["iter"] >= steps[-1] * 2 / 3]
            lp = [float(np.median([r["prices"][i] for r in late])) for i in range(len(COSTS))]
            lyl = [math.log(p - q) for p in lp]
            best = min(rows, key=lambda r: r["rms_log"])
            out[world]["modes"][mode] = {"late_prices": lp, "late_slope": slope(lx, lyl),
                                         "late_rms_log": float(np.sqrt(np.mean([(a - b) ** 2 for a, b in zip(lyl, PAPER_POINTS[world])]))),
                                         "late_max_abs": float(max(abs(a - b) for a, b in zip(lp, paper))), "best": best, "rows": rows}
            lines.append(f"| constant rate, {MODE_NAME[mode]}: steps {late[0]['iter']} to {late[-1]['iter']} (median) | " + " | ".join(f"{p:.3f}" for p in lp)
                         + f" | {slope(lx, lyl):.3f} | {out[world]['modes'][mode]['late_rms_log']:.3f} | {out[world]['modes'][mode]['late_max_abs']:.3f} |")
            lines.append(f"| constant rate, {MODE_NAME[mode]}: closest checkpoint, step {best['iter']} | " + " | ".join(f"{p:.3f}" for p in best["prices"])
                         + f" | {best['slope']:.3f} | {best['rms_log']:.3f} | {best['max_abs']:.3f} |")
        lines.append("")
        lines.append("Weights only (statistics re-estimated), by training step:\n")
        lines.append("| step | " + " | ".join(f"cost {c * 100:.2f}%" for c in COSTS) + " | slope | rms distance | largest price difference |")
        lines.append("|---|" + "---|" * (len(COSTS) + 3))
        for r in table["recal"]:
            if r["iter"] % 1000 == 0 or r["iter"] <= 3000:
                lines.append(f"| {r['iter']} | " + " | ".join(f"{p:.3f}" for p in r["prices"]) + f" | {r['slope']:.3f} | {r['rms_log']:.3f} | {r['max_abs']:.3f} |")
        lines.append("")
    # one training budget for both worlds: the step that minimises the summed distance of the weights-only prices
    if "bs" in out and "heston" in out:
        hb = {r["iter"]: r for r in out["bs"]["modes"]["recal"]["rows"]}; hh = {r["iter"]: r for r in out["heston"]["modes"]["recal"]["rows"]}
        common = sorted(set(hb) & set(hh))
        best = min(common, key=lambda it: hb[it]["rms_log"] ** 2 + hh[it]["rms_log"] ** 2)
        out["joint_best_step"] = {"iter": best, "bs": hb[best], "heston": hh[best]}
        lines.append("## One training budget for both worlds (weights only)\n")
        lines.append(f"The step that minimises the summed squared distance to the paper's ten points is {best}: Black-Scholes slope {hb[best]['slope']:.3f}, "
                     f"largest price difference {hb[best]['max_abs']:.3f}; Heston slope {hh[best]['slope']:.3f}, largest price difference {hh[best]['max_abs']:.3f}.\n")
    with open(os.path.join(args.dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
