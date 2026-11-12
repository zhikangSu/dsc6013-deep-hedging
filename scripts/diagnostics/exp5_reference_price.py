"""Experiment 5 (paper Figures 10-11): which price is subtracted before taking logs?

The paper plots log(p_eps - p_0) against log(eps) and states at the end of Section 5.3.1 that it "compared to the
risk-neutral price q" because the 2/3 law is a continuous-time result where p_0 = q.  Our first analysis
(scripts/analyze_replication.py) subtracted the zero-cost price of the network itself, which is higher than q
because of the discrete-hedging risk.  This script computes the log-log slope both ways from the existing runs in
results/W3_R5_entropic_{bs,heston} and compares the points with the ones read off the paper's figures.

PAPER_POINTS were digitised from the published figures (Quantitative Finance 19(8), p. 1288): the centres of the
red dots, with the y axis calibrated on the printed tick marks (residual below 0.001) and checked by reproducing
the regression slope printed in the title of Figure 11 (0.706 from the digitised dots, 0.71 printed).  The x
positions of the dots are log(2^-10) ... log(2^-6), so the caption's "2^(-i+5)" is a misprint for 2^(-i-5).

    python scripts/diagnostics/exp5_reference_price.py --out results/W10_exp5_reference
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np
import torch

from deephedge.pricing.bs import bs_price
from deephedge.pricing.heston_cf import heston_call
from deephedge.sim.heston import HestonParams

PAPER_POINTS = {  # log(p_eps - q) for eps = 2^-10 ... 2^-6
    "bs": [-1.331, -0.906, -0.457, 0.048, 0.589],
    "heston": [-1.379, -0.919, -0.474, 0.057, 0.578],
}
PAPER_TITLE = {"bs": "line with slope 2/3 imposed", "heston": "regression, 0.71"}
COSTS = [2.0 ** -k for k in (10, 9, 8, 7, 6)]
T = 30 / 365


def slope(xs, ys):
    return float(np.polyfit(xs, ys, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/W10_exp5_reference")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    f64 = lambda x: torch.tensor(x, dtype=torch.float64)
    q = {"bs": float(bs_price(f64(100.0), 100.0, f64(0.2), f64(T))),
         "heston": float(heston_call(f64([100.0]), f64([0.04]), f64([T]), 100.0,
                                     HestonParams(kappa=1.0, theta=0.04, sigma=2.0, rho=-0.7, v0=0.04, s0=100.0))[0])}
    lx = [math.log(c) for c in COSTS]
    lines = ["# Experiment 5: reference price for the cost exponent\n"]
    summary = {}
    for world in ("bs", "heston"):
        rows, mc_q = {}, []
        for f in sorted(glob.glob(f"{args.results}/W3_R5_entropic_{world}/cost_*/seed*/metrics.json")):
            c = float(f.split("cost_")[1].split("/")[0]); seed = int(f.split("seed")[1].split("/")[0])
            m = json.load(open(f))["metrics"]["deep"]
            rows.setdefault(seed, {})[c] = m["price"]
            if c == 0:
                mc_q.append(m["mean_loss"])
        seeds = sorted(rows)
        s_net = [slope(lx, [math.log(rows[s][c] - rows[s][0.0]) for c in COSTS]) for s in seeds]
        s_q = [slope(lx, [math.log(rows[s][c] - q[world]) for c in COSTS]) for s in seeds]
        s_mc = [slope(lx, [math.log(rows[s][c] - float(np.mean(mc_q))) for c in COSTS]) for s in seeds]
        ours = [float(np.mean([rows[s][c] for s in seeds])) for c in COSTS]
        p0 = float(np.mean([rows[s][0.0] for s in seeds]))
        paper_p = [q[world] + math.exp(y) for y in PAPER_POINTS[world]]
        s_paper = slope(lx, PAPER_POINTS[world])
        summary[world] = {"q": q[world], "q_mc": float(np.mean(mc_q)), "p0_network": p0, "ours": ours, "paper": paper_p,
                          "slope_minus_network_p0": [float(np.mean(s_net)), float(np.std(s_net))],
                          "slope_minus_q": [float(np.mean(s_q)), float(np.std(s_q))],
                          "slope_minus_q_mc": [float(np.mean(s_mc)), float(np.std(s_mc))],
                          "slope_paper_dots": s_paper}
        lines.append(f"## {world.upper()} world, entropic risk, lambda = 1\n")
        lines.append(f"risk-neutral price q = {q[world]:.4f} (closed form; simulated mean payoff {np.mean(mc_q):.4f}); "
                     f"zero-cost price of the network p0 = {p0:.4f}; seeds {len(seeds)}\n")
        lines.append("| cost eps | paper p_eps (digitised) | ours p_eps | ours - paper | log(p - q): paper | ours |")
        lines.append("|---|---|---|---|---|---|")
        for c, pp, po, y in zip(COSTS, paper_p, ours, PAPER_POINTS[world]):
            lines.append(f"| {c:.6f} | {pp:.3f} | {po:.3f} | {po - pp:+.3f} | {y:.3f} | {math.log(po - q[world]):.3f} |")
        lines.append("")
        lines.append("| log-log slope | value |")
        lines.append("|---|---|")
        lines.append(f"| paper, as printed | {PAPER_TITLE[world]} |")
        lines.append(f"| paper, regression through the digitised dots | {s_paper:.3f} |")
        lines.append(f"| ours, p_eps minus q (the paper's definition) | {np.mean(s_q):.3f} ± {np.std(s_q):.3f} |")
        lines.append(f"| ours, p_eps minus the simulated mean payoff | {np.mean(s_mc):.3f} ± {np.std(s_mc):.3f} |")
        lines.append(f"| ours, p_eps minus the network's zero-cost price (first analysis) | {np.mean(s_net):.3f} ± {np.std(s_net):.3f} |")
        lines.append("")
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
