"""Experiment 5 with rule-based hedges: how far does a no-trade band around the model hedge get?

Same worlds, costs and risk measure as the paper's Figures 10-11 (entropic risk, lambda = 1, proportional cost
eps = 2^-10 ... 2^-6, liquidation at maturity free).  The stock position follows a rule around a target delta
(the Black-Scholes delta in the Black-Scholes world, the model delta d u/d s in the Heston world); in the Heston
world the variance-swap position is the model hedge (d u/d v)/(d L/d v) throughout.  Rules for the stock leg:

    target      the target delta itself, rebalanced every day
    band        a Whalley-Wilmott-shaped band around the target, width multiplier tuned
    const band  a band of constant half-width around the target, width tuned
    scaled band the band rule around c x target, c and the width multiplier tuned

Parameters are tuned on validation paths and scored on separate test paths.  The output compares the best rule of
each family with our converged networks and with the points digitised from the paper.

    python scripts/diagnostics/exp5_band_rule.py --out results/W10_exp5_reference
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp5_reference_price import PAPER_POINTS, COSTS  # noqa: E402

from deephedge.train.loop import World  # noqa: E402
from deephedge.hedgers.deep import pnl_from_deltas  # noqa: E402
from deephedge.hedgers.classical import band_around, ww_half_width  # noqa: E402
from deephedge.eval.metrics import risk_value  # noqa: E402

LOSS = {"type": "entropic", "lam": 1.0}
MULT = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
CONST = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3]
SCALE = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
Q = {"heston": 1.6918, "bs": 2.2872}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/W10_exp5_reference")
    ap.add_argument("--n_val", type=int, default=50000)
    ap.add_argument("--n_test", type=int, default=100000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ref = json.load(open(os.path.join(args.out, "summary.json")))
    out, lines = {}, ["# Experiment 5: rule-based hedges under the entropic risk (lambda = 1)\n"]
    for world_name, cfg_file in (("bs", "experiments/base_bs.yaml"), ("heston", "experiments/base_heston.yaml")):
        cfg = yaml.safe_load(open(cfg_file))
        world = World(cfg["world"])
        sets = {}
        for name, n, seed in (("val", args.n_val, 777), ("test", args.n_test, 778)):
            torch.manual_seed(seed)
            paths, feats, prices, Z = world.sample(n, "cpu")
            base = world.baseline_deltas("heston_model" if world_name == "heston" else "bs_delta", paths)   # [N, n, d]
            hw = ww_half_width(paths, world.dt, world.K, 1.0)                                                # shape of the band for eps = 1
            sets[name] = (paths, prices, Z, base, hw)

        def price(name, stock, eps):
            paths, prices, Z, base, _ = sets[name]
            d = base.clone(); d[..., 0] = stock
            return risk_value(pnl_from_deltas(d, prices, Z, eps)[0], LOSS)

        def rule(name, kind, par, eps):
            _, _, _, base, hw = sets[name]
            tgt = base[..., 0]
            if kind == "target":
                return tgt
            if kind == "band":
                return band_around(tgt, par * hw * eps ** (1.0 / 3.0))
            if kind == "const":
                return band_around(tgt, torch.full_like(tgt, par))
            c, m = par
            return band_around(c * tgt, m * hw * eps ** (1.0 / 3.0))

        q = Q[world_name]; paper = [q + math.exp(y) for y in PAPER_POINTS[world_name]]
        rows = {k: [] for k in ("target", "band", "const", "scaled")}; best_par = {k: [] for k in rows}
        for eps in COSTS:
            rows["target"].append(price("test", rule("test", "target", None, eps), eps)); best_par["target"].append(None)
            for kind, grid in (("band", MULT), ("const", CONST), ("scaled", [(c, m) for c in SCALE for m in MULT])):
                vals = [price("val", rule("val", kind, g, eps), eps) for g in grid]
                g = grid[int(np.argmin(vals))]
                rows[kind].append(price("test", rule("test", kind, g, eps), eps)); best_par[kind].append(g)
        lx = [math.log(c) for c in COSTS]
        slope = lambda v: float(np.polyfit(lx, [math.log(p - q) for p in v], 1)[0])
        net = ref[world_name]["ours"]
        out[world_name] = {"q": q, "paper": paper, "network": net, "rules": rows, "params": best_par,
                           "slopes": {k: slope(v) for k, v in rows.items()}, "n_val": args.n_val, "n_test": args.n_test}
        name = "Black-Scholes" if world_name == "bs" else "Heston (variance swap at the model hedge)"
        lines.append(f"## {name}: price on {args.n_test} test paths; parameters tuned on {args.n_val} validation paths\n")
        lines.append("| stock position | " + " | ".join(f"cost {c * 100:.2f}%" for c in COSTS) + " | slope (q subtracted) |")
        lines.append("|---|" + "---|" * (len(COSTS) + 1))
        lines.append("| paper (digitised) | " + " | ".join(f"{p:.3f}" for p in paper) + f" | {slope(paper):.2f} |")
        lines.append("| our network, converged | " + " | ".join(f"{p:.3f}" for p in net) + f" | {slope(net):.2f} |")
        lab = {"target": "target delta, daily", "band": "band around the target (tuned width)", "const": "constant band around the target (tuned width)",
               "scaled": "band around c x target (tuned c and width)"}
        for k in ("target", "band", "const", "scaled"):
            extra = "" if k == "target" else " — " + ", ".join(str(g) for g in best_par[k])
            lines.append(f"| {lab[k]}{extra} | " + " | ".join(f"{p:.3f}" for p in rows[k]) + f" | {slope(rows[k]):.2f} |")
        lines.append("")
    with open(os.path.join(args.out, "band_rule.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.out, "band_rule.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
