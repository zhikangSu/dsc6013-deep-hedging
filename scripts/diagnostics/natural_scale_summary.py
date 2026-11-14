"""Summarise the natural-unit runs (scripts/diagnostics/natural_scale_runs.py) against every number the paper
reports for the same experiments, and against our runs with the swap quoted x1000 under the same training setup
(results/W10_exp4_constlr).

For each experiment the table lists, per checkpoint, the price of the current weights (batch-norm statistics
re-estimated) and the other quantities the paper prints:
    experiments 1 and 3   table under Figure 7: losses when the risk-neutral price q is charged
                          (mean of the positive part, ES 0.5, ES 0.99)
    experiment 4          Figure 5: price, mean loss, standard deviation and mean cost of both architectures
    experiment 5 (Heston) price at the highest and the lowest cost level (Figure 11)

    python scripts/diagnostics/natural_scale_summary.py            # -> results/W11_natural_scale/summary.{md,json}
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAT = os.path.join(ROOT, "results", "W11_natural_scale")
SCALED = os.path.join(ROOT, "results", "W10_exp4_constlr")
Q = 1.6918
PAPER = {"exp1": {"price": 1.94, "loss_pos_q": 0.1514, "cvar50_q": 0.2531, "cvar99_q": 2.3631},
         "exp3": {"price": 3.49, "loss_pos_q": 0.2635, "cvar50_q": 0.527, "cvar99_q": 1.8034},
         "exp4_prev": {"price": 5.5137, "mean_loss": 2.65, "std": 0.88, "cost": 0.96},
         "exp4_noprev": {"price": 6.7446, "mean_loss": 2.65, "std": 1.23, "cost": 0.96},
         "exp5h_c64": {"price": 3.474}, "exp5h_c1024": {"price": 1.944}}
# the same experiments with the swap quoted x1000 (file prefixes in results/W10_exp4_constlr)
SCALED_FILES = {"exp1": ["early_exp1_prev_true", "exp1fp_prev_true"], "exp3": ["early_exp3_prev_true", "exp3_b256_prev_true"],
                "exp4_prev": ["early_b256_prev_true", "b256_prev_true"], "exp4_noprev": ["early_b256_prev_false", "b256_prev_false"],
                "exp5h_c64": ["early_exp5h_c64_prev_true", "exp5h_c64_prev_true"]}


def load(pattern):
    """step -> list over seeds of the 'recal' record, plus the running-average prices."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        for h in json.load(open(f))["history"]:
            if h.get("phase", "const") != "const":
                continue
            r = dict(h["recal"]); r["run0.1"] = h["run0.1"]["price"]
            out.setdefault(h["iter"], []).append(r)
    return out


def fields(recs):
    g = lambda k: [r[k] for r in recs if k in r]
    m = lambda x: float(np.mean(x)) if x else None
    d = {"n": len(recs), "price": m(g("price")), "price_min": min(g("price")), "price_max": max(g("price")), "cost": m(g("cost")), "run0.1": float(np.median(g("run0.1")))}
    if g("cvar99"):
        d.update({"std": m(g("std")), "mean_loss": m(g("mean_loss")), "loss_pos_q": m(g("loss_pos_q")), "cvar50_q": m(g("cvar50")) - Q, "cvar99_q": m(g("cvar99")) - Q,
                  "pos_swap": float(np.mean([r["pos_mid_mean"][1] for r in recs if "pos_mid_mean" in r])) if any("pos_mid_mean" in r for r in recs) else None,
                  "pos_swap_sd": float(np.mean([r["pos_mid_std"][1] for r in recs if "pos_mid_std" in r])) if any("pos_mid_std" in r for r in recs) else None,
                  "turnover": m(g("turnover")), "loss_quantiles": np.mean([r["loss_quantiles"] for r in recs if "loss_quantiles" in r], axis=0).round(3).tolist()})
    return d


def main():
    res, md = {}, ["# Natural-unit variance swap: training trajectories against the paper's numbers", "",
                   "Paper's stated setup (batch 256, Adam, learning rate 0.005, no decay), 200,000 steps; prices are those of the current weights with the batch-norm "
                   "statistics re-estimated, on 200,000 fixed validation paths; mean over seeds, range in brackets. `swap position`: mean position in the variance swap "
                   "half-way through the life of the option, in natural units (the model hedge holds several hundred). "
                   "`x1000`: the same setup with the swap quoted at 1000 times its natural unit (results/W10_exp4_constlr), where available. "
                   "`distance`: mean absolute relative deviation from the paper over the listed quantities.", ""]
    f3 = lambda x: "—" if x is None else f"{x:.3f}"
    for name, P in PAPER.items():
        nat = load(os.path.join(NAT, f"{name}_seed*.json"))
        if not nat:
            continue
        sc = {}
        for pre in SCALED_FILES.get(name, []):
            for it, recs in load(os.path.join(SCALED, pre + "_seed*.json")).items():
                sc.setdefault(it, recs)
        N = {it: fields(r) for it, r in sorted(nat.items())}; S = {it: fields(r) for it, r in sorted(sc.items())}
        keys = [k for k in P if k != "price"]
        for d in N.values():
            d["distance"] = float(np.mean([abs(d[k] - P[k]) / P[k] for k in P]))
        best = min(N, key=lambda it: N[it]["distance"])
        below = [it for it in sorted(N) if N[it]["price"] <= P["price"]]
        late = [N[it]["price"] for it in N if it >= 150000]
        res[name] = {"paper": P, "natural": N, "x1000": S, "best_step": best, "first_step_at_or_below_paper": below[0] if below else None,
                     "late": {"min": min(late), "max": max(late), "median": float(np.median(late))}}
        md += [f"## {name}", "", "paper: " + ", ".join(f"{k} {v}" for k, v in P.items()), "",
               "| step | price | " + "".join(f"{k} | " for k in keys) + "swap position | distance | x1000: price |", "|---|" + "---|" * (4 + len(keys))]
        for it in sorted(N):
            if it % 10000 and it != best:
                continue
            n = N[it]; s_ = S.get(it)
            md.append("| " + " | ".join([str(it) + (" (closest)" if it == best else ""), f"{n['price']:.3f} [{n['price_min']:.2f}, {n['price_max']:.2f}]"] + [f3(n.get(k)) for k in keys]
                                        + [f"{n['pos_swap']:.0f}", f"{n['distance']:.3f}", f"{s_['price']:.3f}" if s_ else "—"]) + " |")
        md += ["", f"Price first at or below the paper's {P['price']} at step {below[0] if below else 'never (within 200,000 steps)'}; "
               f"steps 150,000 to 200,000: median {res[name]['late']['median']:.3f}, range {res[name]['late']['min']:.3f} to {res[name]['late']['max']:.3f}. "
               f"Closest to all the paper's numbers at step {best}: " + ", ".join(f"{k} {N[best][k]:.3f} (paper {P[k]})" for k in P) + ".", ""]
    with open(os.path.join(NAT, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(NAT, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
