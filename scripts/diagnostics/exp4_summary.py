"""Summarise the training-setup diagnostics (scripts/diagnostics/exp4_constant_lr.py).

    python scripts/diagnostics/exp4_summary.py --dir results/W10_exp4_constlr

Writes summary.md and summary.json next to the runs:

  groups       for every group of runs (file prefix): the price in the late constant-learning-rate phase and after
               the decay, under the three evaluation modes; for groups with both architectures, how often the simple
               network is priced above the recurrent one at the same seed and step
  trajectory   price, mean cost, mean loss and standard deviation of the weights (batch-norm statistics re-estimated)
               against the training step, mean and range over seeds
  fingerprint  the training step at which our networks are closest to the two networks of the paper's Figure 5, whose
               mean and standard deviation were digitised from the published histogram (PAPER_FIG5)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

MODES = ["recal", "run0.1", "run0.01"]
MODE_NAME = {"recal": "statistics re-estimated", "run0.1": "running average, momentum 0.1", "run0.01": "running average, momentum 0.01"}
# Figure 5 of the paper: price from the table under the figure; mean and standard deviation of the histogram of
# p0 - Z + (delta.S)_T - C_T (bar heights read off the figure); mean loss = price - mean, mean cost = mean loss - q.
PAPER_FIG5 = {"true": {"price": 5.5137, "mean_loss": 2.65, "std": 0.88, "cost": 0.96},
              "false": {"price": 6.7446, "mean_loss": 2.65, "std": 1.23, "cost": 0.96}}
# Table under Figure 7 (no cost, losses when q is charged): strategy trained with ES 0.99 / ES 0.5
PAPER_FIG7 = {"exp3": {"price": 3.49, "loss_pos_q": 0.2635, "cvar50_q": 0.527, "cvar99_q": 1.8034},
              "exp1": {"price": 1.94, "loss_pos_q": 0.1514, "cvar50_q": 0.2531, "cvar99_q": 2.3631}}
Q = 1.6918


def q(v, p):
    return float(np.percentile(v, p))


def stat(v):
    return {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)} if len(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/W10_exp4_constlr")
    ap.add_argument("--late_frac", type=float, default=1 / 3, help="constant-phase checkpoints after this fraction count as 'late'")
    args = ap.parse_args()

    groups: dict[str, dict] = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*_prev_*_seed*.json"))):
        m = re.match(r"(.*)_prev_(true|false)_seed(\d+)\.json", os.path.basename(f))
        if m:
            groups.setdefault(m.group(1), {}).setdefault(m.group(2), {})[int(m.group(3))] = json.load(open(f))

    lines = ["# Training-setup diagnostics for experiments 3 to 5\n"]
    out = {"groups": {}, "trajectory": {}, "fingerprint": {}}

    # ---------- late constant phase and after decay ----------
    for g, by_prev in sorted(groups.items()):
        if g.startswith("early") or g == "exp3fp":      # exp3fp repeats exp3_b256 with more statistics; exp1fp is experiment 1
            continue
        a = next(iter(next(iter(by_prev.values())).values()))["args"]
        const_iters = a["const_iters"]; late_from = const_iters * args.late_frac
        loss = a.get("loss", "cvar")
        lines.append(f"## {g}: batch {a['batch']}, {'ES ' + str(a['alpha']) if loss == 'cvar' else 'entropic, lambda ' + str(a.get('lam', 1.0))}, "
                     f"cost {a['cost']}, constant lr {a['lr']} for {const_iters} steps" + (f", then decay over {a['decay_iters']} steps" if a["decay_iters"] else "") + "\n")
        lines.append(f"Late constant phase: checkpoints from step {int(np.ceil(late_from / a['eval_every']) * a['eval_every'])} to {const_iters}.\n")
        lines.append("| network | evaluation | seeds | values | late constant phase: median | 25%-75% | min-max | mean cost | after decay: mean ± sd |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        out["groups"][g] = {}
        late = {}
        for prev in ("true", "false"):
            runs = by_prev.get(prev, {})
            for mode in MODES if runs else []:
                vals, costs, final, keyed = [], [], [], {}
                for seed, r in runs.items():
                    for h in r["history"]:
                        if h["phase"] == "const" and h["iter"] >= late_from:
                            vals.append(h[mode]["price"]); costs.append(h[mode]["cost"]); keyed[(seed, h["iter"])] = h[mode]["price"]
                    if r["history"][-1]["phase"] == "decay":
                        final.append(r["history"][-1][mode]["price"])
                late[(prev, mode)] = keyed
                fin = f"{np.mean(final):.3f} ± {np.std(final):.3f}" if final else "—"
                name = "recurrent (previous position as input)" if prev == "true" else "simple"
                lines.append(f"| {name} | {MODE_NAME[mode]} | {len(runs)} | {len(vals)} | {np.median(vals):.2f} | {q(vals, 25):.2f}-{q(vals, 75):.2f} | "
                             f"{min(vals):.2f}-{max(vals):.2f} | {np.median(costs):.2f} | {fin} |")
                out["groups"][g][f"{prev}/{mode}"] = {"seeds": len(runs), "n": len(vals), "median": float(np.median(vals)), "q25": q(vals, 25), "q75": q(vals, 75),
                                                      "min": float(min(vals)), "max": float(max(vals)), "cost": float(np.median(costs)),
                                                      "final_mean": float(np.mean(final)) if final else None, "final_sd": float(np.std(final)) if final else None}
        lines.append("")
        if "true" in by_prev and "false" in by_prev:
            lines.append("| evaluation | pairs (same seed and step) | simple priced above recurrent | median of simple / recurrent |")
            lines.append("|---|---|---|---|")
            for mode in MODES:
                a_, b_ = late[("true", mode)], late[("false", mode)]
                keys = sorted(set(a_) & set(b_))
                ratio = [b_[k] / a_[k] for k in keys]
                share = float(np.mean([r > 1 for r in ratio]))
                lines.append(f"| {MODE_NAME[mode]} | {len(keys)} | {share:.0%} | {np.median(ratio):.3f} |")
                out["groups"][g][f"pairs/{mode}"] = {"n": len(keys), "share_simple_above": share, "median_ratio": float(np.median(ratio))}
            lines.append("")

    # ---------- trajectories of the weights (re-estimated statistics) ----------
    def traj(names, prev):
        recs = {}
        for g in names:
            for seed, r in groups.get(g, {}).get(prev, {}).items():
                for h in r["history"]:
                    recs.setdefault(h["iter"], {})[seed] = h          # the long runs overwrite the short ones at shared steps
        rows = []
        for it in sorted(recs):
            hs = [h["recal"] for h in recs[it].values()]
            row = {"iter": it, "phase": next(iter(recs[it].values()))["phase"], "price": stat([h["price"] for h in hs]), "cost": stat([h["cost"] for h in hs]),
                   "mean_loss": stat([h["mean_loss"] for h in hs])}
            for k in ("std", "cvar50", "cvar99", "loss_pos_q"):
                v = [h[k] for h in hs if k in h]
                row[k] = stat(v) if v else None
            rows.append(row)
        return rows

    sets = {"exp4": (["early_b256", "b256"], ("true", "false")), "exp3": (["early_exp3", "exp3_b256"], ("true",)), "exp1": (["early_exp1"], ("true",)),
            "exp5h_c64": (["early_exp5h_c64", "exp5h_c64"], ("true",)), "exp5bs_c64": (["early_exp5bs_c64", "exp5bs_c64"], ("true",))}
    for name, (gs, prevs) in sets.items():
        t = {p: traj(gs, p) for p in prevs}
        if not any(t.values()):
            continue
        out["trajectory"][name] = t
        lines.append(f"## Trajectory, {name} (batch-norm statistics re-estimated; mean over seeds, range in brackets)\n")
        lines.append("| step | " + " | ".join(f"{'recurrent' if p == 'true' else 'simple'}: price | mean cost | sd of P&L" for p in prevs) + " |")
        lines.append("|---|" + "---|---|---|" * len(prevs))
        for it in sorted({r["iter"] for p in prevs for r in t[p]}):
            cells = []
            for p in prevs:
                r = next((x for x in t[p] if x["iter"] == it), None)
                cells += [f"{r['price']['mean']:.2f} [{r['price']['min']:.2f}, {r['price']['max']:.2f}] (n={r['price']['n']})", f"{r['cost']['mean']:.2f}",
                          f"{r['std']['mean']:.2f}" if r.get("std") else "—"] if r else ["—", "—", "—"]
            lines.append(f"| {it} | " + " | ".join(cells) + " |")
        lines.append("")

    # ---------- which training step looks like the paper's networks ----------
    if "exp4" in out["trajectory"]:
        lines.append("## Figure 5 of the paper against our training trajectory (experiment 4)\n")
        lines.append("| network | paper: price / mean loss / sd / mean cost | our step with the closest mean cost | there: price [range] / mean loss / sd / mean cost |")
        lines.append("|---|---|---|---|")
        for prev in ("true", "false"):
            P = PAPER_FIG5[prev]
            rows = [r for r in out["trajectory"]["exp4"][prev] if r["iter"] <= 5000 and r["phase"] == "const"]
            best = min(rows, key=lambda r: abs(r["cost"]["mean"] - P["cost"]))
            out["fingerprint"][prev] = {"paper": P, "step": best["iter"], "price": best["price"], "mean_loss": best["mean_loss"]["mean"],
                                        "std": best["std"]["mean"] if best.get("std") else None, "cost": best["cost"]["mean"]}
            lines.append(f"| {'recurrent' if prev == 'true' else 'simple'} | {P['price']:.2f} / {P['mean_loss']:.2f} / {P['std']:.2f} / {P['cost']:.2f} | {best['iter']} | "
                         f"{best['price']['mean']:.2f} [{best['price']['min']:.2f}, {best['price']['max']:.2f}] / {best['mean_loss']['mean']:.2f} / "
                         + (f"{best['std']['mean']:.2f}" if best.get("std") else "—") + f" / {best['cost']['mean']:.2f} |")
        lines.append("")
    for name in ("exp3", "exp1"):
        if name in out["trajectory"] and out["trajectory"][name]["true"] and out["trajectory"][name]["true"][0].get("cvar50"):
            P = PAPER_FIG7[name]
            rows = out["trajectory"][name]["true"]
            lines.append(f"## Table under Figure 7 of the paper against our trajectory ({name}); losses when q = {Q} is charged\n")
            lines.append(f"paper: price {P['price']}, mean of the positive part {P['loss_pos_q']:.3f}, ES 0.5 {P['cvar50_q']:.3f}, ES 0.99 {P['cvar99_q']:.3f}\n")
            lines.append("| step | price | mean of the positive part | ES 0.5 | ES 0.99 |")
            lines.append("|---|---|---|---|---|")
            for r in rows:
                if r.get("cvar50"):
                    lines.append(f"| {r['iter']} | {r['price']['mean']:.2f} [{r['price']['min']:.2f}, {r['price']['max']:.2f}] | {r['loss_pos_q']['mean']:.3f} | "
                                 f"{r['cvar50']['mean'] - Q:.3f} | {r['cvar99']['mean'] - Q:.3f} |")
            lines.append("")

    # the same table by evaluation mode, late constant phase (runs "exp3fp": experiment 3 with the extra statistics recorded)
    if "exp3fp" in groups:
        P = PAPER_FIG7["exp3"]; out["fingerprint"]["exp3_modes"] = {}
        lines.append("## Table under Figure 7 of the paper against the three evaluation modes (experiment 3, steps 7500 to 12500, 3 seeds)\n")
        lines.append("| | mean of the positive part | ES 0.5 | ES 0.99 |")
        lines.append("|---|---|---|---|")
        lines.append(f"| paper | {P['loss_pos_q']:.3f} | {P['cvar50_q']:.3f} | {P['cvar99_q']:.3f} |")
        for mode in MODES:
            rows = [h[mode] for r in groups["exp3fp"]["true"].values() for h in r["history"] if h["iter"] >= 7500]
            med = [float(np.median([x["loss_pos_q"] for x in rows])), float(np.median([x["cvar50"] for x in rows])) - Q, float(np.median([x["cvar99"] for x in rows])) - Q]
            out["fingerprint"]["exp3_modes"][mode] = med
            lines.append(f"| ours, constant lr, {MODE_NAME[mode]} | {med[0]:.3f} | {med[1]:.3f} | {med[2]:.3f} |")
        lines.append("")

    # experiment 1 (ES 0.5) under the paper's setup, late constant phase: the tail of a network trained for ES 0.5
    if "exp1fp" in groups:
        P = PAPER_FIG7["exp1"]
        rows = [h["recal"] for r in groups["exp1fp"]["true"].values() for h in r["history"] if h["iter"] >= 5000 and h.get("phase", "const") == "const"]
        t = [x["cvar99"] - Q for x in rows]
        out["fingerprint"]["exp1_recal"] = {"n": len(rows), "loss_pos_q": float(np.median([x["loss_pos_q"] for x in rows])), "cvar50_q": float(np.median([x["cvar50"] for x in rows])) - Q,
                                            "cvar99_q": float(np.median(t)), "cvar99_q_min": float(min(t)), "cvar99_q_max": float(max(t))}
        F = out["fingerprint"]["exp1_recal"]
        lines.append("## Table under Figure 7 of the paper, network trained for ES 0.5 (experiment 1, constant lr, steps 5000 to 12500, 3 seeds, statistics re-estimated)\n")
        lines.append("| | mean of the positive part | ES 0.5 | ES 0.99 (min-max over checkpoints) |")
        lines.append("|---|---|---|---|")
        lines.append(f"| paper | {P['loss_pos_q']:.3f} | {P['cvar50_q']:.3f} | {P['cvar99_q']:.3f} |")
        lines.append(f"| ours, constant lr | {F['loss_pos_q']:.3f} | {F['cvar50_q']:.3f} | {F['cvar99_q']:.3f} ({F['cvar99_q_min']:.2f}-{F['cvar99_q_max']:.2f}) |")
        lines.append("")

    with open(os.path.join(args.dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
