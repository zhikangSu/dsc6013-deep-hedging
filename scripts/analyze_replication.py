"""Turn the raw replication runs into the figures and tables of the report (W2-W4 deliverables).

    python scripts/analyze_replication.py --results results --out results/W2_W3_replication

Reads results/W2_R1_cvar50, W3_R3_cvar99, W3_R4_cost1pct, W3_R5_entropic_{bs,heston}, W4_I1_diagnosis.
Robust to missing runs (partial results are summarised with whatever seeds exist).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

Q_PAPER = 1.69  # risk-neutral price of the ATM call under the paper's Heston parameters


def load_runs(pattern: str):
    runs = []
    for d in sorted(glob.glob(pattern)):
        mp = os.path.join(d, "metrics.json")
        if not os.path.exists(mp):
            continue
        with open(mp) as f:
            m = json.load(f)
        pnl = torch.load(os.path.join(d, "pnl.pt")) if os.path.exists(os.path.join(d, "pnl.pt")) else None
        sample = torch.load(os.path.join(d, "sample.pt")) if os.path.exists(os.path.join(d, "sample.pt")) else None
        runs.append({"dir": d, "metrics": m, "pnl": pnl, "sample": sample})
    return runs


def cvar(loss: torch.Tensor, alpha: float) -> float:
    k = max(1, int(round((1 - alpha) * loss.numel())))
    return torch.topk(loss, k).values.mean().item()


def trade_stats(sample, name="deep", tol=0.01):
    """Mean turnover and mean number of steps with |Δδ¹| > tol, from the saved sample paths."""
    if sample is None or name not in sample["deltas"]:
        return float("nan"), float("nan")
    d = sample["deltas"][name][..., 0].float()
    dprev = torch.cat([torch.zeros_like(d[:, :1]), d[:, :-1]], dim=1)
    dd = (d - dprev).abs()
    return dd.sum(1).mean().item(), (dd > tol).float().sum(1).mean().item()


def mean_std(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan")
    a = np.array(xs, dtype=float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def fmt(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/W2_W3_replication")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = args.results
    lines = ["# Replication summary (auto-generated)\n"]

    # ---------------- R1: no cost, CVaR 0.5 (Figures 2-4) ----------------
    r1 = load_runs(f"{R}/W2_R1_cvar50/seed*")
    if r1:
        lines.append("## R1  Heston, no transaction cost, CVaR(0.5)  [paper Fig. 2-4; p0 = 1.94]\n")
        lines.append("| strategy | price p0 = CVaR_0.5(loss) | mean P&L + q | std | CVaR_0.99(loss) | seeds |")
        lines.append("|---|---|---|---|---|---|")
        for name in ("deep", "heston_model", "bs_delta"):
            ps = [r["metrics"]["metrics"][name]["price"] for r in r1 if name in r["metrics"]["metrics"]]
            mp = [r["metrics"]["metrics"][name]["mean_pnl"] + Q_PAPER for r in r1 if name in r["metrics"]["metrics"]]
            sd = [r["metrics"]["metrics"][name]["std_pnl"] for r in r1 if name in r["metrics"]["metrics"]]
            c99 = [r["metrics"]["metrics"][name]["cvar_0.99"] for r in r1 if name in r["metrics"]["metrics"]]
            if ps:
                lines.append(f"| {name} | {fmt(*mean_std(ps))} | {fmt(*mean_std(mp))} | {fmt(*mean_std(sd))} | {fmt(*mean_std(c99))} | {len(ps)} |")
        # Figure 2/4: histogram of terminal hedging error q - Z + gains for seed 0
        r = r1[0]
        if r["pnl"] is not None:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, lab in (("heston_model", "model (Heston) hedge"), ("deep", "deep hedge")):
                if name in r["pnl"]:
                    x = r["pnl"][name].float().numpy() + Q_PAPER
                    ax.hist(x, bins=120, range=(-3, 3), alpha=0.55, label=lab, density=True)
            ax.set_xlabel("terminal hedging error  q − Z + (δ·S)_T"); ax.set_ylabel("density")
            ax.set_title("R1: Heston, no cost, CVaR 0.5 — paper Fig. 2/4"); ax.legend()
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig2_4_hist_nocost.png"), dpi=150); plt.close(fig)
        # Figure 3: delta difference surface at k = 15 from sampled paths (all seeds pooled)
        pts = []
        for rr in r1:
            s = rr["sample"]
            if s is None or "heston_model" not in s["deltas"]:
                continue
            k = 15
            S = s["S"][:, k].float().numpy(); V = s["V"][:, k].float().numpy()
            dd = (s["deltas"]["deep"][:, k, 0] - s["deltas"]["heston_model"][:, k, 0]).float().numpy()
            pts.append(np.stack([S, V, dd], 1))
        if pts:
            P = np.concatenate(pts)
            m = (P[:, 0] >= 95) & (P[:, 0] <= 103) & (P[:, 1] >= 0.03) & (P[:, 1] <= 0.13)
            P = P[m]
            if len(P) > 50:
                H, xe, ye = np.histogram2d(P[:, 0], P[:, 1], bins=[8, 8], weights=P[:, 2])
                C, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=[xe, ye])
                with np.errstate(invalid="ignore"):
                    M = H / C
                fig, ax = plt.subplots(figsize=(6, 4.5))
                im = ax.imshow(M.T, origin="lower", extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="auto", cmap="RdBu_r", vmin=-0.1, vmax=0.1)
                ax.set_xlabel("S at k=15"); ax.set_ylabel("V at k=15"); ax.set_title("R2: network δ¹ − model δ¹ at k=15 (paper Fig. 3)")
                fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig3_delta_diff_k15.png"), dpi=150); plt.close(fig)
                lines.append(f"\nFig. 3 analogue: mean |network δ − model δ| at k=15 over the paper's grid = {np.nanmean(np.abs(P[:, 2])):.4f} (n={len(P)}), max binned |diff| = {np.nanmax(np.abs(M)):.4f}\n")

    # ---------------- R3: CVaR 0.99 vs 0.5 cross-evaluation (Figures 6-7) ----------------
    r3 = load_runs(f"{R}/W3_R3_cvar99/seed*")
    if r3 and r1:
        lines.append("\n## R3  CVaR(0.99) vs CVaR(0.5), no cost  [paper Fig. 6-7; p0(0.99) = 3.49]\n")
        ps = [r["metrics"]["metrics"]["deep"]["price"] for r in r3]
        lines.append(f"price p0 of the 0.99 strategy: {fmt(*mean_std(ps))} (paper 3.49), seeds {len(ps)}\n")
        lines.append("Priced at the risk-neutral q = 1.69 (paper table under Fig. 7):\n")
        lines.append("| strategy trained with | mean loss | realized CVaR_0.5 | realized CVaR_0.99 |")
        lines.append("|---|---|---|---|")
        for lab, runs, paper in (("CVaR 0.99", r3, "0.2635 / 0.527 / 1.8034"), ("CVaR 0.5", r1, "0.1514 / 0.2531 / 2.3631")):
            ml, c5, c9 = [], [], []
            for rr in runs:
                if rr["pnl"] is None:
                    continue
                loss = -(rr["pnl"]["deep"].float() + Q_PAPER)
                ml.append(loss.mean().item()); c5.append(cvar(loss, 0.5)); c9.append(cvar(loss, 0.99))
            if ml:
                lines.append(f"| {lab} | {fmt(*mean_std(ml),4)} | {fmt(*mean_std(c5),4)} | {fmt(*mean_std(c9),4)} |  paper: {paper}")
        r = r3[0]
        if r["pnl"] is not None and r1[0]["pnl"] is not None:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(r1[0]["pnl"]["deep"].float().numpy() + Q_PAPER, bins=150, range=(-6, 3), alpha=0.55, density=True, label="CVaR 0.5 strategy")
            ax.hist(r["pnl"]["deep"].float().numpy() + Q_PAPER, bins=150, range=(-6, 3), alpha=0.55, density=True, label="CVaR 0.99 strategy")
            ax.set_yscale("log"); ax.set_xlabel("q − Z + (δ·S)_T"); ax.legend(); ax.set_title("R3: risk aversion trades mean loss for tail (paper Fig. 6/7)")
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig6_7_cvar_levels.png"), dpi=150); plt.close(fig)

    # ---------------- R4: cost 1%, recurrent vs simple (Figure 5) ----------------
    lines.append("\n## R4  Proportional cost 1%, CVaR(0.99): previous position as input vs not  [paper Fig. 5: 5.5137 vs 6.7446]\n")
    lines.append("| use_prev | price p0 | mean loss at p0 | mean cost | turnover | steps with trade > 0.01 | seeds |")
    lines.append("|---|---|---|---|---|---|---|")
    for prev in ("true", "false"):
        runs = load_runs(f"{R}/W3_R4_cost1pct/prev_{prev}/seed*")
        if not runs:
            continue
        ps = [r["metrics"]["metrics"]["deep"]["price"] for r in runs]
        ml = [-(r["metrics"]["metrics"]["deep"]["mean_pnl"] + r["metrics"]["metrics"]["deep"]["price"]) for r in runs]
        cs = [r["metrics"]["metrics"]["deep"]["mean_cost"] for r in runs]
        ts = [trade_stats(r["sample"]) for r in runs]
        lines.append(f"| {prev} | {fmt(*mean_std(ps))} | {fmt(*mean_std(ml),4)} | {fmt(*mean_std(cs))} | {fmt(*mean_std([t[0] for t in ts]),2)} | {fmt(*mean_std([t[1] for t in ts]),1)} | {len(ps)} |")

    # ---------------- R5: entropic price vs cost (Figures 10-11) ----------------
    for world, paper in (("bs", "0.67"), ("heston", "0.71")):
        base = f"{R}/W3_R5_entropic_{world}"
        if not os.path.isdir(base):
            continue
        lines.append(f"\n## R5  Entropic risk (λ=1), {world.upper()} world: price increment vs cost  [paper slope ≈ {paper}]\n")
        costs = sorted(float(os.path.basename(d).split("_", 1)[1]) for d in glob.glob(f"{base}/cost_*"))
        table = {}
        for c in costs:
            cname = [os.path.basename(d) for d in glob.glob(f"{base}/cost_*") if float(os.path.basename(d).split("_", 1)[1]) == c][0]
            for r in load_runs(f"{base}/{cname}/seed*"):
                seed = r["metrics"]["seed"]
                table.setdefault(seed, {})[c] = r["metrics"]["metrics"]["deep"]["price"]
        slopes = []
        fig, ax = plt.subplots(figsize=(6, 4))
        lines.append("| seed | " + " | ".join(f"c={c:g}" for c in costs) + " | slope |")
        lines.append("|---|" + "---|" * (len(costs) + 1))
        for seed, row in sorted(table.items()):
            if 0.0 not in row:
                continue
            p0 = row[0.0]
            xs = [math.log(c) for c in costs if c > 0 and c in row and row[c] - p0 > 0]
            ys = [math.log(row[c] - p0) for c in costs if c > 0 and c in row and row[c] - p0 > 0]
            slope = np.polyfit(xs, ys, 1)[0] if len(xs) >= 3 else float("nan")
            slopes.append(slope)
            ax.plot(xs, ys, "o-", label=f"seed {seed} slope {slope:.2f}")
            lines.append(f"| {seed} | " + " | ".join(f"{row.get(c, float('nan')):.4f}" for c in costs) + f" | {slope:.3f} |")
        ax.set_xlabel("log ε"); ax.set_ylabel("log(p_ε − p_0)"); ax.set_title(f"R5 {world}: slope ≈ 2/3 expected (paper {paper})"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, f"fig10_11_slope_{world}.png"), dpi=150); plt.close(fig)
        if slopes:
            lines.append(f"\nmean slope {np.nanmean(slopes):.3f} ± {np.nanstd(slopes):.3f}\n")

    # ---------------- I1: diagnosis, trades vs cost with/without position input ----------------
    base = f"{R}/W4_I1_diagnosis"
    if os.path.isdir(base):
        lines.append("\n## I1  Diagnosis (stock only, CVaR 0.95): does the network learn to stop trading?\n")
        lines.append("| cost ε | use_prev | price | mean cost | steps with trade > 0.01 (of 30) | turnover | CVaR_0.95 | seeds |")
        lines.append("|---|---|---|---|---|---|---|---|")
        rows = {}
        for d in sorted(glob.glob(f"{base}/cost_*")):
            c = float(os.path.basename(d).split("_", 1)[1])
            for prev in ("true", "false"):
                runs = load_runs(f"{d}/prev_{prev}/seed*")
                if not runs:
                    continue
                g = lambda k: [r["metrics"]["metrics"]["deep"][k] for r in runs]
                ts = [trade_stats(r["sample"]) for r in runs]
                rows[(c, prev)] = (mean_std(g("price")), mean_std(g("mean_cost")), mean_std([t[1] for t in ts]), mean_std([t[0] for t in ts]), mean_std(g("cvar_0.95")), len(runs))
                p, cc, t, to, cv, n = rows[(c, prev)]
                lines.append(f"| {c:g} | {prev} | {fmt(*p)} | {fmt(*cc,4)} | {fmt(*t,1)} | {fmt(*to,2)} | {fmt(*cv)} | {n} |")
            # baselines on the same paths (from the prev_true runs)
            runs = load_runs(f"{d}/prev_true/seed*")
            for b in ("heston_model", "bs_delta"):
                vals = [r["metrics"]["metrics"][b] for r in runs if b in r["metrics"]["metrics"]]
                if vals:
                    tsb = [trade_stats(r["sample"], b) for r in runs]
                    lines.append(f"| {c:g} | {b} | {fmt(*mean_std([v['price'] for v in vals]))} | {fmt(*mean_std([v['mean_cost'] for v in vals]),4)} | {fmt(*mean_std([t[1] for t in tsb]),1)} | {fmt(*mean_std([v['mean_turnover'] for v in vals]),2)} | {fmt(*mean_std([v['cvar_0.95'] for v in vals]))} | {len(vals)} |")
        if rows:
            fig, ax = plt.subplots(figsize=(6, 4))
            for prev, mk in (("true", "o-"), ("false", "s--")):
                cs = sorted(c for (c, p) in rows if p == prev)
                ax.plot(cs, [rows[(c, prev)][2][0] for c in cs], mk, label=f"use_prev={prev}")
            ax.set_xscale("symlog", linthresh=1e-4); ax.set_xlabel("proportional cost ε"); ax.set_ylabel("steps with |Δδ| > 0.01 (of 30)")
            ax.set_title("I1: without the position input the network trades every step"); ax.legend()
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "i1_trades_vs_cost.png"), dpi=150); plt.close(fig)

    with open(os.path.join(args.out, "replication_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
