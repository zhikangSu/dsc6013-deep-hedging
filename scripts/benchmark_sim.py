"""I2: fair benchmark of rule-based and learned hedgers on common simulated test paths.

    python scripts/benchmark_sim.py --models results/W4_I1_diagnosis --ntb results/W4_I1_ntb \
        --out results/W4_I2_benchmark --device cuda:0

One validation set and one test set are drawn once and shared by every cost level and strategy.
Rule-based hedgers with free parameters are tuned on the validation set by minimising CVaR_0.95 and
then evaluated, together with the trained policies (one per cost level and seed), on the test set.

Rules.  Targets: the Black-Scholes delta at the instantaneous vol, the model delta u_S, and the
minimum-variance delta (Heston: u_S + rho sigma u_v / S; Bates: the jump-aware ratio, see
`deephedge.hedgers.classical.min_variance_delta`).  Around a target we allow three one- or
two-parameter families: a Whalley-Wilmott band (risk aversion lambda), rebalancing every m days,
and a constant scaling c of the target, alone or inside a band.

Uncertainty.  Every strategy is evaluated on the same paths, so comparisons are paired: the
script bootstraps the test paths (same resample for all strategies) and reports the standard
error of each CVaR and 95% intervals for differences between strategies.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from deephedge.train.loop import World, build_model
from deephedge.hedgers.deep import pnl_from_deltas
from deephedge.hedgers.ntb import NTBHedger
from deephedge.hedgers.classical import (bs_delta_hedge, leland_delta_hedge, time_based_hedge, heston_model_hedge,
                                         min_variance_delta, band_around, ww_half_width)
from deephedge.eval.metrics import summarize_pnl
from deephedge.risk.measures import empirical_cvar

WW_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1e3, 1e4, 1e5]
TIME_GRID = [1, 2, 3, 5, 6, 10, 15]
SCALE_GRID = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]


def cvar95(pnl):
    return empirical_cvar(pnl.double(), 0.95).item()


EVAL_WORLD_CFG = None  # optional override: evaluate every policy in a different world (misspecification test)


def load_policy(run_dir, device):
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    ntb_ref = cfg["world"].get("ntb_ref", "bs")
    if EVAL_WORLD_CFG is not None:
        cfg = dict(cfg)
        cfg["world"] = dict(EVAL_WORLD_CFG)
    world = World(cfg["world"])
    model = build_model(cfg, world, device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    model.eval()
    model.ntb_ref = ntb_ref
    return model, world, cfg


@torch.no_grad()
def make_targets(world, paths, n_nodes):
    """Reference deltas [N, n] shared by all rules: BS, model (u_S), minimum variance."""
    T = {"bs": bs_delta_hedge(paths, world.dt, world.K, d=1)[..., 0],
         "model": heston_model_hedge(paths, world.p, world.dt, world.K, d=1, n_nodes=n_nodes)[0][..., 0]}
    if world.model == "bates":
        jumps = (world.pb.lam, world.pb.mu_j, world.pb.sig_j)
        T["mv"] = min_variance_delta(paths, world.p, world.dt, world.K, jumps=jumps, n_nodes=n_nodes)
        T["mv_nojump"] = min_variance_delta(paths, world.p, world.dt, world.K, n_nodes=n_nodes)
    else:
        T["mv"] = min_variance_delta(paths, world.p, world.dt, world.K, n_nodes=n_nodes)
    return T


@torch.no_grad()
def rule_positions(rule, param, T, H1, world, paths, cost):
    """Positions [N, n] of a rule.  H1 is the Whalley-Wilmott half-width for unit risk aversion."""
    if rule == "no_hedge":
        return torch.zeros_like(T["bs"])
    if rule == "bs_delta":
        return T["bs"]
    if rule == "model_delta":
        return T["model"]
    if rule == "mv_delta":
        return T["mv"]
    if rule == "mv_nojump":
        return T["mv_nojump"]
    if rule == "leland":
        return leland_delta_hedge(paths, world.dt, world.K, cost, d=1)[..., 0]
    if rule in ("ww", "ww_mv"):
        return band_around(T["bs" if rule == "ww" else "mv"], H1 / param ** (1.0 / 3.0))
    if rule in ("time", "time_mv"):
        return time_based_hedge(T["bs" if rule == "time" else "mv"].unsqueeze(-1), int(param))[..., 0]
    if rule in ("bs_scaled", "mv_scaled"):
        return param * T["bs" if rule == "bs_scaled" else "mv"]
    if rule == "ww_mv_scaled":
        c, lam = param
        return band_around(c * T["mv"], H1 / lam ** (1.0 / 3.0))
    raise ValueError(rule)


def rule_grids(cost, world):
    g = {"ww": WW_GRID, "time": TIME_GRID, "bs_scaled": SCALE_GRID, "ww_mv": WW_GRID, "time_mv": TIME_GRID,
         "mv_scaled": SCALE_GRID, "ww_mv_scaled": [(c, lam) for c in SCALE_GRID for lam in WW_GRID]}
    if cost == 0:   # the band has zero width without costs
        g["ww"] = g["ww_mv"] = [1.0]
        g["ww_mv_scaled"] = [(c, 1.0) for c in SCALE_GRID]
    return g


def fmt_param(p):
    if p is None:
        return ""
    if isinstance(p, tuple):
        return f"c={p[0]:g},lam={p[1]:g}"
    return f"{p:g}"


@torch.no_grad()
def policy_positions(model, world, T, feats, prices, chunk=100000):
    out = []
    for a in range(0, feats.shape[0], chunk):
        f, pr = feats[a:a + chunk], prices[a:a + chunk]
        if isinstance(model, NTBHedger):
            ref = T["mv" if getattr(model, "ntb_ref", "bs") == "mv" else "bs"][a:a + chunk]
            out.append(model(f, pr, delta_ref=ref))
        else:
            out.append(model(f, pr))
    return torch.cat(out)[..., 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="results/W4_I1_diagnosis")
    ap.add_argument("--ntb", default="results/W4_I1_ntb", help="comma-separated directories of band-network runs")
    ap.add_argument("--out", default="results/W4_I2_benchmark")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_test", type=int, default=500000)
    ap.add_argument("--n_val", type=int, default=200000)
    ap.add_argument("--n_nodes", type=int, default=1024, help="quadrature nodes of the Heston pricer")
    ap.add_argument("--n_boot", type=int, default=400)
    ap.add_argument("--export_paths", type=int, default=400, help="save this many test paths with positions for figures")
    ap.add_argument("--eval_world_cfg", default=None, help="YAML whose `world` section replaces the training world (misspecification test)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    global EVAL_WORLD_CFG
    if args.eval_world_cfg:
        with open(args.eval_world_cfg) as f:
            EVAL_WORLD_CFG = yaml.safe_load(f)["world"]

    finished = lambda pattern: [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "model.pt"))]
    cost_dirs = sorted(glob.glob(os.path.join(args.models, "cost_*")), key=lambda d: float(os.path.basename(d).split("_", 1)[1]))
    cost_dirs = [cd for cd in cost_dirs if finished(os.path.join(cd, "prev_true", "seed*"))]
    _, world, _ = load_policy(finished(os.path.join(cost_dirs[0], "prev_true", "seed*"))[0], dev)
    assert world.d == 1, "the benchmark is for stock-only hedging"

    t0 = time.time()
    torch.manual_seed(777)
    vpaths, vf, vp, vz = world.sample(args.n_val, dev)
    vT = make_targets(world, vpaths, args.n_nodes)
    torch.manual_seed(999)
    paths, feats, prices, Z = world.sample(args.n_test, dev)
    T = make_targets(world, paths, args.n_nodes)
    print(f"world {world.model}: {args.n_val} validation and {args.n_test} test paths, targets in {time.time() - t0:.0f}s", flush=True)
    t0_delta = {k: v[0, 0].item() for k, v in T.items()}
    print("positions at t=0:", {k: round(v, 4) for k, v in t0_delta.items()}, flush=True)

    fixed = ["no_hedge", "bs_delta", "model_delta", "leland", "mv_delta"] + (["mv_nojump"] if "mv_nojump" in T else [])
    rows, paired_rows, tuning_all, hists = [], [], {}, {}
    bins = np.linspace(-30.0, 6.0, 181)
    export = {}
    for cd in cost_dirs:
        cost = float(os.path.basename(cd).split("_", 1)[1])
        vH1 = ww_half_width(vpaths, world.dt, world.K, cost)
        H1 = ww_half_width(paths, world.dt, world.K, cost)
        # ---- tune the rule families on the validation set ----
        best, val_score = {}, {}
        for rule in fixed:
            pnl = pnl_from_deltas(rule_positions(rule, None, vT, vH1, world, vpaths, cost).unsqueeze(-1), vp, vz, cost)[0]
            best[rule], val_score[rule] = None, cvar95(pnl)
        for rule, grid in rule_grids(cost, world).items():
            scores = {}
            for g in grid:
                pnl = pnl_from_deltas(rule_positions(rule, g, vT, vH1, world, vpaths, cost).unsqueeze(-1), vp, vz, cost)[0]
                scores[fmt_param(g)] = cvar95(pnl)
            k = min(range(len(grid)), key=lambda i: scores[fmt_param(grid[i])])
            best[rule], val_score[rule] = grid[k], scores[fmt_param(grid[k])]
            tuning_all[f"{rule}_cost{cost:g}"] = {"best": fmt_param(grid[k]), "at_grid_edge": bool(k in (0, len(grid) - 1) and len(grid) > 1 and not isinstance(grid[k], tuple)),
                                                  "scores": scores}
        best_rule = min((r for r in val_score if r != "no_hedge"), key=val_score.get)
        best_bs_rule = min(("bs_delta", "leland", "ww", "time", "bs_scaled"), key=val_score.get)
        # ---- test: rules and policies on the same paths ----
        names, losses, stats = [], [], []

        def add(name, rule, param, pos):
            pnl, c, t, nt = pnl_from_deltas(pos.unsqueeze(-1), prices, Z, cost)
            s = summarize_pnl(pnl.cpu(), c.cpu(), t.cpu(), nt.cpu())
            s.update({"cost_eps": cost, "strategy": name, "rule": rule, "param": fmt_param(param), "mean_position": pos.mean().item(),
                      "val_cvar95": val_score.get(rule, float("nan"))})
            names.append(name); losses.append(-pnl.float()); stats.append(s)
            if rule in ("no_hedge", "bs_delta", "mv_delta", best_rule) or name.endswith("_s0"):
                hists[f"{name}|{cost:g}"] = np.histogram(pnl.cpu().numpy(), bins=bins)[0].tolist()
            if args.export_paths and (rule in ("bs_delta", "mv_delta", "model_delta", "ww", "ww_mv", best_rule) or name.endswith("_s0")):
                export[f"{name}|{cost:g}"] = pos[:args.export_paths].cpu().half()

        for rule in list(best):
            add(rule, rule, best[rule], rule_positions(rule, best[rule], T, H1, world, paths, cost))
        for prev in ("true", "false"):
            for rd in finished(os.path.join(cd, f"prev_{prev}", "seed*")):
                m, _, _ = load_policy(rd, dev)
                add(f"deep_prev_{prev}_s{os.path.basename(rd)[4:]}", f"deep_prev_{prev}", None, policy_positions(m, world, T, feats, prices))
        for nd in [d for d in args.ntb.split(",") if d]:
            for rd in finished(os.path.join(nd, os.path.basename(cd), "seed*")):
                m, _, _ = load_policy(rd, dev)
                fam = "ntb_mv" if m.ntb_ref == "mv" else "ntb"
                add(f"{fam}_s{os.path.basename(rd)[4:]}", fam, None, policy_positions(m, world, T, feats, prices))
        # ---- paired bootstrap over test paths ----
        L = torch.stack(losses)                                    # [n_strat, N]
        N = L.shape[1]
        k = max(1, int(round(0.05 * N)))
        g = torch.Generator(device=dev).manual_seed(12345)
        boot = torch.empty(args.n_boot, L.shape[0], device=dev)
        for b in range(args.n_boot):
            idx = torch.randint(0, N, (N,), device=dev, generator=g)
            boot[b] = torch.topk(L[:, idx], k, dim=1).values.mean(1)
        point = torch.topk(L, k, dim=1).values.mean(1)
        col = {n: i for i, n in enumerate(names)}
        for i, s in enumerate(stats):
            s["cvar95_se"] = boot[:, i].std().item()
            rows.append(s)
            print(f"cost {cost:g} {s['strategy']:22s} {s['param']:18s} mean {s['mean_pnl']:8.4f} cvar95 {s['cvar_0.95']:7.4f} +-{s['cvar95_se']:.4f} "
                  f"cost {s['mean_cost']:.4f} trades {s['mean_n_trades']:5.2f} pos {s['mean_position']:.3f}", flush=True)

        def family(prefix):
            return [n for n in names if n.startswith(prefix + "_s")]

        def compare(a_names, b_names, label_a, label_b):
            if not a_names or not b_names:
                return
            ia, ib = [col[n] for n in a_names], [col[n] for n in b_names]
            d0 = (point[ia].mean() - point[ib].mean()).item()
            d = boot[:, ia].mean(1) - boot[:, ib].mean(1)
            base = point[ib].mean().item()
            paired_rows.append({"cost_eps": cost, "a": label_a, "b": label_b, "cvar95_a": point[ia].mean().item(), "cvar95_b": base,
                                "diff": d0, "ci_lo": d.quantile(0.025).item(), "ci_hi": d.quantile(0.975).item(),
                                "rel_diff_pct": 100.0 * d0 / base, "rel_lo_pct": 100.0 * d.quantile(0.025).item() / base,
                                "rel_hi_pct": 100.0 * d.quantile(0.975).item() / base})

        for fam in ("deep_prev_true", "deep_prev_false", "ntb", "ntb_mv"):
            for ref, lab in ((best_rule, f"best_rule[{best_rule}]"), (best_bs_rule, f"best_bs_rule[{best_bs_rule}]"), ("bs_delta", "bs_delta"), ("mv_delta", "mv_delta")):
                compare(family(fam), [ref], fam, lab)
        compare(family("deep_prev_true"), family("deep_prev_false"), "deep_prev_true", "deep_prev_false")
        compare(family("ntb_mv"), family("ntb"), "ntb_mv", "ntb")
        compare(family("ntb"), ["ww"], "ntb", "ww")
        compare(family("ntb_mv"), ["ww_mv"], "ntb_mv", "ww_mv")
        for a, b in (("mv_delta", "bs_delta"), ("model_delta", "bs_delta"), ("ww", "bs_delta"), ("ww_mv", "mv_delta"), ("mv_scaled", "mv_delta"),
                     ("ww_mv_scaled", "ww_mv"), ("mv_nojump", "mv_delta")):
            if a in col and b in col:
                compare([a], [b], a, b)
        compare([best_rule], ["bs_delta"], f"best_rule[{best_rule}]", "bs_delta")
        compare([best_rule], [best_bs_rule], f"best_rule[{best_rule}]", f"best_bs_rule[{best_bs_rule}]")
        print(f"cost {cost:g}: best rule on validation = {best_rule}({fmt_param(best[best_rule])}), best BS-based = {best_bs_rule}", flush=True)
        del L, boot

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "benchmark_raw.csv"), index=False)
    agg = df.groupby(["cost_eps", "rule"], sort=False).agg(
        param=("param", "first"), mean_pnl=("mean_pnl", "mean"), cvar95=("cvar_0.95", "mean"), cvar95_sd=("cvar_0.95", "std"),
        cvar95_se=("cvar95_se", "mean"), cvar99=("cvar_0.99", "mean"), cost=("mean_cost", "mean"), trades=("mean_n_trades", "mean"),
        turnover=("mean_turnover", "mean"), mean_position=("mean_position", "mean"), n_seeds=("strategy", "count")).reset_index()
    agg.to_csv(os.path.join(args.out, "benchmark.csv"), index=False)
    pd.DataFrame(paired_rows).to_csv(os.path.join(args.out, "paired.csv"), index=False)
    with open(os.path.join(args.out, "tuning.json"), "w") as f:
        json.dump(tuning_all, f, indent=1)
    with open(os.path.join(args.out, "hist.json"), "w") as f:
        json.dump({"bin_edges": bins.tolist(), "pnl_hist": hists, "n_test": args.n_test, "t0_positions": t0_delta}, f)
    if args.export_paths:
        torch.save({"S": paths["S"][:args.export_paths].cpu(), "V": paths["V"][:args.export_paths].cpu(), "Z": Z[:args.export_paths].cpu(),
                    "positions": export}, os.path.join(args.out, "paths_sample.pt"))
    from deephedge.eval.tables import df_to_markdown
    with open(os.path.join(args.out, "benchmark.md"), "w") as f:
        f.write(df_to_markdown(agg, ".4f"))
        f.write("\n\n## Paired differences in CVaR 0.95 on the same test paths (a minus b, 95% bootstrap interval)\n\n")
        f.write(df_to_markdown(pd.DataFrame(paired_rows), ".4f"))
    print(agg.to_string())
    print(pd.DataFrame(paired_rows).to_string())


if __name__ == "__main__":
    main()
