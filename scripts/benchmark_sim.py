"""I2: fair benchmark of rule-based and learned hedgers on common simulated test paths.

    python scripts/benchmark_sim.py --world heston --models results/W4_I1_diagnosis --ntb results/W4_I1_ntb \
        --out results/W4_I2_benchmark --device cuda:0

For every cost level the rule-based hedgers with a free parameter (Whalley-Wilmott risk aversion,
time-based rebalancing interval) are tuned on a separate validation set by minimising CVaR_0.95,
then everything is evaluated on one shared test set.  Learned policies are loaded from the
I1 runs (one per cost level and seed).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml

from deephedge.train.loop import World, build_model, policy_deltas
from deephedge.hedgers.deep import pnl_from_deltas
from deephedge.hedgers.classical import bs_delta_hedge, leland_delta_hedge, whalley_wilmott_hedge, time_based_hedge, heston_model_hedge
from deephedge.eval.metrics import summarize_pnl
from deephedge.risk.measures import empirical_cvar

WW_GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
TIME_GRID = [1, 2, 3, 5, 6, 10, 15]


def cvar95(pnl):
    return empirical_cvar(pnl.double(), 0.95).item()


def rule_deltas(name, param, world, paths, cost):
    if name == "no_hedge":
        return torch.zeros(paths["S"].shape[0], world.n_steps, world.d, device=paths["S"].device, dtype=paths["S"].dtype)
    if name == "bs_delta":
        return bs_delta_hedge(paths, world.dt, world.K, d=world.d)
    if name == "model_delta":
        d, _ = heston_model_hedge(paths, world.p, world.dt, world.K, d=world.d)
        return d
    if name == "leland":
        return leland_delta_hedge(paths, world.dt, world.K, cost, d=world.d)
    if name == "ww":
        return whalley_wilmott_hedge(paths, world.dt, world.K, cost, param, d=world.d)
    if name == "time":
        target = bs_delta_hedge(paths, world.dt, world.K, d=world.d)
        return time_based_hedge(target, param)
    raise ValueError(name)


EVAL_WORLD_CFG = None  # optional override: evaluate every policy in a different world (misspecification test)


def load_policy(run_dir, device):
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    if EVAL_WORLD_CFG is not None:
        cfg = dict(cfg)
        cfg["world"] = dict(EVAL_WORLD_CFG)
    world = World(cfg["world"])
    model = build_model(cfg, world, device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    model.eval()
    return model, world, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="results/W4_I1_diagnosis")
    ap.add_argument("--ntb", default="results/W4_I1_ntb")
    ap.add_argument("--out", default="results/W4_I2_benchmark")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_test", type=int, default=100000)
    ap.add_argument("--n_val", type=int, default=50000)
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--eval_world_cfg", default=None, help="YAML whose `world` section replaces the training world (misspecification test)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    global EVAL_WORLD_CFG
    if args.eval_world_cfg:
        with open(args.eval_world_cfg) as f:
            EVAL_WORLD_CFG = yaml.safe_load(f)["world"]

    cost_dirs = sorted(glob.glob(os.path.join(args.models, "cost_*")), key=lambda d: float(os.path.basename(d).split("_", 1)[1]))
    rows = []
    for cd in cost_dirs:
        cost = float(os.path.basename(cd).split("_", 1)[1])
        finished = lambda pattern: [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "model.pt"))]
        any_run = finished(os.path.join(cd, "prev_true", "seed*"))
        if not any_run:
            continue
        _, world, cfg = load_policy(any_run[0], dev)
        # validation set for tuning
        torch.manual_seed(777)
        vpaths, vf, vp, vz = world.sample(args.n_val, dev)
        best = {}
        for name, grid in (("ww", WW_GRID), ("time", TIME_GRID)):
            scores = {}
            for g in grid:
                d = rule_deltas(name, g, world, vpaths, cost)
                pnl, _, _, _ = pnl_from_deltas(d, vp, vz, cost)
                scores[g] = cvar95(pnl)
            best[name] = min(scores, key=scores.get)
            with open(os.path.join(args.out, f"tuning_{name}_cost{cost:g}.json"), "w") as f:
                json.dump(scores, f, indent=1)
        # shared test set
        torch.manual_seed(999)
        acc = {}
        def add(name, pnl, c, t, nt):
            a = acc.setdefault(name, {"pnl": [], "c": [], "t": [], "nt": []})
            a["pnl"].append(pnl.cpu()); a["c"].append(c.cpu()); a["t"].append(t.cpu()); a["nt"].append(nt.cpu())
        policies = {}
        for prev in ("true", "false"):
            for rd in finished(os.path.join(cd, f"prev_{prev}", "seed*")):
                m, _, _ = load_policy(rd, dev)
                policies[f"deep_prev_{prev}_s{os.path.basename(rd)[4:]}"] = m
        for rd in finished(os.path.join(args.ntb, os.path.basename(cd), "seed*")):
            m, _, _ = load_policy(rd, dev)
            policies[f"ntb_s{os.path.basename(rd)[4:]}"] = m
        done = 0
        while done < args.n_test:
            n = min(args.chunk, args.n_test - done)
            paths, feats, prices, Z = world.sample(n, dev)
            for name, param in (("no_hedge", None), ("bs_delta", None), ("model_delta", None), ("leland", None),
                                ("ww", best["ww"]), ("time", best["time"])):
                d = rule_deltas(name, param, world, paths, cost)
                add(name if param is None else f"{name}({param:g})", *pnl_from_deltas(d, prices, Z, cost))
            with torch.no_grad():
                for name, m in policies.items():
                    d = policy_deltas(m, world, paths, feats, prices)
                    add(name, *pnl_from_deltas(d, prices, Z, cost))
            done += n
        for name, a in acc.items():
            pnl = torch.cat(a["pnl"]); c = torch.cat(a["c"]); t = torch.cat(a["t"]); nt = torch.cat(a["nt"])
            s = summarize_pnl(pnl, c, t, nt)
            s.update({"cost_eps": cost, "strategy": name})
            rows.append(s)
            print(f"cost {cost:g} {name:24s} mean {s['mean_pnl']:8.4f} cvar95 {s['cvar_0.95']:8.4f} cvar99 {s['cvar_0.99']:8.4f} cost {s['mean_cost']:.4f} trades {s['mean_n_trades']:5.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "benchmark_raw.csv"), index=False)
    # aggregate learned policies over seeds
    df["family"] = df["strategy"].str.replace(r"_s\d+$", "", regex=True)
    agg = df.groupby(["cost_eps", "family"]).agg(mean_pnl=("mean_pnl", "mean"), cvar95=("cvar_0.95", "mean"), cvar95_sd=("cvar_0.95", "std"),
                                                cvar99=("cvar_0.99", "mean"), cost=("mean_cost", "mean"), trades=("mean_n_trades", "mean"),
                                                turnover=("mean_turnover", "mean"), n_seeds=("strategy", "count")).reset_index()
    agg.to_csv(os.path.join(args.out, "benchmark.csv"), index=False)
    from deephedge.eval.tables import df_to_markdown
    with open(os.path.join(args.out, "benchmark.md"), "w") as f:
        f.write(df_to_markdown(agg, ".4f"))
    print(agg.to_string())


if __name__ == "__main__":
    main()
