"""Command-line entry point: train one configuration for one seed, evaluate, save results.

    python -m deephedge.run --config experiments/base_heston.yaml --seed 0 --device cuda:0 \
        --out results/W2_R1_cvar50/seed0 [--set cost_eps=0.01 --set model.use_prev=false]

scripts/make_jobs.py writes the full list of these commands for the replication.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import yaml

from deephedge.train.loop import train, evaluate


def _parse_value(value: str):
    v = value.strip()
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [] if not inner else [_parse_value(x) for x in inner.split(",")]
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _set(cfg: dict, key: str, value: str):
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = _parse_value(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. cost_eps=0.01 or model.use_prev=false")
    ap.add_argument("--n_test", type=int, default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for s in args.set:
        k, v = s.split("=", 1)
        _set(cfg, k, v)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    logf = open(os.path.join(args.out, "train.log"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    log(f"config {args.config} seed {args.seed} device {args.device} overrides {args.set}")
    t0 = time.time()
    model, world, objective, history = train(cfg, args.device, args.seed, log)
    test_cfg = cfg.get("test", {})
    n_test = args.n_test or int(test_cfg.get("n_test", 100000))
    baselines = tuple(test_cfg.get("baselines", []))
    metrics, raw, sample = evaluate(model, world, cfg, args.device, args.seed, n_test, baselines,
                                    keep_paths=int(test_cfg.get("keep_paths", 2000)))
    out = {"seed": args.seed, "train_time_s": time.time() - t0, "history": history, "metrics": metrics,
           "w_var": float(objective.w.item()) if objective.type == "cvar" else None}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    if test_cfg.get("save_pnl", True):
        torch.save({k: v.half() for k, v in raw.items()}, os.path.join(args.out, "pnl.pt"))
    if sample is not None:
        torch.save(sample, os.path.join(args.out, "sample.pt"))
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    if getattr(model, "pre_recal_state", None) is not None:
        torch.save(model.pre_recal_state, os.path.join(args.out, "model_prerecal.pt"))
    for name, m in metrics.items():
        log(f"{name:14s} price {m['price']:.4f} mean_pnl {m['mean_pnl']:.4f} std {m['std_pnl']:.4f} "
            f"cvar99 {m['cvar_0.99']:.4f} cost {m['mean_cost']:.4f} trades {m['mean_n_trades']:.2f}")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
