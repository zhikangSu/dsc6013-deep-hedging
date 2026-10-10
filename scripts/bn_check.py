"""Diagnose the batch-norm train/eval gap on a saved run: evaluate the same validation paths with
(a) eval-mode running statistics, (b) train-mode batch statistics, (c) after recalibration."""
import argparse
import os

import torch
import yaml

from deephedge.train.loop import World, build_model, policy_deltas, recalibrate_bn
from deephedge.hedgers.deep import pnl_from_deltas
from deephedge.eval.metrics import risk_value

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--n", type=int, default=50000)
args = ap.parse_args()
cfg = yaml.safe_load(open(os.path.join(args.run, "config.yaml")))
world = World(cfg["world"])
model = build_model(cfg, world, args.device)
model.load_state_dict(torch.load(os.path.join(args.run, "model.pt"), map_location=args.device))
cost = float(cfg.get("cost_eps", 0.0))
torch.manual_seed(123)
paths, f, p, z = world.sample(args.n, args.device)


def risk(mode):
    with torch.no_grad():
        d = policy_deltas(model, world, paths, f, p)
        pnl, _, _, _ = pnl_from_deltas(d, p, z, cost)
    return risk_value(pnl, cfg["loss"]), pnl.mean().item()


model.eval(); print("eval-mode  (running stats):", risk("eval"))
model.train(); print("train-mode (batch stats)  :", risk("train"))
recalibrate_bn(model, world, args.device, n_batches=200, batch=4096)
model.eval(); print("after recalibration       :", risk("recal"))
