"""Experiment 4 (paper Figure 5: 1% cost, CVaR 0.99, with vs without the previous position as input)
under the training setup the paper describes: Adam, learning rate 0.005, no decay.

The main replication decays the learning rate after 60% of the steps and re-estimates the batch-norm
statistics before evaluating.  This script keeps the learning rate constant for `--const_iters` steps,
then decays it for `--decay_iters` steps, and at regular checkpoints prices the *current* weights on a fixed
validation set under three evaluation modes:

    recal    batch-norm statistics re-estimated on fresh paths (weights only, no stale statistics)
    run0.1   running averages, momentum 0.1  (PyTorch default)
    run0.01  running averages, momentum 0.01 (TensorFlow default, decay 0.99)

so that the effect of the learning rate (weights) is separated from the effect of the running averages.

    python scripts/diagnostics/exp4_constant_lr.py --use_prev true --batch 256 --seed 0 \
        --out results/W10_exp4_constlr/b256_prev_true_seed0.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import torch
import yaml
from torch import nn

from deephedge.train.loop import World, Objective, build_model, policy_deltas, recalibrate_bn
from deephedge.hedgers.deep import pnl_from_deltas
from deephedge.eval.metrics import risk_value
from deephedge.risk.measures import empirical_cvar


QUANTILES = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]   # of the loss before any price is charged


class ShadowStats:
    """Second set of batch-norm running averages with its own momentum (does not affect training)."""

    def __init__(self, model: nn.Module, momentum: float):
        self.m = momentum
        self.on = True
        self.bns = [b for b in model.modules() if isinstance(b, nn.BatchNorm1d)]
        self.mean = [torch.zeros_like(b.running_mean) for b in self.bns]
        self.var = [torch.ones_like(b.running_var) for b in self.bns]
        for i, b in enumerate(self.bns):
            b.register_forward_hook(self._hook(i))

    def _hook(self, i: int):
        def f(mod, inp, out):
            if self.on and mod.training:
                x = inp[0].detach()
                self.mean[i].mul_(1 - self.m).add_(self.m * x.mean(0))
                self.var[i].mul_(1 - self.m).add_(self.m * x.var(0, unbiased=True))
        return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/base_heston.yaml")
    ap.add_argument("--use_prev", required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", choices=["cvar", "entropic"], default="cvar")
    ap.add_argument("--alpha", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--cost", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--lr_final", type=float, default=0.0003)
    ap.add_argument("--const_iters", type=int, default=30000)
    ap.add_argument("--decay_iters", type=int, default=10000)
    ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--n_val", type=int, default=200000)
    ap.add_argument("--q", type=float, default=1.6918, help="risk-neutral price used for loss_pos_q")
    ap.add_argument("--train_mode_eval", action="store_true", help="also price with batch norm in training mode on evaluation batches of --batch paths")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = "cpu"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    cfg = yaml.safe_load(open(args.config))
    cfg["loss"] = {"type": "cvar", "alpha": args.alpha} if args.loss == "cvar" else {"type": "entropic", "lam": args.lam}
    cfg["cost_eps"] = args.cost
    cfg["model"]["use_prev"] = args.use_prev.lower() == "true"

    torch.manual_seed(args.seed)
    world = World(cfg["world"])
    objective = Objective(cfg["loss"], dev)
    model = build_model(cfg, world, dev)
    shadow = ShadowStats(model, 0.01)
    opt = torch.optim.Adam(list(model.parameters()) + objective.params, lr=args.lr)

    torch.manual_seed(args.seed + 10_000)
    vpaths, vf, vp, vz = world.sample(args.n_val, dev)
    torch.manual_seed(args.seed + 1)

    def stats(pnl, cost, turn) -> dict:
        qs = torch.quantile(-pnl[:100000].double(), torch.tensor(QUANTILES, dtype=torch.float64))
        return {"price": risk_value(pnl, cfg["loss"]), "cost": cost.mean().item(), "turnover": turn.mean().item(),
                "mean_loss": (-pnl).mean().item(), "std": pnl.std().item(), "loss_quantiles": [round(x, 4) for x in qs.tolist()],
                "cvar50": empirical_cvar(pnl.double(), 0.5).item(), "cvar99": empirical_cvar(pnl.double(), 0.99).item(),
                # mean of the positive part of the loss once the risk-neutral price is charged (the "mean loss" of the paper's Figure 7)
                "loss_pos_q": torch.relu(-pnl - args.q).mean().item()}

    scale = torch.tensor([1.0] + [world.varswap_scale] * (world.d - 1))        # positions are reported in natural units

    @torch.no_grad()
    def price(m: nn.Module) -> dict:
        m.eval()
        d = policy_deltas(m, world, vpaths, vf, vp)
        pnl, cost, turn, _ = pnl_from_deltas(d, vp, vz, args.cost)
        out = stats(pnl, cost, turn)
        mid = d[:, d.shape[1] // 2] * scale
        out["pos_mid_mean"] = mid.mean(0).tolist(); out["pos_mid_std"] = mid.std(0).tolist()
        out["pos_first_mean"] = (d[:, 0] * scale).mean(0).tolist()
        return out

    @torch.no_grad()
    def price_train_mode(m: nn.Module, bs: int) -> dict:
        """Batch norm left in training mode at evaluation: every evaluation batch of `bs` paths is normalised with its own statistics."""
        m.train()
        out = [[], [], []]
        for a in range(0, vf.shape[0] - bs + 1, bs):
            d = m(vf[a:a + bs], vp[a:a + bs])
            pnl, cost, turn, _ = pnl_from_deltas(d, vp[a:a + bs], vz[a:a + bs], args.cost)
            for o, x in zip(out, (pnl, cost, turn)):
                o.append(x)
        return stats(*[torch.cat(o) for o in out])

    def checkpoint(it: int, phase: str, lr_now: float, t0: float) -> dict:
        rng = torch.get_rng_state()
        shadow.on = False
        rec = {"iter": it, "phase": phase, "lr": lr_now, "time": time.time() - t0}
        m = copy.deepcopy(model)
        rec["run0.1"] = price(m)
        with torch.no_grad():
            for b, mu, v in zip([x for x in m.modules() if isinstance(x, nn.BatchNorm1d)], shadow.mean, shadow.var):
                b.running_mean.copy_(mu); b.running_var.copy_(v)
        rec["run0.01"] = price(m)
        if args.train_mode_eval:
            rec[f"batch{args.batch}"] = price_train_mode(copy.deepcopy(model), args.batch)
        recalibrate_bn(m, world, dev, n_batches=50, batch=4096, seed=args.seed)
        rec["recal"] = price(m)
        shadow.on = True
        model.train()
        torch.set_rng_state(rng)
        tm = f"  batch{args.batch} {rec[f'batch{args.batch}']['price']:.3f}" if args.train_mode_eval else ""
        print(f"it {it:6d} {phase:5s} lr {lr_now:.5f}  recal {rec['recal']['price']:.3f}  run0.1 {rec['run0.1']['price']:.3f}  "
              f"run0.01 {rec['run0.01']['price']:.3f}{tm}  cost {rec['recal']['cost']:.3f}  t {rec['time']:.0f}s", flush=True)
        return rec

    total = args.const_iters + args.decay_iters
    ratio = args.lr_final / args.lr
    history = []
    t0 = time.time()
    model.train()
    for it in range(1, total + 1):
        if it > args.const_iters:
            lr_now = args.lr * ratio ** ((it - args.const_iters) / args.decay_iters)
            for g in opt.param_groups:
                g["lr"] = lr_now
        else:
            lr_now = args.lr
        paths, feats, prices, Z = world.sample(args.batch, dev)
        deltas = policy_deltas(model, world, paths, feats, prices)
        pnl = pnl_from_deltas(deltas, prices, Z, args.cost)[0]
        loss = objective(pnl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if it % args.eval_every == 0 or it == total:
            history.append(checkpoint(it, "const" if it <= args.const_iters else "decay", lr_now, t0))
            with open(args.out + ".part", "w") as f:                    # inspectable while the job runs
                json.dump({"args": vars(args), "history": history}, f, indent=1)

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=1)
    os.remove(args.out + ".part")


if __name__ == "__main__":
    main()
