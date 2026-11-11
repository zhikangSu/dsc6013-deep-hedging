"""Record how a deep hedger converges to the model hedge (data for the animated slide).

    python scripts/deck/training_movie.py --out results/W8_deck/training_movie.json --device cuda:0

Trains the R1 configuration (Heston, stock + variance swap, CVaR 0.5, no costs) once and, at a
geometric ladder of training steps, evaluates a batch-norm-recalibrated copy of the network on a
fixed test set: the histogram of the hedging error q - Z + (delta . S)_T, the price (CVaR 0.5) and
the average stock position at day 15 as a function of the spot, next to the Heston model hedge.
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np
import torch
import yaml

from deephedge.train.loop import World, Objective, build_model, policy_deltas, recalibrate_bn
from deephedge.hedgers.deep import pnl_from_deltas
from deephedge.risk.measures import empirical_cvar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/base_heston.yaml")
    ap.add_argument("--out", default="results/W8_deck/training_movie.json")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_iter", type=int, default=8000)
    ap.add_argument("--n_test", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--day", type=int, default=15)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = yaml.safe_load(open(args.config))
    dev = args.device
    world = World(cfg["world"])
    tr = cfg["train"]
    batch, lr, lr_final = int(tr["batch_size"]), float(tr["lr"]), float(tr["lr_final"])
    torch.manual_seed(args.seed)
    objective = Objective(cfg["loss"], dev)
    model = build_model(cfg, world, dev)
    opt = torch.optim.Adam(list(model.parameters()) + objective.params, lr=lr)
    n_const = int(0.6 * args.n_iter)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1.0 if it <= n_const else (lr_final / lr) ** ((it - n_const) / (args.n_iter - n_const)))

    torch.manual_seed(args.seed + 20_000)
    paths, feats, prices, Z = world.sample(args.n_test, dev)
    q = Z.mean().item()
    edges = np.linspace(-3.0, 3.0, 121)
    s_edges = np.linspace(88.0, 112.0, 49)
    S_day = paths["S"][:, args.day]
    bin_idx = torch.bucketize(S_day, torch.tensor(s_edges, device=dev, dtype=S_day.dtype))

    def binned(x):
        out = []
        for b in range(1, len(s_edges)):
            m = bin_idx == b
            out.append(round(x[m].mean().item(), 4) if m.sum() > 200 else None)
        return out

    def snapshot(deltas, label, step=None):
        pnl = pnl_from_deltas(deltas, prices, Z, 0.0)[0]
        err = (q + pnl).double()
        return {"label": label, "step": step, "price": empirical_cvar(pnl.double(), 0.5).item(), "std": err.std().item(),
                "cvar99_at_q": empirical_cvar(err, 0.99).item(),
                "hist": np.histogram(err.clamp(-2.999, 2.999).cpu().numpy(), bins=edges)[0].tolist(),
                "delta_stock": binned(deltas[..., 0]), "delta_swap": binned(deltas[..., 1] / world.varswap_scale)}

    model_d = world.baseline_deltas("heston_model", paths)
    bs_d = world.baseline_deltas("bs_delta", paths)
    out = {"q": q, "paper_price": 1.94, "hist_edges": edges.tolist(), "s_centres": (0.5 * (s_edges[1:] + s_edges[:-1])).tolist(),
           "day": args.day, "n_test": args.n_test, "model": snapshot(model_d, "model hedge"), "bs": snapshot(bs_d, "BS delta, stock only"),
           "no_hedge": snapshot(torch.zeros_like(model_d), "no hedge"), "frames": []}
    ladder = sorted(set([0, 10, 20, 40, 80, 150, 300, 600, 1200, 2400, 4800, args.n_iter]))

    def record(step):
        m = copy.deepcopy(model)
        recalibrate_bn(m, world, dev, n_batches=100, batch=batch, seed=args.seed)
        with torch.no_grad():
            d = policy_deltas(m, world, paths, feats, prices)
        f = snapshot(d, "deep hedge", step)
        out["frames"].append(f)
        print(f"step {step:5d} price {f['price']:.4f} std {f['std']:.4f} (model {out['model']['price']:.4f} / {out['model']['std']:.4f})", flush=True)

    record(0)
    torch.manual_seed(args.seed + 1)
    model.train()
    for it in range(1, args.n_iter + 1):
        p, f, pr, z = world.sample(batch, dev)
        pnl = pnl_from_deltas(policy_deltas(model, world, p, f, pr), pr, z, 0.0)[0]
        loss = objective(pnl)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step(); sched.step()
        if it in ladder:
            state = torch.random.get_rng_state(), (torch.cuda.get_rng_state(dev) if str(dev).startswith("cuda") else None)
            record(it)
            torch.random.set_rng_state(state[0])
            if state[1] is not None:
                torch.cuda.set_rng_state(state[1], dev)
            model.train()
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
