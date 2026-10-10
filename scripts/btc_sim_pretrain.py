"""W6: pretrain the real-data hedgers on simulated Bitcoin-like hourly episodes (sim-to-real).

    python scripts/btc_sim_pretrain.py --out results/W6_btc_pretrain --device cuda:0

Episodes mimic the real ones: 24 hourly steps, a short call or put with random moneyness and
time-to-maturity, hedged with the underlying under a 5 bps proportional cost.  The underlying
follows a Bates (stochastic volatility + jumps) model whose parameters are drawn per episode
from wide ranges (domain randomisation); the option is valued with Black-Scholes at a sticky
implied vol so that the features (moneyness, ttm, iv, bs_delta, is_call) are built exactly as
for the real data.  The networks are then fine-tuned on real episodes by scripts/btc_train.py
with --init_dir pointing to this directory.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch

from deephedge.data.episodes_torch import standardize_features
from deephedge.hedgers.shared import FeedForwardHedger, BandHedger, episode_pnl
from deephedge.risk.measures import cvar_oce, empirical_cvar
from deephedge.sim.heston import HestonParams, cir_exact_step

HOUR = 1.0 / (365.0 * 24.0)
SQRT2 = math.sqrt(2.0)


def ncdf(x):
    return 0.5 * (1.0 + torch.erf(x / SQRT2))


def bs_value_delta(S, K, iv, tau, is_call):
    tau = tau.clamp_min(1e-6)
    d1 = (torch.log(S / K) + 0.5 * iv ** 2 * tau) / (iv * torch.sqrt(tau))
    d2 = d1 - iv * torch.sqrt(tau)
    call = S * ncdf(d1) - K * ncdf(d2)
    put = call - S + K
    value = torch.where(is_call > 0.5, call, put)
    delta = torch.where(is_call > 0.5, ncdf(d1), ncdf(d1) - 1.0)
    return value, delta


@torch.no_grad()
def simulate_episodes(n: int, device, T: int = 24, randomize: bool = True, seed: int | None = None):
    if seed is not None:
        torch.manual_seed(seed)
    dt = HOUR
    # per-episode market parameters (annualised)
    sig0 = torch.empty(n, device=device).uniform_(0.35, 1.3) if randomize else torch.full((n,), 0.7, device=device)
    v0 = sig0 ** 2
    kappa = torch.empty(n, device=device).uniform_(1.0, 8.0) if randomize else torch.full((n,), 3.0, device=device)
    volvol = torch.empty(n, device=device).uniform_(0.5, 3.0) if randomize else torch.full((n,), 1.5, device=device)
    rho = torch.empty(n, device=device).uniform_(-0.6, 0.3) if randomize else torch.full((n,), -0.3, device=device)
    lam = torch.empty(n, device=device).uniform_(0.0, 30.0) if randomize else torch.full((n,), 10.0, device=device)
    mu_j = torch.empty(n, device=device).uniform_(-0.06, 0.03) if randomize else torch.full((n,), -0.03, device=device)
    sig_j = torch.empty(n, device=device).uniform_(0.02, 0.12) if randomize else torch.full((n,), 0.06, device=device)
    S0 = torch.exp(torch.empty(n, device=device).uniform_(math.log(8000.0), math.log(100000.0)))
    is_call = (torch.rand(n, device=device) < 0.5).float()
    m0 = torch.exp(torch.randn(n, device=device) * 0.18).clamp(0.6, 1.8)        # S/K at the start
    K = S0 / m0
    ttm0 = torch.exp(torch.empty(n, device=device).uniform_(math.log(1.5 / 365), math.log(120.0 / 365)))
    iv = sig0 * torch.exp(torch.randn(n, device=device) * 0.1)                  # sticky implied vol
    # simulate the underlying hour by hour (per-path CIR parameters -> vectorised exact step)
    log_s = torch.log(S0)
    v = v0.clone()
    S = torch.empty(n, T, device=device)
    for k in range(T):
        S[:, k] = torch.exp(log_s)
        if k == T - 1:
            break
        e = torch.exp(-kappa * dt)
        c = volvol ** 2 * (1.0 - e) / (4.0 * kappa)
        d = 4.0 * kappa * (v0) / volvol ** 2           # long-run variance = initial variance
        lamc = v.clamp_min(0.0) * e / c
        nn_ = torch.poisson(lamc / 2.0)
        g = torch.distributions.Gamma(nn_ + d / 2.0, torch.ones_like(d)).sample()
        v_next = 2.0 * c * g
        int_v = v * dt
        int_sqrt_v_dw = (v_next - v - kappa * v0 * dt + kappa * int_v) / volvol
        z = torch.randn(n, device=device)
        nj = torch.poisson(lam * dt)
        jump = nj * mu_j + torch.sqrt(nj) * sig_j * torch.randn(n, device=device)
        kappa_j = torch.exp(mu_j + 0.5 * sig_j ** 2) - 1.0
        log_s = log_s - 0.5 * int_v + rho * int_sqrt_v_dw + torch.sqrt(1.0 - rho ** 2) * torch.sqrt(int_v.clamp_min(0)) * z \
            + jump - lam * kappa_j * dt
        v = v_next
    steps = torch.arange(T, device=device).float().unsqueeze(0)
    ttm = (ttm0.unsqueeze(1) - steps * dt).clamp_min(0.5 / 365)
    ivm = iv.unsqueeze(1).expand(n, T)
    icm = is_call.unsqueeze(1).expand(n, T)
    V, delta = bs_value_delta(S, K.unsqueeze(1), ivm, ttm, icm)
    feat = torch.stack([S / K.unsqueeze(1), ttm, ivm, delta, icm], dim=-1)
    mask = torch.ones(n, T, dtype=torch.bool, device=device)
    return {"feat": feat, "xfeat": standardize_features(feat), "S": S, "V": V, "mask": mask}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/W6_btc_pretrain")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cost", type=float, default=0.0005)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--models", default="ffn_noprev,ffn_prev,band")
    ap.add_argument("--no_randomize", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    val = simulate_episodes(20000, dev, randomize=not args.no_randomize, seed=4242)
    for kind in args.models.split(","):
        torch.manual_seed(0)
        if kind == "ffn_noprev":
            model = FeedForwardHedger(5, 32, use_prev=False)
        elif kind == "ffn_prev":
            model = FeedForwardHedger(5, 32, use_prev=True)
        else:
            model = BandHedger(5, 32)
        model = model.to(dev)
        w = torch.nn.Parameter(torch.zeros((), device=dev))
        opt = torch.optim.Adam(list(model.parameters()) + [w], lr=1e-3)
        t0 = time.time()
        for it in range(1, args.iters + 1):
            ep = simulate_episodes(args.batch, dev, randomize=not args.no_randomize)
            model.train()
            d = model(ep["xfeat"], ep["mask"], ep["feat"][..., 3])
            pnl, _, _, _ = episode_pnl(d, ep["S"], ep["V"], ep["mask"], args.cost)
            loss = cvar_oce(pnl / ep["S"][:, 0], 0.95, w)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            if it % 500 == 0 or it == args.iters:
                model.eval()
                with torch.no_grad():
                    d = model(val["xfeat"], val["mask"], val["feat"][..., 3])
                    pnl, c, nt, _ = episode_pnl(d, val["S"], val["V"], val["mask"], args.cost)
                    vr = empirical_cvar(pnl / val["S"][:, 0], 0.95).item()
                print(f"{kind} it {it} loss {loss.item():.5f} val_cvar95(scaled) {vr:.5f} mean_cost {c.mean():.2f} trades {nt.float().mean():.2f} t {time.time()-t0:.0f}s", flush=True)
        torch.save(model.state_dict(), os.path.join(args.out, f"{kind}_pretrained.pt"))


if __name__ == "__main__":
    main()
