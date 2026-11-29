"""Read-only diagnostic: how much of the learned policies' edge over the delta hedges in the stock-only
Heston benchmark is explained by the minimum-variance delta (u_S + rho*sigma/S * u_V)?"""
import os, sys, math, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from deephedge.sim.heston import PAPER_HESTON as p, simulate_heston
from deephedge.pricing.heston_cf import heston_call
from deephedge.pricing.bs import bs_delta
from deephedge.hedgers.deep import pnl_from_deltas

def cvar(loss, a):
    k = max(1, int(round((1 - a) * loss.numel())))
    return loss.sort(descending=True).values[:k].mean().item()

torch.manual_seed(20261110)
N, n, dt, K = 100_000, 30, 1 / 365, 100.0
t0 = time.time()
paths = simulate_heston(p, N, n, dt, dtype=torch.float64)
S, V = paths["S"], paths["V"]
payoff = (S[:, -1] - K).clamp_min(0)
k = torch.arange(n, dtype=torch.float64).unsqueeze(0).expand(N, -1)
tau = (n - k) * dt
price, d_s, d_v = heston_call(S[:, :-1], V[:, :-1], tau, K, p, n_nodes=1024)
mv = d_s + p.rho * p.sigma * d_v / S[:, :-1]
bs = bs_delta(S[:, :-1], K, V[:, :-1].clamp_min(1e-8).sqrt(), tau)
print(f"sim+pricing {time.time()-t0:.0f}s; E[payoff]={payoff.mean():.4f}; t0 deltas: heston {d_s[0,0]:.3f} mv {mv[0,0]:.3f} bs {bs[0,0]:.3f}")
print(f"mean position over paths and days: heston {d_s.mean():.3f}  mv {mv.mean():.3f}  bs {bs.mean():.3f}")
prices = S.unsqueeze(-1)
def held(delta, m):  # rebalance every m days
    idx = (torch.arange(n) // m) * m
    return delta[:, idx]
print("cost   no_hedge  bs_delta  heston_delta  mv_delta(daily)  mv best m   [CVaR 0.95 of loss]")
for eps in (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01):
    row = []
    for d in (torch.zeros_like(bs), bs, d_s, mv):
        pnl, *_ = pnl_from_deltas(d.unsqueeze(-1), prices, payoff, eps)
        row.append(cvar(-pnl, 0.95))
    best = min(((cvar(-pnl_from_deltas(held(mv, m).unsqueeze(-1), prices, payoff, eps)[0], 0.95), m) for m in (1, 2, 3, 5, 6, 10)))
    print(f"{eps:<6} {row[0]:8.3f} {row[1]:9.3f} {row[2]:13.3f} {row[3]:16.3f}   {best[0]:.3f} (m={best[1]})")
# scaled versions of the MV delta: is a simple shrink even better for the tail?
for c in (0.6, 0.8, 0.9, 1.0, 1.1):
    pnl, *_ = pnl_from_deltas((c * mv).unsqueeze(-1), prices, payoff, 0.0)
    print(f"zero cost, {c:.1f} x mv delta: CVaR95 {cvar(-pnl, 0.95):.3f}  CVaR99 {cvar(-pnl, 0.99):.3f}  std {pnl.std():.3f}")
