"""Rule-based hedging strategies evaluated on simulated paths.

Every function returns positions `deltas` of shape [N, n_steps, d] that can be fed to
`pnl_from_deltas` with the same prices tensor, so that all strategies share one P&L definition.
"""
from __future__ import annotations

import math

import torch

from deephedge.sim.heston import HestonParams
from deephedge.pricing.bs import bs_delta, bs_gamma
from deephedge.pricing.heston_cf import heston_call, bates_call
from deephedge.instruments.variance_swap import dL_dv_discrete


@torch.no_grad()
def heston_model_hedge(paths: dict, p: HestonParams, dt: float, K: float, d: int = 2, n_nodes: int = 1024,
                       K2: float | None = None):
    """Paper eq. (33): delta^1 = d u/d s, delta^2 = (d u/d v) / (d L/d v) with u the Heston price of the
    liability: a call struck at K, or a call spread long K / short K2 when K2 is given.

    Also returns the model price u(t_k, S_k, V_k) along the paths.
    """
    S, V = paths["S"][:, :-1], paths["V"][:, :-1]
    N, n = S.shape
    k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0).expand(N, -1)
    tau = (n - k) * dt
    price, delta_s, dv = heston_call(S.double(), V.double(), tau, K, p, n_nodes=n_nodes)
    if K2 is not None:
        price2, delta2, dv2 = heston_call(S.double(), V.double(), tau, K2, p, n_nodes=n_nodes)
        price, delta_s, dv = price - price2, delta_s - delta2, dv - dv2
    deltas = [delta_s]
    if d == 2:
        dl = dL_dv_discrete(n - k, p, dt)
        deltas.append(dv / dl)
    return torch.stack(deltas, dim=-1).to(paths["S"].dtype), price.to(paths["S"].dtype)


@torch.no_grad()
def bs_delta_hedge(paths: dict, dt: float, K: float, sigma: float | None = None, d: int = 1):
    """Black-Scholes delta using the instantaneous vol sqrt(V_k) (or a constant sigma)."""
    S, V = paths["S"][:, :-1], paths["V"][:, :-1]
    N, n = S.shape
    k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0).expand(N, -1)
    tau = (n - k) * dt
    sig = torch.full_like(S.double(), sigma) if sigma is not None else V.double().clamp_min(1e-8).sqrt()
    delta = bs_delta(S.double(), K, sig, tau)
    out = delta.unsqueeze(-1)
    if d == 2:
        out = torch.cat([out, torch.zeros_like(out)], dim=-1)
    return out.to(paths["S"].dtype)


@torch.no_grad()
def leland_delta_hedge(paths: dict, dt: float, K: float, cost_eps: float, sigma: float | None = None, d: int = 1):
    """Leland (1985): hedge with the BS delta at the cost-adjusted vol sigma_L^2 = sigma^2 (1 + Le),
    Le = sqrt(2/pi) * (2 eps) / (sigma sqrt(dt)) for a one-way proportional cost eps."""
    S, V = paths["S"][:, :-1], paths["V"][:, :-1]
    N, n = S.shape
    k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0).expand(N, -1)
    tau = (n - k) * dt
    sig = torch.full_like(S.double(), sigma) if sigma is not None else V.double().clamp_min(1e-8).sqrt()
    le = math.sqrt(2.0 / math.pi) * (2.0 * cost_eps) / (sig * math.sqrt(dt))
    sig_l = sig * torch.sqrt(1.0 + le)
    delta = bs_delta(S.double(), K, sig_l, tau)
    out = delta.unsqueeze(-1)
    if d == 2:
        out = torch.cat([out, torch.zeros_like(out)], dim=-1)
    return out.to(paths["S"].dtype)


@torch.no_grad()
def whalley_wilmott_hedge(paths: dict, dt: float, K: float, cost_eps: float, risk_aversion: float,
                          sigma: float | None = None, d: int = 1, target: torch.Tensor | None = None):
    """Whalley-Wilmott (1997) no-trade band around the BS delta (or a supplied target delta).

    Half-width  H = (3/2 * eps * S * Gamma^2 / risk_aversion)^{1/3}.
    The position is left alone while it lies inside [target - H, target + H] and moved to the
    nearest band edge otherwise.
    """
    S, V = paths["S"][:, :-1], paths["V"][:, :-1]
    N, n = S.shape
    k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0).expand(N, -1)
    tau = (n - k) * dt
    sig = torch.full_like(S.double(), sigma) if sigma is not None else V.double().clamp_min(1e-8).sqrt()
    if target is None:
        target = bs_delta(S.double(), K, sig, tau)
    else:
        target = target.double()
    gamma = bs_gamma(S.double(), K, sig, tau)
    H = (1.5 * cost_eps * S.double() * gamma ** 2 / risk_aversion).clamp_min(0.0) ** (1.0 / 3.0)
    pos = torch.zeros(N, device=S.device, dtype=torch.float64)
    out = torch.empty(N, n, device=S.device, dtype=torch.float64)
    for j in range(n):
        lo, hi = target[:, j] - H[:, j], target[:, j] + H[:, j]
        pos = torch.where(pos < lo, lo, torch.where(pos > hi, hi, pos))
        out[:, j] = pos
    out = out.unsqueeze(-1)
    if d == 2:
        out = torch.cat([out, torch.zeros_like(out)], dim=-1)
    return out.to(paths["S"].dtype)


@torch.no_grad()
def min_variance_delta(paths: dict, p: HestonParams, dt: float, K: float, jumps: tuple | None = None,
                       n_nodes: int = 1024, chunk_paths: int = 20000):
    """Local minimum-variance hedge ratio with the stock alone, [N, n_steps].

    Heston:  delta_MV = u_S + rho sigma u_v / S.  The model delta u_S is the stock leg of a two-instrument
    hedge; with the stock alone the variance risk is partly hedged through the correlation, which for
    rho < 0 lowers the position.
    Bates (jumps = (lam, mu_J, sig_J)):
        delta_MV = [ v (u_S + rho sigma u_v / S) + lam E_J[(e^J - 1)(u(S e^J) - u(S))] / S ]
                   / [ v + lam E_J[(e^J - 1)^2] ],
    the ratio of the instantaneous covariance of option and stock to the variance of the stock.
    """
    S, V = paths["S"][:, :-1].double(), paths["V"][:, :-1].double()
    N, n = S.shape
    k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0)
    out = torch.empty(N, n, device=S.device, dtype=torch.float64)
    for a in range(0, N, chunk_paths):
        s, v = S[a:a + chunk_paths], V[a:a + chunk_paths]
        tau = ((n - k) * dt).expand(s.shape[0], -1)
        if jumps is None:
            _, d_s, d_v = heston_call(s, v, tau, K, p, n_nodes=n_nodes)
            out[a:a + chunk_paths] = d_s + p.rho * p.sigma * d_v / s
        else:
            lam, mu_j, sig_j = jumps
            _, d_s, d_v, jc = bates_call(s, v, tau, K, p, lam, mu_j, sig_j, n_nodes=n_nodes)
            ej2 = math.exp(2.0 * mu_j + 2.0 * sig_j ** 2) - 2.0 * math.exp(mu_j + 0.5 * sig_j ** 2) + 1.0
            num = v * (d_s + p.rho * p.sigma * d_v / s) + lam * jc / s
            out[a:a + chunk_paths] = num / (v + lam * ej2)
    return out.to(paths["S"].dtype)


@torch.no_grad()
def band_around(target: torch.Tensor, half_width: torch.Tensor):
    """Hold the position while it is inside [target - H, target + H], otherwise move to the nearest edge.
    target, half_width [N, n] -> positions [N, n]."""
    pos = torch.zeros(target.shape[0], device=target.device, dtype=target.dtype)
    out = torch.empty_like(target)
    for j in range(target.shape[1]):
        lo, hi = target[:, j] - half_width[:, j], target[:, j] + half_width[:, j]
        pos = torch.where(pos < lo, lo, torch.where(pos > hi, hi, pos))
        out[:, j] = pos
    return out


@torch.no_grad()
def ww_half_width(paths: dict, dt: float, K: float, cost_eps: float):
    """Whalley-Wilmott half-width for unit risk aversion, (3/2 eps S Gamma^2)^{1/3}, [N, n]; divide by
    risk_aversion^{1/3} to get the band used by `whalley_wilmott_hedge`."""
    S, V = paths["S"][:, :-1].double(), paths["V"][:, :-1].double()
    N, n = S.shape
    k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0).expand(N, -1)
    gamma = bs_gamma(S, K, V.clamp_min(1e-8).sqrt(), (n - k) * dt)
    return ((1.5 * cost_eps * S * gamma ** 2).clamp_min(0.0) ** (1.0 / 3.0)).to(paths["S"].dtype)


@torch.no_grad()
def time_based_hedge(target: torch.Tensor, every: int):
    """Rebalance to `target` only every `every` steps (Sepp's time-based hedging), hold in between."""
    out = target.clone()
    for j in range(target.shape[1]):
        if j % every != 0:
            out[:, j] = out[:, j - 1]
    return out
