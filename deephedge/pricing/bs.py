"""Black-Scholes formulas (torch, vectorised, r = 0 by default)."""
from __future__ import annotations

import math

import torch

_SQRT2 = math.sqrt(2.0)


def _ncdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _npdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bt(*xs):
    """Broadcast inputs as float64 tensors on the device of the first tensor argument."""
    dev = None
    for x in xs:
        if isinstance(x, torch.Tensor):
            dev = x.device
            break
    return torch.broadcast_tensors(*[torch.as_tensor(x, dtype=torch.float64, device=dev) for x in xs])


def d1d2(S, K, sigma, tau, r: float = 0.0):
    sig_sqrt = sigma * torch.sqrt(tau)
    sig_sqrt = sig_sqrt.clamp_min(1e-12)
    d1 = (torch.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / sig_sqrt
    d2 = d1 - sig_sqrt
    return d1, d2


def bs_price(S, K, sigma, tau, r: float = 0.0, call: bool | torch.Tensor = True):
    """European option price.  `call` may be a bool or a tensor of 1 (call) / 0 (put)."""
    S, K, sigma, tau = _bt(S, K, sigma, tau)
    d1, d2 = d1d2(S, K, sigma, tau, r)
    disc = math.exp(-r * 1.0) ** tau if r != 0 else 1.0
    c = S * _ncdf(d1) - K * disc * _ncdf(d2)
    if isinstance(call, bool):
        if call:
            return c
        return c - S + K * disc
    call = torch.as_tensor(call, dtype=torch.float64, device=S.device)
    p = c - S + K * disc
    return torch.where(call > 0.5, c, p)


def bs_delta(S, K, sigma, tau, r: float = 0.0, call: bool | torch.Tensor = True):
    S, K, sigma, tau = _bt(S, K, sigma, tau)
    d1, _ = d1d2(S, K, sigma, tau, r)
    dc = _ncdf(d1)
    if isinstance(call, bool):
        return dc if call else dc - 1.0
    call = torch.as_tensor(call, dtype=torch.float64, device=S.device)
    return torch.where(call > 0.5, dc, dc - 1.0)


def bs_gamma(S, K, sigma, tau, r: float = 0.0):
    S, K, sigma, tau = _bt(S, K, sigma, tau)
    d1, _ = d1d2(S, K, sigma, tau, r)
    return _npdf(d1) / (S * sigma * torch.sqrt(tau)).clamp_min(1e-12)


def bs_vega(S, K, sigma, tau, r: float = 0.0):
    S, K, sigma, tau = _bt(S, K, sigma, tau)
    d1, _ = d1d2(S, K, sigma, tau, r)
    return S * _npdf(d1) * torch.sqrt(tau)


def bs_implied_vol(price, S, K, tau, call: bool = True, lo: float = 1e-4, hi: float = 5.0, n_iter: int = 60):
    """Vectorised bisection for the implied volatility (r = 0)."""
    price, S, K, tau = _bt(price, S, K, tau)
    lo_t = torch.full_like(price, lo)
    hi_t = torch.full_like(price, hi)
    for _ in range(n_iter):
        mid = 0.5 * (lo_t + hi_t)
        pm = bs_price(S, K, mid, tau, 0.0, call)
        too_high = pm > price
        hi_t = torch.where(too_high, mid, hi_t)
        lo_t = torch.where(too_high, lo_t, mid)
    return 0.5 * (lo_t + hi_t)
