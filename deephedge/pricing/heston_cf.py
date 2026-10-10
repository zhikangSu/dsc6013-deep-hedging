"""Semi-analytic Heston pricing via the characteristic function ("little Heston trap" form,
Albrecher et al. 2007), vectorised in torch so that millions of (S, v, tau) points can be priced
on a GPU.  Used only for the model-hedge baseline and for verification, never inside training.

For j = 1, 2 (u1 = 1/2, u2 = -1/2, b1 = kappa - rho sigma, b2 = kappa, a = kappa theta):
    d_j = sqrt((rho sigma i phi - b_j)^2 - sigma^2 (2 u_j i phi - phi^2))
    g_j = (b_j - rho sigma i phi - d_j) / (b_j - rho sigma i phi + d_j)
    C_j = (a / sigma^2) [ (b_j - rho sigma i phi - d_j) tau - 2 log((1 - g_j e^{-d_j tau}) / (1 - g_j)) ]
    D_j = (b_j - rho sigma i phi - d_j) / sigma^2 * (1 - e^{-d_j tau}) / (1 - g_j e^{-d_j tau})
    f_j = exp(C_j + D_j v + i phi x),   x = log S
    P_j = 1/2 + (1/pi) int_0^inf Re[ e^{-i phi log K} f_j / (i phi) ] dphi
    Call = S P1 - K P2  (r = 0),   dCall/dS = P1,   dCall/dv = S dP1/dv - K dP2/dv.

The integral is computed with Gauss-Legendre nodes on [0, U] where U is scaled per point by the
expected integrated variance (the characteristic function decays roughly like a Gaussian in phi
with that scale).  Points that are many standard deviations away from the money, or with a
negligible expected variance, fall back to the Black-Scholes formula with the expected variance,
where the option is intrinsic or worthless anyway.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from deephedge.sim.heston import HestonParams
from deephedge.pricing.bs import bs_price, bs_delta, bs_vega


def expected_integrated_variance(v: torch.Tensor, tau: torch.Tensor, p: HestonParams) -> torch.Tensor:
    """E[int_t^T V_s ds | V_t = v] = (v - theta)(1 - e^{-kappa tau})/kappa + theta tau."""
    return (v - p.theta) * (1.0 - torch.exp(-p.kappa * tau)) / p.kappa + p.theta * tau


def _gl_nodes(n: int, device, dtype):
    x, w = np.polynomial.legendre.leggauss(n)
    u = torch.tensor((x + 1.0) / 2.0, device=device, dtype=dtype)
    w = torch.tensor(w / 2.0, device=device, dtype=dtype)
    return u, w


def heston_call(
    S: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, K: float, p: HestonParams,
    n_nodes: int = 1024, chunk: int = 20000, with_greeks: bool = True,
):
    """Price (and delta, dC/dv) of a European call for broadcastable tensors S, v, tau.

    Returns (price, delta, dprice_dv) as float64 tensors with the broadcast shape.
    """
    S, v, tau = torch.broadcast_tensors(*[torch.as_tensor(x, dtype=torch.float64) for x in (S, v, tau)])
    shape = S.shape
    S, v, tau = S.reshape(-1), v.reshape(-1), tau.reshape(-1)
    device = S.device
    n = S.numel()
    price = torch.empty(n, dtype=torch.float64, device=device)
    delta = torch.empty_like(price)
    dv = torch.empty_like(price)
    u_nodes, w_nodes = _gl_nodes(n_nodes, device, torch.float64)

    eiv = expected_integrated_variance(v.clamp_min(0.0), tau, p).clamp_min(0.0)
    std = torch.sqrt(eiv)
    x = torch.log(S)
    lk = math.log(K)
    # Fallback region: negligible variance, or far from the money in standard-deviation units.
    fallback = (eiv < 2e-6) | ((x - lk).abs() > 15.0 * std) | (tau <= 0)
    sig_eff = torch.sqrt(eiv / tau.clamp_min(1e-12))
    if fallback.any():
        idx = fallback.nonzero(as_tuple=True)[0]
        tau_f = tau[idx].clamp_min(1e-12)
        price[idx] = bs_price(S[idx], K, sig_eff[idx], tau_f, 0.0, True)
        delta[idx] = bs_delta(S[idx], K, sig_eff[idx], tau_f, 0.0, True)
        # dC/dv via chain rule through the effective variance: d(sigma_eff^2 tau)/dv = (1-e^{-k tau})/k
        vega = bs_vega(S[idx], K, sig_eff[idx], tau_f)  # dC/dsigma
        dsig_dv = (1.0 - torch.exp(-p.kappa * tau_f)) / p.kappa / (2.0 * sig_eff[idx].clamp_min(1e-12) * tau_f)
        dv[idx] = vega * dsig_dv

    main = (~fallback).nonzero(as_tuple=True)[0]
    for start in range(0, main.numel(), chunk):
        idx = main[start:start + chunk]
        Si, vi, ti, xi, stdi = S[idx], v[idx].clamp_min(0.0), tau[idx], x[idx], std[idx]
        U = (40.0 / stdi.clamp_min(1e-9)).clamp(50.0, 5e5)          # [m]
        phi = U.unsqueeze(1) * u_nodes.unsqueeze(0)                   # [m, n_nodes]
        w = U.unsqueeze(1) * w_nodes.unsqueeze(0)
        phi = phi.clamp_min(1e-12)
        iphi = 1j * phi
        P = []
        dP = []
        for j in (1, 2):
            uj = 0.5 if j == 1 else -0.5
            bj = p.kappa - p.rho * p.sigma if j == 1 else p.kappa
            a = p.kappa * p.theta
            rsi = p.rho * p.sigma * iphi
            dj = torch.sqrt((rsi - bj) ** 2 - p.sigma ** 2 * (2.0 * uj * iphi - phi ** 2))
            gj = (bj - rsi - dj) / (bj - rsi + dj)
            edt = torch.exp(-dj * ti.unsqueeze(1))
            Cj = (a / p.sigma ** 2) * ((bj - rsi - dj) * ti.unsqueeze(1) - 2.0 * torch.log((1.0 - gj * edt) / (1.0 - gj)))
            Dj = (bj - rsi - dj) / p.sigma ** 2 * (1.0 - edt) / (1.0 - gj * edt)
            fj = torch.exp(Cj + Dj * vi.unsqueeze(1) + iphi * xi.unsqueeze(1))
            integrand = (torch.exp(-iphi * lk) * fj / iphi).real
            Pj = 0.5 + (w * integrand).sum(dim=1) / math.pi
            dPj = (w * (torch.exp(-iphi * lk) * Dj * fj / iphi).real).sum(dim=1) / math.pi
            P.append(Pj)
            dP.append(dPj)
        price[idx] = Si * P[0] - K * P[1]
        delta[idx] = P[0]
        dv[idx] = Si * dP[0] - K * dP[1]
    if not with_greeks:
        return price.reshape(shape)
    return price.reshape(shape), delta.reshape(shape), dv.reshape(shape)
