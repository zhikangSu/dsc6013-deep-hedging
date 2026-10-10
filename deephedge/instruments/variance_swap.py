"""Idealised variance swap used as the second hedging instrument (paper eq. (30)-(31)).

    S^2_t = E_Q[ int_0^T V_s ds | F_t ] = int_0^t V_s ds + L(t, V_t)
    L(t, v) = (v - theta)/kappa * (1 - e^{-kappa (T - t)}) + theta (T - t)

Because our simulator integrates V with the left-point rule, we use the discrete analogue so that
S^2 is an exact martingale on the simulated grid:

    L_disc(k, v) = sum_{j=k}^{n-1} E[V_j | V_k = v] dt
                 = theta (n-k) dt + (v - theta) dt (1 - e^{-kappa (n-k) dt}) / (1 - e^{-kappa dt}).

The two agree to ~0.1% for dt = 1/365.
"""
from __future__ import annotations

import math

import torch

from deephedge.sim.heston import HestonParams


def L_continuous(tau: torch.Tensor, v: torch.Tensor, p: HestonParams) -> torch.Tensor:
    return (v - p.theta) / p.kappa * (1.0 - torch.exp(-p.kappa * tau)) + p.theta * tau


def dL_dv_continuous(tau: torch.Tensor, p: HestonParams) -> torch.Tensor:
    return (1.0 - torch.exp(-p.kappa * tau)) / p.kappa


def L_discrete(n_remaining: torch.Tensor, v: torch.Tensor, p: HestonParams, dt: float) -> torch.Tensor:
    e1 = math.exp(-p.kappa * dt)
    fac = dt * (1.0 - torch.exp(-p.kappa * n_remaining * dt)) / (1.0 - e1)
    return p.theta * n_remaining * dt + (v - p.theta) * fac


def dL_dv_discrete(n_remaining: torch.Tensor, p: HestonParams, dt: float) -> torch.Tensor:
    e1 = math.exp(-p.kappa * dt)
    return dt * (1.0 - torch.exp(-p.kappa * n_remaining * dt)) / (1.0 - e1)


def variance_swap_path(paths: dict[str, torch.Tensor], p: HestonParams, dt: float, discrete: bool = True) -> torch.Tensor:
    """Price path S^2_k, k = 0..n, for simulated Heston paths {S, V, IV}."""
    V, IV = paths["V"], paths["IV"]
    n_steps = V.shape[1] - 1
    k = torch.arange(n_steps + 1, device=V.device, dtype=V.dtype).unsqueeze(0)
    n_rem = (n_steps - k).expand_as(V)
    if discrete:
        L = L_discrete(n_rem, V, p, dt)
    else:
        L = L_continuous(n_rem * dt, V, p)
    return IV + L
