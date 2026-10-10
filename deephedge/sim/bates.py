"""Bates (1996) stochastic-volatility-with-jumps model (Sepp's "SVJ" dynamics), risk-neutral.

    dS/S = -lam * kappa_J dt + sqrt(V) dB + (e^J - 1) dN,   J ~ N(mu_J, sig_J^2),  kappa_J = E[e^J] - 1
    dV   = kappa (theta - V) dt + sigma sqrt(V) dW,  d<B,W> = rho dt

The diffusion part reuses the exact-CIR / Broadie-Kaya step of the Heston simulator; jumps are a
compound Poisson process added to log S, with the drift compensated so that S stays a martingale.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from deephedge.sim.heston import HestonParams, cir_exact_step


@dataclass(frozen=True)
class BatesParams:
    kappa: float = 2.0
    theta: float = 0.25      # long-run variance (50% vol)
    sigma: float = 1.0
    rho: float = -0.3
    v0: float = 0.25
    s0: float = 100.0
    lam: float = 5.0         # jump intensity per year
    mu_j: float = -0.05      # mean log-jump
    sig_j: float = 0.10      # log-jump std

    @property
    def heston(self) -> HestonParams:
        return HestonParams(self.kappa, self.theta, self.sigma, self.rho, self.v0, self.s0)

    @property
    def kappa_j(self) -> float:
        return math.exp(self.mu_j + 0.5 * self.sig_j ** 2) - 1.0


@torch.no_grad()
def simulate_bates(p: BatesParams, n_paths: int, n_steps: int, dt: float, device="cpu", dtype=torch.float32):
    h = p.heston
    S = torch.empty(n_paths, n_steps + 1, device=device, dtype=dtype)
    V = torch.empty_like(S)
    IV = torch.empty_like(S)
    S[:, 0] = p.s0; V[:, 0] = p.v0; IV[:, 0] = 0.0
    log_s = torch.full((n_paths,), math.log(p.s0), device=device, dtype=dtype)
    v = torch.full((n_paths,), p.v0, device=device, dtype=dtype)
    sq = math.sqrt(1.0 - p.rho ** 2)
    lam_dt = torch.full((n_paths,), p.lam * dt, device=device, dtype=dtype)
    for k in range(n_steps):
        v_next = cir_exact_step(v, h, dt)
        int_v = v * dt
        int_sqrt_v_dw = (v_next - v - p.kappa * p.theta * dt + p.kappa * int_v) / p.sigma
        z = torch.randn(n_paths, device=device, dtype=dtype)
        n_j = torch.poisson(lam_dt)
        jump = n_j * p.mu_j + torch.sqrt(n_j) * p.sig_j * torch.randn(n_paths, device=device, dtype=dtype)
        log_s = log_s - 0.5 * int_v + p.rho * int_sqrt_v_dw + sq * torch.sqrt(int_v.clamp_min(0.0)) * z \
            + jump - p.lam * p.kappa_j * dt
        v = v_next
        S[:, k + 1] = torch.exp(log_s); V[:, k + 1] = v; IV[:, k + 1] = IV[:, k] + int_v
    return {"S": S, "V": V, "IV": IV}
