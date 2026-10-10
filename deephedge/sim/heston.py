"""Heston model simulation with exact CIR sampling.

The paper (Buehler et al. 2019, Section 5.2) uses the Heston model

    dS_t = sqrt(V_t) S_t dB_t,   dV_t = kappa (theta - V_t) dt + sigma sqrt(V_t) dW_t,  d<B,W> = rho dt

with kappa=1, theta=0.04, sigma=2, rho=-0.7, v0=0.04, s0=100 under the risk-neutral measure (r=0).
Those parameters violate the Feller condition (2 kappa theta = 0.08 << sigma^2 = 4), so an Euler
scheme would produce negative variances.  We therefore sample the variance from its exact
transition law (a scaled non-central chi-square, Glasserman 2004 Sec. 3.4) and use the simplified
Broadie-Kaya scheme for the log price, exactly as described in the paper's footnote: the integral
of V over a step is approximated with the left-point value.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class HestonParams:
    kappa: float = 1.0    # alpha in the paper
    theta: float = 0.04   # b in the paper
    sigma: float = 2.0    # vol of vol
    rho: float = -0.7
    v0: float = 0.04
    s0: float = 100.0

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / sigma^2; values below 1 violate the Feller condition."""
        return 2.0 * self.kappa * self.theta / self.sigma ** 2


PAPER_HESTON = HestonParams()


def cir_exact_step(v: torch.Tensor, p: HestonParams, dt: float) -> torch.Tensor:
    """One exact transition of the CIR process.

    V_{t+dt} | V_t = v  ~  c * chi'^2_d(lambda),  with
        c = sigma^2 (1 - e^{-kappa dt}) / (4 kappa),  d = 4 kappa theta / sigma^2,
        lambda = v e^{-kappa dt} / c.
    A non-central chi-square with d degrees of freedom is a Poisson(lambda/2) mixture of central
    chi-squares with d + 2N degrees of freedom, and chi^2_k = 2 * Gamma(k/2, 1).  This works for
    any d > 0, including the paper's d = 0.04.
    """
    e = math.exp(-p.kappa * dt)
    c = p.sigma ** 2 * (1.0 - e) / (4.0 * p.kappa)
    d = 4.0 * p.kappa * p.theta / p.sigma ** 2
    lam = v.clamp_min(0.0) * e / c
    n = torch.poisson(lam / 2.0)
    shape = n + d / 2.0
    g = torch.distributions.Gamma(shape, torch.ones_like(shape)).sample()
    return 2.0 * c * g


def cir_conditional_moments(v: torch.Tensor, p: HestonParams, dt: float):
    """Exact conditional mean and variance of V_{t+dt} given V_t = v (for tests)."""
    e = math.exp(-p.kappa * dt)
    mean = v * e + p.theta * (1.0 - e)
    var = v * (p.sigma ** 2 / p.kappa) * e * (1.0 - e) + p.theta * (p.sigma ** 2 / (2.0 * p.kappa)) * (1.0 - e) ** 2
    return mean, var


@torch.no_grad()
def simulate_heston(
    p: HestonParams,
    n_paths: int,
    n_steps: int,
    dt: float,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    int_rule: str = "left",
) -> dict[str, torch.Tensor]:
    """Simulate Heston paths.

    Returns a dict with
        S  : [n_paths, n_steps+1] stock price
        V  : [n_paths, n_steps+1] instantaneous variance
        IV : [n_paths, n_steps+1] running integrated variance sum_j V_j dt (left point)
    """
    S = torch.empty(n_paths, n_steps + 1, device=device, dtype=dtype)
    V = torch.empty_like(S)
    IV = torch.empty_like(S)
    S[:, 0] = p.s0
    V[:, 0] = p.v0
    IV[:, 0] = 0.0
    log_s = torch.full((n_paths,), math.log(p.s0), device=device, dtype=dtype)
    v = torch.full((n_paths,), p.v0, device=device, dtype=dtype)
    sq = math.sqrt(1.0 - p.rho ** 2)
    for k in range(n_steps):
        v_next = cir_exact_step(v, p, dt)
        if int_rule == "left":
            int_v = v * dt
        elif int_rule == "trapezoid":
            int_v = 0.5 * (v + v_next) * dt
        else:
            raise ValueError(int_rule)
        # Broadie-Kaya identity: int sqrt(V) dW = (V_{t+dt} - V_t - kappa theta dt + kappa int V ds) / sigma
        int_sqrt_v_dw = (v_next - v - p.kappa * p.theta * dt + p.kappa * int_v) / p.sigma
        z = torch.randn(n_paths, device=device, dtype=dtype)
        log_s = log_s - 0.5 * int_v + p.rho * int_sqrt_v_dw + sq * torch.sqrt(int_v.clamp_min(0.0)) * z
        v = v_next
        S[:, k + 1] = torch.exp(log_s)
        V[:, k + 1] = v
        IV[:, k + 1] = IV[:, k] + int_v
    return {"S": S, "V": V, "IV": IV}


@torch.no_grad()
def simulate_gbm(
    s0: float, sigma: float, n_paths: int, n_steps: int, dt: float,
    device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32, drift: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Black-Scholes world (used for the paper's Figure 10 and for classical baselines)."""
    z = torch.randn(n_paths, n_steps, device=device, dtype=dtype)
    inc = (drift - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * z
    log_s = math.log(s0) + torch.cumsum(inc, dim=1)
    S = torch.cat([torch.full((n_paths, 1), s0, device=device, dtype=dtype), torch.exp(log_s)], dim=1)
    V = torch.full_like(S, sigma ** 2)
    IV = torch.arange(n_steps + 1, device=device, dtype=dtype).unsqueeze(0).expand(n_paths, -1) * (sigma ** 2 * dt)
    return {"S": S, "V": V, "IV": IV.clone()}
