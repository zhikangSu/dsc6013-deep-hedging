"""Convex risk measures used as training objectives (paper Section 3, OCE form of eq. (6)).

All functions take the terminal P&L X (profit positive) and return the risk rho(X), a number
to be minimised.  Losses are L = -X.
"""
from __future__ import annotations

import torch


def cvar_oce(pnl: torch.Tensor, alpha: float, w: torch.Tensor) -> torch.Tensor:
    """OCE form of expected shortfall: rho = w + E[(-X - w)^+] / (1 - alpha).

    Minimising jointly over the network parameters and the scalar w gives the CVaR of the loss
    (paper Example 3, eq. (28)); the minimising w is the VaR.
    """
    loss = -pnl
    return w + torch.relu(loss - w).mean() / (1.0 - alpha)


def empirical_cvar(pnl: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact empirical expected shortfall of the loss -X at level alpha (mean of the worst 1-alpha)."""
    loss = -pnl
    n = loss.numel()
    k = max(1, int(round((1.0 - alpha) * n)))
    worst, _ = torch.topk(loss, k)
    return worst.mean()


def entropic(pnl: torch.Tensor, lam: float) -> torch.Tensor:
    """Entropic risk rho(X) = (1/lam) log E[exp(-lam X)] (paper Lemma 3.4), computed stably."""
    n = pnl.numel()
    return (torch.logsumexp(-lam * pnl, dim=0) - torch.log(torch.tensor(float(n), device=pnl.device))) / lam


def quadratic(pnl: torch.Tensor, p0: float = 0.0) -> torch.Tensor:
    """Mean-squared hedging error for a given exogenous price p0 (paper eq. (4))."""
    return ((pnl + p0) ** 2).mean()


def mean_variance(pnl: torch.Tensor, lam: float) -> torch.Tensor:
    return -pnl.mean() + lam * pnl.var()
