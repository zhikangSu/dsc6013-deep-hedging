"""The deep hedging policy of Buehler et al. (2019), Section 4.2 / 5.1.

delta_k = F^{theta_k}(I_k, delta_{k-1})  for k = 0..n-1, with one small feed-forward network per
time step ("semi-recurrent").  Network: L = 3 layers, N0 = 2d inputs (d market features and the
d previous positions), N1 = N2 = d + 15 hidden units, N3 = d outputs, ReLU, batch normalisation
before each activation.  Setting use_prev=False removes the previous position from the input;
this is the "simple" network the paper compares against in Figure 5 and, as it happens, the
specification used by Kumar (2026) on Bitcoin options.
"""
from __future__ import annotations

import torch
from torch import nn


class StepNet(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_out: int):
        super().__init__()
        self.l1 = nn.Linear(n_in, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.l3 = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn1(self.l1(x)))
        h = torch.relu(self.bn2(self.l2(h)))
        return self.l3(h)


class DeepHedger(nn.Module):
    def __init__(self, n_steps: int, d: int, n_features: int, hidden: int | None = None, use_prev: bool = True):
        super().__init__()
        self.n_steps, self.d, self.use_prev = n_steps, d, use_prev
        hidden = hidden or d + 15
        n_in = n_features + (d if use_prev else 0)
        self.nets = nn.ModuleList([StepNet(n_in, hidden, d) for _ in range(n_steps)])

    def forward(self, features: torch.Tensor, prices: torch.Tensor):
        """features [N, n_steps, F]; prices [N, n_steps+1, d]  ->  deltas [N, n_steps, d]."""
        N = features.shape[0]
        delta_prev = torch.zeros(N, self.d, device=features.device, dtype=features.dtype)
        out = []
        for k in range(self.n_steps):
            x = features[:, k]
            if self.use_prev:
                x = torch.cat([x, delta_prev], dim=1)
            delta = self.nets[k](x)
            out.append(delta)
            delta_prev = delta
        return torch.stack(out, dim=1)


def pnl_from_deltas(deltas: torch.Tensor, prices: torch.Tensor, payoff: torch.Tensor, cost_eps: float):
    """Terminal P&L of a short position in Z hedged with positions `deltas` (paper eq. (1), (34)).

    pnl = -Z + sum_k delta_k . (S_{k+1} - S_k) - sum_k eps * sum_i |delta_k^i - delta_{k-1}^i| S_k^i
    with delta_{-1} = 0; the forced liquidation at maturity is free (paper Section 2.3: "In our numerical examples we have
    assumed zero transaction costs at maturity").
    Returns pnl [N], cost [N], turnover [N] (sum of |trade| in units of the first instrument), n_trades [N].
    """
    d_prev = torch.cat([torch.zeros_like(deltas[:, :1]), deltas[:, :-1]], dim=1)
    trades = deltas - d_prev                                  # [N, n, d]
    gains = (deltas * (prices[:, 1:] - prices[:, :-1])).sum(dim=(1, 2))
    cost = cost_eps * (trades.abs() * prices[:, :-1]).sum(dim=(1, 2))
    turnover = trades[..., 0].abs().sum(dim=1)
    n_trades = (trades[..., 0].abs() > 1e-4).sum(dim=1).to(deltas.dtype)
    pnl = -payoff + gains - cost
    return pnl, cost, turnover, n_trades
