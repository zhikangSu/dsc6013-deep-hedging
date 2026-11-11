"""Shared-weight hedging policies for variable-length (real-data) episodes.

Real Bitcoin episodes have 4-24 hourly steps, so instead of one network per step (paper
Section 5.1) we use one network applied at every step with time-to-maturity among its inputs
(the paper's Remark 5 variant).  Three policies share this interface:

    deltas = policy(features, mask, delta_ref)        # [N, T] positions in units of the underlying

* FeedForwardHedger(use_prev=False): Kumar (2026) specification - the position is a function of
  the current features only, so it cannot "hold" a position.
* FeedForwardHedger(use_prev=True): Buehler et al. semi-recurrent policy - the previous position
  is an input.
* BandHedger: no-transaction band around the reference (Black-Scholes) delta, band half-widths
  produced by the network (Imaki et al. 2021).
"""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_out: int, n_layers: int = 2):
        super().__init__()
        layers = []
        d = n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FeedForwardHedger(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, use_prev: bool = True, out_scale: float = 1.5):
        super().__init__()
        self.use_prev = use_prev
        self.out_scale = out_scale
        self.net = MLP(n_features + (1 if use_prev else 0), hidden, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, delta_ref: torch.Tensor | None = None):
        N, T, _ = features.shape
        pos = torch.zeros(N, device=features.device, dtype=features.dtype)
        out = []
        for k in range(T):
            x = features[:, k]
            if self.use_prev:
                x = torch.cat([x, pos.unsqueeze(1)], dim=1)
            new = self.out_scale * torch.tanh(self.net(x)).squeeze(1)
            pos = torch.where(mask[:, k], new, pos)
            out.append(pos)
        return torch.stack(out, dim=1)


class BandHedger(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.use_prev = False
        self.net = MLP(n_features, hidden, 2)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, delta_ref: torch.Tensor | None = None):
        if delta_ref is None:
            raise ValueError("BandHedger needs delta_ref [N, T]")
        N, T, _ = features.shape
        pos = torch.zeros(N, device=features.device, dtype=features.dtype)
        out = []
        for k in range(T):
            ab = torch.nn.functional.softplus(self.net(features[:, k]))
            lo = delta_ref[:, k] - ab[:, 0]
            hi = delta_ref[:, k] + ab[:, 1]
            new = torch.minimum(torch.maximum(pos, lo), hi)
            pos = torch.where(mask[:, k], new, pos)
            out.append(pos)
        return torch.stack(out, dim=1)


class LookbackHedger(nn.Module):
    """Feed-forward policy on the features of the last `lookback` steps (Kumar 2026 uses 4); the first
    steps are padded with the first observation.  No previous-position input."""

    def __init__(self, n_features: int, hidden: int = 32, lookback: int = 4, out_scale: float = 1.5):
        super().__init__()
        self.use_prev, self.lookback, self.out_scale = False, lookback, out_scale
        self.net = MLP(n_features * lookback, hidden, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, delta_ref: torch.Tensor | None = None):
        N, T, F = features.shape
        x = torch.cat([features[:, :1].expand(N, self.lookback - 1, F), features], dim=1)
        windows = torch.cat([x[:, i:i + T] for i in range(self.lookback)], dim=-1)      # oldest step first
        pos = self.out_scale * torch.tanh(self.net(windows)).squeeze(-1)
        return torch.where(mask, pos, torch.zeros_like(pos))


class LSTMHedger(nn.Module):
    """One-layer LSTM over the episode (Kumar 2026 uses 32 units); the recurrent state can carry
    information about past features and, implicitly, past positions."""

    def __init__(self, n_features: int, hidden: int = 32, out_scale: float = 1.5):
        super().__init__()
        self.use_prev, self.out_scale = False, out_scale
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, delta_ref: torch.Tensor | None = None):
        h, _ = self.lstm(features)
        pos = self.out_scale * torch.tanh(self.head(h)).squeeze(-1)
        return torch.where(mask, pos, torch.zeros_like(pos))


def make_hedger(kind: str, n_features: int, hidden: int = 32) -> nn.Module:
    if kind == "ffn_noprev":
        return FeedForwardHedger(n_features, hidden, use_prev=False)
    if kind == "ffn_prev":
        return FeedForwardHedger(n_features, hidden, use_prev=True)
    if kind == "band":
        return BandHedger(n_features, hidden)
    if kind == "ffn_lb4":
        return LookbackHedger(n_features, hidden, lookback=4)
    if kind == "lstm":
        return LSTMHedger(n_features, hidden)
    raise ValueError(kind)


def episode_pnl(deltas: torch.Tensor, S: torch.Tensor, V: torch.Tensor, mask: torch.Tensor, cost_eps: float,
                liquidate: bool = True):
    """P&L in USD of a short option hedged with the underlying over a padded episode.

    deltas [N, T]  position held from step k to k+1 (set at step k)
    S      [N, T]  underlying price at each step, V [N, T] option value (USD) at each step
    mask   [N, T]  True for valid steps; the episode ends at the last valid step T_e
    pnl = -(V_{T_e} - V_0) + sum_{k<T_e} delta_k (S_{k+1} - S_k) - eps * sum_k |delta_k - delta_{k-1}| S_k
          - eps * |delta_{T_e-1}| S_{T_e}  (liquidation, if liquidate)
    Returns pnl, cost, n_trades, turnover  (all [N]).
    """
    N, T = deltas.shape
    valid_next = mask[:, 1:] & mask[:, :-1]                       # step k -> k+1 both valid
    deltas = torch.where(mask, deltas, torch.zeros_like(deltas))
    dS = torch.where(valid_next, S[:, 1:] - S[:, :-1], torch.zeros_like(S[:, 1:]))
    gains = (deltas[:, :-1] * dS).sum(dim=1)
    last_idx = mask.sum(dim=1).clamp_min(1) - 1                   # index of last valid step
    V_end = V.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    S_end = S.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    d_prev = torch.cat([torch.zeros_like(deltas[:, :1]), deltas[:, :-1]], dim=1)
    trades = torch.where(mask, deltas - d_prev, torch.zeros_like(deltas))
    # no new trade at the last step (position is liquidated instead)
    last_mask = torch.zeros_like(mask)
    last_mask.scatter_(1, last_idx.unsqueeze(1), True)
    trades = torch.where(last_mask, torch.zeros_like(trades), trades)
    cost = cost_eps * (trades.abs() * torch.where(mask, S, torch.zeros_like(S))).sum(dim=1)
    n_trades = (trades.abs() > 1e-6).sum(dim=1).to(deltas.dtype)
    turnover = trades.abs().sum(dim=1)
    if liquidate:
        prev_last = last_idx - 1
        d_last = deltas.gather(1, prev_last.clamp_min(0).unsqueeze(1)).squeeze(1)
        cost = cost + cost_eps * d_last.abs() * S_end
        n_trades = n_trades + (d_last.abs() > 1e-6).to(deltas.dtype)
        turnover = turnover + d_last.abs()
    pnl = -(V_end - V[:, 0]) + gains - cost
    return pnl, cost, n_trades, turnover
