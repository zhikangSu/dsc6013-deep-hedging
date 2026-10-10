"""No-Transaction Band Network (Imaki, Imajo, Ito, Minami, Nakagawa 2021).

Instead of outputting the position directly, each step's network outputs the two half-widths of
a band around a reference delta (here the Black-Scholes delta computed from the current
instantaneous vol):

    lower_k = delta_ref_k - softplus(a_k),   upper_k = delta_ref_k + softplus(b_k)
    delta_k = clamp(delta_{k-1}, lower_k, upper_k)

The network never sees delta_{k-1}, which removes the action-dependence that makes the plain
semi-recurrent policy harder to train, while the clamp gives the "do nothing inside the band"
structure of Whalley-Wilmott for free.  Only the first hedging instrument (the stock) is banded;
any further instruments are not used by this hedger.
"""
from __future__ import annotations

import torch
from torch import nn

from deephedge.hedgers.deep import StepNet


class NTBHedger(nn.Module):
    def __init__(self, n_steps: int, d: int, n_features: int, hidden: int | None = None):
        super().__init__()
        self.n_steps, self.d = n_steps, d
        hidden = hidden or n_features + 15
        self.nets = nn.ModuleList([StepNet(n_features + 1, hidden, 2) for _ in range(n_steps)])
        self.use_prev = False

    def forward(self, features: torch.Tensor, prices: torch.Tensor, delta_ref: torch.Tensor | None = None):
        """features [N, n, F]; prices [N, n+1, d]; delta_ref [N, n] reference delta -> deltas [N, n, d]."""
        if delta_ref is None:
            raise ValueError("NTBHedger needs a reference delta per step")
        N = features.shape[0]
        pos = torch.zeros(N, device=features.device, dtype=features.dtype)
        out = []
        for k in range(self.n_steps):
            x = torch.cat([features[:, k], delta_ref[:, k:k + 1]], dim=1)
            ab = torch.nn.functional.softplus(self.nets[k](x))
            lo = delta_ref[:, k] - ab[:, 0]
            hi = delta_ref[:, k] + ab[:, 1]
            pos = torch.minimum(torch.maximum(pos, lo), hi)
            full = torch.zeros(N, self.d, device=features.device, dtype=features.dtype)
            full[:, 0] = pos
            out.append(full)
        return torch.stack(out, dim=1)
