"""Terminal payoffs Z of the liability being hedged (short position: the hedger pays Z)."""
from __future__ import annotations

import torch


def call_payoff(S_T: torch.Tensor, K: float = 100.0) -> torch.Tensor:
    return (S_T - K).clamp_min(0.0)


def put_payoff(S_T: torch.Tensor, K: float = 100.0) -> torch.Tensor:
    return (K - S_T).clamp_min(0.0)


def call_spread_payoff(S_T: torch.Tensor, K1: float = 100.0, K2: float = 101.0) -> torch.Tensor:
    return (S_T - K1).clamp_min(0.0) - (S_T - K2).clamp_min(0.0)


PAYOFFS = {"call": call_payoff, "put": put_payoff, "call_spread": call_spread_payoff}
