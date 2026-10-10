"""Evaluation metrics shared by every strategy."""
from __future__ import annotations

import torch

from deephedge.risk.measures import empirical_cvar, entropic


def summarize_pnl(pnl: torch.Tensor, cost: torch.Tensor, turnover: torch.Tensor, n_trades: torch.Tensor,
                  alphas=(0.5, 0.95, 0.99), entropic_lam: float | None = 1.0) -> dict:
    pnl = pnl.detach().double()
    out = {
        "n": int(pnl.numel()),
        "mean_pnl": pnl.mean().item(),
        "std_pnl": pnl.std().item(),
        "mean_loss": (-pnl).mean().item(),
        "mean_cost": cost.double().mean().item(),
        "mean_turnover": turnover.double().mean().item(),
        "mean_n_trades": n_trades.double().mean().item(),
        "q01": pnl.quantile(0.01).item(),
        "q05": pnl.quantile(0.05).item(),
        "q50": pnl.quantile(0.50).item(),
        "q95": pnl.quantile(0.95).item(),
    }
    for a in alphas:
        out[f"cvar_{a}"] = empirical_cvar(pnl, a).item()
    if entropic_lam is not None:
        out[f"entropic_{entropic_lam}"] = entropic(pnl, entropic_lam).item()
    return out


def risk_value(pnl: torch.Tensor, loss_cfg: dict) -> float:
    """The risk measure of the training objective, evaluated empirically (this is the price p_0)."""
    t = loss_cfg["type"]
    if t == "cvar":
        return empirical_cvar(pnl.double(), loss_cfg["alpha"]).item()
    if t == "entropic":
        return entropic(pnl.double(), loss_cfg["lam"]).item()
    if t == "quadratic":
        return ((pnl.double() + loss_cfg.get("p0", 0.0)) ** 2).mean().item()
    raise ValueError(t)


def bootstrap_ci(values: torch.Tensor, stat, n_boot: int = 500, seed: int = 0, groups: torch.Tensor | None = None):
    """Bootstrap CI of a statistic; if `groups` is given, resample whole groups (cluster bootstrap)."""
    g = torch.Generator().manual_seed(seed)
    values = values.detach().cpu().double()
    stats = []
    if groups is None:
        n = values.numel()
        for _ in range(n_boot):
            idx = torch.randint(0, n, (n,), generator=g)
            stats.append(stat(values[idx]))
    else:
        groups = groups.cpu()
        uniq = groups.unique()
        members = [torch.nonzero(groups == u, as_tuple=True)[0] for u in uniq]
        m = len(members)
        for _ in range(n_boot):
            pick = torch.randint(0, m, (m,), generator=g)
            idx = torch.cat([members[i] for i in pick.tolist()])
            stats.append(stat(values[idx]))
    stats = torch.tensor(stats)
    return stats.quantile(0.025).item(), stats.quantile(0.975).item()
