"""Hedging episodes from hourly Deribit snapshots, following Kumar (2026, arXiv:2608.29025).

Episode definition
------------------
One episode = one option contract on one Tardis snapshot day, followed hourly from its first hourly
snapshot with a valid two-sided quote to the last snapshot of the first uninterrupted run of such quotes
(a step without a two-sided quote ends the episode at the previous step).  Episodes shorter than
``min_steps`` (4) hourly steps are dropped and at most ``max_steps`` (24) steps are kept.  Entry
filters at step 0: 0.5 <= moneyness <= 2.0, 1 day <= time to maturity <= 180 days and 5% <= mark IV
<= 300%.  Kumar additionally drops quotes whose relative bid-ask spread exceeds 50% of the mid (a
tick-size artefact of very low-priced contracts); that filter is available as ``max_rel_spread`` but
off by default, the per-step relative spread is stored so it can be applied downstream.

Units: Deribit inverse options are quoted in BTC per option, so the USD option value is
``mid_btc * underlying_price`` (``option_value_usd``; ``option_value_mark_usd`` uses the mark price).
Features per step: moneyness = S / K, ttm in years (365 days), iv = mark_iv / 100 capped at 3.0,
the Black-Scholes delta with r = 0 and a call indicator (``type == 'call'``).

The second half of the module holds the episode-level P&L accounting (short option hedged with the
underlying, proportional costs) used by every strategy evaluated on real data, so that classical rules
and trained networks share one definition of P&L, cost and trade count.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import ndtr

YEAR_DAYS = 365.0
MAX_STEPS = 24
MIN_STEPS = 4

EPISODE_COLUMNS = [
    "episode_id", "day", "symbol", "type", "strike", "step", "ts_hour", "underlying_price",
    "option_value_usd", "option_value_mark_usd", "iv", "ttm", "moneyness", "bs_delta", "deribit_delta",
    # extras (not in the minimal spec, kept for diagnostics / downstream filters)
    "bid_price_btc", "ask_price_btc", "rel_spread", "mark_iv", "expiration",
]


# --------------------------------------------------------------------------------------------------
# Black-Scholes in numpy (r = 0)
# --------------------------------------------------------------------------------------------------
def _d1(S, K, sigma, tau):
    S, K, sigma, tau = (np.asarray(x, dtype=np.float64) for x in (S, K, sigma, tau))
    sig_sqrt = np.maximum(sigma * np.sqrt(np.maximum(tau, 0.0)), 1e-12)
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * np.maximum(tau, 0.0)) / sig_sqrt
    return d1, sig_sqrt


def bs_delta_np(S, K, sigma, tau, is_call) -> np.ndarray:
    """Black-Scholes delta, r = 0.  ``is_call`` is a bool array (True = call)."""
    d1, _ = _d1(S, K, sigma, tau)
    nd1 = ndtr(d1)
    return np.where(np.asarray(is_call, dtype=bool), nd1, nd1 - 1.0)


def bs_gamma_np(S, K, sigma, tau) -> np.ndarray:
    """Black-Scholes gamma d^2 V / dS^2 (per USD^2 when S, K are in USD), r = 0."""
    d1, sig_sqrt = _d1(S, K, sigma, tau)
    pdf = np.exp(-0.5 * d1 ** 2) / math.sqrt(2.0 * math.pi)
    return pdf / (np.asarray(S, dtype=np.float64) * sig_sqrt)


def bs_price_np(S, K, sigma, tau, is_call) -> np.ndarray:
    d1, sig_sqrt = _d1(S, K, sigma, tau)
    d2 = d1 - sig_sqrt
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    call = S * ndtr(d1) - K * ndtr(d2)
    return np.where(np.asarray(is_call, dtype=bool), call, call - S + K)


# --------------------------------------------------------------------------------------------------
# Episode construction
# --------------------------------------------------------------------------------------------------
def build_episodes(hourly: pd.DataFrame, day: str, *, min_steps: int = MIN_STEPS,
                   max_steps: int = MAX_STEPS, moneyness_range=(0.5, 2.0),
                   ttm_days_range=(1.0, 180.0), iv_pct_range=(5.0, 300.0), iv_cap: float = 3.0,
                   max_rel_spread: float | None = None) -> pd.DataFrame:
    """Turn one day's hourly snapshot table (see :mod:`deephedge.data.tardis`) into episodes.

    Returns a long frame with ``EPISODE_COLUMNS`` (one row per episode step), sorted by
    ``episode_id, step``.
    """
    if hourly is None or len(hourly) == 0:
        return _empty_episodes()
    df = hourly.sort_values(["symbol", "ts_hour"], kind="stable").reset_index(drop=True)
    day_start = pd.Timestamp(day, tz="UTC")
    ts_hour = pd.to_datetime(df["ts_hour"], utc=True)
    expiration = pd.to_datetime(df["expiration"], utc=True)
    hour_idx = ((ts_hour - day_start) / pd.Timedelta(hours=1)).round().astype(int)
    bid = df["bid_price_btc"].astype(float)
    ask = df["ask_price_btc"].astype(float)
    S = df["underlying_price"].astype(float)
    K = df["strike"].astype(float)
    mark_iv = df["mark_iv"].astype(float)
    ttm_days = (expiration - ts_hour) / pd.Timedelta(days=1)
    mid = 0.5 * (bid + ask)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_spread = (ask - bid) / mid

    # a usable step: two-sided, non-crossed quote plus the fields needed for the features
    valid = (bid.notna() & ask.notna() & (bid > 0) & (ask > 0) & (ask >= bid)
             & S.notna() & (S > 0) & K.notna() & (K > 0)
             & mark_iv.notna() & (mark_iv > 0) & (ttm_days > 0))
    if max_rel_spread is not None:
        valid &= rel_spread <= max_rel_spread

    sym = df["symbol"]
    started = valid.groupby(sym, sort=False).cummax()
    first_valid = started & ~started.groupby(sym, sort=False).shift(1, fill_value=False)
    gap = hour_idx.groupby(sym, sort=False).diff().ne(1)          # True on a symbol's first row too
    brk = started & (~valid | (gap & ~first_valid))
    broken = brk.groupby(sym, sort=False).cummax()
    keep = (started & ~broken).to_numpy()

    ep = df.loc[keep, ["symbol", "type", "strike", "ts_hour", "expiration", "underlying_price",
                       "bid_price_btc", "ask_price_btc", "mark_price_btc", "mark_iv", "delta"]].copy()
    ep["ttm_days"] = ttm_days[keep].to_numpy()
    ep["mid_btc"] = mid[keep].to_numpy()
    ep["rel_spread"] = rel_spread[keep].to_numpy()
    ep["step"] = ep.groupby("symbol", sort=False).cumcount()
    ep = ep[ep["step"] < max_steps]
    if ep.empty:
        return _empty_episodes()

    # entry filters (evaluated at step 0)
    first = ep[ep["step"] == 0]
    m0 = first["underlying_price"] / first["strike"]
    ok = ((m0 >= moneyness_range[0]) & (m0 <= moneyness_range[1])
          & (first["ttm_days"] >= ttm_days_range[0]) & (first["ttm_days"] <= ttm_days_range[1])
          & (first["mark_iv"] >= iv_pct_range[0]) & (first["mark_iv"] <= iv_pct_range[1]))
    ep = ep[ep["symbol"].isin(first.loc[ok, "symbol"])]
    n_steps = ep.groupby("symbol", sort=False)["step"].transform("size")
    ep = ep[n_steps >= min_steps]
    if ep.empty:
        return _empty_episodes()

    S = ep["underlying_price"].to_numpy(np.float64)
    K = ep["strike"].to_numpy(np.float64)
    iv = np.minimum(ep["mark_iv"].to_numpy(np.float64) / 100.0, iv_cap)
    ttm = ep["ttm_days"].to_numpy(np.float64) / YEAR_DAYS
    is_call = (ep["type"].astype(str).str.lower() == "call").to_numpy()
    out = pd.DataFrame({
        "episode_id": (day + "_" + ep["symbol"].astype(str)).to_numpy(),
        "day": day,
        "symbol": ep["symbol"].astype(str).to_numpy(),
        "type": ep["type"].astype(str).to_numpy(),
        "strike": K,
        "step": ep["step"].to_numpy(np.int64),
        "ts_hour": pd.to_datetime(ep["ts_hour"], utc=True).to_numpy(),
        "underlying_price": S,
        "option_value_usd": ep["mid_btc"].to_numpy(np.float64) * S,
        "option_value_mark_usd": ep["mark_price_btc"].to_numpy(np.float64) * S,
        "iv": iv,
        "ttm": ttm,
        "moneyness": S / K,
        "bs_delta": bs_delta_np(S, K, iv, ttm, is_call),
        "deribit_delta": ep["delta"].to_numpy(np.float64),
        "bid_price_btc": ep["bid_price_btc"].to_numpy(np.float64),
        "ask_price_btc": ep["ask_price_btc"].to_numpy(np.float64),
        "rel_spread": ep["rel_spread"].to_numpy(np.float64),
        "mark_iv": ep["mark_iv"].to_numpy(np.float64),
        "expiration": pd.to_datetime(ep["expiration"], utc=True).to_numpy(),
    })
    out["ts_hour"] = pd.to_datetime(out["ts_hour"], utc=True)
    out["expiration"] = pd.to_datetime(out["expiration"], utc=True)
    out = out.sort_values(["episode_id", "step"], kind="stable").reset_index(drop=True)
    return out[EPISODE_COLUMNS]


def _empty_episodes() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in EPISODE_COLUMNS})
    for c in ("episode_id", "day", "symbol", "type"):
        out[c] = pd.Series(dtype="object")
    out["step"] = pd.Series(dtype="int64")
    for c in ("ts_hour", "expiration"):
        out[c] = pd.Series(dtype="datetime64[ns, UTC]")
    return out[EPISODE_COLUMNS]


def summarize_episodes(ep: pd.DataFrame) -> dict:
    """Per-day summary numbers (used for summary.csv)."""
    if ep.empty:
        return {"n_episodes": 0, "n_episode_rows": 0, "mean_steps": float("nan"),
                "mean_underlying_price": float("nan")}
    n = ep.groupby("episode_id", sort=False).size()
    return {
        "n_episodes": int(len(n)),
        "n_episode_rows": int(len(ep)),
        "mean_steps": float(n.mean()),
        "mean_underlying_price": float(ep["underlying_price"].mean()),
    }


# --------------------------------------------------------------------------------------------------
# Episode P&L accounting (short option hedged with the underlying)
# --------------------------------------------------------------------------------------------------
def episodes_to_arrays(ep: pd.DataFrame, max_steps: int = MAX_STEPS) -> dict:
    """Long episode table -> padded ``[N, max_steps]`` arrays plus a boolean ``mask``.

    Row ``i`` of every array is one episode; ``mask[i, k]`` is True for its steps ``k < n_steps[i]``.
    """
    ep = ep.sort_values(["episode_id", "step"], kind="stable")
    codes, ids = pd.factorize(ep["episode_id"], sort=False)
    step = ep["step"].to_numpy(np.int64)
    if step.max(initial=-1) >= max_steps:
        raise ValueError(f"episode steps exceed max_steps={max_steps}")
    N, T = len(ids), max_steps
    mask = np.zeros((N, T), dtype=bool)
    mask[codes, step] = True
    n_steps = mask.sum(1)
    if not np.array_equal(mask.cumsum(1)[np.arange(N), n_steps - 1], n_steps) or \
            not np.all(mask[:, 0]):
        raise ValueError("episode steps must be contiguous and start at 0")

    def grid(col, fill=np.nan, dtype=np.float64):
        a = np.full((N, T), fill, dtype=dtype)
        a[codes, step] = ep[col].to_numpy(dtype)
        return a

    first = ep[~ep.duplicated("episode_id")]
    is_call_row = (ep["type"].astype(str).str.lower() == "call").to_numpy()
    is_call = np.zeros(N, dtype=bool)
    is_call[codes] = is_call_row
    out = {
        "episode_id": np.asarray(ids), "mask": mask, "n_steps": n_steps,
        "day": first["day"].to_numpy(), "symbol": first["symbol"].to_numpy(),
        "strike": first["strike"].to_numpy(np.float64), "is_call": is_call,
        "S": grid("underlying_price"), "V": grid("option_value_usd"),
        "bs_delta": grid("bs_delta"), "iv": grid("iv"), "ttm": grid("ttm"),
        "moneyness": grid("moneyness"),
    }
    for c in ("option_value_mark_usd", "deribit_delta", "rel_spread"):
        if c in ep.columns:
            out[c] = grid(c)
    return out


def episode_pnl(S: np.ndarray, V: np.ndarray, pos: np.ndarray, mask: np.ndarray,
                cost_rate: float = 0.0005, trade_tol: float = 1e-6) -> dict:
    """Terminal P&L of a SHORT option hedged with ``pos`` units of the underlying, per episode.

    ``S`` (USD), ``V`` (USD option value), ``pos`` (BTC per option) and ``mask`` are ``[N, T]``.
    ``pos[i, k]`` is the position held from step ``k`` to ``k + 1``; the position at the last step of
    each episode is forced to zero (liquidation).  With ``pos_{-1} = 0``,

        P&L = -(V_T - V_0) + sum_{k<T} pos_k (S_{k+1} - S_k) - sum_{k<=T} cost_rate |pos_k - pos_{k-1}| S_k,

    so the initial trade and the liquidation are both charged.  A trade is counted at every step with
    ``|pos_k - pos_{k-1}| > trade_tol``.
    """
    mask = np.asarray(mask, dtype=bool)
    N, T = mask.shape
    rows = np.arange(N)
    n = mask.sum(1)
    last = n - 1
    S = np.where(mask, np.asarray(S, dtype=np.float64), 0.0)
    V = np.where(mask, np.asarray(V, dtype=np.float64), 0.0)
    pos = np.where(mask, np.asarray(pos, dtype=np.float64), 0.0).copy()
    pos[rows, last] = 0.0                                   # liquidate at the final step
    held = mask.copy()
    held[rows, last] = False                                # interval k -> k+1 exists for k < last
    dS = np.zeros((N, T))
    dS[:, :-1] = S[:, 1:] - S[:, :-1]
    hedge = (pos * np.where(held, dS, 0.0)).sum(1)
    prev = np.zeros_like(pos)
    prev[:, 1:] = pos[:, :-1]
    dpos = np.where(mask, pos - prev, 0.0)
    cost = (cost_rate * np.abs(dpos) * S).sum(1)
    option = -(V[rows, last] - V[:, 0])
    return {
        "pnl": option + hedge - cost,
        "option_pnl": option,
        "hedge_pnl": hedge,
        "cost": cost,
        "turnover": np.abs(dpos).sum(1),
        "n_trades": (np.abs(dpos) > trade_tol).sum(1),
        "positions": pos,
    }


def delta_hedge_positions(target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rebalance to ``target`` (e.g. the BS delta) at every step."""
    return np.where(mask, np.nan_to_num(np.asarray(target, dtype=np.float64)), 0.0)


def band_positions(target: np.ndarray, half_width: np.ndarray, mask: np.ndarray,
                   pos0: float = 0.0) -> np.ndarray:
    """No-trade band around ``target``: hold while inside ``[target - H, target + H]``, otherwise move
    to the nearest band edge (Whalley-Wilmott rule; the initial trade from ``pos0`` also goes to the
    edge).  Positions after an episode's last step are irrelevant and set to 0."""
    target = np.nan_to_num(np.asarray(target, dtype=np.float64))
    half_width = np.nan_to_num(np.asarray(half_width, dtype=np.float64))
    mask = np.asarray(mask, dtype=bool)
    N, T = mask.shape
    pos = np.zeros((N, T))
    cur = np.full(N, float(pos0))
    for k in range(T):
        lo = target[:, k] - half_width[:, k]
        hi = target[:, k] + half_width[:, k]
        cur = np.where(mask[:, k], np.minimum(np.maximum(cur, lo), hi), cur)
        pos[:, k] = cur
    return np.where(mask, pos, 0.0)


def whalley_wilmott_half_width(S, gamma, lam: float, cost_rate: float = 0.0005,
                               dimensionless: bool = True) -> np.ndarray:
    """Half-width of the Whalley-Wilmott (1997) no-trade band.

    ``dimensionless=True`` (default): H = (3 k S^2 Γ^2 / (2 λ))^{1/3} as in Kumar (2026, eq. 4); S Γ is
    dimensionless, so λ is a pure number and λ ~ 60 gives bands of a few hundredths of a delta.
    ``dimensionless=False``: the literal H = (3 k S Γ^2 / (2 λ))^{1/3} of the original paper, in which λ
    is an absolute risk aversion in 1/USD; with λ = O(10) and S = O(10^4) USD this band is ~1e-3 wide
    and the strategy trades nearly every hour.
    """
    S = np.asarray(S, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    scale = S ** 2 if dimensionless else S
    x = 1.5 * cost_rate * scale * gamma ** 2 / lam
    return np.cbrt(np.nan_to_num(np.maximum(x, 0.0)))


def pnl_summary(res: dict, alpha: float = 0.95) -> dict:
    """Mean / std of P&L, CVaR (mean P&L of the worst (1 - alpha) share of episodes, reported in P&L
    units, i.e. negative), mean cost, mean turnover, mean number of trades and the episode count."""
    pnl = np.asarray(res["pnl"], dtype=np.float64)
    n = pnl.size
    k = max(1, int(math.ceil((1.0 - alpha) * n)))
    worst = np.sort(pnl)[:k]
    return {
        "n_episodes": int(n),
        "mean_pnl": float(pnl.mean()) if n else float("nan"),
        "std_pnl": float(pnl.std(ddof=1)) if n > 1 else float("nan"),
        f"cvar{int(round(alpha * 100))}_pnl": float(worst.mean()) if n else float("nan"),
        "mean_cost": float(np.mean(res["cost"])) if n else float("nan"),
        "mean_turnover": float(np.mean(res["turnover"])) if n else float("nan"),
        "mean_trades": float(np.mean(res["n_trades"])) if n else float("nan"),
    }
