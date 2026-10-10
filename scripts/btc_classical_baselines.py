#!/usr/bin/env python
"""Rule-based hedgers on the real BTC option episodes (setting of Kumar 2026, arXiv:2608.29025).

A SHORT option is hedged hourly with the underlying under a proportional cost
``cost_rate * |Δposition| * S`` (5 bps by default; the initial trade and the final liquidation are
charged).  Strategies:

  bs_delta        rebalance to the Black-Scholes delta (contract's own mark IV, r = 0) every hour
  ww_lam{λ}       Whalley-Wilmott no-trade band around the BS delta with half-width
                  H = (1.5 k S^2 Γ^2 / λ)^(1/3)  (Kumar eq. 4; S Γ is dimensionless), λ in {1,5,20,60,200}
  ww_usd_lam{λ}   same band with the literal H = (1.5 k S Γ^2 / λ)^(1/3) (λ in 1/USD) -- diagnostic only
  no_hedge        hold to the end

Two configurations are reported: ``spec`` (all episodes, 5 bps per trade) and ``kumar_like``
(episodes truncated at the first step whose relative bid-ask spread exceeds 50%, episodes shorter than
4 steps dropped, 2.5 bps per trade = half of Kumar's 5 bps round trip, band computed with k = 5 bps),
which is the closest reproduction of the paper's Table 1 setting.

Usage (bendi):  cd ~/dh/repo && ~/dh/.venv/bin/python scripts/btc_classical_baselines.py
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deephedge.data.episodes import (  # noqa: E402
    MAX_STEPS, MIN_STEPS, band_positions, bs_gamma_np, delta_hedge_positions, episode_pnl,
    episodes_to_arrays, pnl_summary, whalley_wilmott_half_width,
)

RESULT_COLUMNS = ["config", "strategy", "n_episodes", "mean_pnl", "std_pnl", "cvar95_pnl", "mean_cost",
                  "mean_turnover", "mean_trades", "mean_steps", "cost_rate", "n_days"]


def load_episodes(episodes_dir: str, start: str | None, end: str | None) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(glob.glob(os.path.join(os.path.expanduser(episodes_dir), "????-??-??.parquet")))
    days = []
    frames = []
    for f in files:
        day = Path(f).stem
        if (start and day < start) or (end and day > end):
            continue
        df = pd.read_parquet(f)
        if len(df):
            frames.append(df)
            days.append(day)
    if not frames:
        raise SystemExit(f"no episode parquet files in {episodes_dir} (start={start}, end={end})")
    return pd.concat(frames, ignore_index=True), days


def truncate_at_spread(arrs: dict, max_rel_spread: float, min_steps: int = MIN_STEPS) -> dict:
    """Kumar's relative-spread filter applied to episodes: end an episode at the step before the first
    step whose spread exceeds ``max_rel_spread`` and drop episodes shorter than ``min_steps``."""
    ok = np.where(arrs["mask"], np.nan_to_num(arrs["rel_spread"], nan=np.inf) <= max_rel_spread, False)
    mask = np.cumprod(ok, axis=1).astype(bool)
    keep = mask.sum(1) >= min_steps
    out = {}
    for k, v in arrs.items():
        v = np.asarray(v)
        out[k] = v[keep]
    out["mask"] = mask[keep]
    out["n_steps"] = out["mask"].sum(1)
    for k in ("S", "V", "bs_delta", "iv", "ttm", "moneyness", "option_value_mark_usd", "deribit_delta",
              "rel_spread"):
        if k in out:
            out[k] = np.where(out["mask"], out[k], np.nan)
    return out


def evaluate(arrs: dict, cost_rate: float, lams: list[float], band_cost_rate: float,
             value: str = "mid", literal_band: bool = True) -> tuple[list[dict], dict]:
    mask, S = arrs["mask"], arrs["S"]
    V = arrs["V"] if value == "mid" else arrs["option_value_mark_usd"]
    K = arrs["strike"][:, None]
    delta = arrs["bs_delta"]
    gamma = bs_gamma_np(np.where(mask, S, 1.0), K, np.where(mask, arrs["iv"], 1.0),
                        np.where(mask, arrs["ttm"], 1.0))
    gamma = np.where(mask, gamma, 0.0)
    strategies: dict[str, np.ndarray] = {"bs_delta": delta_hedge_positions(delta, mask)}
    for lam in lams:
        H = whalley_wilmott_half_width(S, gamma, lam, band_cost_rate, dimensionless=True)
        strategies[f"ww_lam{lam:g}"] = band_positions(delta, H, mask)
    if literal_band:
        for lam in lams:
            H = whalley_wilmott_half_width(S, gamma, lam, band_cost_rate, dimensionless=False)
            strategies[f"ww_usd_lam{lam:g}"] = band_positions(delta, H, mask)
    strategies["no_hedge"] = np.zeros_like(S)

    rows, per_episode = [], {}
    for name, pos in strategies.items():
        res = episode_pnl(S, V, pos, mask, cost_rate=cost_rate)
        row = {"strategy": name, **pnl_summary(res), "mean_steps": float(arrs["n_steps"].mean()),
               "cost_rate": cost_rate, "n_days": int(len(np.unique(arrs["day"])))}
        rows.append(row)
        per_episode[name] = res
    return rows, per_episode


def sanity_report(per_episode: dict) -> str:
    """Sign / unit check: the delta hedge must shrink the P&L dispersion of the unhedged short option
    and the hedge leg must be negatively correlated with the option leg."""
    bs, nh = per_episode["bs_delta"], per_episode["no_hedge"]
    corr = np.corrcoef(bs["option_pnl"], bs["hedge_pnl"])[0, 1]
    lines = [
        f"std(P&L) unhedged = {nh['pnl'].std():.2f} USD, BS-delta hedged = {bs['pnl'].std():.2f} USD "
        f"(ratio {bs['pnl'].std() / max(nh['pnl'].std(), 1e-9):.3f})",
        f"corr(option leg, hedge leg) under BS delta = {corr:.3f} (should be clearly negative)",
    ]
    ok = bs["pnl"].std() < nh["pnl"].std() and corr < 0
    lines.append("sign/unit check: " + ("OK" if ok else "FAILED -- inspect P&L sign conventions / units"))
    return "\n".join(lines)


def by_day_table(arrs: dict, per_episode: dict, config: str) -> pd.DataFrame:
    rows = []
    days = np.asarray(arrs["day"])
    for name, res in per_episode.items():
        for d in np.unique(days):
            m = days == d
            rows.append({"config": config, "strategy": name, "day": d, "n_episodes": int(m.sum()),
                         "mean_pnl": float(res["pnl"][m].mean()), "mean_cost": float(res["cost"][m].mean()),
                         "mean_trades": float(res["n_trades"][m].mean()),
                         "mean_underlying": float(np.nanmean(arrs["S"][m][:, 0]))})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes-dir", default="~/dh-data/episodes")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "W5_btc_classical"
                                         / "baselines.csv"))
    ap.add_argument("--start", default=None, help="first day (YYYY-MM-DD) to include")
    ap.add_argument("--end", default=None, help="last day (YYYY-MM-DD) to include")
    ap.add_argument("--cost-rate", type=float, default=0.0005, help="cost per trade as a fraction of |ΔBTC| * S")
    ap.add_argument("--lams", default="1,5,20,60,200")
    ap.add_argument("--value", choices=["mid", "mark"], default="mid", help="option value used for P&L")
    ap.add_argument("--max-rel-spread", type=float, default=0.5, help="spread cap of the kumar_like config")
    ap.add_argument("--by-day", action="store_true", help="also write baselines_by_day.csv")
    ap.add_argument("--no-literal-band", action="store_true", help="skip the ww_usd_* diagnostic rows")
    args = ap.parse_args(argv)
    lams = [float(x) for x in args.lams.split(",") if x]

    ep, days = load_episodes(args.episodes_dir, args.start, args.end)
    arrs = episodes_to_arrays(ep, MAX_STEPS)
    print(f"{len(days)} day(s) {days[0]} .. {days[-1]}: {len(arrs['episode_id'])} episodes, "
          f"{len(ep)} hourly steps, mean steps {arrs['n_steps'].mean():.2f}, "
          f"mean underlying {np.nanmean(arrs['S']):.0f} USD")

    all_rows, by_day = [], []
    # (1) the specification: every episode, cost_rate per trade, band with the same k
    rows, per_ep = evaluate(arrs, args.cost_rate, lams, args.cost_rate, args.value,
                            literal_band=not args.no_literal_band)
    all_rows += [{"config": "spec", **r} for r in rows]
    print("\n[spec] " + sanity_report(per_ep))
    if args.by_day:
        by_day.append(by_day_table(arrs, per_ep, "spec"))
    # (2) Kumar-like: relative spread <= 50% at every step, half the round-trip cost per trade
    arrs_k = truncate_at_spread(arrs, args.max_rel_spread)
    if len(arrs_k["episode_id"]):
        rows_k, per_ep_k = evaluate(arrs_k, args.cost_rate / 2, lams, args.cost_rate, args.value,
                                    literal_band=False)
        all_rows += [{"config": "kumar_like", **r} for r in rows_k]
        print(f"[kumar_like] {len(arrs_k['episode_id'])} episodes after the {args.max_rel_spread:.0%} "
              f"relative-spread cap; " + sanity_report(per_ep_k).replace("\n", "; "))
        if args.by_day:
            by_day.append(by_day_table(arrs_k, per_ep_k, "kumar_like"))

    table = pd.DataFrame(all_rows)[RESULT_COLUMNS]
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.4f")
    if by_day:
        pd.concat(by_day, ignore_index=True).to_csv(out.with_name("baselines_by_day.csv"), index=False,
                                                    float_format="%.4f")
    pd.set_option("display.width", 200)
    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
