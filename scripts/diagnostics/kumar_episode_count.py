"""How many test episodes do different construction rules give on Kumar's 16 test days?

Kumar (2026) reports 11,546 test episodes, a delta-hedge tail figure of 885 and a mean cost of 9.70 USD.  Our main
construction gives 8,064.  This script rebuilds the episodes of the 16 test days from the hourly snapshots
(data/hourly) under different rules and prints, for each, the number of episodes, the CVaR 95% of the hourly
delta hedge under our cost convention and under Kumar's, and the mean cost under Kumar's convention.

    python scripts/diagnostics/kumar_episode_count.py > results/W10_btc_checks/episode_count.txt
"""
import glob, numpy as np, pandas as pd, torch
from deephedge.data.episodes import build_episodes, EPISODE_COLUMNS, bs_delta_np, YEAR_DAYS
from deephedge.data.episodes_torch import frames_to_tensors
from deephedge.hedgers.shared import episode_pnl
INF = float("inf")
days = sorted(f.split("/")[-1][:10] for f in glob.glob("data/hourly/*.parquet") if "2023-09" <= f.split("/")[-1][:7] <= "2024-12")
H = {d: pd.read_parquet(f"data/hourly/{d}.parquet") for d in days}
print(len(days), "days", days[0], days[-1], "| hourly rows", sum(len(h) for h in H.values()))

def gaps_allowed(hourly, day, min_steps=4, max_steps=24, max_rel_spread=None, mny=(0, INF), ttm=(0, INF), ivr=(0, INF), iv_cap=3.0):
    """Every hourly snapshot of the day with a valid two-sided quote counts as a step; invalid snapshots are dropped, not a break."""
    df = hourly.sort_values(["symbol", "ts_hour"], kind="stable").reset_index(drop=True)
    ts = pd.to_datetime(df["ts_hour"], utc=True); exp = pd.to_datetime(df["expiration"], utc=True)
    bid, ask = df["bid_price_btc"].astype(float), df["ask_price_btc"].astype(float)
    S, K, miv = df["underlying_price"].astype(float), df["strike"].astype(float), df["mark_iv"].astype(float)
    td = (exp - ts) / pd.Timedelta(days=1); mid = 0.5 * (bid + ask); rs = (ask - bid) / mid
    valid = bid.notna() & ask.notna() & (bid > 0) & (ask > 0) & (ask >= bid) & (S > 0) & (K > 0) & (miv > 0) & (td > 0)
    if max_rel_spread is not None:
        valid &= rs <= max_rel_spread
    ep = df.loc[valid, ["symbol", "type", "strike", "ts_hour", "expiration", "underlying_price", "bid_price_btc", "ask_price_btc", "mark_price_btc", "mark_iv", "delta"]].copy()
    ep["ttm_days"] = td[valid].to_numpy(); ep["mid_btc"] = mid[valid].to_numpy(); ep["rel_spread"] = rs[valid].to_numpy()
    ep["step"] = ep.groupby("symbol", sort=False).cumcount(); ep = ep[ep["step"] < max_steps]
    first = ep[ep["step"] == 0]; m0 = first["underlying_price"] / first["strike"]
    ok = (m0 >= mny[0]) & (m0 <= mny[1]) & (first["ttm_days"] >= ttm[0]) & (first["ttm_days"] <= ttm[1]) & (first["mark_iv"] >= ivr[0]) & (first["mark_iv"] <= ivr[1])
    ep = ep[ep["symbol"].isin(first.loc[ok, "symbol"])]
    n = ep.groupby("symbol", sort=False)["step"].transform("size"); ep = ep[n >= min_steps]
    S_, K_ = ep["underlying_price"].to_numpy(float), ep["strike"].to_numpy(float)
    iv = np.minimum(ep["mark_iv"].to_numpy(float) / 100, iv_cap); t = ep["ttm_days"].to_numpy(float) / YEAR_DAYS
    call = (ep["type"].astype(str).str.lower() == "call").to_numpy()
    out = pd.DataFrame({"episode_id": (day + "_" + ep["symbol"].astype(str)).to_numpy(), "day": day, "symbol": ep["symbol"].astype(str).to_numpy(), "type": ep["type"].astype(str).to_numpy(),
                        "strike": K_, "step": ep["step"].to_numpy(np.int64), "ts_hour": pd.to_datetime(ep["ts_hour"], utc=True).to_numpy(), "underlying_price": S_,
                        "option_value_usd": ep["mid_btc"].to_numpy(float) * S_, "option_value_mark_usd": ep["mark_price_btc"].to_numpy(float) * S_, "iv": iv, "ttm": t, "moneyness": S_ / K_,
                        "bs_delta": bs_delta_np(S_, K_, iv, t, call), "deribit_delta": ep["delta"].to_numpy(float), "bid_price_btc": ep["bid_price_btc"].to_numpy(float),
                        "ask_price_btc": ep["ask_price_btc"].to_numpy(float), "rel_spread": ep["rel_spread"].to_numpy(float), "mark_iv": ep["mark_iv"].to_numpy(float),
                        "expiration": pd.to_datetime(ep["expiration"], utc=True).to_numpy()})
    return out[EPISODE_COLUMNS]

def metrics(frames, spread=None, mode="truncate"):
    df = pd.concat(frames, ignore_index=True)
    if len(df) == 0: return 0, float("nan"), float("nan"), float("nan")
    d = frames_to_tensors(df, max_rel_spread=spread, spread_mode=mode)
    ref = torch.where(d["mask"], d["feat"][..., 3], torch.zeros_like(d["feat"][..., 3]))
    out = []
    for cost, liq in ((0.0005, True), (0.00025, False)):
        pnl, c, _, _ = episode_pnl(ref, d["S"], d["V"], d["mask"], cost, liquidate=liq)
        p = pnl.double().numpy(); k = max(1, int(round(0.05 * len(p))))
        out += [-np.sort(p)[:k].mean(), c.double().mean().item()]
    return d["feat"].shape[0], out[0], out[2], out[3]

def row(name, frames, spread=None, mode="truncate"):
    n, cv_ours, cv_k, cost_k = metrics(frames, spread, mode)
    print(f"{name:78s} episodes {n:6d} | delta CVaR95: our cost {cv_ours:7.1f}, Kumar's cost {cv_k:7.1f} | mean cost (Kumar) {cost_k:6.2f}")

print("Kumar reports: 11,546 episodes; delta hedge tail 885 (sign reversed in his table); mean cost 9.70\n")
ours = [build_episodes(H[d], d) for d in days]
row("ours: entry filters, first uninterrupted run, no spread cap", ours)
row("ours + spread cap 50%, truncate (main results)", ours, 0.5, "truncate")
row("ours + spread cap 50%, drop", ours, 0.5, "drop")
nof = [build_episodes(H[d], d, moneyness_range=(0, INF), ttm_days_range=(0, INF), iv_pct_range=(0, INF)) for d in days]
row("no entry filters, first uninterrupted run, no cap", nof)
row("no entry filters, first uninterrupted run, cap 50% truncate", nof, 0.5, "truncate")
row("no entry filters, first uninterrupted run, cap 50% drop", nof, 0.5, "drop")
for lab, kw in (("no moneyness filter only", dict(moneyness_range=(0, INF))), ("no maturity filter only", dict(ttm_days_range=(0, INF))), ("no IV filter only", dict(iv_pct_range=(0, INF))),
                ("maturity >= 0 (same-day expiries allowed), <= 180 d", dict(ttm_days_range=(0, 180.0))), ("maturity >= 1 d, no upper limit", dict(ttm_days_range=(1.0, INF)))):
    row("ours but " + lab + ", no cap", [build_episodes(H[d], d, **kw) for d in days])
g = [gaps_allowed(H[d], d) for d in days]
row("gaps allowed, no entry filters, no cap", g)
g5 = [gaps_allowed(H[d], d, max_rel_spread=0.5) for d in days]
row("gaps allowed, no entry filters, quotes above 50% spread dropped", g5)
g5f = [gaps_allowed(H[d], d, max_rel_spread=0.5, mny=(0.5, 2.0), ttm=(1, 180), ivr=(5, 300)) for d in days]
row("gaps allowed, our entry filters, quotes above 50% spread dropped", g5f)
for ms in (2, 3, 5):
    row(f"gaps allowed, no entry filters, 50% dropped, min steps {ms}", [gaps_allowed(H[d], d, max_rel_spread=0.5, min_steps=ms) for d in days])
