"""Synthetic-data checks of the Tardis hourly-snapshot logic, the episode builder and the episode P&L
accounting (deephedge.data.tardis / deephedge.data.episodes)."""
import gzip

import numpy as np
import pandas as pd
import pytest

from deephedge.data.tardis import (HOUR_US, HOURLY_COLUMNS, TARDIS_HEADER, assemble_hourly, day_start_us,
                                   extract_day, hour_slot, reduce_batch)
from deephedge.data.episodes import (EPISODE_COLUMNS, band_positions, bs_delta_np, bs_gamma_np,
                                     build_episodes, delta_hedge_positions, episode_pnl,
                                     episodes_to_arrays, pnl_summary, whalley_wilmott_half_width)

DAY = "2024-01-01"
T0 = day_start_us(DAY)
EXP = T0 + 30 * 24 * HOUR_US + 8 * HOUR_US  # 31 Jan 08:00 UTC


def _row(symbol, ts_us, bid=0.01, ask=0.012, mark=0.011, iv=60.0, under=42000.0, strike=42000.0,
         typ="call", delta=0.5):
    fmt = lambda x: "" if x is None else repr(float(x))
    return {
        "exchange": "deribit", "symbol": symbol, "timestamp": str(ts_us), "local_timestamp": str(ts_us + 5),
        "type": typ, "strike_price": fmt(strike), "expiration": str(EXP), "open_interest": "10",
        "last_price": fmt(mark), "bid_price": fmt(bid), "bid_amount": "1", "bid_iv": fmt(iv),
        "ask_price": fmt(ask), "ask_amount": "1", "ask_iv": fmt(iv), "mark_price": fmt(mark),
        "mark_iv": fmt(iv), "underlying_index": "BTC-26JAN24", "underlying_price": fmt(under),
        "delta": fmt(delta), "gamma": "0.0001", "vega": "10", "theta": "-5", "rho": "0.1",
    }


def _write_csv_gz(path, rows):
    with gzip.open(path, "wt") as f:
        f.write(",".join(TARDIS_HEADER) + "\n")
        for r in rows:
            f.write(",".join(r[c] for c in TARDIS_HEADER) + "\n")


def test_hour_slot_boundaries():
    ts = np.array([T0, T0 + 1, T0 + HOUR_US - 1, T0 + HOUR_US, T0 + HOUR_US + 1, T0 + 23 * HOUR_US,
                   T0 + 23 * HOUR_US + 1, T0 - 10])
    assert hour_slot(ts, T0).tolist() == [0, 1, 1, 1, 2, 23, 24, 0]


def test_hourly_snapshot_logic(tmp_path):
    a = "BTC-26JAN24-42000-C"
    rows = [
        _row(a, T0 + 30 * 60_000_000, bid=0.010),                 # 00:30
        _row(a, T0 + 90 * 60_000_000, bid=0.020),                 # 01:30
        _row(a, T0 + 2 * HOUR_US - 1, bid=0.030),                 # 01:59:59.999999
        _row(a, T0 + 2 * HOUR_US, bid=0.040),                     # 02:00:00 exactly -> belongs to 02:00
        _row(a, T0 + 5 * HOUR_US + 600_000_000, bid=0.050),       # 05:10
        _row("BTC-26JAN24-50000-C", T0 + 23 * HOUR_US + 1, bid=0.001),  # after 23:00 -> no boundary
        _row("BTC-26JAN24-40000-P", T0, bid=0.070, typ="put"),    # exactly midnight -> 00:00 onwards
        _row("ETH-26JAN24-2500-C", T0 + HOUR_US, bid=0.1),        # not BTC
        _row("BTC-26JAN24-30000-P", T0 + 9 * HOUR_US, bid=0.050, typ="put"),
        _row("BTC-26JAN24-30000-P", T0 + 10 * HOUR_US, bid=None, ask=0.1, typ="put"),  # bid disappears
    ]
    rows = rows[::-1]  # file order must not matter: everything is keyed on the exchange timestamp
    path = tmp_path / f"deribit_options_chain_{DAY}.csv.gz"
    _write_csv_gz(path, rows)
    out_path = tmp_path / f"{DAY}.parquet"
    df, stats = extract_day(path, out_path, block_size=1 << 20)

    assert list(df.columns) == HOURLY_COLUMNS
    assert stats["n_raw_rows"] == len(rows) and stats["n_btc_rows"] == len(rows) - 1
    assert stats["n_instruments"] == 4
    assert not df["symbol"].str.startswith("ETH").any()
    assert "BTC-26JAN24-50000-C" not in set(df["symbol"])

    sa = df[df["symbol"] == a].set_index(df.loc[df["symbol"] == a, "ts_hour"].dt.hour)
    assert sa.index.min() == 1 and sa.index.max() == 23 and len(sa) == 23
    assert sa.loc[1, "bid_price_btc"] == pytest.approx(0.010)
    assert sa.loc[2, "bid_price_btc"] == pytest.approx(0.040)
    assert sa.loc[3, "bid_price_btc"] == pytest.approx(0.040)   # carried forward
    assert sa.loc[5, "bid_price_btc"] == pytest.approx(0.040)   # 05:10 update is after the 05:00 boundary
    assert sa.loc[6, "bid_price_btc"] == pytest.approx(0.050)
    assert sa.loc[23, "bid_price_btc"] == pytest.approx(0.050)
    assert sa.loc[2, "quote_ts"] == pd.Timestamp(T0 + 2 * HOUR_US, unit="us", tz="UTC")
    assert (sa["type"] == "call").all() and (sa["strike"] == 42000).all()
    assert sa["expiration"].iloc[0] == pd.Timestamp(EXP, unit="us", tz="UTC")

    sp = df[df["symbol"] == "BTC-26JAN24-40000-P"]
    assert len(sp) == 24 and sp["ts_hour"].dt.hour.min() == 0 and (sp["type"] == "put").all()

    sm = df[df["symbol"] == "BTC-26JAN24-30000-P"].set_index(df.loc[df["symbol"] == "BTC-26JAN24-30000-P",
                                                                    "ts_hour"].dt.hour)
    assert sm.loc[9, "bid_price_btc"] == pytest.approx(0.050)
    assert np.isnan(sm.loc[10, "bid_price_btc"]) and np.isnan(sm.loc[23, "bid_price_btc"])  # no column ffill
    assert sm.loc[10, "ask_price_btc"] == pytest.approx(0.1)

    back = pd.read_parquet(out_path)
    assert len(back) == len(df) and str(back["ts_hour"].dtype).startswith("datetime64")


def test_reduce_batch_and_assemble_are_order_independent():
    base = {"type": "call", "strike_price": 1.0, "expiration": EXP, "open_interest": 1.0, "bid_price": 1.0,
            "ask_price": 2.0, "mark_price": 1.5, "bid_iv": 50.0, "ask_iv": 50.0, "mark_iv": 50.0,
            "underlying_price": 100.0, "delta": 0.5}
    rows = [dict(base, symbol="BTC-X", timestamp=T0 + 10, bid_price=1.0),
            dict(base, symbol="BTC-X", timestamp=T0 + 20, bid_price=2.0),
            dict(base, symbol="BTC-X", timestamp=T0 + 3 * HOUR_US + 5, bid_price=3.0)]
    df = pd.DataFrame(rows)
    red1, n1 = reduce_batch(df.iloc[[1, 0, 2]], T0)
    red2, n2 = reduce_batch(df, T0)
    assert n1 == n2 == 3
    h1 = assemble_hourly([red1], DAY)
    h2 = assemble_hourly([red2.iloc[:1], red2.iloc[1:]], DAY)
    pd.testing.assert_frame_equal(h1, h2)
    s = h1.set_index(h1["ts_hour"].dt.hour)["bid_price_btc"]
    assert s.loc[1] == 2.0 and s.loc[3] == 2.0 and s.loc[4] == 3.0 and s.loc[23] == 3.0


def _hourly_frame(spec):
    """spec: list of (symbol, type, strike, {hour: (bid, ask)}) with S = 42000 and iv = 60%."""
    rows = []
    for symbol, typ, strike, quotes, S in spec:
        for h, (bid, ask) in quotes.items():
            rows.append({"ts_hour": pd.Timestamp(DAY, tz="UTC") + pd.Timedelta(hours=h), "symbol": symbol,
                         "type": typ, "strike": strike, "expiration": pd.Timestamp(EXP, unit="us", tz="UTC"),
                         "bid_price_btc": bid, "ask_price_btc": ask, "mark_price_btc": 0.011,
                         "bid_iv": 60.0, "ask_iv": 60.0, "mark_iv": 60.0, "underlying_price": S,
                         "open_interest": 1.0, "delta": 0.5,
                         "quote_ts": pd.Timestamp(DAY, tz="UTC") + pd.Timedelta(hours=h)})
    return pd.DataFrame(rows)


def test_build_episodes_runs_filters_and_features():
    S = 42000.0
    full = {h: (0.010, 0.012) for h in range(1, 24)}
    broken = dict(full)
    broken[10] = (0.010, np.nan)              # ask disappears at 10:00 -> episode ends at 09:00
    short = {h: (0.010, 0.012) for h in (5, 6, 7)}
    late = {h: (0.010, 0.012) for h in range(3, 24)}
    late[1] = (np.nan, np.nan)
    late[2] = (0.0, 0.012)                    # zero bid is not a quote
    hourly = _hourly_frame([
        ("BTC-A-42000-C", "call", 42000.0, broken, S),
        ("BTC-B-42000-P", "put", 42000.0, short, S),
        ("BTC-C-14000-C", "call", 14000.0, full, S),       # moneyness 3 -> excluded
        ("BTC-D-42000-P", "put", 42000.0, late, S),
    ])
    ep = build_episodes(hourly, DAY)
    assert list(ep.columns) == EPISODE_COLUMNS
    n = ep.groupby("episode_id")["step"].agg(["size", "min", "max"])
    assert set(n.index) == {f"{DAY}_BTC-A-42000-C", f"{DAY}_BTC-D-42000-P"}
    assert n.loc[f"{DAY}_BTC-A-42000-C"].tolist() == [9, 0, 8]       # hours 1..9
    assert n.loc[f"{DAY}_BTC-D-42000-P"].tolist() == [21, 0, 20]     # hours 3..23
    a = ep[ep["symbol"] == "BTC-A-42000-C"]
    assert a["ts_hour"].dt.hour.tolist() == list(range(1, 10))
    assert a["option_value_usd"].iloc[0] == pytest.approx(0.011 * S)
    assert a["option_value_mark_usd"].iloc[0] == pytest.approx(0.011 * S)
    assert a["moneyness"].iloc[0] == pytest.approx(1.0)
    assert a["iv"].iloc[0] == pytest.approx(0.6)
    assert a["ttm"].iloc[0] == pytest.approx((30 + 7 / 24) / 365.0)
    assert 0.5 < a["bs_delta"].iloc[0] < 0.6          # ATM call, r = 0
    d = ep[ep["symbol"] == "BTC-D-42000-P"]
    assert -0.5 < d["bs_delta"].iloc[0] < -0.4
    assert a["rel_spread"].iloc[0] == pytest.approx(0.002 / 0.011)
    # the spread filter shortens an episode when switched on
    ep2 = build_episodes(hourly.assign(ask_price_btc=np.where(hourly["ts_hour"].dt.hour == 6, 0.03,
                                                              hourly["ask_price_btc"])),
                         DAY, max_rel_spread=0.5)
    assert ep2[ep2["symbol"] == "BTC-A-42000-C"]["step"].max() == 4   # hours 1..5
    # iv cap and the 300% IV entry filter
    ep3 = build_episodes(hourly.assign(mark_iv=350.0), DAY)
    assert ep3.empty
    ep4 = build_episodes(hourly.assign(mark_iv=np.where(hourly["ts_hour"].dt.hour > 1, 350.0, 60.0)), DAY)
    assert ep4[ep4["symbol"] == "BTC-A-42000-C"]["iv"].max() == pytest.approx(3.0)


def test_bs_delta_gamma_against_torch_reference():
    torch = pytest.importorskip("torch")
    from deephedge.pricing.bs import bs_delta, bs_gamma
    S, K, sig, tau = 42000.0, 40000.0, 0.7, 20 / 365
    assert bs_delta_np(S, K, sig, tau, True) == pytest.approx(bs_delta(S, K, sig, tau).item())
    assert bs_delta_np(S, K, sig, tau, False) == pytest.approx(bs_delta(S, K, sig, tau, call=False).item())
    assert bs_gamma_np(S, K, sig, tau) == pytest.approx(bs_gamma(S, K, sig, tau).item(), rel=1e-9)
    del torch


def test_episode_pnl_hand_example():
    # one 3-step episode plus a shorter 2-step episode to exercise the padding mask
    S = np.array([[100.0, 110.0, 105.0], [50.0, 60.0, np.nan]])
    V = np.array([[10.0, 15.0, 12.0], [5.0, 9.0, np.nan]])
    mask = np.array([[True, True, True], [True, True, False]])
    pos = np.array([[0.5, 0.6, 0.0], [0.4, 0.0, 0.0]])
    res = episode_pnl(S, V, pos, mask, cost_rate=0.0005)
    # episode 0: option -(12-10) = -2 ; hedge 0.5*10 + 0.6*(-5) = 2 ; cost 0.0005*(0.5*100 + 0.1*110 + 0.6*105)
    assert res["option_pnl"][0] == pytest.approx(-2.0)
    assert res["hedge_pnl"][0] == pytest.approx(2.0)
    assert res["cost"][0] == pytest.approx(0.0005 * (50 + 11 + 63))
    assert res["pnl"][0] == pytest.approx(-2.0 + 2.0 - 0.0005 * 124)
    assert res["n_trades"][0] == 3 and res["turnover"][0] == pytest.approx(0.5 + 0.1 + 0.6)
    # episode 1: option -(9-5) = -4 ; hedge 0.4*10 = 4 ; cost 0.0005*(0.4*50 + 0.4*60) ; liquidation at step 1
    assert res["option_pnl"][1] == pytest.approx(-4.0)
    assert res["hedge_pnl"][1] == pytest.approx(4.0)
    assert res["cost"][1] == pytest.approx(0.0005 * (20 + 24))
    assert res["n_trades"][1] == 2
    assert res["positions"][1].tolist() == [0.4, 0.0, 0.0]
    # no hedge: only the option leg
    res0 = episode_pnl(S, V, np.zeros_like(pos), mask)
    assert res0["pnl"].tolist() == pytest.approx([-2.0, -4.0]) and res0["n_trades"].sum() == 0
    # a linear claim V = S hedged with delta = 1 is replicated exactly: P&L = -costs
    Sl = np.array([[100.0, 120.0, 90.0, 95.0]])
    ml = np.ones((1, 4), dtype=bool)
    resl = episode_pnl(Sl, Sl.copy(), delta_hedge_positions(np.ones((1, 4)), ml), ml, cost_rate=0.001)
    assert resl["pnl"][0] == pytest.approx(-resl["cost"][0])
    assert resl["cost"][0] == pytest.approx(0.001 * (100 + 95))
    summ = pnl_summary(res)
    assert summ["n_episodes"] == 2 and summ["mean_trades"] == 2.5
    assert summ["cvar95_pnl"] == pytest.approx(min(res["pnl"]))


def test_band_positions_hold_inside_band():
    target = np.array([[0.50, 0.52, 0.48, 0.60, 0.61]])
    H = np.full_like(target, 0.05)
    mask = np.ones_like(target, dtype=bool)
    pos = band_positions(target, H, mask)
    assert pos[0].tolist() == pytest.approx([0.45, 0.47, 0.47, 0.55, 0.56])
    # the width shrinks with lambda and the dimensionless form is the USD form scaled by S^(1/3)
    S, g = 42000.0, 2.0e-5
    h1, h60 = whalley_wilmott_half_width(S, g, 1.0), whalley_wilmott_half_width(S, g, 60.0)
    assert h1 > h60 > 0
    assert whalley_wilmott_half_width(S, g, 60.0, dimensionless=False) == pytest.approx(h60 / S ** (1 / 3))
    # episodes_to_arrays round trip
    ep = pd.DataFrame({
        "episode_id": ["e1"] * 4 + ["e2"] * 5, "day": [DAY] * 9, "symbol": ["s1"] * 4 + ["s2"] * 5,
        "type": ["call"] * 4 + ["put"] * 5, "strike": 40000.0, "step": list(range(4)) + list(range(5)),
        "underlying_price": np.arange(9, dtype=float) + 40000, "option_value_usd": 1.0, "bs_delta": 0.5,
        "iv": 0.6, "ttm": 0.1, "moneyness": 1.0, "option_value_mark_usd": 1.0, "deribit_delta": 0.5,
        "rel_spread": 0.1,
    })
    arrs = episodes_to_arrays(ep, max_steps=6)
    assert arrs["mask"].sum(1).tolist() == [4, 5] and arrs["is_call"].tolist() == [True, False]
    assert arrs["S"][1, 4] == 40008.0 and np.isnan(arrs["S"][0, 4])
