"""The numpy P&L used by the classical-baseline script and the torch P&L used for training the
learned hedgers must agree on real episodes (same strategy -> same numbers)."""
import glob
import os

import numpy as np
import pytest
import torch

from deephedge.data.episodes import episodes_to_arrays, episode_pnl as pnl_np, delta_hedge_positions, \
    band_positions, whalley_wilmott_half_width, bs_gamma_np
from deephedge.hedgers.shared import episode_pnl as pnl_torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(HERE, "data", "episodes", "*.parquet")))


@pytest.mark.skipif(not FILES, reason="no episode parquet files available locally")
def test_torch_and_numpy_pnl_agree_on_real_episodes():
    import pandas as pd
    ep = pd.read_parquet(FILES[0])
    arr = episodes_to_arrays(ep)
    S, V, mask = arr["S"], arr["V"], arr["mask"]
    cost = 0.0005
    # delta hedge
    pos = delta_hedge_positions(arr["bs_delta"], mask)
    r_np = pnl_np(S, V, pos, mask, cost)
    t = lambda a: torch.as_tensor(np.nan_to_num(a), dtype=torch.float64)
    pnl_t, cost_t, ntr_t, _ = pnl_torch(t(pos), t(S), t(V), torch.as_tensor(mask), cost)
    assert np.allclose(pnl_t.numpy(), r_np["pnl"], atol=1e-6)
    assert np.allclose(cost_t.numpy(), r_np["cost"], atol=1e-6)
    assert np.allclose(ntr_t.numpy(), r_np["n_trades"])
    # Whalley-Wilmott band (Kumar's dimensionless form), lambda = 60
    S_ = np.nan_to_num(S); K = arr["strike"][:, None]
    gamma = bs_gamma_np(S_, K, np.nan_to_num(arr["iv"], nan=0.5), np.maximum(np.nan_to_num(arr["ttm"], nan=0.01), 1e-6))
    H = whalley_wilmott_half_width(S_, gamma, 60.0, cost)
    pos_b = band_positions(arr["bs_delta"], H, mask)
    r_np_b = pnl_np(S, V, pos_b, mask, cost)
    pnl_tb, cost_tb, ntr_tb, _ = pnl_torch(t(pos_b), t(S), t(V), torch.as_tensor(mask), cost)
    assert np.allclose(pnl_tb.numpy(), r_np_b["pnl"], atol=1e-6)
    assert np.allclose(ntr_tb.numpy(), r_np_b["n_trades"])
    assert r_np_b["n_trades"].mean() < r_np["n_trades"].mean()
