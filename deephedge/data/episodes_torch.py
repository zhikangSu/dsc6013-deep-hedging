"""Load long-format episode parquet files into padded tensors for training and evaluation."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch

FEATURES = ["moneyness", "ttm", "iv", "bs_delta", "is_call"]
# Fixed feature standardisation shared by real-data training and simulation pretraining, so that
# a network pretrained on simulated episodes sees the same input scale on real episodes.
FIXED_MEAN = [1.0, 0.08, 0.7, 0.0, 0.5]
FIXED_STD = [0.2, 0.08, 0.3, 0.5, 0.5]


def standardize_features(feat):
    import torch as _t
    mean = _t.as_tensor(FIXED_MEAN, device=feat.device, dtype=feat.dtype)
    std = _t.as_tensor(FIXED_STD, device=feat.device, dtype=feat.dtype)
    return (feat - mean) / std


def load_episode_frames(episode_dir: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Concatenate daily episode parquet files whose day is in [start, end] (inclusive, 'YYYY-MM-DD')."""
    files = sorted(glob.glob(os.path.join(episode_dir, "*.parquet")))
    frames = []
    for f in files:
        day = os.path.basename(f).replace(".parquet", "")
        if start and day < start:
            continue
        if end and day > end:
            continue
        df = pd.read_parquet(f)
        if "day" not in df.columns:
            df["day"] = day
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def apply_spread_cap(df: pd.DataFrame, max_rel_spread: float, min_steps: int = 4, mode: str = "truncate") -> pd.DataFrame:
    """Kumar (2026) caps the relative bid-ask spread at 50%.  mode="truncate" (ours) ends an episode at the
    first step above the cap; mode="drop" (closer to the paper's wording: quotes above the cap are discarded)
    removes only the offending steps and keeps hedging across the gap.  Episodes left with fewer than
    `min_steps` steps are dropped in both modes."""
    if "rel_spread" not in df.columns or max_rel_spread is None:
        return df
    df = df.sort_values(["episode_id", "step"]).copy()
    bad = (df["rel_spread"] > max_rel_spread) | df["rel_spread"].isna()
    if mode == "truncate":
        df["_bad_cum"] = bad.groupby(df["episode_id"]).cumsum()
        df = df[df["_bad_cum"] == 0].drop(columns="_bad_cum")
    elif mode == "drop":
        df = df[~bad]
    else:
        raise ValueError(mode)
    n = df.groupby("episode_id")["step"].transform("count")
    return df[n >= min_steps]


def frames_to_tensors(df: pd.DataFrame, max_steps: int = 24, device="cpu", dtype=torch.float32,
                      value_col: str = "option_value_usd", max_rel_spread: float | None = None,
                      spread_mode: str = "truncate"):
    """Returns dict with padded tensors: feat [N, T, F], S [N, T], V [N, T], mask [N, T], day_idx [N], ids."""
    if df.empty:
        raise ValueError("no episodes")
    if max_rel_spread is not None:
        df = apply_spread_cap(df, max_rel_spread, mode=spread_mode)
    if df.empty:
        raise ValueError("no episodes after the spread cap")
    df = df.sort_values(["episode_id", "step"])
    df["is_call"] = (df["type"].astype(str).str.lower().str.startswith("c")).astype(float)
    if "iv" in df.columns:
        df["iv"] = df["iv"].clip(upper=3.0)
    groups = df.groupby("episode_id", sort=False)
    ids = list(groups.groups.keys())
    N = len(ids)
    feat = np.zeros((N, max_steps, len(FEATURES)), dtype=np.float32)
    S = np.zeros((N, max_steps), dtype=np.float32)
    V = np.zeros((N, max_steps), dtype=np.float32)
    mask = np.zeros((N, max_steps), dtype=bool)
    days = []
    for i, (eid, g) in enumerate(groups):
        n = min(len(g), max_steps)
        feat[i, :n] = g[FEATURES].to_numpy(dtype=np.float32)[:n]
        S[i, :n] = g["underlying_price"].to_numpy(dtype=np.float32)[:n]
        V[i, :n] = g[value_col].to_numpy(dtype=np.float32)[:n]
        mask[i, :n] = True
        days.append(str(g["day"].iloc[0]))
    day_codes, day_idx = np.unique(np.array(days), return_inverse=True)
    t = lambda a: torch.as_tensor(a, device=device)
    return {"feat": t(feat).to(dtype), "S": t(S).to(dtype), "V": t(V).to(dtype), "mask": t(mask),
            "day_idx": t(day_idx.astype(np.int64)), "days": list(day_codes), "ids": ids}
