"""Streaming extraction of hourly Deribit option-chain snapshots from Tardis.dev daily CSV files.

Tardis.dev's free ``options_chain`` dataset gives, for the first day of every month, one full UTC day
of tick-level ticker updates (quotes, mark price / IV, greeks, open interest) for every listed Deribit
option.  A daily file is 350-600 MB gzipped (~10 million rows), so it is never loaded whole: the file
is streamed in record batches with pyarrow's CSV reader, every batch is reduced to the last update per
(symbol, hour boundary), and only those reductions (a few thousand rows per batch) stay in memory.

Snapshot rule
-------------
For each hour boundary h = 00:00, 01:00, ..., 23:00 UTC and each BTC option symbol the snapshot holds
the last quote update with ``timestamp <= h`` (the state of the book at the top of the hour).  A symbol
with no update between two boundaries carries its last known state forward within the day; nothing is
carried across days.  Because a daily file starts at 00:00:00 the 00:00 snapshot only contains symbols
with an update in the very first microsecond, i.e. it is (almost) empty and episodes effectively start
at 01:00.  Updates after 23:00 belong to no boundary and are dropped.

Prices in the raw file (``bid_price``, ``ask_price``, ``mark_price``) are quoted in BTC per option
(Deribit inverse options); ``underlying_price`` is the USD price of the underlying future; the IVs are
in percent.  Those units are kept unchanged here (columns are renamed ``*_btc`` to make it explicit);
conversion to USD happens in :mod:`deephedge.data.episodes`.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

HOUR_US = 3_600_000_000
N_HOURS = 24

# Raw columns read from the Tardis file (all other columns are skipped while parsing) and their types.
# Giving explicit types avoids the streaming reader inferring a type from the first block only.
RAW_TYPES: dict[str, pa.DataType] = {
    "symbol": pa.string(),
    "timestamp": pa.int64(),
    "type": pa.string(),
    "strike_price": pa.float64(),
    "expiration": pa.int64(),
    "open_interest": pa.float64(),
    "bid_price": pa.float64(),
    "ask_price": pa.float64(),
    "mark_price": pa.float64(),
    "bid_iv": pa.float64(),
    "ask_iv": pa.float64(),
    "mark_iv": pa.float64(),
    "underlying_price": pa.float64(),
    "delta": pa.float64(),
}
RAW_COLUMNS = list(RAW_TYPES)

# Full header of a Tardis options_chain file (used by the tests to write synthetic files).
TARDIS_HEADER = [
    "exchange", "symbol", "timestamp", "local_timestamp", "type", "strike_price", "expiration",
    "open_interest", "last_price", "bid_price", "bid_amount", "bid_iv", "ask_price", "ask_amount",
    "ask_iv", "mark_price", "mark_iv", "underlying_index", "underlying_price", "delta", "gamma",
    "vega", "theta", "rho",
]

HOURLY_COLUMNS = [
    "ts_hour", "symbol", "type", "strike", "expiration", "bid_price_btc", "ask_price_btc",
    "mark_price_btc", "bid_iv", "ask_iv", "mark_iv", "underlying_price", "open_interest", "delta",
    "quote_ts",  # timestamp of the update the snapshot row comes from (staleness = ts_hour - quote_ts)
]

_DAY_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def day_from_path(path: str | os.PathLike) -> str:
    """``.../deribit_options_chain_2024-01-01.csv.gz`` -> ``'2024-01-01'``."""
    m = _DAY_RE.search(Path(path).name)
    if m is None:
        raise ValueError(f"no YYYY-MM-DD date in file name {path!r}")
    return m.group(1)


def day_start_us(day: str) -> int:
    """Microseconds since the epoch of ``day`` 00:00:00 UTC."""
    return int(pd.Timestamp(day, tz="UTC").value // 1000)


def iter_raw_batches(path: str | os.PathLike, block_size: int = 64 << 20,
                     columns: list[str] | None = None) -> Iterator[pa.RecordBatch]:
    """Stream a (gzipped) Tardis CSV file as pyarrow record batches holding only ``columns``.

    pyarrow decompresses and parses the file block by block (``block_size`` bytes of uncompressed
    text at a time), so memory use is bounded by a few blocks regardless of the file size.
    """
    columns = list(RAW_COLUMNS if columns is None else columns)
    read_opts = pacsv.ReadOptions(block_size=block_size, use_threads=True)
    conv_opts = pacsv.ConvertOptions(include_columns=columns,
                                     column_types={c: RAW_TYPES[c] for c in columns if c in RAW_TYPES})
    with pacsv.open_csv(str(path), read_options=read_opts, convert_options=conv_opts) as reader:
        for batch in reader:
            yield batch


def hour_slot(timestamp_us: np.ndarray, day_start: int) -> np.ndarray:
    """Index of the first hour boundary at or after each update (0 = 00:00, ..., 24 = past 23:00).

    An update at exactly h:00:00.000000 belongs to the h boundary; updates (if any) earlier than the
    start of the day are assigned to the 00:00 boundary.
    """
    rel = np.asarray(timestamp_us, dtype=np.int64) - np.int64(day_start)
    slot = (np.maximum(rel, 0) + (HOUR_US - 1)) // HOUR_US
    return slot.astype(np.int64)


def filter_symbols(batch: pa.RecordBatch | pa.Table | pd.DataFrame, symbol_prefix: str | None):
    """Keep the rows whose symbol starts with ``symbol_prefix`` (``None`` keeps everything).

    Returns the filtered batch / frame and its row count."""
    if symbol_prefix is None:
        n = len(batch) if isinstance(batch, pd.DataFrame) else batch.num_rows
        return batch, n
    if isinstance(batch, pd.DataFrame):
        out = batch[batch["symbol"].str.startswith(symbol_prefix)]
        return out, len(out)
    out = batch.filter(pc.starts_with(batch.column("symbol"), symbol_prefix))
    return out, out.num_rows


def reduce_batch(batch: pa.RecordBatch | pa.Table | pd.DataFrame, day_start: int,
                 symbol_prefix: str | None = "BTC-") -> tuple[pd.DataFrame, int]:
    """Reduce one batch of updates to the last update per (symbol, hour slot).

    Returns the reduced frame (raw column names plus ``slot``) and the number of rows of the batch
    that matched ``symbol_prefix``.  Rows after the 23:00 boundary are discarded.
    """
    batch, n_match = filter_symbols(batch, symbol_prefix)
    df = batch if isinstance(batch, pd.DataFrame) else batch.to_pandas()
    if n_match == 0:
        return df.iloc[0:0].assign(slot=np.zeros(0, dtype=np.int64)), 0
    df = df.assign(slot=hour_slot(df["timestamp"].to_numpy(np.int64), day_start))
    df = df[df["slot"] < N_HOURS]
    # stable sort by exchange timestamp, ties resolved by file order; keep the latest per (symbol, slot)
    df = df.sort_values("timestamp", kind="stable").drop_duplicates(["symbol", "slot"], keep="last")
    return df, n_match


def assemble_hourly(parts: Iterable[pd.DataFrame], day: str) -> pd.DataFrame:
    """Combine per-batch reductions into the hourly snapshot table for ``day``.

    The last update per (symbol, slot) is selected across batches, then each symbol's state is carried
    forward to later boundaries that saw no update.  The carry-forward moves whole rows (a pointer to the
    source update), so a missing bid in the latest update stays missing instead of being filled from an
    older update.
    """
    day_start = day_start_us(day)
    parts = [p for p in parts if len(p)]
    if not parts:
        return _empty_hourly()
    red = pd.concat(parts, ignore_index=True)
    red = (red.sort_values("timestamp", kind="stable")
              .drop_duplicates(["symbol", "slot"], keep="last")
              .reset_index(drop=True))
    symbols = np.sort(red["symbol"].unique())
    grid = pd.MultiIndex.from_product([symbols, np.arange(N_HOURS)], names=["symbol", "slot"])
    ptr = pd.Series(np.arange(len(red), dtype=np.float64),
                    index=pd.MultiIndex.from_frame(red[["symbol", "slot"]]))
    ptr = ptr.reindex(grid)
    ptr = ptr.groupby(level="symbol", sort=False).ffill().dropna()
    rows = red.iloc[ptr.to_numpy(np.int64)].reset_index(drop=True)
    slot = ptr.index.get_level_values("slot").to_numpy(np.int64)

    out = pd.DataFrame({
        "ts_hour": pd.to_datetime(day_start + slot * HOUR_US, unit="us", utc=True),
        "symbol": rows["symbol"].astype(str).to_numpy(),
        "type": rows["type"].astype(str).to_numpy(),
        "strike": rows["strike_price"].to_numpy(np.float64),
        "expiration": pd.to_datetime(rows["expiration"].to_numpy(np.int64), unit="us", utc=True),
        "bid_price_btc": rows["bid_price"].to_numpy(np.float64),
        "ask_price_btc": rows["ask_price"].to_numpy(np.float64),
        "mark_price_btc": rows["mark_price"].to_numpy(np.float64),
        "bid_iv": rows["bid_iv"].to_numpy(np.float64),
        "ask_iv": rows["ask_iv"].to_numpy(np.float64),
        "mark_iv": rows["mark_iv"].to_numpy(np.float64),
        "underlying_price": rows["underlying_price"].to_numpy(np.float64),
        "open_interest": rows["open_interest"].to_numpy(np.float64),
        "delta": rows["delta"].to_numpy(np.float64),
        "quote_ts": pd.to_datetime(rows["timestamp"].to_numpy(np.int64), unit="us", utc=True),
    })
    out = out.sort_values(["ts_hour", "symbol"], kind="stable").reset_index(drop=True)
    return out[HOURLY_COLUMNS]


def _empty_hourly() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in HOURLY_COLUMNS})
    for c in ("ts_hour", "expiration", "quote_ts"):
        out[c] = pd.Series(dtype="datetime64[us, UTC]")
    for c in ("symbol", "type"):
        out[c] = pd.Series(dtype="object")
    return out[HOURLY_COLUMNS]


def extract_day(path: str | os.PathLike, out_path: str | os.PathLike | None = None, *,
                day: str | None = None, block_size: int = 64 << 20,
                symbol_prefix: str = "BTC-") -> tuple[pd.DataFrame, dict]:
    """Stream one daily Tardis file into its hourly snapshot table.

    Returns ``(hourly_frame, stats)``; if ``out_path`` is given the frame is also written there as
    parquet (atomically, via a temporary file).  ``stats`` has the raw row count, the number of rows
    matching ``symbol_prefix``, the number of distinct instruments and the wall time.
    """
    t0 = time.time()
    day = day or day_from_path(path)
    day_start = day_start_us(day)
    parts: list[pd.DataFrame] = []
    n_raw = n_match = 0
    symbols: set[str] = set()
    for batch in iter_raw_batches(path, block_size=block_size):
        n_raw += batch.num_rows
        sub, k = filter_symbols(batch, symbol_prefix)
        n_match += k
        if k:
            symbols.update(pc.unique(sub.column("symbol")).to_pylist())
            red, _ = reduce_batch(sub, day_start, symbol_prefix=None)
            if len(red):
                parts.append(red)
    t_read = time.time() - t0
    hourly = assemble_hourly(parts, day)
    if out_path is not None:
        write_parquet_atomic(hourly, out_path)
    stats = {
        "day": day,
        "n_raw_rows": int(n_raw),
        "n_btc_rows": int(n_match),
        "n_instruments": int(len(symbols)),
        "n_hourly_rows": int(len(hourly)),
        "read_seconds": round(t_read, 1),
        "extract_seconds": round(time.time() - t0, 1),
    }
    return hourly, stats


def write_parquet_atomic(df: pd.DataFrame, out_path: str | os.PathLike) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)


def read_hourly(path: str | os.PathLike) -> pd.DataFrame:
    return pd.read_parquet(path)
