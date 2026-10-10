#!/usr/bin/env python
"""Build hourly snapshots and hedging episodes for every downloaded Tardis day (parallel, resumable).

For each day that has a raw file ``~/dh-data/tardis/deribit_options_chain_YYYY-MM-DD.csv.gz`` or an
hourly parquet but no episode parquet yet:
  1. stream the raw file into ``~/dh-data/hourly/YYYY-MM-DD.parquet``   (deephedge.data.tardis)
     (skipped when a non-empty hourly parquet already exists),
  2. verify the hourly parquet (re-read its metadata; row count must match and be > 0) and then
     DELETE the raw .csv.gz (raw files are 0.4-1.2 GB each; the hourly parquet is < 1 MB and is the
     source of truth from then on; ``--keep-raw`` disables the deletion),
  3. build ``~/dh-data/episodes/YYYY-MM-DD.parquet``                      (deephedge.data.episodes)
and append the day's statistics to ``~/dh-data/episodes/summary.csv``.  Every poll also removes raw
files of days whose hourly parquet is already verified (e.g. left over from an earlier run).

Days whose outputs exist are skipped, parquet files are written atomically and a pid lock prevents two
concurrent builds, so the script can be re-run at any time.  With ``--watch`` it keeps polling for newly
downloaded files until ``--max-wait-min`` is exceeded or the downloader's newest ``download*.log``
contains DOWNLOAD_DONE / ALL_DONE and nothing is pending.

Typical use on bendi:
    cd ~/dh/repo && nohup ~/dh/.venv-data/bin/python scripts/build_btc_episodes.py --watch \
        > ~/dh-data/build.nohup.out 2>&1 &
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without `pip install -e .`

from deephedge.data.tardis import day_from_path, extract_day, write_parquet_atomic  # noqa: E402
from deephedge.data.episodes import build_episodes, summarize_episodes  # noqa: E402

LOG = logging.getLogger("build_btc_episodes")
SUMMARY_COLUMNS = [
    "day", "n_raw_rows", "n_btc_rows", "n_instruments", "n_hourly_rows", "n_hourly_two_sided",
    "n_episodes", "n_episode_rows", "mean_steps", "mean_underlying_price", "raw_mb", "hourly_mb",
    "episodes_mb", "extract_seconds", "episodes_seconds", "total_seconds", "raw_deleted", "finished_at",
]
DONE_MARKERS = ("DOWNLOAD_DONE", "ALL_DONE")


def _init_worker(cpu_per_worker: int) -> None:
    import pyarrow as pa
    pa.set_cpu_count(max(1, cpu_per_worker))
    pa.set_io_thread_count(max(1, cpu_per_worker))


def parquet_rows(path: Path | None) -> int:
    """Row count from the parquet footer (0 if the file is missing or unreadable)."""
    if path is None or not Path(path).exists():
        return 0
    try:
        return int(pq.read_metadata(str(path)).num_rows)
    except Exception:  # truncated / corrupt file
        return 0


def delete_raw_if_verified(raw_path: Path | None, hourly_path: Path) -> bool:
    """Remove the raw .csv.gz once the hourly parquet is readable with > 0 rows."""
    if raw_path is None or not raw_path.exists():
        return False
    if parquet_rows(hourly_path) <= 0:
        return False
    raw_path.unlink()
    return True


def process_day(day: str, raw_path: str | None, hourly_dir: str, episodes_dir: str,
                delete_raw: bool = True, force: bool = False) -> dict:
    """Extract one day end to end; returns the summary row.  Runs inside a worker process."""
    t0 = time.time()
    raw = Path(raw_path) if raw_path else None
    hourly_path = Path(hourly_dir) / f"{day}.parquet"
    episodes_path = Path(episodes_dir) / f"{day}.parquet"
    stats: dict = {"day": day, "raw_mb": round(raw.stat().st_size / 2 ** 20, 1) if raw and raw.exists()
                   else float("nan")}
    reuse_hourly = parquet_rows(hourly_path) > 0 and not (force and raw is not None and raw.exists())
    if reuse_hourly:
        hourly = pd.read_parquet(hourly_path)
        stats.update({"n_raw_rows": float("nan"), "n_btc_rows": float("nan"),
                      "n_instruments": int(hourly["symbol"].nunique()),
                      "n_hourly_rows": int(len(hourly)), "extract_seconds": 0.0})
    else:
        if raw is None or not raw.exists():
            raise FileNotFoundError(f"{day}: neither a verified hourly parquet nor a raw file exists")
        hourly, s = extract_day(raw, hourly_path, day=day)
        stats.update({k: s[k] for k in ("n_raw_rows", "n_btc_rows", "n_instruments", "n_hourly_rows",
                                        "extract_seconds")})
        n_check = parquet_rows(hourly_path)
        if n_check != len(hourly) or n_check <= 0:
            raise RuntimeError(f"{day}: hourly parquet verification failed ({n_check} rows on disk, "
                               f"{len(hourly)} extracted)")
    stats["raw_deleted"] = delete_raw_if_verified(raw, hourly_path) if delete_raw else False

    t1 = time.time()
    two_sided = (hourly["bid_price_btc"].gt(0) & hourly["ask_price_btc"].gt(0)).sum()
    episodes = build_episodes(hourly, day)
    write_parquet_atomic(episodes, episodes_path)
    stats.update(summarize_episodes(episodes))
    stats.update({
        "n_hourly_two_sided": int(two_sided),
        "hourly_mb": round(hourly_path.stat().st_size / 2 ** 20, 2),
        "episodes_mb": round(episodes_path.stat().st_size / 2 ** 20, 2),
        "episodes_seconds": round(time.time() - t1, 1),
        "total_seconds": round(time.time() - t0, 1),
        "finished_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
    })
    return stats


def load_summary(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype={"day": str})
        for c in SUMMARY_COLUMNS:
            if c not in df.columns:
                df[c] = float("nan")
        return df[SUMMARY_COLUMNS]
    return pd.DataFrame(columns=SUMMARY_COLUMNS)


def save_summary(df: pd.DataFrame, path: Path) -> None:
    df = df.drop_duplicates("day", keep="last").sort_values("day")
    tmp = path.with_name(path.name + ".tmp")
    df[SUMMARY_COLUMNS].to_csv(tmp, index=False)
    os.replace(tmp, path)


def raw_files(tardis_dir: Path) -> dict[str, Path]:
    return {day_from_path(f): f for f in sorted(tardis_dir.glob("deribit_options_chain_*.csv.gz"))}


def pending_days(tardis_dir: Path, hourly_dir: Path, episodes_dir: Path, days: list[str] | None,
                 force: bool) -> list[tuple[str, Path | None]]:
    """Days with a source (raw file or verified hourly parquet) but no episode parquet (or --force)."""
    raw = raw_files(tardis_dir)
    hourly = {p.stem: p for p in hourly_dir.glob("????-??-??.parquet")}
    out = []
    for day in sorted(set(raw) | set(hourly)):
        if days and day not in days:
            continue
        if (episodes_dir / f"{day}.parquet").exists() and not force:
            continue
        if day in raw or parquet_rows(hourly.get(day)) > 0:
            out.append((day, raw.get(day)))
    return out


def cleanup_raw(tardis_dir: Path, hourly_dir: Path) -> list[str]:
    """Delete raw files of days whose hourly parquet is already verified (main process, cheap)."""
    deleted = []
    for day, raw in raw_files(tardis_dir).items():
        if delete_raw_if_verified(raw, hourly_dir / f"{day}.parquet"):
            deleted.append(day)
    return deleted


def download_finished(tardis_dir: Path) -> bool:
    logs = sorted(tardis_dir.glob("download*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return False
    try:
        text = logs[-1].read_text(errors="ignore")
    except OSError:
        return False
    return any(m in text for m in DONE_MARKERS)


def acquire_lock(lock_path: Path) -> bool:
    if lock_path.exists():
        try:
            pid = int(lock_path.read_text().strip())
            os.kill(pid, 0)
            return False  # another build is alive
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    lock_path.write_text(str(os.getpid()))
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tardis-dir", default="~/dh-data/tardis")
    ap.add_argument("--hourly-dir", default="~/dh-data/hourly")
    ap.add_argument("--episodes-dir", default="~/dh-data/episodes")
    ap.add_argument("--log", default="~/dh-data/build.log")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--cpu-per-worker", type=int, default=4, help="pyarrow threads per worker")
    ap.add_argument("--days", nargs="*", default=None, help="only these days (YYYY-MM-DD)")
    ap.add_argument("--force", action="store_true", help="rebuild days whose outputs exist")
    ap.add_argument("--keep-raw", action="store_true", help="do not delete raw .csv.gz files")
    ap.add_argument("--watch", action="store_true", help="keep polling for new downloads")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--max-wait-min", type=float, default=24 * 60)
    args = ap.parse_args(argv)

    tardis_dir, hourly_dir, episodes_dir = (Path(os.path.expanduser(p)) for p in
                                            (args.tardis_dir, args.hourly_dir, args.episodes_dir))
    hourly_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(os.path.expanduser(args.log))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)])
    lock_path = log_path.with_name("build.lock")
    if not acquire_lock(lock_path):
        LOG.warning("another build is running (pid in %s); exiting", lock_path)
        return 1
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run the cleanup below on kill
    summary_path = episodes_dir / "summary.csv"
    summary = load_summary(summary_path)
    delete_raw = not args.keep_raw
    t_start = time.time()
    n_done = n_fail = 0
    force = args.force
    try:
        while True:
            if delete_raw:
                for day in cleanup_raw(tardis_dir, hourly_dir):
                    LOG.info("deleted raw file of %s (hourly parquet verified)", day)
                    summary.loc[summary["day"] == day, "raw_deleted"] = True
                    save_summary(summary, summary_path)
            todo = pending_days(tardis_dir, hourly_dir, episodes_dir, args.days, force)
            if todo:
                LOG.info("%d day(s) to process with %d workers: %s", len(todo), args.workers,
                         ", ".join(d for d, _ in todo))
                with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                         initargs=(args.cpu_per_worker,)) as pool:
                    futs = {pool.submit(process_day, day, str(raw) if raw else None, str(hourly_dir),
                                        str(episodes_dir), delete_raw, force): day for day, raw in todo}
                    for fut in as_completed(futs):
                        day = futs[fut]
                        try:
                            row = fut.result()
                        except Exception as exc:  # keep going with the other days
                            n_fail += 1
                            LOG.exception("FAILED %s: %s", day, exc)
                            continue
                        n_done += 1
                        summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
                        save_summary(summary, summary_path)
                        LOG.info("DONE %s raw=%s btc=%s instruments=%s hourly=%s episodes=%s "
                                 "mean_steps=%.2f raw_mb=%s hourly_mb=%s episodes_mb=%s extract=%ss "
                                 "episodes=%ss total=%ss raw_deleted=%s",
                                 row["day"], row.get("n_raw_rows"), row.get("n_btc_rows"),
                                 row.get("n_instruments"), row.get("n_hourly_rows"),
                                 row.get("n_episodes"), row.get("mean_steps", float("nan")),
                                 row.get("raw_mb"), row.get("hourly_mb"), row.get("episodes_mb"),
                                 row.get("extract_seconds"), row.get("episodes_seconds"),
                                 row.get("total_seconds"), row.get("raw_deleted"))
            force = False  # --force only applies to the first pass
            if not args.watch:
                break
            if download_finished(tardis_dir) and not pending_days(tardis_dir, hourly_dir, episodes_dir,
                                                                    args.days, False):
                LOG.info("download finished and nothing pending; stopping watch")
                break
            if (time.time() - t_start) / 60 > args.max_wait_min:
                LOG.info("max wait exceeded; stopping watch")
                break
            time.sleep(args.poll_seconds)
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass
    LOG.info("finished: %d day(s) built, %d failed, %d day(s) in summary", n_done, n_fail, len(summary))
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
