#!/usr/bin/env python
"""Reproduce Sepp (2013) Tables 2, 3, 5, 7 and 9 (diffusion and jump-diffusion, time-based hedging).

Prints the tables (ours next to the paper's values) and writes CSV files to ``results/W4_sepp/``:

* ``table2_sharpe_parameters.csv`` - u, c, p, f, N*, C(N*), u - C(N*), sqrt(V(N*)), S(N*) for
  DF / JD and both cases (plus the martingale-JD variant), with the paper's values alongside;
* ``table3_df_caseI.csv``, ``table5_df_caseII.csv`` - analytic vs Monte-Carlo, N = N*, 15 ... 1920;
* ``table7_jd_caseI.csv``, ``table9_jd_caseII.csv`` - same for the jump-diffusion with the paper's
  dynamics (4.8) (no jump compensator, analytic and MC consistent);
* ``table7_jd_caseI_martingale.csv``, ``table9_jd_caseII_martingale.csv`` - the JD with compensated
  (martingale) jumps in both the analytic Gamma_jd and the simulation.

Units follow the paper's Section 5.1: P&L / Vol / Costs are multiplied by the trade notional
``1000 / Gamma(0, T, S; sigma_i)`` (830 for case I, 1521 for case II); Sharpe = P&L / Vol / sqrt(T).

Usage::

    .venv/bin/python scripts/sepp_tables.py [--paths 20000] [--seed 0] [--out results/W4_sepp] [--quick]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from deephedge.hedgers.sepp import (  # noqa: E402
    CASE_I,
    CASE_II,
    PAPER_TABLE2,
    PAPER_TIME_BASED_TABLES,
    coefficients,
    optimal_N,
    time_based_table,
)

CASES = {"I": CASE_I, "II": CASE_II}
TABLE_FILES = {
    ("I", "df"): ("Table 3: Diffusion model, case I, time-based hedging", "table3_df_caseI"),
    ("II", "df"): ("Table 5: Diffusion model, case II, time-based hedging", "table5_df_caseII"),
    ("I", "jd"): ("Table 7: Jump-diffusion model, case I, time-based hedging", "table7_jd_caseI"),
    ("II", "jd"): ("Table 9: Jump-diffusion model, case II, time-based hedging", "table9_jd_caseII"),
}


def build_table2(include_martingale_jd: bool = True) -> pd.DataFrame:
    rows = []
    variants = [("df", {}), ("jd", {})]
    if include_martingale_jd:
        variants.append(("jd", {"compensate_jumps": True}))
    for name, case in CASES.items():
        for model, kw in variants:
            coef = coefficients(case, model, **kw)
            n_star = optimal_N(coef)
            label = model.upper() + (" (martingale jumps)" if kw.get("compensate_jumps") else "")
            ref = PAPER_TABLE2[(name, model)]
            rows.append({
                "case": name, "model": label, "notional": case.notional,
                "u_%": 100 * coef.u, "c_%": 100 * coef.c, "p_%": 100 * coef.p, "f_%": 100 * coef.f,
                "N*": n_star,
                "N*_cubic_3.14_corrected": optimal_N(coef, method="cubic"),
                "N*_cubic_3.14_as_printed": optimal_N(coef, method="cubic_paper"),
                "C(N*)_%": 100 * float(coef.expected_cost(n_star)),
                "u-C(N*)_%": 100 * float(coef.expected_pnl(n_star)),
                "sqrtV(N*)_%": 100 * float(coef.volatility(n_star)),
                "S(N*)": float(coef.sharpe(n_star)),
                "S(paper N*)": float(coef.sharpe(ref["N_star"])),
                "paper_u_%": ref["u"], "paper_c_%": ref["c"], "paper_p_%": ref["p"], "paper_f_%": ref["f"],
                "paper_N*": ref["N_star"], "paper_C(N*)_%": ref["C"], "paper_u-C(N*)_%": ref["u_minus_C"],
                "paper_sqrtV(N*)_%": ref["sqrtV"], "paper_S(N*)": ref["S"],
            })
    return pd.DataFrame(rows)


def print_table2(df: pd.DataFrame) -> None:
    print("\nTable 2: Sharpe ratio parameters (ours | paper); u, c, p, f, C, u-C, sqrtV in percent")
    base = df[~df["model"].str.contains("martingale")]
    cols = [(r["case"], r["model"]) for _, r in base.iterrows()]
    header = "{:<14}".format("") + "".join("{:>22}".format(f"Case {c} {m}") for c, m in cols)
    print(header)
    spec = [("u", "u_%", "paper_u_%", "{:.4f}"), ("c", "c_%", "paper_c_%", "{:.4f}"),
            ("p", "p_%", "paper_p_%", "{:.4f}"), ("f", "f_%", "paper_f_%", "{:.4f}"),
            ("N*", "N*", "paper_N*", "{:d}"), ("C(N*)", "C(N*)_%", "paper_C(N*)_%", "{:.4f}"),
            ("u-C(N*)", "u-C(N*)_%", "paper_u-C(N*)_%", "{:.4f}"),
            ("sqrt V(N*)", "sqrtV(N*)_%", "paper_sqrtV(N*)_%", "{:.4f}"), ("S(N*)", "S(N*)", "paper_S(N*)", "{:.2f}")]
    for label, ours, paper, fmt in spec:
        line = "{:<14}".format(label)
        for _, r in base.iterrows():
            a = fmt.format(int(r[ours]) if fmt == "{:d}" else r[ours])
            b = fmt.format(int(r[paper]) if fmt == "{:d}" else r[paper])
            line += "{:>22}".format(f"{a} | {b}")
        print(line)
    print("N* from (3.14) with the corrected 8/27 coefficient / as printed (1/3): "
          + ", ".join(f"Case {r['case']} {r['model']}: {r['N*_cubic_3.14_corrected']}/{r['N*_cubic_3.14_as_printed']}"
                      for _, r in base.iterrows()))
    mart = df[df["model"].str.contains("martingale")]
    if len(mart):
        print("JD with compensated (martingale) jumps: "
              + "; ".join(f"Case {r['case']}: u={r['u_%']:.4f}% c={r['c_%']:.4f}% p={r['p_%']:.4f}% f={r['f_%']:.4f}% "
                          f"N*={r['N*']} S={r['S(N*)']:.2f}" for _, r in mart.iterrows()))


def build_time_based(name: str, model: str, n_paths: int, seed: int, compensate_jumps: bool | None) -> pd.DataFrame:
    case = CASES[name]
    an_kw = {} if compensate_jumps is None else {"compensate_jumps": compensate_jumps}
    mc_kw = {} if compensate_jumps is None else {"compensate_jumps": compensate_jumps}
    rows = time_based_table(case, model, n_paths=n_paths, seed=seed, analytic_kwargs=an_kw, mc_kwargs=mc_kw)
    ref = PAPER_TIME_BASED_TABLES[(name, model)]
    paper_n_star = PAPER_TABLE2[(name, model)]["N_star"]
    for i, r in enumerate(rows):
        key = paper_n_star if i == 0 else r["N"]  # our "Optimal" row is compared with the paper's
        vals = ref.get(key)
        r["paper_N"] = key if vals else np.nan
        names = ["paper_an_pnl", "paper_an_vol", "paper_an_cost", "paper_an_sharpe",
                 "paper_mc_pnl", "paper_mc_vol", "paper_mc_cost", "paper_mc_sharpe"]
        for k, v in zip(names, vals if vals else [np.nan] * 8):
            r[k] = v
    return pd.DataFrame(rows)


def print_time_based(title: str, df: pd.DataFrame, n_paths: int) -> None:
    print(f"\n{title}  (MC: {n_paths} paths; 'paper' columns transcribed from the paper, its MC used 2,000 paths)")
    show = df[["freq", "N", "an_pnl", "an_vol", "an_cost", "an_sharpe", "mc_pnl", "mc_vol", "mc_cost", "mc_sharpe",
               "mc_stderr", "paper_N", "paper_an_pnl", "paper_an_vol", "paper_an_cost", "paper_an_sharpe",
               "paper_mc_pnl", "paper_mc_vol", "paper_mc_cost", "paper_mc_sharpe"]]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", type=int, default=50000, help="Monte-Carlo paths per frequency (paper: 2000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "W4_sepp")
    ap.add_argument("--quick", action="store_true", help="use 2000 paths (the paper's setting)")
    ap.add_argument("--no-martingale-jd", action="store_true", help="skip the compensated-jump JD variant")
    args = ap.parse_args(argv)
    n_paths = 2000 if args.quick else args.paths
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    t2 = build_table2(include_martingale_jd=not args.no_martingale_jd)
    t2.to_csv(args.out / "table2_sharpe_parameters.csv", index=False, float_format="%.6g")
    print_table2(t2)

    jobs = [("I", "df", None), ("II", "df", None), ("I", "jd", False), ("II", "jd", False)]
    if not args.no_martingale_jd:
        jobs += [("I", "jd", True), ("II", "jd", True)]
    for idx, (name, model, comp) in enumerate(jobs):
        title, stem = TABLE_FILES[(name, model)]
        if comp is True:
            title += " [compensated / martingale jumps]"
            stem += "_martingale"
        elif comp is False:
            title += " [paper dynamics (4.8), uncompensated jumps]"
        df = build_time_based(name, model, n_paths, args.seed + 100 * idx, comp)
        df.insert(0, "model", model.upper())
        df.insert(0, "case", name)
        df.to_csv(args.out / f"{stem}.csv", index=False, float_format="%.6g")
        print_time_based(title, df, n_paths)
    print(f"\nCSV files written to {args.out}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
