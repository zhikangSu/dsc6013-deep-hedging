"""Replication checks for ``deephedge.hedgers.sepp`` against Sepp (2013), Tables 1-9.

All reference numbers are transcribed from the paper (``PAPER_TABLE2`` / ``PAPER_TIME_BASED_TABLES``).
Monte-Carlo tests use modest path counts so the whole file runs in a few seconds.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import integrate

from deephedge.hedgers.sepp import (
    CASE_I,
    CASE_II,
    PAPER_TABLE2,
    PAPER_TIME_BASED_TABLES,
    cash_gamma,
    coefficients,
    delta_band,
    df_coefficients,
    jd_coefficients,
    optimal_N,
    optimal_N_cubic,
    price_band,
    quadratic_mgf,
    sharpe,
    simulate_time_based,
    time_based_table,
)

CASES = {"I": CASE_I, "II": CASE_II}


def pct(x: float) -> float:
    return 100.0 * x


# ------------------------------------------------------------------------------------------
# Table 1 / Section 5.1 conventions
# ------------------------------------------------------------------------------------------
def test_notional_matches_section_5_1():
    assert round(CASE_I.notional) == 830
    assert round(CASE_II.notional) == 1521


def test_jd_diffusion_vol_matches_table_1():
    assert CASE_I.sigma_r_jd == pytest.approx(0.1414, abs=5e-5)
    assert CASE_II.sigma_r_jd == pytest.approx(0.2291, abs=5e-5)
    assert CASE_I.theta_jd == pytest.approx(CASE_I.sigma_r**2)


def test_cash_gamma_equals_half_s2_uss():
    """Eq. (2.4) against the textbook BSM gamma S phi(d1) / (2 sigma sqrt(tau))."""
    for S, sigma, tau in [(1.0, 0.165, 1.0), (0.9, 0.3, 0.5), (1.2, 0.2, 0.1)]:
        d1 = (math.log(S) + 0.5 * sigma**2 * tau) / (sigma * math.sqrt(tau))
        ref = S * math.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi) / (2 * sigma * math.sqrt(tau))
        assert float(cash_gamma(tau, S, 1.0, sigma)) == pytest.approx(ref, rel=1e-12)


# ------------------------------------------------------------------------------------------
# Table 2 - Sharpe-ratio coefficients (diffusion model)
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["I", "II"])
def test_table2_df_coefficients(name):
    coef = df_coefficients(CASES[name])
    ref = PAPER_TABLE2[(name, "df")]
    # the paper prints 4 decimals in percent; allow half a unit in the last digit (+ a hair)
    assert pct(coef.u) == pytest.approx(ref["u"], abs=8e-5)
    assert pct(coef.c) == pytest.approx(ref["c"], abs=8e-5)
    assert pct(coef.p) == pytest.approx(ref["p"], abs=8e-5)
    assert pct(coef.f) == pytest.approx(ref["f"], abs=8e-5)


def test_table2_df_case_I_ground_truth():
    """The numbers quoted in the project brief: u = 0.5692%, c = 0.0151%, p = 0.2461%, f = 0.0004%."""
    coef = df_coefficients(CASE_I)
    assert round(pct(coef.u), 4) == 0.5692
    assert round(pct(coef.c), 4) == 0.0151
    assert round(pct(coef.p), 4) == 0.2461
    assert round(pct(coef.f), 4) == 0.0004
    # the exponent-free (7.7) variant gives the 0.2463% of the independent re-derivation
    assert round(pct(df_coefficients(CASE_I, simplified_gamma2=True).p), 4) == 0.2463


def test_table2_df_optimum_case_I():
    coef = df_coefficients(CASE_I)
    n_star = optimal_N(coef)
    assert 238 <= n_star <= 242  # exact maximiser is 241; paper prints 239
    assert optimal_N(coef, method="cubic_paper") == 239  # paper's printed (3.14)
    assert coef.sharpe(n_star) == pytest.approx(0.885, abs=0.01)  # paper: 0.89 (Table 2) / 0.88 (Table 3)
    # grid maximiser really is the maximum
    assert coef.sharpe(n_star) >= max(coef.sharpe(239), coef.sharpe(240), coef.sharpe(241))
    # derived rows of Table 2 at the paper's N*
    assert pct(coef.expected_cost(239)) == pytest.approx(0.2334, abs=1e-3)
    assert pct(coef.expected_pnl(239)) == pytest.approx(0.3358, abs=1e-3)


def test_table2_df_optimum_case_II():
    coef = df_coefficients(CASE_II)
    n_star = optimal_N(coef)
    assert 127 <= n_star <= 131
    assert optimal_N(coef, method="cubic_paper") == 129
    assert coef.sharpe(n_star) == pytest.approx(1.30, abs=0.01)
    assert pct(coef.expected_cost(129)) == pytest.approx(0.6485, abs=1e-3)
    assert pct(coef.expected_pnl(129)) == pytest.approx(1.2073, abs=1e-3)


# ------------------------------------------------------------------------------------------
# Table 2 - jump-diffusion
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, tol_u", [("I", 1.5e-3), ("II", 6e-3)])
def test_table2_jd_coefficients(name, tol_u):
    coef = jd_coefficients(CASES[name])
    ref = PAPER_TABLE2[(name, "jd")]
    assert pct(coef.u) == pytest.approx(ref["u"], abs=tol_u)  # see module docstring (Gamma_jd)
    assert pct(coef.c) == pytest.approx(ref["c"], abs=1.5e-4)
    assert pct(coef.p) == pytest.approx(ref["p"], abs=1.5e-3)
    assert pct(coef.f) == pytest.approx(ref["f"], abs=1.5e-4)
    assert abs(optimal_N(coef) - ref["N_star"]) <= 4
    assert coef.sharpe(optimal_N(coef)) == pytest.approx(ref["S"], abs=0.02)


def test_jd_reduces_to_df_without_jumps():
    """With lam = 0 the Poisson sum (7.11) collapses to Z of (7.2) and (7.10) must equal (7.4)."""
    for case in (CASE_I, CASE_II, replace(CASE_I, S0=1.1), replace(CASE_II, K=0.9, T=0.5)):
        no_jumps = replace(case, lam=0.0)
        a, b = df_coefficients(case), jd_coefficients(no_jumps)
        for key in ("u", "c", "p", "f", "gamma_bar", "gamma2_bar"):
            assert getattr(a, key) == pytest.approx(getattr(b, key), rel=1e-10), key


def test_quadratic_mgf_matches_quadrature():
    """Closed form (7.2) against numerical integration."""
    for q2, q1, mu, var in [(73.46, -1.0, -0.03, 0.01), (22.2, -1.0, -0.0156, 0.03125), (5.0, 0.7, 0.2, 0.2)]:
        sd = math.sqrt(var)
        f = lambda x: math.exp(-q2 * x**2 - q1 * x) * math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
        num, _ = integrate.quad(f, mu - 12 * sd, mu + 12 * sd, epsabs=0, epsrel=1e-11)
        assert float(quadratic_mgf(q2, q1, mu, var)) == pytest.approx(num, rel=1e-8)


# ------------------------------------------------------------------------------------------
# Sharpe ratio (3.12) and the optimisation (3.13)-(3.14)
# ------------------------------------------------------------------------------------------
def test_cubic_root_satisfies_stationarity_and_limit_4_6():
    coef = df_coefficients(CASE_I)
    u, c, p, f = coef.u, coef.c, coef.p, coef.f
    n = optimal_N_cubic(coef)
    resid = -2 * c * p / n + u * p / (n * math.sqrt(n)) - c * f  # eq. (3.13)
    assert abs(resid) < 1e-12 * (c * f)
    # f -> 0 recovers N* = (u / 2c)^2, eq. (4.6)
    assert optimal_N_cubic(replace(coef, f=0.0)) == pytest.approx((u / (2 * c)) ** 2, rel=1e-12)
    assert optimal_N_cubic(replace(coef, f=1e-30)) == pytest.approx((u / (2 * c)) ** 2, rel=1e-6)
    # the printed 1/3 coefficient biases the f -> 0 limit by ~1.8%
    assert optimal_N_cubic(replace(coef, f=1e-30), R_coefficient=1 / 3) < 0.99 * (u / (2 * c)) ** 2
    # the grid search agrees with the (correct) cubic to within rounding
    assert abs(optimal_N(coef) - n) <= 1.0


def test_sharpe_vectorised_and_scaled_rows_of_table_3():
    coef = df_coefficients(CASE_I)
    N = np.array([15, 30, 60])
    s = sharpe(coef, N)
    assert s.shape == (3,)
    assert np.all(np.diff(s) > 0)
    rows = time_based_table(CASE_I, "df", Ns=[15], n_paths=None, include_optimal=False)
    r = rows[0]
    # Table 3, "1 per m": P&L 4.24, Vol 10.77, Costs 0.49, Sharpe 0.39 (notional 830)
    assert r["an_pnl"] == pytest.approx(4.24, abs=0.01)
    assert r["an_vol"] == pytest.approx(10.77, abs=0.01)
    assert r["an_cost"] == pytest.approx(0.49, abs=0.01)
    assert r["an_sharpe"] == pytest.approx(0.39, abs=0.005)


@pytest.mark.parametrize("key", [("I", "df"), ("II", "df"), ("I", "jd"), ("II", "jd")])
def test_analytic_columns_of_time_based_tables(key):
    name, model = key
    case = CASES[name]
    coef = coefficients(case, model)
    n = case.notional
    tol = 0.02 if model == "df" else 0.12  # JD: Gamma_jd differs from the paper's in the 3rd digit
    for N, vals in PAPER_TIME_BASED_TABLES[key].items():
        pnl, vol, cost, sr = vals[:4]
        assert float(coef.expected_pnl(N)) * n == pytest.approx(pnl, abs=tol + 0.002 * abs(pnl)), (key, N, "pnl")
        assert float(coef.volatility(N)) * n == pytest.approx(vol, abs=tol + 0.003 * vol), (key, N, "vol")
        assert float(coef.expected_cost(N)) * n == pytest.approx(cost, abs=tol + 0.003 * cost), (key, N, "cost")
        assert float(coef.sharpe(N)) == pytest.approx(sr, abs=0.012), (key, N, "sharpe")


# ------------------------------------------------------------------------------------------
# Band conversions (3.5), (3.7), (3.8) against Tables 4, 6, 8
# ------------------------------------------------------------------------------------------
def test_price_and_delta_bands():
    assert float(price_band(CASE_I, 239)) == pytest.approx(0.0097, abs=5e-5)  # Table 4
    assert float(price_band(CASE_I, 15)) == pytest.approx(0.0387, abs=5e-5)
    assert float(price_band(CASE_I, 138, model="jd")) == pytest.approx(0.0128, abs=5e-5)  # Table 8
    assert float(price_band(CASE_II, 15)) == pytest.approx(0.0645, abs=5e-5)  # Table 6
    assert float(delta_band(CASE_I, 15, gamma_maturity="full")) == pytest.approx(0.0977, abs=5e-5)  # Table 4
    assert float(delta_band(CASE_I, 239, gamma_maturity="full")) == pytest.approx(0.0245, abs=5e-5)
    assert float(delta_band(CASE_II, 15)) == pytest.approx(0.1313, abs=5e-5)  # Table 6, (3.7) as printed
    assert float(delta_band(CASE_I, 15, model="jd")) == pytest.approx(0.1384, abs=5e-5)  # Table 8
    assert float(delta_band(CASE_I, 138, model="jd")) == pytest.approx(0.0456, abs=5e-5)


# ------------------------------------------------------------------------------------------
# Monte Carlo with the exact accounting of eq. (5.1)
# ------------------------------------------------------------------------------------------
def test_mc_df_case_I_matches_analytic():
    N, n_paths = 60, 8000
    coef = df_coefficients(CASE_I)
    res = simulate_time_based(CASE_I, N, n_paths=n_paths, model="df", seed=123)
    assert res.n_paths == n_paths and res.pnl is None
    assert res.mean_S_T == pytest.approx(1.0, abs=0.01)
    se = res.stderr_pnl
    assert abs(res.mean_pnl - float(coef.expected_pnl(N))) < 4 * se + 5e-5
    # MC "Costs" = re-hedging costs, comparable with C(N) = c sqrt(N); the initial hedge is booked in u
    assert res.initial_cost == pytest.approx(CASE_I.initial_hedge_cost)
    assert res.mean_cost_total == pytest.approx(res.mean_cost + res.initial_cost)
    assert res.mean_cost == pytest.approx(float(coef.expected_cost(N)), rel=0.10)
    assert res.std_pnl == pytest.approx(float(coef.volatility(N)), rel=0.15)
    assert res.sharpe == pytest.approx(float(coef.sharpe(N)), abs=0.1)
    # approximate P&L (2.3)/(2.5) along the same paths is close to the exact accounting
    assert res.mean_pnl_approx == pytest.approx(res.mean_pnl, abs=4 * se + 1e-4)
    assert res.mean_cost_approx == pytest.approx(res.mean_cost, rel=0.1)
    # table convention
    s = res.scaled()
    assert s["pnl"] == pytest.approx(res.mean_pnl * CASE_I.notional)
    assert s["sharpe"] == pytest.approx(res.sharpe)


def test_mc_jd_martingale_property():
    n_paths = 20000
    res_m = simulate_time_based(CASE_I, 12, n_paths=n_paths, model="jd", seed=1, compensate_jumps=True, approx=False)
    res_u = simulate_time_based(CASE_I, 12, n_paths=n_paths, model="jd", seed=1, compensate_jumps=False, approx=False)
    assert math.isnan(res_m.mean_pnl_approx)
    assert res_m.mean_S_T == pytest.approx(1.0, abs=0.006)  # E[S_T] = S0 under the compensated dynamics
    drift = math.exp(CASE_I.lam * CASE_I.T * (math.exp(CASE_I.nu) - 1.0))  # eq. (4.8) literally
    assert res_u.mean_S_T == pytest.approx(drift, abs=0.006)
    assert abs(res_u.mean_S_T - 1.0) > 0.03  # the two conventions are distinguishable


def test_mc_jd_case_I_matches_analytic_paper_dynamics():
    N, n_paths = 60, 8000
    coef = jd_coefficients(CASE_I, compensate_jumps=False)
    res = simulate_time_based(CASE_I, N, n_paths=n_paths, model="jd", seed=7, compensate_jumps=False)
    se = res.stderr_pnl
    assert abs(res.mean_pnl - float(coef.expected_pnl(N))) < 4 * se + 1e-4
    assert res.mean_cost == pytest.approx(float(coef.expected_cost(N)), rel=0.10)
    assert res.std_pnl == pytest.approx(float(coef.volatility(N)), rel=0.20)


def test_mc_put_hedge_runs_and_has_similar_pnl():
    """Put and call have the same gamma, so the hedged P&L statistics are close (Section 2.2)."""
    put = replace(CASE_I, option="put")
    rc = simulate_time_based(CASE_I, 30, n_paths=4000, model="df", seed=5, approx=False)
    rp = simulate_time_based(put, 30, n_paths=4000, model="df", seed=5, approx=False)
    assert rp.mean_pnl == pytest.approx(rc.mean_pnl, abs=4 * rc.stderr_pnl + 1e-4)
    assert rp.std_pnl == pytest.approx(rc.std_pnl, rel=0.1)


def test_time_based_table_structure():
    rows = time_based_table(CASE_I, "df", Ns=[15, 30], n_paths=400, seed=3)
    assert [r["freq"] for r in rows] == ["Optimal", "1 per m", "2 per m"]
    assert rows[0]["N"] == optimal_N(df_coefficients(CASE_I))
    for r in rows:
        for k in ("an_pnl", "an_vol", "an_cost", "an_sharpe", "mc_pnl", "mc_vol", "mc_cost", "mc_sharpe", "mc_stderr"):
            assert np.isfinite(r[k]), k
