"""Analytic Sharpe-ratio framework for discrete delta hedging with transaction costs (Sepp 2013).

Reference
---------
Artur Sepp (2013), "When You Hedge Discretely: Optimization of Sharpe Ratio for Delta-Hedging
Strategy under Discrete Hedging and Transaction Costs", *Journal of Investment Strategies* 3(1),
19-59.  Equation numbers quoted below ("eq. (x.y)") refer to that paper.

Scope
-----
* the log-normal diffusion (DF, Section 4.1 / Appendix 7.1) and the jump-diffusion
  (JD, Section 4.2 / Appendix 7.2) dynamics under the *time-based* hedging strategy;
* the Sharpe-ratio representation (3.12), its optimisation (3.13)-(3.14) and the heuristic
  conversion of a hedging frequency into price / delta bands, eqs. (3.5), (3.7), (3.8);
* a vectorised Monte-Carlo simulator of the time-based delta hedge with the exact P&L
  accounting of eq. (5.1) (borrowing, re-hedging and transaction-cost terms).

The stochastic-volatility parts of the paper (SV / SVJ, Sections 4.3-4.4, Appendix 7.3, B)
are intentionally **not** implemented.

Conventions (Section 5.1 of the paper)
--------------------------------------
* ``S = K = 1``, ``T = 1``, call option, zero rates, option priced and hedged at the implied
  volatility ``sigma_i``; the P&L is realised under the objective measure with realised
  volatility ``sigma_r``.
* All Sharpe-ratio coefficients ``u, c, p, f`` are *per unit notional* (one option on a unit
  spot).  Tables 3-18 of the paper multiply the per-unit numbers by the trade notional
  ``1000 / Gamma(0, T, S; sigma_i)`` (cash-gamma of eq. (2.4)), i.e. 830 for case I and
  1521 for case II; :meth:`SeppCase.notional` reproduces this and
  :func:`time_based_table` applies it.  Hence "P&L = 4.24" in Table 3 means
  ``(u - c sqrt(N)) * 830`` with ``N = 15``.
* The Sharpe ratio is ``S(N) = (1/sqrt(T)) (u - c sqrt(N)) / sqrt(p/N + f)``, eq. (3.12).
* For the jump-diffusion the diffusion volatility is reduced so that the expected quadratic
  variation ``sigma_r_jd**2 + lam * nu**2`` equals the diffusion case's ``sigma_r**2``
  (Table 1: 14.14% / 22.91%).

Known discrepancies with the printed paper (documented, not "fixed" silently)
------------------------------------------------------------------------------
* eq. (3.14): the cubic that follows from the stationarity condition (3.13) has
  ``R = -(8/27 (c/u)^3 + cf/(2up))`` (Press et al. formulas).  The paper prints ``1/3``
  instead of ``8/27``; the printed coefficient is what reproduces the paper's ``N* = 239``
  (case I) and ``129`` (case II), whereas the exact maximiser of (3.12) is 241 and 130
  (continuous roots 240.98 and 129.53; S(N) is flat there, so S(N*) agrees to 4 digits).
  :func:`optimal_N` returns the exact integer maximiser; :func:`optimal_N_cubic` exposes
  both coefficients.
* Table 2's derived rows (``C(N*)``, ``u - C(N*)``, ``sqrt(V(N*))``, ``S(N*)``) were evidently
  computed from the *rounded* coefficients (e.g. ``f = 0.0004%`` exactly) - with the
  unrounded ``f = 0.00044%`` one obtains ``sqrt(V(N*)) = 0.3832%`` and ``S = 0.88``, which is
  what Table 3's "Optimal" row shows (``Vol = 3.18``).
* eq. (4.8) is written without a jump compensator, and the analytic ``Gamma_jd`` of
  eqs. (7.10)-(7.11) is derived for that (non-martingale) dynamics; the paper's own Monte-Carlo
  columns are reproduced by the same uncompensated dynamics (e.g. Table 9, N = 1920: paper MC
  cost 34.31 vs 34.07 uncompensated / 35.51 compensated here, with 50,000 paths).  The
  simulator nevertheless defaults to the compensated (martingale) dynamics as requested by the
  project; both the analytic and the Monte-Carlo functions take ``compensate_jumps`` so that
  consistent pairs can be formed (``scripts/sepp_tables.py`` reports both).
* The paper's MC "Costs" column excludes the deterministic initial hedge cost
  ``k/2 S(t0)|Delta(t0)|`` (0.22 / 1.70 in notional units), which is booked in ``u`` instead;
  :class:`MCResult` follows that split (``mean_cost`` vs ``initial_cost``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy.special import ndtr

__all__ = [
    "Q_CONST",
    "SeppCase",
    "CASE_I",
    "CASE_II",
    "SharpeCoefficients",
    "MCResult",
    "cash_gamma",
    "bs_price",
    "bs_delta",
    "quadratic_mgf",
    "jd_Q",
    "df_coefficients",
    "jd_coefficients",
    "coefficients",
    "sharpe",
    "optimal_N",
    "optimal_N_cubic",
    "price_band",
    "delta_band",
    "simulate_time_based",
    "time_based_table",
    "PAPER_TABLE2",
    "PAPER_TIME_BASED_TABLES",
    "PAPER_FREQ_LABELS",
]

Model = Literal["df", "jd"]

#: q = pi sqrt(3) / 4, eq. (4.4) / (7.8): ratio of the exact integral int_0^T T^2/sqrt(T^2-t^2) dt
#: = pi/2 to its mid-point approximation 2/sqrt(3).
Q_CONST = math.pi * math.sqrt(3.0) / 4.0


# --------------------------------------------------------------------------------------------
# Black-Scholes-Merton building blocks (zero rates and dividends, Section 2.1 assumption 1)
# --------------------------------------------------------------------------------------------
def cash_gamma(tau, S, K, sigma):
    """Option cash-gamma ``Gamma(t, T, S; sigma) = 1/2 S^2 U_SS``, eq. (2.4), ``tau = T - t``.

    Written in the paper's form ``K / (2 sqrt(2 pi tau sigma^2)) exp(-d2^2 / 2)`` with
    ``d2 = (ln(S/K) - tau sigma^2 / 2) / sqrt(tau sigma^2)``; identical to
    ``S phi(d1) / (2 sigma sqrt(tau))`` because ``S phi(d1) = K phi(d2)`` when rates are zero.
    Call and put share the same gamma.
    """
    v = np.asarray(tau, dtype=float) * sigma**2
    d2 = (np.log(np.asarray(S, dtype=float) / K) - 0.5 * v) / np.sqrt(v)
    return K / (2.0 * np.sqrt(2.0 * np.pi * v)) * np.exp(-0.5 * d2**2)


def _d1(S, K, sigma, tau):
    sq = sigma * np.sqrt(tau)
    return (np.log(S / K) + 0.5 * sq**2) / sq


def bs_price(S, K, sigma, tau, option: str = "call"):
    """BSM value ``U(t, S; sigma)`` solving eq. (2.1) (zero rates), for ``tau = T - t > 0``."""
    S = np.asarray(S, dtype=float)
    d1 = _d1(S, K, sigma, tau)
    d2 = d1 - sigma * np.sqrt(tau)
    if option == "call":
        return S * ndtr(d1) - K * ndtr(d2)
    if option == "put":
        return K * ndtr(-d2) - S * ndtr(-d1)
    raise ValueError(option)


def bs_delta(S, K, sigma, tau, option: str = "call"):
    """BSM delta ``Delta(t, S; sigma) = U_S`` (Section 2.1), for ``tau = T - t > 0``."""
    S = np.asarray(S, dtype=float)
    d1 = _d1(S, K, sigma, tau)
    if option == "call":
        return ndtr(d1)
    if option == "put":
        return ndtr(d1) - 1.0
    raise ValueError(option)


def terminal_delta(S_T, K, option: str = "call"):
    """Delta at maturity used in eq. (5.1): ``1`` (``-1``) if the call (put) is in the money."""
    S_T = np.asarray(S_T, dtype=float)
    if option == "call":
        return (S_T > K).astype(float)
    if option == "put":
        return -(S_T < K).astype(float)
    raise ValueError(option)


def payoff(S_T, K, option: str = "call"):
    S_T = np.asarray(S_T, dtype=float)
    return np.maximum(S_T - K, 0.0) if option == "call" else np.maximum(K - S_T, 0.0)


# --------------------------------------------------------------------------------------------
# Case specification (Table 1)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SeppCase:
    """Parameters of one of the paper's illustration cases (Table 1, Section 5.1).

    ``sigma_r`` is the realised volatility of the *diffusion* model.  For the jump-diffusion
    the paper keeps the expected quadratic variation unchanged, so the diffusion part gets
    ``sigma_r_jd = sqrt(sigma_r^2 - lam nu^2)`` (14.14% / 22.91% in Table 1) and
    ``theta_jd = sigma_r_jd^2 + lam nu^2 = sigma_r^2``, eq. (4.9).
    """

    name: str
    sigma_i: float  #: implied BSM volatility (option priced and hedged at this vol)
    sigma_r: float  #: realised volatility under P (diffusion model)
    k: float  #: proportional transaction cost k = 2 (ask - bid) / (ask + bid), k/2 paid per trade
    T: float = 1.0  #: option maturity (years)
    S0: float = 1.0  #: spot
    K: float = 1.0  #: strike
    lam: float = 1.0  #: jump intensity lambda of the Poisson process N(t) in eq. (4.8)
    nu: float = -0.05  #: constant jump in log-price, eq. (4.8)
    option: str = "call"
    notional_scale: float = 1000.0  #: trade notional = notional_scale / Gamma(0, T, S; sigma_i)

    # ---- derived quantities -------------------------------------------------------------
    @property
    def theta_jd(self) -> float:
        """Expected quadratic variation of ln S under the JD, eq. (4.9) (= sigma_r^2 by design)."""
        return self.sigma_r**2

    @property
    def sigma_r_jd(self) -> float:
        """Diffusion volatility of the JD model, Section 5.1 ("adjusted by lam nu^2")."""
        v = self.sigma_r**2 - self.lam * self.nu**2
        if v <= 0:
            raise ValueError("lam * nu^2 exceeds sigma_r^2: no admissible diffusion volatility")
        return math.sqrt(v)

    @property
    def gamma0(self) -> float:
        """Cash-gamma at inception ``Gamma(0, T, S; sigma_i)``, eq. (2.4)."""
        return float(cash_gamma(self.T, self.S0, self.K, self.sigma_i))

    @property
    def notional(self) -> float:
        """Trade notional ``1000 / Gamma(0, T, S; sigma_i)`` of Section 5.1 (830 / 1521)."""
        return self.notional_scale / self.gamma0

    @property
    def delta0(self) -> float:
        """Initial delta ``Delta(t0, S)`` (BSM at the implied vol)."""
        return float(bs_delta(self.S0, self.K, self.sigma_i, self.T, self.option))

    @property
    def initial_hedge_cost(self) -> float:
        """Cost to enter the hedge ``k/2 S(t0) |Delta(t0, S)|`` (Sections 4.1-4.2, eq. (5.1))."""
        return 0.5 * self.k * self.S0 * abs(self.delta0)

    def diffusion_vol(self, model: Model) -> float:
        return self.sigma_r if model == "df" else self.sigma_r_jd

    def quadratic_variance(self, model: Model) -> float:
        """Expected realised variance of ln S: sigma_r^2 (DF) or theta_jd of eq. (4.9) (JD)."""
        return self.sigma_r**2 if model == "df" else self.theta_jd


#: Case I: option on a liquid index / ETF, implied vol at a 10% premium to realised, k = 0.001.
CASE_I = SeppCase(name="I", sigma_i=0.165, sigma_r=0.15, k=0.001, lam=1.0, nu=-0.05)
#: Case II: option on a high-beta stock, implied vol at a 20% premium to realised, k = 0.004.
CASE_II = SeppCase(name="II", sigma_i=0.30, sigma_r=0.25, k=0.004, lam=1.0, nu=-0.10)


# --------------------------------------------------------------------------------------------
# Appendix A helpers
# --------------------------------------------------------------------------------------------
def quadratic_mgf(q2, q1, mu, var):
    """``Z(q2, q1; mu, var) = E[exp(-q2 X^2 - q1 X)]`` for ``X ~ N(mu, var)``, eq. (7.2).

    ``Z = exp(C^2 / (2 (2B + 1)) - A) / sqrt(2B + 1)`` with ``B = q2 var``,
    ``C = (2 mu q2 + q1) sqrt(var)``, ``A = q2 mu^2 + q1 mu`` (requires ``q2 > 0``).
    """
    B = q2 * var
    C = (2.0 * mu * q2 + q1) * np.sqrt(var)
    A = q2 * mu**2 + q1 * mu
    return np.exp(0.5 * C**2 / (2.0 * B + 1.0) - A) / np.sqrt(2.0 * B + 1.0)


def _q_constants(case: SeppCase) -> tuple[float, float]:
    """``q2, q1`` of eq. (7.6): ``Gamma^2(T/2, T, S e^X; sigma_i) = Gamma^2(0, T/2, S; sigma_i) e^{-q2 X^2 - q1 X}``.

    ``q2 = 1 / (T sigma_i^2 / 2)``, ``q1 = 2 (ln(S/K) - T sigma_i^2 / 4) / (T sigma_i^2 / 2)``.
    (For ``Gamma`` itself the exponents are ``q2/2, q1/2``, used in (7.10).)
    """
    half = 0.5 * case.T * case.sigma_i**2
    q2 = 1.0 / half
    q1 = 2.0 * (math.log(case.S0 / case.K) - 0.25 * case.T * case.sigma_i**2) / half
    return q2, q1


def jd_Q(case: SeppCase, horizon: float, q2: float, q1: float, compensate_jumps: bool = False,
         tol: float = 1e-15, max_jumps: int = 500) -> float:
    """``Q_jd(T'; q2, q1) = E[exp(-q2 X^2(T') - q1 X(T'))]`` under the jump-diffusion, eq. (7.11).

    Conditioning on ``m`` jumps, ``X(T') ~ N(-sigma_r^2 T'/2 + m nu, sigma_r^2 T')`` so
    ``Q = sum_m Pois(m; lam T') Z(q2, q1; -sigma_r^2 T'/2 + m nu, sigma_r^2 T')``.

    ``compensate_jumps=True`` adds the martingale drift correction ``-lam (e^nu - 1) T'`` to the
    conditional mean (dynamics (4.8) with a compensated Poisson process); the paper's eq. (7.11)
    corresponds to ``False``.  The Poisson sum is truncated once the remaining mass is below
    ``tol`` (``Z <= 1``).
    """
    sr2 = case.sigma_r_jd**2
    lam_T = case.lam * horizon
    mu0 = -0.5 * sr2 * horizon
    if compensate_jumps:
        mu0 -= case.lam * (math.exp(case.nu) - 1.0) * horizon
    var = sr2 * horizon
    total, w, m = 0.0, math.exp(-lam_T), 0
    while True:
        total += w * float(quadratic_mgf(q2, q1, mu0 + m * case.nu, var))
        m += 1
        w *= lam_T / m
        if (m > lam_T and w < tol) or m >= max_jumps:
            break
    return total


# --------------------------------------------------------------------------------------------
# Sharpe-ratio coefficients u, c, p, f (Section 3.1 - 3.2, 4.1 - 4.2, Appendix A)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SharpeCoefficients:
    """Coefficients of eqs. (3.9)-(3.12), per unit notional.

    ``U(N) = u`` (expected P&L net of the initial hedge cost, independent of N),
    ``C(N) = c sqrt(N)`` (expected transaction costs), ``V(N) = p/N + f`` (P&L variance).
    """

    u: float
    c: float
    p: float
    f: float
    T: float
    model: str
    case: str
    #: expected P&L *before* the initial hedge cost and jump re-hedging costs, eq. (4.3)/(7.9)
    U: float
    #: expected cash-gamma E[Gamma(T/2, T, S*; sigma_i)] -- Gamma_df (7.4) / Gamma_jd (7.10)
    gamma_bar: float
    #: E[Gamma^2(T/2, T, S*; sigma_i)] -- Gamma2_df (7.6) / Gamma2_jd (7.13)
    gamma2_bar: float
    #: expected quadratic variation (sigma_r^2 or theta_jd)
    theta: float
    #: constant part of the expected transaction costs (JD: k lam T |nu| Gamma_jd, eq. (4.10))
    cost_const: float = 0.0

    def expected_pnl(self, N):
        """``u - c sqrt(N)``: expected P&L net of all expected transaction costs."""
        return self.u - self.c * np.sqrt(np.asarray(N, dtype=float))

    def expected_cost(self, N):
        """``C(N) = c sqrt(N)``, eq. (3.10) (JD: plus the constant jump term, eq. (4.10))."""
        return self.c * np.sqrt(np.asarray(N, dtype=float)) + self.cost_const

    def variance(self, N):
        """``V(N) = p / N + f``, eq. (3.11)."""
        return self.p / np.asarray(N, dtype=float) + self.f

    def volatility(self, N):
        return np.sqrt(self.variance(N))

    def sharpe(self, N):
        """``S(N) = (1/sqrt(T)) (u - c sqrt(N)) / sqrt(p/N + f)``, eq. (3.12)."""
        return sharpe(self, N)

    def as_dict(self) -> dict:
        return {"u": self.u, "c": self.c, "p": self.p, "f": self.f}


def sharpe(coef: SharpeCoefficients, N):
    """Sharpe ratio of the time-based strategy, eq. (3.12)."""
    N = np.asarray(N, dtype=float)
    return (coef.u - coef.c * np.sqrt(N)) / np.sqrt(coef.p / N + coef.f) / math.sqrt(coef.T)


def df_coefficients(case: SeppCase, simplified_gamma2: bool = False) -> SharpeCoefficients:
    """Diffusion model, Section 4.1 and Appendix 7.1.

    * ``Gamma_df = Gamma(0, T, S; sqrt((sigma_r^2 + sigma_i^2)/2))``, eq. (7.4)
      (= E[Gamma(T/2, T, S*; sigma_i)], the mid-point rule of (7.3));
    * ``Gamma2_df = Gamma^2(0, T/2, S; sigma_i) Z(q2, q1; -T sigma_r^2/4, T sigma_r^2/2)``,
      eq. (7.6) (``simplified_gamma2=True`` uses the exponent-free (7.7) instead, which gives
      ``p = 0.2463%`` rather than the paper's ``0.2461%`` for case I);
    * ``U_df = (sigma_i^2 - sigma_r^2) T Gamma_df``, eq. (4.3);
      ``u_df = U_df - k/2 S |Delta(t0, S)|``;
    * ``c_df = k T sqrt(2 sigma_r^2 / (pi T)) Gamma_df``, eq. (4.5);
    * ``p_df = 2 q sigma_r^4 T^2 Gamma2_df``, ``f_df = (sigma_i^2 - sigma_r^2)^2 T^2 (Gamma2_df - Gamma_df^2)``,
      eq. (4.4) with ``q = pi sqrt(3)/4``.
    """
    T, si, sr, k = case.T, case.sigma_i, case.sigma_r, case.k
    sig_bar = math.sqrt(0.5 * (sr**2 + si**2))
    gamma_bar = float(cash_gamma(T, case.S0, case.K, sig_bar))  # (7.4)
    gamma_half = float(cash_gamma(0.5 * T, case.S0, case.K, si))  # Gamma(0, T/2, S; sigma_i)
    if simplified_gamma2:
        gamma2_bar = gamma_half**2 / math.sqrt(2.0 * sr**2 / si**2 + 1.0)  # (7.7)
    else:
        q2, q1 = _q_constants(case)
        gamma2_bar = gamma_half**2 * float(quadratic_mgf(q2, q1, -0.25 * T * sr**2, 0.5 * T * sr**2))  # (7.6)
    U = (si**2 - sr**2) * T * gamma_bar  # (4.3)
    u = U - case.initial_hedge_cost
    c = k * T * math.sqrt(2.0 * sr**2 / (math.pi * T)) * gamma_bar  # (4.5)
    p = 2.0 * Q_CONST * sr**4 * T**2 * gamma2_bar  # (4.4)
    f = (si**2 - sr**2) ** 2 * T**2 * (gamma2_bar - gamma_bar**2)  # (4.4)
    return SharpeCoefficients(u=u, c=c, p=p, f=f, T=T, model="df", case=case.name, U=U,
                              gamma_bar=gamma_bar, gamma2_bar=gamma2_bar, theta=sr**2)


def jd_coefficients(case: SeppCase, compensate_jumps: bool = False) -> SharpeCoefficients:
    """Jump-diffusion model, Section 4.2 and Appendix 7.2.

    * ``theta_jd = sigma_r^2 + lam nu^2``, eq. (4.9) (``sigma_r`` is the JD diffusion vol);
    * ``Gamma_jd = Gamma(0, T/2, S; sigma_i) Q_jd(T/2; q2/2, q1/2)``, eq. (7.10);
      ``Gamma2_jd = Gamma^2(0, T/2, S; sigma_i) Q_jd(T/2; q2, q1)``, eq. (7.13);
    * ``U_jd = (sigma_i^2 - theta_jd) T Gamma_jd``, eq. (7.9);
      ``u_jd = U_jd - k lam T |nu| Gamma_jd - k/2 S |Delta(t0, S)|`` (Section 4.2);
    * ``c_jd = k T sqrt(2 sigma_r^2 / (pi T)) Gamma_jd``, eq. (4.10);
    * ``p_jd = q Gamma2_jd T^2 (2 sigma_r^4 + lam sigma_r^2 nu^2)``,
      ``f_jd = q Gamma2_jd T lam nu^4 + ((sigma_i^2 - theta_jd) T)^2 (Gamma2_jd - Gamma_jd^2)``
      (Section 4.2, from (7.12) and the realised-variance variance (7.14)).

    ``compensate_jumps`` is forwarded to :func:`jd_Q` (see there); the paper's numbers
    correspond to the default ``False``.
    """
    T, si, k = case.T, case.sigma_i, case.k
    sr = case.sigma_r_jd
    lam, nu = case.lam, case.nu
    theta = sr**2 + lam * nu**2  # (4.9)
    gamma_half = float(cash_gamma(0.5 * T, case.S0, case.K, si))
    q2, q1 = _q_constants(case)
    gamma_bar = gamma_half * jd_Q(case, 0.5 * T, 0.5 * q2, 0.5 * q1, compensate_jumps)  # (7.10)
    gamma2_bar = gamma_half**2 * jd_Q(case, 0.5 * T, q2, q1, compensate_jumps)  # (7.13)
    U = (si**2 - theta) * T * gamma_bar  # (7.9)
    cost_const = k * lam * T * abs(nu) * gamma_bar  # (4.10), jump re-hedging costs
    u = U - cost_const - case.initial_hedge_cost
    c = k * T * math.sqrt(2.0 * sr**2 / (math.pi * T)) * gamma_bar  # (4.10)
    p = Q_CONST * gamma2_bar * T**2 * (2.0 * sr**4 + lam * sr**2 * nu**2)
    f = Q_CONST * gamma2_bar * T * lam * nu**4 + ((si**2 - theta) * T) ** 2 * (gamma2_bar - gamma_bar**2)
    return SharpeCoefficients(u=u, c=c, p=p, f=f, T=T, model="jd", case=case.name, U=U,
                              gamma_bar=gamma_bar, gamma2_bar=gamma2_bar, theta=theta,
                              cost_const=cost_const)


def coefficients(case: SeppCase, model: Model, **kwargs) -> SharpeCoefficients:
    """Dispatch to :func:`df_coefficients` / :func:`jd_coefficients`."""
    if model == "df":
        return df_coefficients(case, **kwargs)
    if model == "jd":
        return jd_coefficients(case, **kwargs)
    raise ValueError(f"unknown model {model!r} (only 'df' and 'jd' are implemented)")


# --------------------------------------------------------------------------------------------
# Optimal hedging frequency (Section 3.2)
# --------------------------------------------------------------------------------------------
def optimal_N_cubic(coef: SharpeCoefficients, R_coefficient: float = 8.0 / 27.0) -> float:
    """Continuous stationary point of (3.12) via the cubic of eq. (3.14).

    Stationarity (3.13): ``-2cp/N + up/(N sqrt N) - cf = 0``; with ``m = 1/sqrt(N)`` this is
    ``m^3 - (2c/u) m^2 - cf/(up) = 0`` whose single real root (Press et al. 1992, Section 5.6) is
    ``m = A + Q/A + 2c/(3u)``, ``A = (|R| + sqrt(R^2 - Q^3))^(1/3)``, ``Q = 4/9 (c/u)^2``,
    ``R = -(R_coefficient (c/u)^3 + cf/(2up))``.

    The algebra gives ``R_coefficient = 8/27`` (``2 a^3 / 54`` with ``a = -2c/u``); the paper
    prints ``1/3``.  Pass ``R_coefficient=1/3`` to reproduce the paper's printed N* (239 / 129);
    the default is the self-consistent value (it reduces to (4.6), ``N* = (u/2c)^2``, when f = 0).
    """
    u, c, p, f = coef.u, coef.c, coef.p, coef.f
    if c <= 0:
        raise ValueError("c must be positive")
    r = c / u
    if f == 0.0 and R_coefficient == 8.0 / 27.0:
        return (u / (2.0 * c)) ** 2  # (4.6)
    Q = 4.0 / 9.0 * r**2
    R = -(R_coefficient * r**3 + 0.5 * c * f / (u * p))
    D = R**2 - Q**3
    if D < 0:
        # With 8/27 and positive coefficients D = (16/27)(c/u)^3 cf/(2up) + ... > 0 algebraically;
        # for f -> 0 it is only rounding noise (R^2 and Q^3 coincide), so clamp it.
        if D > -1e-9 * Q**3:
            D = 0.0
        else:  # only possible for exotic / negative inputs
            raise ValueError("cubic (3.14) has three real roots; use optimal_N(method='grid')")
    A = (abs(R) + math.sqrt(D)) ** (1.0 / 3.0)
    m = A + Q / A + 2.0 * r / 3.0
    return 1.0 / m**2


def optimal_N(coef: SharpeCoefficients, method: Literal["grid", "cubic", "cubic_paper"] = "grid",
              N_max: int | None = None) -> int:
    """Optimal number of re-hedges ``N*`` maximising the Sharpe ratio (3.12).

    * ``"grid"`` (default): exact maximiser over the integers ``1..N_max`` (robust 1-D search;
      S(N) is unimodal, Section 3.2);
    * ``"cubic"``: ``round(1/m^2)`` from the correctly derived cubic (3.14);
    * ``"cubic_paper"``: the same with the paper's printed coefficient ``1/3`` (reproduces the
      paper's N* = 239 / 129).
    """
    if method == "cubic":
        return int(round(optimal_N_cubic(coef)))
    if method == "cubic_paper":
        return int(round(optimal_N_cubic(coef, R_coefficient=1.0 / 3.0)))
    if method != "grid":
        raise ValueError(method)
    if N_max is None:
        try:
            n_cont = optimal_N_cubic(coef)
        except ValueError:
            n_cont = (coef.u / (2.0 * coef.c)) ** 2
        N_max = int(max(4.0 * n_cont, 50.0)) + 10
    grid = np.arange(1, N_max + 1)
    return int(grid[np.argmax(sharpe(coef, grid))])


# --------------------------------------------------------------------------------------------
# Price- and delta-band conversions (Section 3)
# --------------------------------------------------------------------------------------------
def price_band(case: SeppCase, N, model: Model = "df"):
    """Price band ``alpha_S = sqrt(T) sigma_r / sqrt(N)`` equivalent to frequency N, eq. (3.5).

    For the jump-diffusion ``sigma_r^2`` is replaced by ``theta_jd`` of (4.9) (end of Section 3),
    so with the paper's parametrisation the band is identical for DF and JD.
    """
    sig2 = case.quadratic_variance(model)
    return math.sqrt(case.T * sig2) / np.sqrt(np.asarray(N, dtype=float))


def delta_band(case: SeppCase, N, model: Model = "df", gamma_maturity: Literal["half", "full"] = "half"):
    """Delta band ``alpha_Delta = alpha_S |S U_SS(0, S)|`` equivalent to frequency N, eqs. (3.7)-(3.8).

    ``U_SS(0, S) = 2/S^2 Gamma(0, T/2, S; sqrt((sigma_r^2 + sigma_i^2)/2))`` as printed in (3.7)
    (``gamma_maturity="half"``; matches Tables 6, 8, 10, ...).  Table 4 (DF, case I) instead uses
    the full-maturity expected gamma ``Gamma_df = Gamma(0, T, S; sigma_bar)`` of (4.2)/(7.4)
    (``gamma_maturity="full"``, alpha_Delta = 0.0245 at N = 239).
    """
    sig_bar = math.sqrt(0.5 * (case.quadratic_variance(model) + case.sigma_i**2))
    tau = 0.5 * case.T if gamma_maturity == "half" else case.T
    u_ss = 2.0 / case.S0**2 * float(cash_gamma(tau, case.S0, case.K, sig_bar))
    return price_band(case, N, model) * abs(case.S0 * u_ss)


# --------------------------------------------------------------------------------------------
# Monte Carlo of the time-based delta hedge with the exact accounting of eq. (5.1)
# --------------------------------------------------------------------------------------------
@dataclass
class MCResult:
    """Per-unit-notional Monte-Carlo statistics of the time-based strategy (multiply by
    :attr:`notional` for the paper's table convention; see :meth:`scaled`)."""

    case: str
    model: str
    N: int
    n_paths: int
    compensate_jumps: bool
    notional: float
    T: float
    mean_pnl: float  #: E[P], eq. (5.1) (net of *all* transaction costs, initial hedge included)
    std_pnl: float  #: sample standard deviation of P (ddof = 1)
    #: E[sum_{n=1..N} (k/2) S(t_n) |Delta_n - Delta_{n-1}|]: re-hedging costs incl. the final unwind,
    #: the Monte-Carlo analogue of C(N) = c sqrt(N), eq. (3.10).  Like the paper's MC "Costs"
    #: column it EXCLUDES the deterministic initial hedge cost, which the paper books in u.
    mean_cost: float
    initial_cost: float  #: (k/2) S(t0) |Delta(t0)|, the -dPi_0 term of (5.1) (deterministic)
    skew_pnl: float
    mean_pnl_approx: float  #: E of the approximate P&L (2.3) minus the approximate costs (2.5) and dPi_0
    mean_cost_approx: float  #: E of the approximate re-hedging costs (2.5)
    mean_S_T: float  #: E[S(T)] / S0 - martingale diagnostic
    pnl: np.ndarray | None = field(default=None, repr=False)

    @property
    def sharpe(self) -> float:
        """``(1/sqrt T) E[P] / std[P]`` - the Monte-Carlo analogue of (3.12)."""
        return self.mean_pnl / self.std_pnl / math.sqrt(self.T)

    @property
    def stderr_pnl(self) -> float:
        return self.std_pnl / math.sqrt(self.n_paths)

    @property
    def mean_cost_total(self) -> float:
        """All transaction costs paid along the path: initial hedge + re-hedging + final unwind."""
        return self.mean_cost + self.initial_cost

    def scaled(self) -> dict:
        """Table convention of Section 5.1: P&L, Vol, Costs multiplied by the trade notional."""
        n = self.notional
        return {"N": self.N, "pnl": self.mean_pnl * n, "vol": self.std_pnl * n,
                "cost": self.mean_cost * n, "cost_total": self.mean_cost_total * n, "sharpe": self.sharpe,
                "stderr": self.stderr_pnl * n, "pnl_approx": self.mean_pnl_approx * n,
                "cost_approx": self.mean_cost_approx * n}


def _simulate_log_returns(case: SeppCase, model: Model, n_paths: int, N: int, rng: np.random.Generator,
                          compensate_jumps: bool) -> np.ndarray:
    """Log-returns over the N uniform intervals.

    DF, eq. (4.1): ``dln S = -sigma_r^2/2 dt + sigma_r dW`` (S is a P-martingale).
    JD, eq. (4.8): ``dS/S = sigma_r dW + (e^nu - 1) dN``, i.e.
    ``dln S = -sigma_r^2/2 dt + sigma_r dW + nu dN``; with ``compensate_jumps`` the drift
    ``-lam (e^nu - 1) dt`` is added so that ``E[S(t)] = S0`` (compound-Poisson compensator).
    """
    dt = case.T / N
    sig = case.diffusion_vol(model)
    x = rng.standard_normal((n_paths, N))
    x *= sig * math.sqrt(dt)
    x += -0.5 * sig**2 * dt
    if model == "jd":
        jumps = rng.poisson(case.lam * dt, size=(n_paths, N))
        x += case.nu * jumps
        if compensate_jumps:
            x -= case.lam * (math.exp(case.nu) - 1.0) * dt
    return x


def simulate_time_based(case: SeppCase, N: int, n_paths: int = 2000, model: Model = "df", seed: int | None = 0,
                        compensate_jumps: bool = True, batch_size: int = 1000, keep_pnl: bool = False,
                        approx: bool = True) -> MCResult:
    """Monte-Carlo of the time-based delta hedge of a short option, P&L accounting of eq. (5.1).

    ``P = sum_{n=0}^N dPi_n`` with ``dPi_0 = -(k/2) S(t0) |Delta(t0)|`` and, for n = 1..N,
    ``dPi_n = [Pi_n - Pi_{n-1}] - S(t_n)[Delta_n - Delta_{n-1}] - (k/2) S(t_n)|Delta_n - Delta_{n-1}|``,
    ``Pi_n = S(t_n) Delta_n - U(t_n, S)`` (accrual rate r_n = 0).  At maturity ``U = payoff`` and
    ``Delta_N = 1`` (``-1``) if the call (put) is in the money, so the final hedge is unwound into
    the exercise position at cost.  Deltas and values are BSM at the implied vol ``sigma_i``.

    Returns per-unit-notional statistics; :meth:`MCResult.scaled` gives the paper's table units.
    ``approx=True`` additionally evaluates the paper's approximate realised P&L (2.3) and costs
    (2.5) along the same paths (diagnostic for the analytic formulas).
    """
    if model not in ("df", "jd"):
        raise ValueError(model)
    rng = np.random.default_rng(seed)
    T, K, k, si, opt = case.T, case.K, case.k, case.sigma_i, case.option
    dt = T / N
    tau = T - np.arange(N + 1) * dt  # time to maturity at t_0..t_N
    pnl_chunks, cost_chunks, approx_pnl_chunks, approx_cost_chunks, s_t_sum = [], [], [], [], 0.0
    done = 0
    while done < n_paths:
        b = min(batch_size, n_paths - done)
        x = _simulate_log_returns(case, model, b, N, rng, compensate_jumps)
        S = np.empty((b, N + 1))
        S[:, 0] = case.S0
        S[:, 1:] = case.S0 * np.exp(np.cumsum(x, axis=1))
        del x
        delta = np.empty_like(S)
        U = np.empty_like(S)
        delta[:, :N] = bs_delta(S[:, :N], K, si, tau[:N], opt)
        U[:, :N] = bs_price(S[:, :N], K, si, tau[:N], opt)
        delta[:, N] = terminal_delta(S[:, N], K, opt)
        U[:, N] = payoff(S[:, N], K, opt)
        Pi = S * delta - U  # Pi(t_n, S)
        d_delta = np.diff(delta, axis=1)  # Delta_n - Delta_{n-1}
        S_n = S[:, 1:]
        trade_cost = 0.5 * k * S_n * np.abs(d_delta)
        d_pi = np.diff(Pi, axis=1) - S_n * d_delta - trade_cost
        cost0 = 0.5 * k * S[:, 0] * np.abs(delta[:, 0])  # -dPi_0 of (5.1), deterministic
        pnl_chunks.append(-cost0 + d_pi.sum(axis=1))
        cost_chunks.append(trade_cost.sum(axis=1))  # re-hedging costs only (paper's MC "Costs" column)
        s_t_sum += float(S[:, N].sum())
        if approx:
            ret = S_n / S[:, :-1] - 1.0
            gam = cash_gamma(tau[:-1], S[:, :-1], K, si)  # Gamma(t_{n-1}, T, S*; sigma_i)
            approx_cost = k * (S_n / S[:, :-1]) * np.abs(ret) * gam  # (2.5)
            approx_pnl = (si**2 * dt - ret**2) * gam  # (2.3)
            approx_pnl_chunks.append(approx_pnl.sum(axis=1) - approx_cost.sum(axis=1) - cost0)
            approx_cost_chunks.append(approx_cost.sum(axis=1))
        done += b
    pnl = np.concatenate(pnl_chunks)
    cost = np.concatenate(cost_chunks)
    mean, std = float(pnl.mean()), float(pnl.std(ddof=1))
    skew = float(((pnl - mean) ** 3).mean() / std**3)
    return MCResult(
        case=case.name, model=model, N=N, n_paths=n_paths, compensate_jumps=compensate_jumps,
        notional=case.notional, T=T, mean_pnl=mean, std_pnl=std, mean_cost=float(cost.mean()),
        initial_cost=case.initial_hedge_cost, skew_pnl=skew,
        mean_pnl_approx=float(np.concatenate(approx_pnl_chunks).mean()) if approx else math.nan,
        mean_cost_approx=float(np.concatenate(approx_cost_chunks).mean()) if approx else math.nan,
        mean_S_T=s_t_sum / n_paths / case.S0, pnl=pnl if keep_pnl else None,
    )


# --------------------------------------------------------------------------------------------
# Table helpers (Section 5 conventions)
# --------------------------------------------------------------------------------------------
PAPER_FREQ_LABELS = {15: "1 per m", 30: "2 per m", 60: "1 per w", 120: "2 per w", 240: "1 per d",
                     480: "2 per d", 960: "4 per d", 1920: "8 per d"}
PAPER_N_GRID = (15, 30, 60, 120, 240, 480, 960, 1920)


def time_based_table(case: SeppCase, model: Model, Ns: Sequence[int] | None = None, n_paths: int | None = 2000,
                     seed: int = 0, analytic_kwargs: dict | None = None, mc_kwargs: dict | None = None,
                     include_optimal: bool = True) -> list[dict]:
    """Rows of Tables 3 / 5 / 7 / 9: analytic (and optionally Monte-Carlo) P&L, Vol, Costs, Sharpe
    for each hedging frequency, in the paper's notional units (``x notional``).

    ``n_paths=None`` skips the Monte Carlo.  ``analytic_kwargs`` / ``mc_kwargs`` are forwarded to
    :func:`coefficients` / :func:`simulate_time_based` (e.g. ``compensate_jumps``).
    """
    coef = coefficients(case, model, **(analytic_kwargs or {}))
    Ns = list(PAPER_N_GRID if Ns is None else Ns)
    if include_optimal:
        Ns = [optimal_N(coef)] + Ns
    rows = []
    notional = case.notional
    for i, N in enumerate(Ns):
        row = {
            "freq": "Optimal" if (include_optimal and i == 0) else PAPER_FREQ_LABELS.get(N, ""),
            "N": int(N),
            "an_pnl": float(coef.expected_pnl(N)) * notional,
            "an_vol": float(coef.volatility(N)) * notional,
            "an_cost": float(coef.expected_cost(N)) * notional,
            "an_sharpe": float(coef.sharpe(N)),
        }
        if n_paths:
            res = simulate_time_based(case, int(N), n_paths=n_paths, model=model, seed=seed + i, **(mc_kwargs or {}))
            s = res.scaled()
            row.update({"mc_pnl": s["pnl"], "mc_vol": s["vol"], "mc_cost": s["cost"], "mc_sharpe": s["sharpe"],
                        "mc_stderr": s["stderr"], "mc_cost_total": s["cost_total"], "mc_skew": res.skew_pnl,
                        "mc_pnl_approx": s["pnl_approx"], "mc_cost_approx": s["cost_approx"],
                        "mc_mean_S_T": res.mean_S_T})
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# Reference values transcribed from the paper (for tests / side-by-side comparison)
# --------------------------------------------------------------------------------------------
#: Table 2 (DF and JD columns).  u, c, p, f, C(N*), u-C(N*), sqrt(V(N*)) are in percent.
PAPER_TABLE2 = {
    ("I", "df"): dict(u=0.5692, c=0.0151, p=0.2461, f=0.0004, N_star=239, C=0.2334, u_minus_C=0.3358, sqrtV=0.3781, S=0.89),
    ("I", "jd"): dict(u=0.5510, c=0.0139, p=0.2006, f=0.0020, N_star=138, C=0.1633, u_minus_C=0.3877, sqrtV=0.5877, S=0.66),
    ("II", "df"): dict(u=1.8558, c=0.0571, p=0.5998, f=0.0040, N_star=129, C=0.6485, u_minus_C=1.2073, sqrtV=0.9300, S=1.30),
    ("II", "jd"): dict(u=1.7628, c=0.0506, p=0.4423, f=0.0119, N_star=75, C=0.4382, u_minus_C=1.3246, sqrtV=1.3341, S=0.99),
}

#: Tables 3, 5 (DF) and 7, 9 (JD), time-based hedging.  Each row:
#: N -> (analytic P&L, Vol, Costs, Sharpe, MC P&L, Vol, Costs, Sharpe), notional units.
PAPER_TIME_BASED_TABLES = {
    ("I", "df"): {  # Table 3
        239: (2.79, 3.18, 1.94, 0.88, 2.80, 3.07, 1.98, 0.91),
        15: (4.24, 10.77, 0.49, 0.39, 4.31, 10.47, 0.51, 0.41),
        30: (4.04, 7.72, 0.69, 0.52, 4.04, 8.14, 0.72, 0.50),
        60: (3.75, 5.59, 0.97, 0.67, 3.73, 5.78, 1.01, 0.65),
        120: (3.35, 4.14, 1.37, 0.81, 3.32, 4.19, 1.36, 0.79),
        240: (2.78, 3.18, 1.94, 0.88, 2.62, 3.02, 1.95, 0.87),
        480: (1.98, 2.56, 2.74, 0.77, 1.99, 2.19, 2.74, 0.91),
        960: (0.84, 2.19, 3.88, 0.39, 0.84, 1.51, 3.89, 0.55),
        1920: (-0.76, 1.98, 5.49, -0.39, -0.75, 1.05, 5.47, -0.71),
    },
    ("II", "df"): {  # Table 5
        129: (18.36, 14.12, 9.86, 1.30, 18.28, 13.98, 10.03, 1.31),
        15: (24.86, 31.89, 3.36, 0.78, 25.19, 34.76, 3.61, 0.72),
        30: (23.47, 23.54, 4.76, 1.00, 24.62, 24.97, 5.02, 0.99),
        60: (21.50, 17.97, 6.73, 1.20, 22.04, 18.78, 6.93, 1.17),
        120: (18.71, 14.40, 9.51, 1.30, 18.95, 14.10, 9.65, 1.34),
        240: (14.77, 12.23, 13.45, 1.21, 14.48, 10.51, 13.56, 1.38),
        480: (9.20, 10.98, 19.02, 0.84, 9.40, 7.55, 19.15, 1.25),
        960: (1.32, 10.30, 26.90, 0.13, 1.24, 4.82, 26.99, 0.26),
        1920: (-9.82, 9.95, 38.05, -0.99, -9.81, 4.40, 38.02, -2.23),
    },
    ("I", "jd"): {  # Table 7
        138: (3.22, 4.84, 1.41, 0.66, 3.20, 4.89, 1.41, 0.66),
        15: (4.13, 10.28, 0.50, 0.40, 4.10, 11.01, 0.50, 0.37),
        30: (3.94, 7.72, 0.68, 0.51, 3.93, 8.45, 0.68, 0.46),
        60: (3.68, 6.04, 0.95, 0.61, 3.60, 6.45, 0.94, 0.56),
        120: (3.31, 5.00, 1.32, 0.66, 3.30, 5.21, 1.31, 0.63),
        240: (2.78, 4.38, 1.84, 0.63, 2.78, 4.34, 1.83, 0.64),
        480: (2.04, 4.04, 2.58, 0.51, 2.14, 3.81, 2.59, 0.56),
        960: (0.99, 3.86, 3.63, 0.26, 1.04, 3.51, 3.57, 0.29),
        1920: (-0.49, 3.77, 5.11, -0.13, -0.51, 3.27, 5.11, -0.16),
    },
    ("II", "jd"): {  # Table 9
        75: (20.15, 20.31, 7.08, 0.99, 20.30, 21.20, 7.13, 0.96),
        15: (23.83, 30.95, 3.40, 0.77, 23.74, 35.20, 3.43, 0.67),
        30: (22.60, 24.84, 4.63, 0.91, 22.47, 27.86, 4.56, 0.81),
        60: (20.86, 21.13, 6.38, 0.99, 20.66, 22.15, 6.29, 0.93),
        120: (18.39, 19.00, 8.84, 0.97, 18.43, 19.45, 8.81, 0.95),
        240: (14.90, 17.85, 12.33, 0.83, 15.63, 16.81, 12.24, 0.93),
        480: (9.96, 17.24, 17.27, 0.58, 10.79, 14.85, 17.31, 0.73),
        960: (2.99, 16.93, 24.25, 0.18, 3.66, 13.33, 23.95, 0.27),
        1920: (-6.88, 16.77, 34.11, -0.41, -5.51, 11.88, 34.31, -0.46),
    },
}
