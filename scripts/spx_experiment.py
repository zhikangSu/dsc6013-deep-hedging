"""R8 (paper Section 5.5, reduced): deep hedging on S&P 500 with a GJR-GARCH(1,1)-t market generator.

For every evaluation window (start dates every `--step` trading days from --first to --last):
  1. fit GJR-GARCH(1,1) with Student-t innovations (arch) on the trailing `--train_days` daily log
     returns of the S&P 500 (physical measure, zero mean);
  2. train a deep hedger (one network per day, inputs log S and log sigma, previous position) on
     simulated GARCH paths of T=30 trading days for a short ATM call, expected shortfall 0.75,
     no transaction costs (the paper uses rebalancing frequency instead of costs);
  3. evaluate on 100,000 fresh simulated paths and on the REAL 30-day path that follows the
     window, against the Black-Scholes delta hedge that uses the GARCH forecast of the average
     variance over the remaining life (the paper's "GARCH-filtered BS hedge").

    python scripts/spx_experiment.py --csv data/spx_daily.csv --out results/W3_R8_spx --windows 0:20 --device cuda:0
    python scripts/spx_experiment.py --aggregate --out results/W3_R8_spx
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

from deephedge.hedgers.deep import DeepHedger, pnl_from_deltas
from deephedge.pricing.bs import bs_delta, bs_price
from deephedge.risk.measures import cvar_oce, empirical_cvar
from deephedge.train.loop import recalibrate_bn

T_DAYS = 30
DT = 1.0 / 252.0


def load_returns(csv):
    df = pd.read_csv(csv, header=[0, 1], index_col=0)
    close = df["Close"].iloc[:, 0].astype(float)
    close.index = pd.to_datetime(close.index)
    r = 100.0 * np.log(close).diff().dropna()           # percent log returns
    return close, r


def fit_gjr(r_train: pd.Series):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(r_train, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
        res = am.fit(disp="off", show_warning=False)
    p = res.params
    return {"omega": float(p["omega"]), "alpha": float(p["alpha[1]"]), "gamma": float(p["gamma[1]"]),
            "beta": float(p["beta[1]"]), "nu": float(p["nu"]), "sigma2_last": float(res.conditional_volatility.iloc[-1] ** 2),
            "r_last": float(r_train.iloc[-1]), "loglik": float(res.loglikelihood)}


def filter_sigma2(params, r_hist: np.ndarray, sigma2_0: float):
    """Run the GJR recursion over realised returns; returns sigma2_{t} for t = 1..len(r)+1 (one-step-ahead)."""
    out = np.empty(len(r_hist) + 1)
    s2 = sigma2_0
    out[0] = s2
    for i, r in enumerate(r_hist):
        s2 = params["omega"] + (params["alpha"] + params["gamma"] * (r < 0)) * r * r + params["beta"] * s2
        out[i + 1] = s2
    return out


def forecast_avg_var(params, sigma2_next: float, h: int) -> float:
    """Average of E[sigma^2_{t+1..t+h}] given sigma^2_{t+1} (already known), symmetric innovations."""
    persist = params["alpha"] + 0.5 * params["gamma"] + params["beta"]
    s2 = sigma2_next
    tot = 0.0
    for _ in range(h):
        tot += s2
        s2 = params["omega"] + persist * s2
    return tot / h


@torch.no_grad()
def simulate(params, n, device, T=T_DAYS):
    nu = params["nu"]
    scale = math.sqrt(nu / (nu - 2.0))
    s2 = torch.full((n,), params["sigma2_last"], device=device)
    r_prev = torch.full((n,), params["r_last"], device=device)
    # first step uses the last observed return and variance
    log_s = torch.zeros(n, device=device)
    S = torch.empty(n, T + 1, device=device); SIG = torch.empty(n, T + 1, device=device)
    S[:, 0] = 1.0
    tdist = torch.distributions.StudentT(torch.tensor(nu, device=device))
    for k in range(T):
        s2 = params["omega"] + (params["alpha"] + params["gamma"] * (r_prev < 0).float()) * r_prev ** 2 + params["beta"] * s2
        SIG[:, k] = torch.sqrt(s2 / 1e4 * 252.0)              # annualised vol applicable to step k -> k+1
        z = tdist.sample((n,)) / scale
        r = torch.sqrt(s2) * z                                  # percent return
        log_s = log_s + r / 100.0
        S[:, k + 1] = torch.exp(log_s)
        r_prev = r
    SIG[:, T] = SIG[:, T - 1]
    return S * 100.0, SIG


def features(S, SIG):
    return torch.stack([torch.log(S[:, :-1]), torch.log(SIG[:, :-1])], dim=-1)


def bs_hedge_positions(params, S, SIG):
    """BS delta with the GARCH forecast of average variance over the remaining days (per path/step)."""
    n, T1 = S.shape
    T = T1 - 1
    pos = torch.empty(n, T, device=S.device, dtype=torch.float64)
    persist = params["alpha"] + 0.5 * params["gamma"] + params["beta"]
    for k in range(T):
        h = T - k
        s2 = (SIG[:, k].double() ** 2) / 252.0 * 1e4           # back to percent^2 per day
        tot = torch.zeros_like(s2); cur = s2
        for _ in range(h):
            tot = tot + cur
            cur = params["omega"] + persist * cur
        sig = torch.sqrt(tot / h / 1e4 * 252.0)
        pos[:, k] = bs_delta(S[:, k].double(), 100.0, sig, torch.full_like(sig, h * DT))
    return pos.unsqueeze(-1).to(S.dtype)


def train_hedger(params, device, n_iter=3000, batch=4096, lr=0.005, seed=0, log=print):
    torch.manual_seed(seed)
    model = DeepHedger(T_DAYS, 1, 2, hidden=20, use_prev=True).to(device)
    w = torch.nn.Parameter(torch.zeros((), device=device))
    opt = torch.optim.Adam(list(model.parameters()) + [w], lr=lr)
    n_const = int(0.6 * n_iter)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1.0 if it <= n_const else (0.06) ** ((it - n_const) / (n_iter - n_const)))
    model.train()
    for it in range(1, n_iter + 1):
        S, SIG = simulate(params, batch, device)
        d = model(features(S, SIG), S.unsqueeze(-1))
        pnl, _, _, _ = pnl_from_deltas(d, S.unsqueeze(-1), (S[:, -1] - 100.0).clamp_min(0.0), 0.0)
        loss = cvar_oce(pnl, 0.75, w)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step(); sched.step()
    # BN recalibration with fresh batches
    class _W:  # minimal world adapter for recalibrate_bn
        def sample(self, n, dev):
            S, SIG = simulate(params, n, dev)
            return None, features(S, SIG), S.unsqueeze(-1)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    model.train()
    with torch.no_grad():
        for _ in range(100):
            S, SIG = simulate(params, batch, device)
            model(features(S, SIG), S.unsqueeze(-1))
    for m in bns:
        m.momentum = 0.1
    model.eval()
    return model


@torch.no_grad()
def evaluate_window(model, params, close, r, start_idx, device, n_sim=100000):
    out = {}
    # simulated test set
    S, SIG = simulate(params, n_sim, device)
    Z = (S[:, -1] - 100.0).clamp_min(0.0)
    d_deep = model(features(S, SIG), S.unsqueeze(-1))
    d_bs = bs_hedge_positions(params, S, SIG)
    for name, d in (("deep", d_deep), ("bs_garch", d_bs)):
        pnl, _, _, _ = pnl_from_deltas(d, S.unsqueeze(-1), Z, 0.0)
        out[f"sim_{name}_mean"] = pnl.mean().item(); out[f"sim_{name}_std"] = pnl.std().item()
        out[f"sim_{name}_cvar75"] = empirical_cvar(pnl.double(), 0.75).item(); out[f"sim_{name}_cvar95"] = empirical_cvar(pnl.double(), 0.95).item()
    # real path: the T_DAYS returns after the training window
    r_real = r.iloc[start_idx:start_idx + T_DAYS].to_numpy()
    s2_path = filter_sigma2(params, np.concatenate([[params["r_last"]], r_real]), params["sigma2_last"])  # sigma2 for steps 0..T
    # s2_path[0] is the last in-sample variance; the variance applicable to step k->k+1 is s2_path[k+1]... align as in simulate:
    sig_ann = np.sqrt(s2_path[1:T_DAYS + 2] / 1e4 * 252.0)
    S_real = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(r_real / 100.0)]))
    S_t = torch.tensor(S_real, device=device, dtype=torch.float32).unsqueeze(0)
    SIG_t = torch.tensor(sig_ann[:T_DAYS + 1], device=device, dtype=torch.float32).unsqueeze(0)
    Z = (S_t[:, -1] - 100.0).clamp_min(0.0)
    d_deep = model(features(S_t, SIG_t), S_t.unsqueeze(-1))
    d_bs = bs_hedge_positions(params, S_t, SIG_t)
    for name, d in (("deep", d_deep), ("bs_garch", d_bs)):
        pnl, _, _, nt = pnl_from_deltas(d, S_t.unsqueeze(-1), Z, 0.0)
        out[f"real_{name}_pnl"] = pnl.item()
    out["real_payoff"] = Z.item(); out["real_S_T"] = float(S_real[-1])
    out["premium_bs_garch"] = bs_price(torch.tensor(100.0), 100.0, torch.tensor(math.sqrt(forecast_avg_var(params, s2_path[1], T_DAYS) / 1e4 * 252.0)), torch.tensor(T_DAYS * DT)).item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/spx_daily.csv")
    ap.add_argument("--out", default="results/W3_R8_spx")
    ap.add_argument("--first", default="2018-01-02")
    ap.add_argument("--last", default="2026-08-01")
    ap.add_argument("--step", type=int, default=10, help="trading days between window starts")
    ap.add_argument("--train_days", type=int, default=1260)
    ap.add_argument("--windows", default=None, help="slice a:b of the window list to process")
    ap.add_argument("--n_iter", type=int, default=3000)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.aggregate:
        rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.out, "window_*.json")))]
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, "windows.csv"), index=False)
        real = df[["real_deep_pnl", "real_bs_garch_pnl"]]
        lines = [f"# R8 S&P 500, {len(df)} out-of-sample 30-day windows {df['start'].min()} .. {df['start'].max()}\n",
                 "| strategy | real mean P&L | real std | real CVaR75 | real CVaR95 | sim mean | sim CVaR75 (avg over windows) |", "|---|---|---|---|---|---|---|"]
        for name in ("deep", "bs_garch"):
            x = torch.tensor(df[f"real_{name}_pnl"].to_numpy())
            lines.append(f"| {name} | {x.mean():.3f} | {x.std():.3f} | {empirical_cvar(x.double(), 0.75):.3f} | {empirical_cvar(x.double(), 0.95):.3f} | {df[f'sim_{name}_mean'].mean():.3f} | {df[f'sim_{name}_cvar75'].mean():.3f} |")
        lines.append(f"\nwindows where deep beats BS on the real path: {(df['real_deep_pnl'] > df['real_bs_garch_pnl']).mean():.1%}; "
                     f"mean premium (BS at GARCH vol) {df['premium_bs_garch'].mean():.3f}; mean GARCH nu {df['nu'].mean():.1f}\n")
        open(os.path.join(args.out, "summary.md"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    close, r = load_returns(args.csv)
    dates = r.index
    starts = [i for i, d in enumerate(dates) if pd.Timestamp(args.first) <= d <= pd.Timestamp(args.last)]
    starts = [i for i in starts[::args.step] if i >= args.train_days and i + T_DAYS <= len(r)]
    if args.windows:
        a, b = args.windows.split(":"); starts = starts[int(a):int(b)]
    print(f"{len(starts)} windows on {args.device}", flush=True)
    for j, i in enumerate(starts):
        fn = os.path.join(args.out, f"window_{dates[i].date()}.json")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        params = fit_gjr(r.iloc[i - args.train_days:i])
        model = train_hedger(params, args.device, n_iter=args.n_iter)
        res = evaluate_window(model, params, close, r, i, args.device)
        res.update({"start": str(dates[i].date()), "train_end": str(dates[i - 1].date()), **{k: params[k] for k in ("omega", "alpha", "gamma", "beta", "nu")},
                    "time_s": time.time() - t0})
        json.dump(res, open(fn, "w"), indent=1)
        print(f"{res['start']} nu={params['nu']:.1f} sim cvar75 deep {res['sim_deep_cvar75']:.3f} bs {res['sim_bs_garch_cvar75']:.3f} | real pnl deep {res['real_deep_pnl']:.3f} bs {res['real_bs_garch_pnl']:.3f} ({res['time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
