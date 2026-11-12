"""W6: train and evaluate hedgers on real Deribit Bitcoin option episodes (Kumar 2026 setting).

    python scripts/btc_train.py --episodes ~/dh-data/episodes --out results/W6_btc --device cuda:0

Splits by snapshot day: train <= --train_end, validation in [--val_start, --val_end], test in
[--test_start, --test_end]; an optional extension window is evaluated too.  All strategies use
the same P&L definition (`deephedge.hedgers.shared.episode_pnl`): short one option, hedge with
the underlying hourly, proportional cost on every trade including the initial and final one.

Rule-based: no hedge, Black-Scholes delta, Leland, Whalley-Wilmott band (risk aversion tuned on
the validation set).  Learned: feed-forward without the previous position (Kumar), with the
previous position (Buehler et al.), and the band network (Imaki et al.).  Losses are the OCE
form of CVaR_0.95 on P&L normalised by the initial underlying price so that 2020 and 2024
episodes carry comparable weight; metrics are reported in USD.  Confidence intervals use a
cluster bootstrap over snapshot days; differences between strategies are bootstrapped on the same
resampled days (paired), see btc_paired*.csv.

Sensitivity switches: --cost 0.00025 --no_exit_cost --ww_k 0.0005 reproduces Kumar's cost convention
(|trade| S k/2 per trade, no liquidation charge, band width from k); --spread_mode drop discards
wide-spread quotes instead of truncating the episode; --models also accepts ffn_lb4 (4-step
look-back, Kumar's feed-forward input) and lstm (32 units).  --epochs 0 with --init_dir evaluates
the simulation-pretrained weights without any fine-tuning; --eval_only re-evaluates saved models.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from deephedge.data.episodes_torch import load_episode_frames, frames_to_tensors, FEATURES, standardize_features
from deephedge.hedgers.shared import make_hedger, episode_pnl
from deephedge.risk.measures import cvar_oce, empirical_cvar
from deephedge.eval.tables import df_to_markdown

SQRT2 = math.sqrt(2.0)
HOUR = 1.0 / (365.0 * 24.0)


def ncdf(x):
    return 0.5 * (1.0 + torch.erf(x / SQRT2))


def npdf(x):
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_pieces(feat):
    """From features [N,T,F] (moneyness, ttm, iv, bs_delta, is_call) return d1, gamma-ish inputs."""
    m, tau, iv, is_call = feat[..., 0], feat[..., 1].clamp_min(1e-6), feat[..., 2].clamp_min(1e-4), feat[..., 4]
    d1 = (torch.log(m) + 0.5 * iv ** 2 * tau) / (iv * torch.sqrt(tau))
    return m, tau, iv, is_call, d1


def rule_positions(name, feat, S, cost, param=None, mask=None, ww_k=None):
    m, tau, iv, is_call, d1 = bs_pieces(feat)
    if mask is None:
        mask = torch.ones_like(S, dtype=torch.bool)
    if name == "no_hedge":
        return torch.zeros_like(S)
    if name == "bs_delta":
        return torch.where(mask, feat[..., 3], torch.zeros_like(S))
    if name == "leland":
        le = math.sqrt(2.0 / math.pi) * (2.0 * cost) / (iv * math.sqrt(HOUR))
        iv_l = iv * torch.sqrt(1.0 + le)
        d1l = (torch.log(m) + 0.5 * iv_l ** 2 * tau) / (iv_l * torch.sqrt(tau))
        pos = torch.where(is_call > 0.5, ncdf(d1l), ncdf(d1l) - 1.0)
        return torch.where(mask, pos, torch.zeros_like(S))
    if name == "ww":
        gamma = npdf(d1) / (S.clamp_min(1.0) * iv * torch.sqrt(tau))
        # Kumar (2026) eq. (4): H = (3 k S^2 Gamma^2 / (2 lambda))^{1/3}; S*Gamma is dimensionless,
        # so lambda is a pure number (the textbook form S Gamma^2 would make lambda 1/currency).
        H = (1.5 * (cost if ww_k is None else ww_k) * S.clamp_min(1.0) ** 2 * gamma ** 2 / param).clamp_min(0.0) ** (1.0 / 3.0)
        H = torch.where(torch.isfinite(H) & mask, H, torch.zeros_like(H))
        target = torch.where(mask, feat[..., 3], torch.zeros_like(S))
        pos = torch.zeros(S.shape[0], device=S.device, dtype=S.dtype)
        out = []
        for k in range(S.shape[1]):
            lo, hi = target[:, k] - H[:, k], target[:, k] + H[:, k]
            new = torch.minimum(torch.maximum(pos, lo), hi)
            pos = torch.where(mask[:, k], new, pos)
            out.append(pos)
        return torch.stack(out, dim=1)
    raise ValueError(name)


def metrics_usd(pnl, cost, n_trades, day_idx, n_boot=300, seed=0):
    pnl = pnl.detach().cpu().double(); cost = cost.detach().cpu().double(); n_trades = n_trades.detach().cpu().double()
    out = {"n_episodes": int(pnl.numel()), "n_days": int(day_idx.unique().numel()), "mean_pnl": pnl.mean().item(),
           "std_pnl": pnl.std().item(), "cvar95": empirical_cvar(pnl, 0.95).item(), "cvar99": empirical_cvar(pnl, 0.99).item(),
           "mean_cost": cost.mean().item(), "mean_trades": n_trades.mean().item(), "median_pnl": pnl.median().item()}
    # cluster bootstrap by day
    g = torch.Generator().manual_seed(seed)
    days = day_idx.cpu()
    uniq = days.unique()
    members = [torch.nonzero(days == u, as_tuple=True)[0] for u in uniq]
    means, cvars = [], []
    for _ in range(n_boot):
        pick = torch.randint(0, len(members), (len(members),), generator=g)
        idx = torch.cat([members[i] for i in pick.tolist()])
        means.append(pnl[idx].mean().item()); cvars.append(empirical_cvar(pnl[idx], 0.95).item())
    out["mean_pnl_ci"] = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    out["cvar95_ci"] = [float(np.quantile(cvars, 0.025)), float(np.quantile(cvars, 0.975))]
    return out


def paired_cluster_ci(a_list, b_list, day_idx, n_boot=1000, seed=0):
    """CVaR95 of strategy a minus strategy b (each averaged over its seeds), with a 95% interval from a
    cluster bootstrap over snapshot days in which both strategies see the same resampled days."""
    a = [torch.as_tensor(x).double() for x in a_list]; b = [torch.as_tensor(x).double() for x in b_list]
    days = day_idx.cpu()
    members = [torch.nonzero(days == u, as_tuple=True)[0] for u in days.unique()]
    cv = lambda xs, idx: float(np.mean([empirical_cvar(x[idx], 0.95).item() for x in xs]))
    full = torch.arange(a[0].numel())
    g = torch.Generator().manual_seed(seed)
    da, db = [], []
    for _ in range(n_boot):
        pick = torch.randint(0, len(members), (len(members),), generator=g)
        idx = torch.cat([members[i] for i in pick.tolist()])
        da.append(cv(a, idx)); db.append(cv(b, idx))
    da, db = np.array(da), np.array(db)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    pa, pb = cv(a, full), cv(b, full)
    return {"cvar95_a": pa, "cvar95_a_ci": q(da), "cvar95_b": pb, "diff": pa - pb, "diff_ci": q(da - db),
            "rel_diff_pct": 100.0 * (pa - pb) / pb, "frac_boot_a_better": float(np.mean(da < db))}

def standardize(feat, mean, std):
    return (feat - mean) / std


def train_model(kind, tr, va, cost, device, seed, epochs=40, batch=512, lr=1e-3, hidden=32, init=None, log=print, liquidate=True, score_init=False):
    torch.manual_seed(seed)
    n_feat = tr["feat"].shape[-1]
    model = make_hedger(kind, n_feat, hidden)
    model = model.to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device))
    w = torch.nn.Parameter(torch.zeros((), device=device))
    opt = torch.optim.Adam(list(model.parameters()) + [w], lr=lr)
    N = tr["feat"].shape[0]
    best, best_state, best_epoch = float("inf"), copy.deepcopy(model.state_dict()), -1
    if score_init:      # let early stopping keep the starting weights: score them on the validation set before any update
        model.eval()
        with torch.no_grad():
            d = model(va["xfeat"], va["mask"], va["feat"][..., 3])
            pnl, _, _, _ = episode_pnl(d, va["S"], va["V"], va["mask"], cost, liquidate=liquidate)
            best = empirical_cvar(pnl / va["S"][:, 0], 0.95).item()
        log(f"  {kind} seed {seed} start    val_cvar95(scaled) {best:.5f}")
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            f, S, V, mk, dr = tr["xfeat"][idx], tr["S"][idx], tr["V"][idx], tr["mask"][idx], tr["feat"][idx][..., 3]
            d = model(f, mk, dr)
            pnl, _, _, _ = episode_pnl(d, S, V, mk, cost, liquidate=liquidate)
            loss = cvar_oce(pnl / S[:, 0], 0.95, w)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad():
            d = model(va["xfeat"], va["mask"], va["feat"][..., 3])
            pnl, _, _, _ = episode_pnl(d, va["S"], va["V"], va["mask"], cost, liquidate=liquidate)
            vr = empirical_cvar(pnl / va["S"][:, 0], 0.95).item()
        if vr < best:
            best, best_state, best_epoch = vr, copy.deepcopy(model.state_dict()), ep
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  {kind} seed {seed} epoch {ep:3d} train_loss {loss.item():.5f} val_cvar95(scaled) {vr:.5f} best {best:.5f}@{best_epoch}")
    model.load_state_dict(best_state)
    model.eval()
    return model, best, best_epoch


@torch.no_grad()
def eval_model(model, data, cost, liquidate=True):
    d = model(data["xfeat"], data["mask"], data["feat"][..., 3])
    return episode_pnl(d, data["S"], data["V"], data["mask"], cost, liquidate=liquidate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train_start", default=None, help="first snapshot day of the training set (default: all earlier days)")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_start", default="2023-01-01")
    ap.add_argument("--val_end", default="2023-08-31")
    ap.add_argument("--test_start", default="2023-09-01")
    ap.add_argument("--test_end", default="2024-12-31")
    ap.add_argument("--ext_start", default="2025-01-01")
    ap.add_argument("--ext_end", default="2026-12-31")
    ap.add_argument("--cost", type=float, default=0.0005)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", default="ffn_noprev,ffn_prev,band")
    ap.add_argument("--init_dir", default=None, help="directory with <kind>_pretrained.pt state dicts (sim pretraining)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value", default="mid", choices=["mid", "mark"], help="option value used for P&L")
    ap.add_argument("--max_rel_spread", type=float, default=0.5, help="Kumar's cap on the relative bid-ask spread; <=0 disables")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_exit_cost", action="store_true", help="do not charge the final liquidation (Kumar's convention)")
    ap.add_argument("--ww_k", type=float, default=None, help="cost parameter in the Whalley-Wilmott half-width (default: --cost)")
    ap.add_argument("--spread_mode", default="truncate", choices=["truncate", "drop"])
    ap.add_argument("--score_init", action="store_true", help="with --init_dir: early stopping may keep the starting weights (they are scored first)")
    ap.add_argument("--eval_only", action="store_true", help="load <kind><tag>_seed<s>.pt from --out instead of training")
    ap.add_argument("--suffix", default=None, help="appended to output file names (default: _recheck with --eval_only)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    liq = not args.no_exit_cost
    sfx = args.suffix if args.suffix is not None else ("_recheck" if args.eval_only else "")
    logf = open(os.path.join(args.out, f"train{args.tag}{sfx}.log"), "a")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    splits = {"train": (args.train_start, args.train_end), "val": (args.val_start, args.val_end), "test": (args.test_start, args.test_end),
              "ext": (args.ext_start, args.ext_end)}
    data = {}
    for name, (a, b) in splits.items():
        df = load_episode_frames(args.episodes, a, b)
        if df.empty:
            log(f"{name}: no episodes"); continue
        data[name] = frames_to_tensors(df, device=dev, value_col="option_value_usd" if args.value == "mid" else "option_value_mark_usd",
                                       max_rel_spread=args.max_rel_spread if args.max_rel_spread > 0 else None, spread_mode=args.spread_mode)
        log(f"{name}: {data[name]['feat'].shape[0]} episodes over {len(data[name]['days'])} days, mean steps {data[name]['mask'].sum(1).float().mean():.1f}")
    if "train" not in data or "test" not in data:
        raise SystemExit("need train and test episodes")
    for d in data.values():
        d["xfeat"] = standardize_features(d["feat"])
    cost = args.cost
    rows = []

    def add_row(split, strategy, pnl, c, nt, extra=None):
        m = metrics_usd(pnl, c, nt, data[split]["day_idx"])
        m.update({"split": split, "strategy": strategy, "cost_bps": cost * 1e4})
        if extra:
            m.update(extra)
        rows.append(m)
        log(f"[{split}] {strategy:22s} n={m['n_episodes']:6d} mean {m['mean_pnl']:9.3f} [{m['mean_pnl_ci'][0]:.2f},{m['mean_pnl_ci'][1]:.2f}]"
            f" cvar95 {m['cvar95']:9.2f} cost {m['mean_cost']:7.3f} trades {m['mean_trades']:5.2f}")
        return m

    # ---- rule-based, with WW tuned on validation ----
    per_episode = {}
    ww_grid = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 60.0, 100.0, 200.0, 500.0, 2000.0]
    tune = {}
    if "val" in data:
        for lam in ww_grid:
            pos = rule_positions("ww", data["val"]["feat"], data["val"]["S"], cost, lam, data["val"]["mask"], args.ww_k)
            pnl, _, _, _ = episode_pnl(pos, data["val"]["S"], data["val"]["V"], data["val"]["mask"], cost, liquidate=liq)
            tune[lam] = empirical_cvar(pnl / data["val"]["S"][:, 0], 0.95).item()
        best_lam = min(tune, key=tune.get)
    else:
        best_lam = 60.0
    log(f"WW risk aversion tuned on validation: {best_lam} (scores {tune})")
    for split in [s for s in ("val", "test", "ext") if s in data]:
        for name, param in (("no_hedge", None), ("bs_delta", None), ("leland", None), ("ww", best_lam), ("ww", 60.0)):
            pos = rule_positions(name, data[split]["feat"], data[split]["S"], cost, param, data[split]["mask"], args.ww_k)
            pnl, c, nt, _ = episode_pnl(pos, data[split]["S"], data[split]["V"], data[split]["mask"], cost, liquidate=liq)
            label = name if param is None else f"ww(lam={param:g})"
            add_row(split, label, pnl, c, nt)
            per_episode[(split, label)] = pnl.cpu().numpy()

    # ---- learned ----
    n_seeds = 1 if (args.epochs == 0 and not args.eval_only) else args.seeds
    for kind in [k for k in args.models.split(",") if k]:
        for seed in range(n_seeds):
            init = os.path.join(args.init_dir, f"{kind}_pretrained.pt") if args.init_dir else None
            if init and not os.path.exists(init):
                log(f"no pretrained weights for {kind}, training from scratch"); init = None
            t0 = time.time()
            ckpt = os.path.join(args.out, f"{kind}{args.tag}_seed{seed}.pt")
            if args.eval_only:
                if not os.path.exists(ckpt):
                    log(f"missing {ckpt}, skipped"); continue
                model = make_hedger(kind, data["train"]["feat"].shape[-1]).to(dev)
                model.load_state_dict(torch.load(ckpt, map_location=dev)); model.eval()
                best_ep = float("nan")
            else:
                model, best, best_ep = train_model(kind, data["train"], data.get("val", data["train"]), cost, dev, seed, epochs=args.epochs,
                                                   lr=args.lr, init=init, log=log, liquidate=liq, score_init=args.score_init and init is not None)
                torch.save(model.state_dict(), ckpt)
            for split in [s for s in ("val", "test", "ext") if s in data]:
                pnl, c, nt, _ = eval_model(model, data[split], cost, liquidate=liq)
                add_row(split, f"{kind}{args.tag}_s{seed}", pnl, c, nt, {"best_val_epoch": best_ep, "train_time_s": time.time() - t0})
                per_episode[(split, f"{kind}{args.tag}_s{seed}")] = pnl.cpu().numpy()
    # ---- paired comparisons on the same resampled days ----
    import re
    fam_of = lambda n: re.sub(r"_s\d+$", "", n)
    paired = []
    for split in [s for s in ("val", "test", "ext") if s in data]:
        fams = {}
        for (sp, name), pnl in per_episode.items():
            if sp == split:
                fams.setdefault(fam_of(name), []).append(pnl)
        for ref in ("bs_delta", "ww(lam=60)"):
            for fam, lst in fams.items():
                if fam == ref or fam == "no_hedge":
                    continue
                r = paired_cluster_ci(lst, fams[ref], data[split]["day_idx"])
                paired.append({"split": split, "a": fam, "b": ref, "n_seeds_a": len(lst), **r})
                if split == "test" and ref == "bs_delta":
                    log(f"[test] {fam:26s} minus bs_delta: {r['diff']:8.2f} [{r['diff_ci'][0]:.2f}, {r['diff_ci'][1]:.2f}]  ({r['rel_diff_pct']:+.1f}%)"
                        f"  own CI [{r['cvar95_a_ci'][0]:.0f}, {r['cvar95_a_ci'][1]:.0f}]")
    pd.DataFrame(paired).to_csv(os.path.join(args.out, f"btc_paired{args.tag}{sfx}.csv"), index=False)
    df = pd.DataFrame(rows)
    df["family"] = df["strategy"].str.replace(r"_s\d+$", "", regex=True)
    df.to_csv(os.path.join(args.out, f"btc_results{args.tag}{sfx}.csv"), index=False)
    agg = df.groupby(["split", "family"]).agg(n=("n_episodes", "first"), days=("n_days", "first"), mean_pnl=("mean_pnl", "mean"),
                                              mean_pnl_sd=("mean_pnl", "std"), cvar95=("cvar95", "mean"), cvar95_sd=("cvar95", "std"),
                                              cost=("mean_cost", "mean"), trades=("mean_trades", "mean"), seeds=("strategy", "count")).reset_index()
    agg.to_csv(os.path.join(args.out, f"btc_summary{args.tag}{sfx}.csv"), index=False)
    with open(os.path.join(args.out, f"btc_summary{args.tag}{sfx}.md"), "w") as f:
        f.write(df_to_markdown(agg, ".3f"))
    log(agg.to_string())
    with open(os.path.join(args.out, f"ww_tuning{args.tag}{sfx}.json"), "w") as f:
        json.dump({"best": best_lam, "scores": tune}, f, indent=1)


if __name__ == "__main__":
    main()
