"""Collect every number and series the HTML presentation draws into one JSON file.

    python scripts/deck/collect_data.py            # writes slides/deck/data.json

Nothing is typed by hand here except the paper's published values: all results are read from the
result files of the experiments, so the slides cannot drift from the report tables.
"""
from __future__ import annotations

import ast
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = lambda *p: os.path.join(ROOT, "results", *p)
r2 = lambda x, d=3: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


# ---------------------------------------------------------------- simulated benchmark
BS_RULES = ["bs_delta", "leland", "ww", "time", "bs_scaled"]
MV_RULES = ["mv_delta", "ww_mv", "time_mv", "mv_scaled", "ww_mv_scaled"]


def bench(world_dir):
    if not os.path.exists(R(world_dir, "benchmark.csv")):
        return None
    b = pd.read_csv(R(world_dir, "benchmark.csv"))
    p = pd.read_csv(R(world_dir, "paired.csv"))
    costs = sorted(b.cost_eps.unique())
    out = {"costs": costs, "rows": {}, "best_bs": [], "best_mv": [], "best_bs_name": [], "best_mv_name": [], "edge": {}}
    raw = pd.read_csv(R(world_dir, "benchmark_raw.csv"))
    for rule in b.rule.unique():
        d = b[b.rule == rule].set_index("cost_eps").reindex(costs)
        out["rows"][rule] = {"cvar95": [r2(x) for x in d.cvar95], "se": [r2(x, 4) for x in d.cvar95_se], "trades": [r2(x, 1) for x in d.trades],
                             "cost": [r2(x) for x in d.cost], "pos": [r2(x) for x in d.mean_position], "param": [str(x) if isinstance(x, str) else "" for x in d.param]}
    for c in costs:
        v = raw[raw.cost_eps == c].drop_duplicates("rule").set_index("rule")
        for fam, key in ((BS_RULES, "best_bs"), (MV_RULES, "best_mv")):
            name = min([r for r in fam if r in v.index], key=lambda r: v.loc[r, "val_cvar95"])
            out[key].append(r2(b[(b.rule == name) & (b.cost_eps == c)].cvar95.iloc[0])); out[key + "_name"].append(name)
    for a in ("deep_prev_true", "deep_prev_false", "ntb", "ntb_mv"):
        for ref in ("best_rule", "best_bs_rule", "bs_delta", "mv_delta"):
            d = p[(p.a == a) & (p.b.str.startswith(ref))].set_index("cost_eps").reindex(costs)
            if d.rel_diff_pct.notna().any():
                out["edge"][f"{a}|{ref}"] = {"pct": [r2(x, 2) for x in d.rel_diff_pct], "lo": [r2(x, 2) for x in d.rel_lo_pct], "hi": [r2(x, 2) for x in d.rel_hi_pct],
                                             "ref": [str(x) for x in d.b]}
    for a, bb in (("mv_delta", "bs_delta"), ("ntb_mv", "ww_mv"), ("ntb", "ww")):
        d = p[(p.a == a) & (p.b == bb)].set_index("cost_eps").reindex(costs)
        if d.rel_diff_pct.notna().any():
            out["edge"][f"{a}|{bb}"] = {"pct": [r2(x, 2) for x in d.rel_diff_pct], "lo": [r2(x, 2) for x in d.rel_lo_pct], "hi": [r2(x, 2) for x in d.rel_hi_pct]}
    h = json.load(open(R(world_dir, "hist.json")))
    out["t0"] = {k: r2(v) for k, v in h["t0_positions"].items()}
    out["n_test"] = h["n_test"]
    # loss histograms at zero cost: loss = -pnl (premium not included), rebinned to [0, 16)
    edges = np.array(h["bin_edges"])
    keep = {}
    for key, hist in h["pnl_hist"].items():
        name, cost = key.split("|")
        if float(cost) == 0.0:
            loss_edges = -edges[::-1]; counts = np.array(hist)[::-1]
            m = (loss_edges[:-1] >= -4.0) & (loss_edges[:-1] < 16.0)
            keep[name] = {"x0": float(loss_edges[:-1][m][0]), "dx": float(loss_edges[1] - loss_edges[0]), "p": [round(float(c) / h["n_test"], 5) for c in counts[m]]}
    out["loss_hist"] = keep
    return out


def demo_paths(world_dir="W8_benchmark_heston"):
    s = torch.load(R(world_dir, "paths_sample.pt"))
    S, Z, pos = s["S"].float(), s["Z"].float(), {k: v.float() for k, v in s["positions"].items()}
    out = {"fan": [[round(float(x), 2) for x in S[i]] for i in range(60)]}
    dS = S[:, 1:] - S[:, :-1]
    gains = lambda p: (p * dS).cumsum(1)
    g_bs = gains(pos["bs_delta|0"])
    # two teaching paths: one ending well in the money, one out of the money, both with unremarkable hedges
    err = (Z - g_bs[:, -1] - 1.70).abs()
    def pick(lo, hi):
        cand = [i for i in range(S.shape[0]) if lo < float(S[i, -1]) < hi and float(err[i]) < 0.35 and float(S[i].max() - S[i].min()) < 16]
        return min(cand, key=lambda i: float(err[i]))
    demos = []
    for lo, hi in ((106.5, 109.5), (94.0, 97.5)):
        i = pick(lo, hi)
        d = {"S": [round(float(x), 2) for x in S[i]], "V": [round(float(x), 4) for x in s["V"][i].float()], "Z": round(float(Z[i]), 3)}
        for name in ("bs_delta", "mv_delta", "deep_prev_true_s0"):
            p = pos[f"{name}|0"][i]
            d[name] = {"pos": [round(float(x), 3) for x in p], "gain": [round(float(x), 3) for x in gains(pos[f"{name}|0"])[i]]}
        demos.append(d)
    out["demo"] = demos
    out["t0_deep"] = round(float(pos["deep_prev_true_s0|0"][0, 0]), 3)
    return out


# ---------------------------------------------------------------- real data
LABELS = {
    "ww(lam=60)": ("区间规则 λ=60（Kumar 的设定）", "Band rule, λ=60 (Kumar's)"),
    "ww(lam=2000)": ("区间规则（验证集调参）", "Band rule (tuned)"),
    "leland": ("Leland 规则", "Leland rule"),
    "ffn_noprev": ("前馈网络", "Feed-forward"),
    "ffn_prev": ("前馈 + 上一期持仓", "Feed-forward + previous position"),
    "ffn_lb4": ("前馈，看最近 4 步", "Feed-forward, 4-step look-back"),
    "lstm": ("LSTM", "LSTM"),
    "band": ("区间网络", "Band network"),
}
KINDS = ["ffn_noprev", "ffn_prev", "ffn_lb4", "lstm", "band"]


def paired_rows(files, split):
    rows = {}
    for f in files:
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d = d[(d.split == split) & (d.b == "bs_delta")]
        for _, r in d.iterrows():
            lo, hi = ast.literal_eval(r.diff_ci)
            clo, chi = ast.literal_eval(r.cvar95_a_ci)
            rows[r.a] = {"cvar": r2(r.cvar95_a, 1), "delta_cvar": r2(r.cvar95_b, 1), "pct": r2(r.rel_diff_pct, 1), "lo": r2(100 * lo / r.cvar95_b, 1),
                         "hi": r2(100 * hi / r.cvar95_b, 1), "diff": r2(r["diff"], 1), "diff_lo": r2(lo, 1), "diff_hi": r2(hi, 1), "own_lo": r2(clo, 0), "own_hi": r2(chi, 0)}
    return rows


def window(name, split, files, suffix_scratch, suffix_ft, suffix_zs, n_info):
    rows = paired_rows(files, split)
    if not rows:
        return None
    out = {"name": name, "delta_cvar": next(iter(rows.values()))["delta_cvar"], "groups": {"rule": [], "scratch": [], "finetune": [], "zeroshot": []}, **n_info}
    for key in ("ww(lam=60)", "ww(lam=2000)", "leland"):
        if key in rows:
            out["groups"]["rule"].append({"key": key, "zh": LABELS[key][0], "en": LABELS[key][1], **rows[key]})
    for grp, sufs in (("scratch", suffix_scratch), ("finetune", suffix_ft), ("zeroshot", suffix_zs)):
        for kind in KINDS:
            for suf in sufs:
                k = kind + suf
                if k in rows:
                    out["groups"][grp].append({"key": kind, "zh": LABELS[kind][0], "en": LABELS[kind][1], **rows[k]}); break
    return out


def btc():
    out = {"windows": {}}
    K, S8 = R("W6_btc_kumar"), R("W8_btc_sensitivity")
    kfiles = [f"{K}/btc_paired_recheck.csv", f"{K}/btc_paired_pretrained_recheck.csv", f"{K}/btc_paired_zeroshot.csv",
              f"{S8}/btc_paired_arch.csv", f"{S8}/btc_paired_arch_pretrained.csv", f"{S8}/btc_paired_arch_zeroshot.csv"]
    out["windows"]["kumar"] = window("kumar", "test", kfiles, ["", "_arch"], ["_pretrained", "_arch_pretrained"], ["_zeroshot", "_arch_zeroshot"],
                                     {"days": 16, "episodes": 8064, "period": "2023-09 – 2024-12"})
    out["windows"]["ext"] = window("ext", "ext", kfiles, ["", "_arch"], ["_pretrained", "_arch_pretrained"], ["_zeroshot", "_arch_zeroshot"],
                                   {"days": 19, "episodes": 8772, "period": "2025-01 – 2026-07"})
    Rl = R("W6_btc_rolling")
    out["windows"]["rolling"] = window("rolling", "test", [f"{Rl}/btc_paired_recent_recheck.csv", f"{Rl}/btc_paired_recent_pretrained_recheck.csv", f"{Rl}/btc_paired_zeroshot.csv"],
                                       ["_recent"], ["_recent_pretrained"], ["_zeroshot"], {"days": 7, "episodes": 4008, "period": "2024-05 – 2024-11"})
    out["windows"]["rolling_recentonly"] = window("rolling_recentonly", "test", [f"{Rl}/btc_paired_recentonly_recheck.csv", f"{Rl}/btc_paired_recentonly_pretrained_recheck.csv"],
                                                  ["_recentonly"], ["_recentonly_pretrained"], [], {"days": 7, "episodes": 4008, "period": "2024-05 – 2024-11"})
    P = R("W6_btc_prelim2")
    out["windows"]["y2021"] = window("y2021", "test", [f"{P}/btc_paired_recheck.csv", f"{P}/btc_paired_pretrained_recheck.csv", f"{P}/btc_paired_zeroshot.csv"],
                                     [""], ["_pretrained"], ["_zeroshot"], {"days": 3, "episodes": 544, "period": "2021-10 – 2021-12"})
    # Kumar's cost convention (2.5 bps per trade, no liquidation charge), truncating and dropping wide quotes
    for tag, key in (("_kc", "kumar_cost"), ("_kc_drop", "kumar_cost_drop")):
        files = [f"{S8}/btc_paired{tag}.csv", f"{S8}/btc_paired{tag}_pretrained.csv"] + ([f"{S8}/btc_paired{tag}_zeroshot.csv"] if tag == "_kc" else [])
        for split in ("test", "ext"):
            w = window(key, split, files, [tag], [tag + "_pretrained"], [tag + "_zeroshot"], {})
            if w:
                summ = pd.read_csv(f"{S8}/btc_summary{tag}.csv")
                d = summ[(summ.split == split) & (summ.family == "bs_delta")].iloc[0]
                w.update({"episodes": int(d.n), "days": int(d.days), "delta_mean_cost": r2(d.cost, 2), "delta_trades": r2(d.trades, 1)})
                out["windows"][f"{key}_{split}"] = w
    # episodes built as in Kumar's paper: no entry filters, wide quotes dropped (scripts/btc_checks_kumar_episodes.sh)
    KE = R("W10_btc_checks", "kumar_episodes")
    for key, files, sc, zs, stag in (("ke", [f"{KE}/btc_paired.csv", f"{KE}/btc_paired_zeroshot.csv", f"{KE}/btc_paired_arch_zeroshot.csv"], [""], ["_zeroshot", "_arch_zeroshot"], ""),
                                     ("ke_kc", [f"{KE}/btc_paired_kc.csv", f"{KE}/btc_paired_kc_zeroshot.csv"], ["_kc"], ["_kc_zeroshot"], "_kc")):
        for split in ("test", "ext"):
            w = window(key, split, files, sc, [], zs, {})
            if w:
                summ = pd.read_csv(f"{KE}/btc_summary{stag}.csv")
                d = summ[(summ.split == split) & (summ.family == "bs_delta")].iloc[0]
                w.update({"episodes": int(d.n), "days": int(d.days), "delta_mean_cost": r2(d.cost, 2), "delta_trades": r2(d.trades, 1)})
                out["windows"][f"{key}_{split}"] = w
    if os.path.exists(f"{KE}/subsets.json"):
        out["ke_subsets"] = json.load(open(f"{KE}/subsets.json"))
    # absolute numbers of the rules in the main windows
    summ = pd.read_csv(f"{K}/btc_summary_recheck.csv")
    out["kumar_rules"] = {r.family: {"cvar": r2(r.cvar95, 1), "cost": r2(r.cost, 1), "trades": r2(r.trades, 1), "mean_pnl": r2(r.mean_pnl, 1)}
                          for _, r in summ[summ.split == "test"].iterrows() if r.family in ("no_hedge", "bs_delta", "leland", "ww(lam=60)", "ww(lam=2000)")}
    out["ext_rules"] = {r.family: {"cvar": r2(r.cvar95, 1), "cost": r2(r.cost, 1), "trades": r2(r.trades, 1)}
                        for _, r in summ[summ.split == "ext"].iterrows() if r.family in ("no_hedge", "bs_delta", "leland", "ww(lam=60)", "ww(lam=2000)")}
    # per-day summary of the data set: episodes after the 50% spread cap, median implied vol, role in the Kumar split
    from deephedge.data.episodes_torch import apply_spread_cap
    days = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "episodes", "*.parquet"))):
        day = os.path.basename(f)[:10]
        d = apply_spread_cap(pd.read_parquet(f), 0.5)
        role = "train" if day <= "2022-07-31" else "val" if "2023-05-01" <= day <= "2023-08-31" else "test" if "2023-09-01" <= day <= "2024-12-31" else "ext" if day >= "2025-01-01" else "unused"
        first = d[d.step == d.groupby("episode_id").step.transform("min")]
        days.append({"day": day, "n": int(d.episode_id.nunique()), "iv": r2(first.iv.clip(upper=3).median(), 3), "px": r2(first.underlying_price.median(), 0), "role": role})
    out["days"] = days
    # distance from the BS delta of every Kumar-window model (scripts/diagnostics/btc_position_bias.py)
    bias_file = R("W8_btc_sensitivity", "position_bias.json")
    if os.path.exists(bias_file):
        bias = json.load(open(bias_file)); pts = []
        for grp, tag in (("scratch", ""), ("finetune", "_pretrained"), ("zeroshot", "_zeroshot")):
            for r in out["windows"]["kumar"]["groups"][grp]:
                b = bias.get(f"kumar_test|{r['key']}{tag}")
                if b:
                    pts.append({"group": grp, "key": r["key"], "zh": r["zh"], "en": r["en"], "absdev": r2(b["abs"], 4), "signed": r2(b["signed"], 4), "pct": r["pct"]})
        out["bias"] = {"points": pts, "y2021": {k.split("|")[1]: {"signed": r2(v["signed"], 3), "mean_pnl": r2(v["mean_pnl"], 1)} for k, v in bias.items() if k.startswith("y2021_test|")}}
    return out


# ---------------------------------------------------------------- replication and ablations
def run_metrics(pattern):
    vals = []
    for f in sorted(glob.glob(pattern)):
        m = json.load(open(f))
        hist = m["history"]
        pre = [h for h in hist if not h.get("bn_recalibrated")][-1]["val_risk"]
        post = [h for h in hist if h.get("bn_recalibrated")]
        vals.append({"test_price": m["metrics"]["deep"]["price"], "val_running": pre, "val_recal": post[-1]["val_risk"] if post else None,
                     "model_price": m["metrics"].get("heston_model", {}).get("price")})
    return vals


def agg(vals, key):
    x = [v[key] for v in vals if v.get(key) is not None]
    return {"mean": r2(np.mean(x), 3), "sd": r2(np.std(x, ddof=1) if len(x) > 1 else 0.0, 3), "min": r2(min(x), 3), "max": r2(max(x), 3), "n": len(x)} if x else None


def ablations():
    out = {}
    for name, pat in (("b4096_cvar99", "W3_R3_cvar99/seed*/metrics.json"), ("b4096_cvar50", "W2_R1_cvar50/seed*/metrics.json"),
                      ("b256_cvar99_8k", "W8_batch256/cvar99_steps8000/seed*/metrics.json"), ("b256_cvar99_30k", "W8_batch256/cvar99_steps30000/seed*/metrics.json"),
                      ("b256_cvar99_30k_constlr", "W8_batch256/cvar99_steps30000_constlr/seed*/metrics.json"), ("b256_cvar50_30k", "W8_batch256/cvar50_steps30000/seed*/metrics.json"),
                      ("contswap_cvar50", "W8_varswap_continuous/cvar50/seed*/metrics.json"), ("contswap_cvar99", "W8_varswap_continuous/cvar99/seed*/metrics.json")):
        v = run_metrics(R(pat))
        if v:
            out[name] = {"test": agg(v, "test_price"), "running": agg(v, "val_running"), "recal": agg(v, "val_recal"), "model": agg(v, "model_price")}
    return out


def replication():
    """Series for the five replication cards and for the 'what the paper leaves out' slide."""
    out = {}
    edges = np.linspace(-3.0, 3.0, 61)
    stats = {}
    for key, folder in (("es50", "W2_R1_cvar50"), ("es99", "W3_R3_cvar99")):
        hs, c50, c99 = [], [], []
        for f in sorted(glob.glob(R(folder, "seed*", "pnl.pt"))):
            pnl = torch.load(f)["deep"].double(); x = pnl + 1.6918                # hedging error when the risk-neutral price q is charged
            srt = (-x).sort(descending=True).values
            c50.append(srt[: x.numel() // 2].mean().item()); c99.append(srt[: x.numel() // 100].mean().item())
            hs.append(np.histogram(x.clamp(-2.999, 2.999).numpy(), bins=edges)[0] / x.numel())
        if hs:
            stats[key] = {"hist": [round(float(v), 5) for v in np.mean(hs, axis=0)], "es50": r2(np.mean(c50)), "es99": r2(np.mean(c99))}
    out["risk_aversion"] = {"x0": -3.0, "dx": 0.1, **stats}
    # Experiment 5.  The paper subtracts the risk-neutral price q (Section 5.3.1); scripts/diagnostics/exp5_reference_price.py
    # computes the slope with that definition and with the network's own zero-cost price, and holds the paper's digitised points.
    r5 = {}
    ref = R("W10_exp5_reference", "summary.json")
    ref = json.load(open(ref)) if os.path.exists(ref) else {}
    for w in ("bs", "heston"):
        rows = {}
        for f in glob.glob(R(f"W3_R5_entropic_{w}", "cost_*", "seed*", "metrics.json")):
            c = float(f.split("cost_")[1].split(os.sep)[0]); rows.setdefault(c, []).append(json.load(open(f))["metrics"]["deep"]["price"])
        cs = sorted(c for c in rows if c > 0); p0 = float(np.mean(rows[0.0]))
        inc = [float(np.mean(rows[c])) - p0 for c in cs]
        r5[w] = {"cost": cs, "inc": [r2(v, 4) for v in inc], "slope": r2(np.polyfit(np.log(cs), np.log(inc), 1)[0], 3)}
        if w in ref:
            x = ref[w]
            r5[w].update({"q": r2(x["q"], 4), "p0_network": r2(x["p0_network"], 4), "price": [r2(v, 4) for v in x["ours"]],
                          "paper_price": [r2(v, 4) for v in x["paper"]], "inc_q": [r2(v - x["q"], 4) for v in x["ours"]],
                          "paper_inc": [r2(v - x["q"], 4) for v in x["paper"]], "slope_q": [r2(v, 3) for v in x["slope_minus_q"]],
                          "slope_net": [r2(v, 3) for v in x["slope_minus_network_p0"]], "paper_slope_dots": r2(x["slope_paper_dots"], 3)})
    out["cost_power"] = r5
    # Experiment 5 at all five cost levels: the paper's stated training setup, networks without the position input, band rules
    e5 = {}
    f = R("W10_exp5_constlr", "summary.json")
    if os.path.exists(f):
        x = json.load(open(f))
        for w in ("bs", "heston"):
            if w in x:
                m = x[w]["modes"]["recal"]
                e5.setdefault(w, {})["setup"] = {"price": [r2(v, 3) for v in m["late_prices"]], "slope": r2(m["late_slope"], 3), "seeds": x[w]["seeds"]}
    f = R("W10_exp5_reference", "band_rule.json")
    if os.path.exists(f):
        x = json.load(open(f))
        for w in ("bs", "heston"):
            e5.setdefault(w, {})["rules"] = {k: {"price": [r2(v, 3) for v in x[w]["rules"][k]], "slope": r2(x[w]["slopes"][k], 3)} for k in ("target", "const", "scaled")}
            e5[w]["rules_n"] = [x[w]["n_val"], x[w]["n_test"]]
    for w in ("bs", "heston"):
        fs = [R("W10_exp5_noprev", f"{w}_c{2 ** k}", "seed0", "metrics.json") for k in (10, 9, 8, 7, 6)]
        if all(os.path.exists(f) for f in fs):
            pr = [json.load(open(f))["metrics"]["deep"]["price"] for f in fs]
            qq = r5[w].get("q")
            e5.setdefault(w, {})["noprev"] = {"price": [r2(v, 3) for v in pr],
                                              "slope": r2(np.polyfit(np.log(r5[w]["cost"]), np.log(np.array(pr) - qq), 1)[0], 3) if qq else None}
    out["exp5_checks"] = e5
    # Experiments 3-5 under the paper's stated training setup (batch 256, constant learning rate), three evaluation modes
    cl = R("W10_exp4_constlr", "summary.json")
    out["constlr"] = {k: v for k, v in json.load(open(cl)).items() if k != "trajectory"} if os.path.exists(cl) else None   # the trajectories stay in summary.json
    # natural-unit variance swap, paper's stated setup, 200,000 steps (scripts/diagnostics/natural_scale_summary.py)
    nf = R("W11_natural_scale", "summary.json")
    if os.path.exists(nf):
        nat = {}
        for name, r in json.load(open(nf)).items():
            N = r["natural"]; b = N[str(r["best_step"])]; last = N[str(max(int(k) for k in N))]
            keep = lambda d: {k: (r2(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != "loss_quantiles"}
            nat[name] = {"paper": r["paper"], "best_step": r["best_step"], "best": keep(b), "last": keep(last), "late": {k: r2(v, 3) for k, v in r["late"].items()},
                         "first_at_or_below": r["first_step_at_or_below_paper"], "at": {k: keep(N[k]) for k in ("50000", "100000", "150000", "200000") if k in N}}
        out["natural"] = nat
    r4 = {}
    for prev in ("true", "false"):
        v = [json.load(open(f))["metrics"]["deep"]["price"] for f in glob.glob(R("W3_R4_cost1pct", f"prev_{prev}", "seed*", "metrics.json"))]
        r4[prev] = r2(np.mean(v))
    out["position_input"] = r4
    bn = []
    for f in sorted(glob.glob(R("W2_R1_cvar50", "seed*", "metrics.json"))):
        h = json.load(open(f))["history"]
        bn.append({"running": r2([x for x in h if not x.get("bn_recalibrated")][-1]["val_risk"]), "recal": r2([x for x in h if x.get("bn_recalibrated")][-1]["val_risk"])})
    out["bn_seeds"] = bn
    cs = [json.load(open(f))["metrics"]["deep"] for f in sorted(glob.glob(R("W8_varswap_continuous", "cvar50", "seed*", "metrics.json")))]
    out["contswap"] = {"price": [r2(m["price"], 2) for m in cs], "mean_pnl": [r2(m["mean_pnl"], 2) for m in cs]} if cs else None
    return out


def learning_curve():
    """Real-data learning curve (scripts/btc_learning_curve.sh): CVaR 95% relative to the delta hedge on the
    2025-01..2026-07 window, by number of training days (the k most recent snapshot days before 2024-09)."""
    base = R("W9_learning_curve")
    keep = lambda r: {x: r[x] for x in ("pct", "lo", "hi", "cvar")}
    pts = []
    for d in sorted(glob.glob(os.path.join(base, "k[0-9][0-9]"))):
        rows = paired_rows([f"{d}/btc_paired.csv", f"{d}/btc_paired_pretrained.csv", f"{d}/btc_paired_arch_pretrained.csv"], "test")
        if not rows:
            continue
        m = re.search(r"train: (\d+) episodes over (\d+) days", open(d + ".log").read())
        pt = {"days": int(m.group(2)), "episodes": int(m.group(1)), "delta_cvar": next(iter(rows.values()))["delta_cvar"], "scratch": {}, "finetune": {}}
        for kind in KINDS:
            if kind in rows:
                pt["scratch"][kind] = keep(rows[kind])
            for suf in ("_pretrained", "_arch_pretrained"):
                if kind + suf in rows:
                    pt["finetune"][kind] = keep(rows[kind + suf])
        pt["rules"] = {k: keep(rows[k]) for k in rows if k.startswith("ww(") or k == "leland"}
        pts.append(pt)
    if not pts:
        return None
    z = paired_rows([f"{base}/zeroshot/btc_paired_zeroshot.csv", f"{base}/zeroshot/btc_paired_arch_zeroshot.csv"], "test")
    zs = {kind: keep(z[kind + suf]) for kind in KINDS for suf in ("_zeroshot", "_arch_zeroshot") if kind + suf in z}
    return {"points": pts, "zeroshot": zs, "labels": {k: {"zh": LABELS[k][0], "en": LABELS[k][1]} for k in KINDS},
            "test": {"days": 19, "episodes": 8772, "period": "2025-01 – 2026-07"}, "val": "2024-09 – 2024-12", "train_end": "2024-08"}


def main():
    data = {"heston": bench("W8_benchmark_heston"), "bates": bench("W8_benchmark_bates"), "paths": demo_paths(), "btc": btc(), "ablation": ablations()}
    data["heston"]["t0"]["deep"] = data["paths"]["t0_deep"]
    data["repl"] = replication()
    data["btc"]["lcurve"] = learning_curve()
    for name, d in (("bates_in_heston", "W8_mismatch_bates_policies_in_heston"), ("heston_in_bates", "W8_mismatch_heston_policies_in_bates")):
        data[name] = bench(d)
        if data[name]:
            data[name].pop("loss_hist", None)
    mv = R("W8_deck", "training_movie.json")
    data["movie"] = json.load(open(mv)) if os.path.exists(mv) else None
    # published values of Buehler et al. (2019) used on the scoreboard
    data["paper"] = {"price_cvar50": 1.94, "q": 1.69, "price_cvar99": 3.49, "r4_prev": 5.5137, "r4_noprev": 6.7446, "slope_bs": 0.67, "slope_heston": 0.71,
                     "fig7": {"cvar99": {"mean_loss": 0.2635, "cvar50": 0.527, "cvar99": 1.8034}, "cvar50": {"mean_loss": 0.1514, "cvar50": 0.2531, "cvar99": 2.3631}}}
    out = os.path.join(ROOT, "slides", "deck", "data.json")
    with open(out, "w") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", out, f"{os.path.getsize(out) / 1e3:.0f} kB;", "missing:", [k for k, v in data.items() if v is None])


if __name__ == "__main__":
    main()
