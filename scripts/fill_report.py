"""Regenerate the auto-generated appendix tables of the reports from the result files.

    python scripts/deck/collect_data.py && python scripts/fill_report.py

Every block between <!-- AUTO:NAME --> and <!-- /AUTO:NAME --> in report/report_zh.md and
report/report.md is rewritten; everything else in the reports is hand-written.
"""
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, "slides", "deck", "data.json")))
R = lambda *p: os.path.join(ROOT, "results", *p)
def sg(x, d=1):
    t = f"{x:+.{d}f}"
    if float(t) == 0:                      # no "+0" / "−0"
        t = f"{0:.{d}f}"
    return t.replace("-", "−")
pc = lambda c: f"{c * 100:g}%"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def t_a3(zh):
    ab = D["ablation"]; T = lambda z, e: z if zh else e
    rows = []
    def row(key, label, level):
        a = ab.get(key)
        if a:
            rows.append([label, level, f"{a['running']['mean']:.2f}（{a['running']['min']:.2f}–{a['running']['max']:.2f}）" if zh else f"{a['running']['mean']:.2f} ({a['running']['min']:.2f}–{a['running']['max']:.2f})",
                         f"{a['recal']['mean']:.3f} ± {a['recal']['sd']:.3f}", f"{a['test']['mean']:.3f}", a["test"]["n"]])
    row("b4096_cvar50", T("批大小 4096，8000 步（本项目的设置）", "batch 4096, 8,000 steps (our setting)"), "ES 0.5")
    row("b256_cvar50_30k", T("批大小 256，30000 步", "batch 256, 30,000 steps"), "ES 0.5")
    row("b4096_cvar99", T("批大小 4096，8000 步（本项目的设置）", "batch 4096, 8,000 steps (our setting)"), "ES 0.99")
    row("b256_cvar99_8k", T("批大小 256，8000 步", "batch 256, 8,000 steps"), "ES 0.99")
    row("b256_cvar99_30k", T("批大小 256，30000 步，学习率衰减", "batch 256, 30,000 steps, decaying learning rate"), "ES 0.99")
    row("b256_cvar99_30k_constlr", T("批大小 256，30000 步，恒定学习率（论文的设置）", "batch 256, 30,000 steps, constant learning rate (the paper's setting)"), "ES 0.99")
    rows.append([T("论文报告", "reported in the paper"), "ES 0.5 / ES 0.99", "1.94 / 3.49", "—", "—", "—"])
    return table([T("训练设置", "Training setting"), T("目标", "Objective"), T("滑动平均（验证集）", "Running averages (validation)"), T("重新估计（验证集）", "Re-estimated (validation)"),
                  T("重新估计（20 万条测试路径）", "Re-estimated (200k test paths)"), T("种子数", "Seeds")], rows)


def t_a5(zh):
    T = lambda z, e: z if zh else e
    cols = [("no_hedge", T("不对冲", "No hedge")), ("bs_delta", "BS delta"), ("leland", "Leland"), ("ww", T("WW 区间", "WW band")), ("time", T("每 m 天", "Every m days")),
            ("bs_scaled", "c × BS delta"), ("model_delta", "Heston delta"), ("mv_delta", T("最小方差 delta", "Min-variance delta")), ("ww_mv", T("区间（最小方差）", "Band (min-variance)")),
            ("ntb", T("区间网络", "Band network")), ("ntb_mv", T("区间网络（最小方差参考）", "Band network (min-variance reference)")),
            ("deep_prev_false", T("深度，无持仓", "Deep, no position")), ("deep_prev_true", T("深度，有持仓", "Deep, position"))]
    par = {"ww": "λ=", "time": "m=", "bs_scaled": "c=", "ww_mv": "λ="}
    rows = []
    for wk, name in (("heston", "Heston"), ("bates", "Bates")):
        W = D[wk]
        for i, c in enumerate(W["costs"]):
            r = [f"{name}, {pc(c)}"]
            for key, _ in cols:
                if key not in W["rows"]:
                    r.append("—"); continue
                v = W["rows"][key]["cvar95"][i]; p = W["rows"][key]["param"][i]
                r.append(f"{v:.2f}" + (f" ({par[key]}{p})" if key in par and p and c > 0 or key == "bs_scaled" else ""))
            r.append(f"{W['rows']['ww_mv']['trades'][i]:.0f} / {W['rows']['ntb']['trades'][i]:.0f} / {W['rows']['deep_prev_true']['trades'][i]:.0f}")
            rows.append(r)
    return table([T("模型，成本", "Model, cost")] + [c[1] for c in cols] + [T("交易次数：区间（最小方差）/ 区间网络 / 深度", "Trades: band (min-var) / band network / deep")], rows)


def t_a6(zh):
    T = lambda z, e: z if zh else e
    hb, bh, H, B = D.get("heston_in_bates"), D.get("bates_in_heston"), D["heston"], D["bates"]
    if not hb or not bh:
        return T("（结果待补）", "(pending)")
    rows = []
    for i, c in enumerate(H["costs"]):
        e1 = hb["edge"]["deep_prev_true|best_rule"]; e2 = bh["edge"]["deep_prev_true|best_rule"]
        rows.append([pc(c), f"{B['best_mv'][i]:.2f}", f"{B['rows']['deep_prev_true']['cvar95'][i]:.2f}",
                     f"{hb['rows']['deep_prev_true']['cvar95'][i]:.2f}（{sg(e1['pct'][i])}%）" if zh else f"{hb['rows']['deep_prev_true']['cvar95'][i]:.2f} ({sg(e1['pct'][i])}%)",
                     f"{H['best_mv'][i]:.2f}", f"{H['rows']['deep_prev_true']['cvar95'][i]:.2f}",
                     f"{bh['rows']['deep_prev_true']['cvar95'][i]:.2f}（{sg(e2['pct'][i])}%）" if zh else f"{bh['rows']['deep_prev_true']['cvar95'][i]:.2f} ({sg(e2['pct'][i])}%)"])
    return table([T("成本", "Cost"), T("Bates 模型：最优规则", "Bates model: best rule"), T("在 Bates 训练的网络", "network trained in Bates"), T("在 Heston 训练的网络", "network trained in Heston"),
                  T("Heston 模型：最优规则", "Heston model: best rule"), T("在 Heston 训练的网络", "network trained in Heston"), T("在 Bates 训练的网络", "network trained in Bates")], rows)


GROUPS = [("rule", "规则", "Rule"), ("scratch", "只用真实数据训练", "Trained on real data only"), ("finetune", "模拟预训练，再用真实数据微调（至少一轮）", "Simulator-pretrained, fine-tuned on real data (at least one epoch)"),
          ("zeroshot", "模拟预训练，不微调", "Simulator-pretrained, not fine-tuned")]


def cell(r, zh):
    if r is None:
        return "—"
    b = lambda x: sg(x, 1 if 0 < abs(x) < 1 else 0)          # keep one decimal for bounds that would round to zero
    return f"{sg(r['pct'])}［{b(r['lo'])}，{b(r['hi'])}］" if zh else f"{sg(r['pct'])} [{b(r['lo'])}, {b(r['hi'])}]"


def windows_table(zh, cols):
    W = D["btc"]["windows"]; T = lambda z, e: z if zh else e
    rows = [[T("delta 对冲的 ES 0.95（美元）/ 测试回合 / 天数", "delta hedge ES 0.95 (USD) / test episodes / days")] + [f"{W[k]['delta_cvar']:.0f} / {W[k]['episodes']} / {W[k]['days']}" for k, _ in cols]]
    for g, gz, ge in GROUPS:
        base = W[cols[0][0]]["groups"][g]
        if not base:
            continue
        rows.append([f"*{gz if zh else ge}*"] + [""] * len(cols))
        for r0 in base:
            if g == "rule" and r0["key"] == "leland":
                continue
            row = [r0["zh"] if zh else r0["en"]]
            for k, _ in cols:
                r = next((q for q in W[k]["groups"].get(g, []) if q["key"] == r0["key"]), None)
                row.append(cell(r, zh))
            rows.append(row)
    return table([T("策略", "Strategy")] + [c[1] for c in cols], rows)


def t_3(zh):
    """Main-body Table 3: full in the Chinese report, condensed to ranges in the English one (word limit)."""
    W = D["btc"]["windows"]; T = lambda z, e: z if zh else e
    usd = lambda k: (D["btc"]["kumar_rules"] if k == "kumar" else D["btc"]["ext_rules"])
    head = [T("策略", "Strategy"), T("Kumar 的测试窗口（16 天）", "Kumar's test window (16 days)"), T("留出窗口，2025 到 2026 年（19 天）", "Held-out window, 2025–2026 (19 days)")]
    ww = lambda k: next(q for q in W[k]["groups"]["rule"] if q["key"] == "ww(lam=60)")
    if zh:
        rows = [["不对冲（美元）"] + [f"{usd(k)['no_hedge']['cvar']:.0f}" for k in ("kumar", "ext")],
                ["Black–Scholes delta，逐小时（美元）"] + [f"{usd(k)['bs_delta']['cvar']:.0f}" for k in ("kumar", "ext")],
                ["Whalley–Wilmott 区间，Kumar 的 λ = 60"] + [cell(ww(k), True) for k in ("kumar", "ext")]]
        for g, gz, ge in GROUPS[1:]:
            rows.append([f"*{gz}*", "", ""])
            for r0 in W["kumar"]["groups"][g]:
                rows.append([r0["zh"]] + [cell(next(q for q in W[k]["groups"][g] if q["key"] == r0["key"]), True) for k in ("kumar", "ext")])
        return table(head, rows)
    rows = [["No hedge / hourly Black–Scholes delta (USD)"] + [f"{usd(k)['no_hedge']['cvar']:.0f} / {usd(k)['bs_delta']['cvar']:.0f}" for k in ("kumar", "ext")],
            ["Whalley–Wilmott band, Kumar's λ = 60"] + [cell(ww(k), False) for k in ("kumar", "ext")]]
    names = {"scratch": "Real data only", "finetune": "Pretrained, fine-tuned for at least one epoch", "zeroshot": "Pretrained, not fine-tuned"}
    for g in ("scratch", "finetune", "zeroshot"):
        free, band = [], []
        for k in ("kumar", "ext"):
            ff = sorted((q for q in W[k]["groups"][g] if q["key"] != "band"), key=lambda q: q["pct"])
            free.append(f"{cell(ff[0], False)} to {cell(ff[-1], False)}")
            band.append(cell(next(q for q in W[k]["groups"][g] if q["key"] == "band"), False))
        rows.append([f"{names[g]}: free-form, best to worst"] + free)
        rows.append([f"{names[g]}: band network"] + band)
    return table(head, rows)


def t_a8(zh):
    T = lambda z, e: z if zh else e
    return windows_table(zh, [("kumar", T("Kumar 窗口，2023-09 至 2024-12", "Kumar window, 2023-09 to 2024-12")), ("ext", T("留出窗口，2025-01 至 2026-07", "Held-out window, 2025-01 to 2026-07")),
                              ("rolling", T("滚动窗口，2024-05 至 2024-11", "Rolling window, 2024-05 to 2024-11")), ("y2021", T("2021-10 至 2021-12", "2021-10 to 2021-12"))])


def t_a9(zh):
    T = lambda z, e: z if zh else e
    return windows_table(zh, [("kumar", T("主结果：5 个基点，含平仓，截断", "Main: 5 bps, liquidation charged, truncation")), ("kumar_cost_test", T("Kumar 的成本口径，截断", "Kumar's cost convention, truncation")),
                              ("kumar_cost_drop_test", T("Kumar 的成本口径，丢弃宽价差报价", "Kumar's cost convention, wide quotes dropped")), ("kumar_cost_ext", T("Kumar 的成本口径，2025 至 2026 年", "Kumar's cost convention, 2025–2026 days"))])


def t_a11(zh):
    """Training-days experiment (results/W9_learning_curve): difference to the delta hedge by number of training days."""
    LC = D["btc"]["lcurve"]; T = lambda z, e: z if zh else e; P = LC["points"]
    head = [T("策略", "Strategy")] + [T(f"{p['days']} 天（{p['episodes']} 个回合）", f"{p['days']} days ({p['episodes']:,} episodes)") for p in P]
    rows = []
    for g, gz, ge in GROUPS[1:3]:
        rows.append([f"*{gz if zh else ge}*"] + [""] * len(P))
        for k, lab in LC["labels"].items():
            rows.append([lab["zh"] if zh else lab["en"]] + [cell(p[g].get(k), zh) for p in P])
    rows.append([f"*{GROUPS[3][1] if zh else GROUPS[3][2]}*"] + [""] * len(P))
    for k, lab in LC["labels"].items():
        rows.append([lab["zh"] if zh else lab["en"], cell(LC["zeroshot"].get(k), zh)] + ["〃"] * (len(P) - 1))
    return table(head, rows)


def t_a12(zh):
    """Experiments 1, 3 and 4 by training setting and evaluation mode (results/W10_exp4_constlr)."""
    G = D["repl"]["constlr"]["groups"]; T = lambda z, e: z if zh else e
    g4, g3, g1 = G["b256"], G["exp3_b256"], G.get("exp1fp"); ab = D["ablation"]; P = D["repl"]["position_input"]
    rng = lambda x: f"{x['median']:.2f}（{x['q25']:.2f}–{x['q75']:.2f}）" if zh else f"{x['median']:.2f} ({x['q25']:.2f}–{x['q75']:.2f})"
    big = lambda x: (f"{x['median']:.0f}（{x['min']:.1f}–{x['max']:.0f}）" if zh else f"{x['median']:.0f} ({x['min']:.1f}–{x['max']:.0f})") if x["median"] > 10 else rng(x)
    rows = [[T("论文报告", "Reported in the paper"), "1.94", "3.49", "5.51", "6.74", "1.22"]]
    for mode, lab in (("run0.1", T("批大小 256、恒定学习率；滑动平均，动量 0.1", "Batch 256, constant learning rate; running averages, momentum 0.1")),
                      ("run0.01", T("同上；滑动平均，动量 0.01", "Same; running averages, momentum 0.01")),
                      ("recal", T("同上；重新估计统计量", "Same; statistics re-estimated"))):
        rows.append([lab, big(g1[f"true/{mode}"]) if g1 else "—", rng(g3[f"true/{mode}"]), rng(g4[f"true/{mode}"]), rng(g4[f"false/{mode}"]),
                     f"{g4[f'pairs/{mode}']['median_ratio']:.2f}"])
    a, b = g4["true/recal"], g4["false/recal"]
    rows.append([T("批大小 256，学习率衰减；重新估计", "Batch 256, decaying learning rate; re-estimated"), f"{ab['b256_cvar50_30k']['recal']['mean']:.2f}",
                 f"{ab['b256_cvar99_30k']['recal']['mean']:.2f}", f"{a['final_mean']:.2f} ± {a['final_sd']:.2f}", f"{b['final_mean']:.2f} ± {b['final_sd']:.2f}",
                 f"{b['final_mean'] / a['final_mean']:.2f}"])
    rows.append([T("批大小 4096，学习率衰减；重新估计（本项目的设置）", "Batch 4096, decaying learning rate; re-estimated (our setting)"), f"{ab['b4096_cvar50']['test']['mean']:.2f}",
                 f"{ab['b4096_cvar99']['test']['mean']:.2f}", f"{P['true']:.2f}", f"{P['false']:.2f}", f"{P['false'] / P['true']:.2f}"])
    return table([T("训练设置；评估方式", "Training setting; evaluation"), T("实验 1：ES 0.5，无成本", "Experiment 1: ES 0.5, no cost"), T("实验 3：ES 0.99，无成本", "Experiment 3: ES 0.99, no cost"),
                  T("实验 4：输入上一期持仓", "Experiment 4: position input"), T("实验 4：不输入", "Experiment 4: no position input"), T("不输入 / 输入", "no input / input")], rows)


def t_a13(zh):
    """Experiment 5: the paper's points (digitised from its Figures 10 and 11), our converged networks, the paper's stated
    training setup, networks without the position input and tuned band rules, at the five cost levels."""
    C = D["repl"]["cost_power"]; E = D["repl"].get("exp5_checks", {}); T = lambda z, e: z if zh else e
    pm = lambda x: f"{x[0]:.2f} ± {x[1]:.2f}"; f3 = lambda v: [f"{x:.3f}" for x in v]
    head = [T("策略", "Strategy")] + [f"ε = {c * 100:.2f}%" for c in C["bs"]["cost"]] + [T("斜率", "Slope")]
    rows = []
    for w, name in (("bs", T("Black–Scholes 模型", "Black–Scholes model")), ("heston", T("Heston 模型", "Heston model"))):
        c, e = C[w], E.get(w, {})
        rows.append([f"*{name}*"] + [""] * 6)
        rows.append([T("论文（由图读出）", "Paper (read off the figure)")] + f3(c["paper_price"])
                    + [T(f"{c['paper_slope_dots']:.2f}（图中直线按 2/3 画）", f"{c['paper_slope_dots']:.2f} (line drawn with slope 2/3)") if w == "bs" else f"{D['paper']['slope_heston']:.2f}"])
        rows.append([T("本项目，训练到收敛", "Ours, trained to convergence")] + f3(c["price"]) + [pm(c["slope_q"])])
        if "setup" in e:
            rows.append([T("论文的训练设置（批大小 256、学习率不衰减），重新估计统计量", "Paper's training setup (batch 256, constant learning rate), statistics re-estimated")]
                        + f3(e["setup"]["price"]) + [f"{e['setup']['slope']:.2f}"])
        if "noprev" in e:
            rows.append([T("没有上一期持仓输入的网络，训练到收敛", "Network without the position input, trained to convergence")] + f3(e["noprev"]["price"]) + [f"{e['noprev']['slope']:.2f}"])
        if "rules" in e:
            tgt = T(" BS delta ", "the BS delta") if w == "bs" else T("模型对冲", "the model hedge")
            rows.append([T(f"围绕{tgt}的区间规则，宽度调优", f"Band rule around {tgt}, tuned width")] + f3(e["rules"]["const"]["price"]) + [f"{e['rules']['const']['slope']:.2f}"])
            if w == "heston":
                rows.append([T("围绕 c × 模型 delta 的区间规则，c 与宽度调优", "Band rule around c × model delta, tuned c and width")] + f3(e["rules"]["scaled"]["price"])
                            + [f"{e['rules']['scaled']['slope']:.2f}"])
        rows.append([T("本项目，收敛；改为减去网络的零成本价格", "Ours, converged; the network's zero-cost price subtracted instead")] + [""] * 5 + [pm(c["slope_net"])])
    return table(head, rows)


def t_a14(zh):
    """Real-data experiment rerun on episodes built as in Kumar's paper (results/W10_btc_checks/kumar_episodes)."""
    T = lambda z, e: z if zh else e
    return windows_table(zh, [("ke_test", T("我们的成本口径：Kumar 窗口", "Our cost convention: Kumar's window")), ("ke_ext", T("我们的成本口径：留出窗口", "Our cost convention: held-out window")),
                              ("ke_kc_test", T("Kumar 的成本口径：Kumar 窗口", "Kumar's cost convention: Kumar's window")), ("ke_kc_ext", T("Kumar 的成本口径：留出窗口", "Kumar's cost convention: held-out window"))])


def t_a15(zh):
    """Pretrained networks without fine-tuning, inside and outside the entry filters of the main results."""
    S = D["btc"]["ke_subsets"]; T = lambda z, e: z if zh else e
    cols = [("test", "our cost", "inside"), ("test", "our cost", "outside"), ("test", "Kumar's cost", "inside"), ("test", "Kumar's cost", "outside"),
            ("ext", "our cost", "inside"), ("ext", "our cost", "outside")]
    lab = {"test": T("Kumar 窗口", "Kumar's window"), "ext": T("留出窗口", "held-out window"), "our cost": T("我们的成本口径", "our cost"), "Kumar's cost": T("Kumar 的成本口径", "Kumar's cost"),
           "inside": T("范围内", "inside"), "outside": T("范围外", "outside")}
    head = [T("策略（预训练，不微调）", "Strategy (pretrained, not fine-tuned)")] + [f"{lab[a]}，{lab[b]}，{lab[c]}" if zh else f"{lab[a]}, {lab[b]}, {lab[c]}" for a, b, c in cols]
    first = S["test"]["our cost"]["ffn_noprev"]
    rows = [[T("回合数 / delta 对冲的 ES 0.95（美元）", "Episodes / delta hedge ES 0.95 (USD)")] + [f"{S[a][b]['ffn_noprev'][c]['n']} / {S[a][b]['ffn_noprev'][c]['delta_cvar']:.0f}" for a, b, c in cols]]
    names = {"ffn_noprev": ("前馈网络", "Feed-forward"), "ffn_prev": ("前馈 + 上一期持仓", "Feed-forward + previous position"), "ffn_lb4": ("前馈，看最近 4 步", "Feed-forward, 4-step look-back"),
             "lstm": ("LSTM", "LSTM"), "band": ("区间网络", "Band network")}
    for k, (z, e) in names.items():
        rows.append([T(z, e)] + [cell(S[a][b][k][c], zh) for a, b, c in cols])
    return table(head, rows)


# An independent reproduction: github.com/lozlrc/deep-hedging (README, read on 2026-11-14).  Paper's stated training setup
# (Adam, learning rate 0.005, batch 256, no decay), 30,000 steps, 3 seeds, 500,000 held-out paths, batch-norm statistics re-estimated.
THIRD = {"q": "1.6918", "es50": "1.983 ± 0.002", "es99": "2.857 ± 0.046", "model": "1.946 / 3.418", "f7_99": "0.558", "f7_50": "2.135",
         "fig5": "4.61 ± 0.04 / 4.64 ± 0.10", "bs": "0.698 ± 0.004", "heston": "0.638 ± 0.024"}


def t_a16(zh):
    """The paper, an independent reproduction, and this project under the paper's stated setup and at convergence."""
    T = lambda z, e: z if zh else e
    G = D["repl"]["constlr"]["groups"]; F = D["repl"]["constlr"]["fingerprint"]; ab = D["ablation"]; P = D["repl"]["position_input"]
    ra = D["repl"]["risk_aversion"]; cp = D["repl"]["cost_power"]; ck = D["repl"]["exp5_checks"]
    med = lambda g, k: f"{G[g][k]['median']:.2f}"
    f1 = F["exp1_recal"]
    rng = (f"{f1['cvar99_q']:.2f}（{f1['cvar99_q_min']:.2f}–{f1['cvar99_q_max']:.2f}）" if zh else f"{f1['cvar99_q']:.2f} ({f1['cvar99_q_min']:.2f}–{f1['cvar99_q_max']:.2f})")
    model = f"{ab['b4096_cvar50']['model']['mean']:.3f} / {ab['b4096_cvar99']['model']['mean']:.3f}"
    rows = [[T("风险中性价格 q", "Risk-neutral price q"), "1.69", THIRD["q"], "1.6918", "1.6918"],
            [T("实验 1：价格，ES 0.5，无成本", "Experiment 1: price, ES 0.5, no cost"), "1.94", THIRD["es50"], med("exp1fp", "true/recal"), f"{ab['b4096_cvar50']['test']['mean']:.3f}"],
            [T("实验 3：价格，ES 0.99，无成本", "Experiment 3: price, ES 0.99, no cost"), "3.49", THIRD["es99"], med("exp3_b256", "true/recal"), f"{ab['b4096_cvar99']['test']['mean']:.2f}"],
            [T("模型对冲的价格，ES 0.5 / ES 0.99（不需要训练）", "Model hedge, price at ES 0.5 / ES 0.99 (no training)"), T("没有报告", "not reported"), THIRD["model"], model, model],
            [T("图 7：以 ES 0.99 训练的策略，实现的 ES 0.5（收取 q）", "Figure 7: strategy trained for ES 0.99, realised ES 0.5 (q charged)"), "0.527", THIRD["f7_99"],
             f"{F['exp3_modes']['recal'][1]:.3f}", f"{ra['es99']['es50']:.3f}"],
            [T("图 7：以 ES 0.5 训练的策略，实现的 ES 0.99（收取 q）", "Figure 7: strategy trained for ES 0.5, realised ES 0.99 (q charged)"), "2.363", THIRD["f7_50"], rng, f"{ra['es50']['es99']:.2f}"],
            [T("实验 4：价格，输入 / 不输入上一期持仓", "Experiment 4: price with / without the position input"), "5.51 / 6.74", THIRD["fig5"],
             f"{med('b256', 'true/recal')} / {med('b256', 'false/recal')}", f"{P['true']:.2f} / {P['false']:.2f}"],
            [T("实验 5：成本指数，Black–Scholes 模型", "Experiment 5: cost exponent, Black–Scholes model"), T("0.67（各点 0.69）", "0.67 (points: 0.69)"), THIRD["bs"],
             f"{ck['bs']['setup']['slope']:.3f}", f"{cp['bs']['slope_q'][0]:.3f} ± {cp['bs']['slope_q'][1]:.3f}"],
            [T("实验 5：成本指数，Heston 模型", "Experiment 5: cost exponent, Heston model"), "0.71", THIRD["heston"],
             f"{ck['heston']['setup']['slope']:.3f}", f"{cp['heston']['slope_q'][0]:.3f} ± {cp['heston']['slope_q'][1]:.3f}"]]
    return table([T("项目", "Item"), T("论文", "Paper"), T("独立的第三方复现", "Independent reproduction"), T("本项目，论文写明的训练设置", "This project, the paper's stated setup"),
                  T("本项目，训练到收敛", "This project, at convergence")], rows)


def t_a17(zh):
    """Natural-unit variance swap, the paper's stated setup, 200,000 steps (results/W11_natural_scale)."""
    N = D["repl"]["natural"]; T = lambda z, e: z if zh else e
    G = D["repl"]["constlr"]["groups"]; ab = D["ablation"]; P = D["repl"]["position_input"]; cp = D["repl"]["cost_power"]["heston"]; ck = D["repl"]["exp5_checks"]["heston"]
    br = (lambda a, b, c: f"{a:.2f}（{b:.2f}–{c:.2f}）") if zh else (lambda a, b, c: f"{a:.2f} ({b:.2f}–{c:.2f})")
    F7 = ("loss_pos_q", "cvar50_q", "cvar99_q"); F5 = ("std", "cost")
    spec = [("exp1", T("实验 1：价格 / ES 0.5 / ES 0.99", "Experiment 1: price / ES 0.5 / ES 0.99"), ("price", "cvar50_q", "cvar99_q"), f"{G['exp1fp']['true/recal']['median']:.2f}", f"{ab['b4096_cvar50']['test']['mean']:.3f}"),
            ("exp3", T("实验 3：价格 / ES 0.5 / ES 0.99", "Experiment 3: price / ES 0.5 / ES 0.99"), ("price", "cvar50_q", "cvar99_q"), f"{G['exp3_b256']['true/recal']['median']:.2f}", f"{ab['b4096_cvar99']['test']['mean']:.2f}"),
            ("exp4_prev", T("实验 4，输入持仓：价格 / 标准差 / 平均成本", "Experiment 4, position input: price / s.d. / mean cost"), ("price", "std", "cost"), f"{G['b256']['true/recal']['median']:.2f}", f"{P['true']:.2f}"),
            ("exp4_noprev", T("实验 4，不输入持仓：价格 / 标准差 / 平均成本", "Experiment 4, no position input: price / s.d. / mean cost"), ("price", "std", "cost"), f"{G['b256']['false/recal']['median']:.2f}", f"{P['false']:.2f}"),
            ("exp5h_c64", T("实验 5，Heston，ε = 1.56%：价格", "Experiment 5, Heston, ε = 1.56%: price"), ("price",), f"{ck['setup']['price'][-1]:.2f}", f"{cp['price'][-1]:.2f}"),
            ("exp5h_c1024", T("实验 5，Heston，ε = 0.10%：价格", "Experiment 5, Heston, ε = 0.10%: price"), ("price",), f"{ck['setup']['price'][0]:.2f}", f"{cp['price'][0]:.2f}")]
    rows = []
    for key, lab, ks, x1000, conv in spec:
        r = N[key]; f = lambda d: " / ".join(f"{d[k]:.2f}" for k in ks)
        rows.append([lab, f(r["paper"]), (f"{r['best_step']}" if zh else f"{r['best_step']:,}"), f(r["best"]), br(r["late"]["median"], r["late"]["min"], r["late"]["max"]),
                     f"{r['last']['pos_swap']:.0f} ± {r['last']['pos_swap_sd']:.0f}", x1000, conv])
    return table([T("实验：所列数量", "Experiment: quantities listed"), T("论文", "Paper"), T("最接近论文的一步", "Step closest to the paper"), T("该步的数值", "Values at that step"),
                  T("第 15 万到 20 万步的价格：中位数（范围）", "Price, steps 150,000 to 200,000: median (range)"),
                  T("第 20 万步的互换仓位：均值 ± 路径间标准差", "Swap position at step 200,000: mean ± s.d. across paths"),
                  T("放大 1000 倍，同样设置：价格", "Quoted ×1000, same setup: price"), T("训练到收敛：价格", "At convergence: price")], rows)


BLOCKS = {"TABLE_3": t_3, "TABLE_A3": t_a3, "TABLE_A5": t_a5, "TABLE_A6": t_a6, "TABLE_A8": t_a8, "TABLE_A9": t_a9, "TABLE_A11": t_a11,
          "TABLE_A12": t_a12, "TABLE_A13": t_a13, "TABLE_A14": t_a14, "TABLE_A15": t_a15, "TABLE_A16": t_a16, "TABLE_A17": t_a17}


def main():
    for fn, zh in (("report_zh.md", True), ("report.md", False)):
        p = os.path.join(ROOT, "report", fn)
        s = open(p, encoding="utf-8").read(); n = 0
        for name, f in BLOCKS.items():
            pat = re.compile(rf"(<!-- AUTO:{name} -->\n).*?(\n<!-- /AUTO:{name} -->)", flags=re.S)
            if pat.search(s):
                s = pat.sub(lambda m: m.group(1) + f(zh) + m.group(2), s); n += 1
        open(p, "w", encoding="utf-8").write(s)
        print(fn, "blocks filled:", n)


if __name__ == "__main__":
    main()
