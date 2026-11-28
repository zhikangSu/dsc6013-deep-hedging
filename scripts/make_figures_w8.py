"""Report figures for the November results, drawn from slides/deck/data.json (the same numbers as the slides).

    python scripts/deck/collect_data.py && python scripts/make_figures_w8.py [--lang zh]

    results/W8_figures/benchmark_{lang}.png   CVaR 0.95 vs cost in the Heston world; decomposition in both worlds
    results/W8_figures/btc_forest_{lang}.png  paired difference to the delta hedge, Kumar window and held-out 2025-26 days
    results/W8_figures/lcurve_{lang}.png      the same difference by number of training days (results/W9_learning_curve)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE, NET, REF, LOSS = "#b06f06", "#0b7f76", "#4c5d7b", "#cf3d2c"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    a = ap.parse_args()
    zh = a.lang == "zh"
    T = lambda z, e: z if zh else e
    if zh:
        for f in ("PingFang SC", "Songti SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK SC", "Microsoft YaHei"):
            if any(f == x.name for x in font_manager.fontManager.ttflist):
                plt.rcParams["font.family"] = f; break
        plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 11.5, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5})
    D = json.load(open(os.path.join(ROOT, "slides", "deck", "data.json")))
    out = os.path.join(ROOT, "results", "W8_figures"); os.makedirs(out, exist_ok=True)

    # ---------------- benchmark ----------------
    H, B = D["heston"], D["bates"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw={"width_ratios": [1.25, 1]})
    x = range(len(H["costs"])); net = H["rows"]["deep_prev_true"]["cvar95"]
    ax[0].plot(x, H["best_bs"], "o--", color=REF, label=T("围绕 BS delta 的最优规则", "best rule around the BS delta"))
    ax[0].plot(x, H["best_mv"], "o-", color=RULE, label=T("围绕最小方差 delta 的最优规则", "best rule around the minimum-variance delta"))
    ax[0].plot(x, net, "o-", color=NET, label=T("深度对冲（有持仓输入，3 个种子）", "deep hedge (position input, 3 seeds)"))
    ax[0].fill_between(x, H["best_mv"], net, color=NET, alpha=0.15)
    for i, p in enumerate(H["edge"]["deep_prev_true|best_rule"]["pct"]):
        ax[0].annotate(f"{p:+.1f}%", (i, net[i]), textcoords="offset points", xytext=(-8 if i == len(net) - 1 else 0, -17), ha="right" if i == len(net) - 1 else "center", color=NET, fontsize=10.5)
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels([f"{c * 100:g}%" for c in H["costs"]])
    ax[0].set_xlabel(T("每笔交易的比例成本", "proportional cost per trade")); ax[0].set_ylabel(T("95% 期望损失（越低越好）", "expected shortfall 0.95 (lower is better)"))
    ax[0].set_ylim(min(net) - 0.28, max(H["best_bs"]) + 0.12)
    ax[0].set_title(T("Heston 模型，只用股票对冲", "Heston model, stock-only hedging"), fontsize=12.5); ax[0].legend(fontsize=10.5); ax[0].grid(alpha=0.25)
    labels = [T("BS delta", "BS delta"), T("最小方差 delta", "min-variance delta"), T("深度对冲", "deep hedge")]
    w = 0.36
    for j, (Wd, name) in enumerate(((H, T("Heston（无跳跃）", "Heston (no jumps)")), (B, T("Bates（有跳跃）", "Bates (jumps)")))):
        v = [Wd["rows"]["bs_delta"]["cvar95"][0], Wd["rows"]["mv_delta"]["cvar95"][0], Wd["rows"]["deep_prev_true"]["cvar95"][0]]
        xs = [k + (j - 0.5) * w for k in range(3)]
        bars = ax[1].bar(xs, v, w, color=[REF, RULE, NET], alpha=1.0 if j == 0 else 0.55, edgecolor="white")
        for xx, vv in zip(xs, v):
            ax[1].text(xx, vv + 0.12, f"{vv:.2f}", ha="center", fontsize=10.5)
        ax[1].bar([0], [0], color="#666", alpha=1.0 if j == 0 else 0.5, label=name)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labels); ax[1].legend(fontsize=10.5, loc="upper right"); ax[1].set_ylim(0, 10.6)
    ax[1].set_title(T("无成本：改进大部分来自最小方差 delta", "No costs: most of the improvement\nis the minimum-variance delta"), fontsize=12.5); ax[1].grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"benchmark_{a.lang}.png"), dpi=170); plt.close(fig)

    # ---------------- real data forest ----------------
    groups = [("rule", T("规则", "Rule")), ("scratch", T("只用真实数据训练", "Trained on real data only")),
              ("finetune", T("模拟预训练 + 真实数据微调", "Simulator-pretrained, fine-tuned")), ("zeroshot", T("模拟预训练，不微调", "Simulator-pretrained, not fine-tuned"))]
    fig = plt.figure(figsize=(11.5, 12.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.15, 1.0], width_ratios=[1.32, 1.0], hspace=0.28, wspace=0.06)
    ax0 = fig.add_subplot(gs[0, 0]); axes = [ax0, fig.add_subplot(gs[0, 1], sharey=ax0)]
    axs = fig.add_subplot(gs[1, :])
    plt.setp(axes[1].get_yticklabels(), visible=False)
    for axx, key, title in ((axes[0], "kumar", T("Kumar 的测试窗口\n（16 天，8064 个回合）", "Kumar's test window\n(16 days, 8,064 episodes)")),
                            (axes[1], "ext", T("留出窗口，2025–26 年\n（19 天，8772 个回合）", "Held-out window, 2025–26\n(19 days, 8,772 episodes)"))):
        Wd = D["btc"]["windows"][key]; y = 0; ticks, names = [], []
        for g, gname in groups:
            rows = [r for r in Wd["groups"][g] if g != "rule" or r["key"] == "ww(lam=60)"]
            axx.text(-21, y - 0.1, gname, fontsize=11, color=RULE if g == "rule" else NET, fontweight="bold", va="center", zorder=5,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.6)); y += 1
            for r in rows:
                c = RULE if g == "rule" else NET
                axx.plot([r["lo"], min(r["hi"], 104)], [y, y], color=c, lw=1.8); axx.plot(r["pct"], y, "o", color=c, ms=6.5)
                axx.text(106, y, f"{r['pct']:+.1f}%", va="center", fontsize=10.5, color=LOSS if r["lo"] > 0 else "#333")
                ticks.append(y); names.append(r["zh"] if zh else r["en"]); y += 1
            y += 0.4
        axx.axvline(0, color="#222", lw=1.2); axx.set_xlim(-22, 132); axx.set_ylim(y - 0.4, -0.8)
        axx.set_yticks(ticks); axx.set_yticklabels(names, fontsize=11); axx.grid(alpha=0.25, axis="x")
        axx.set_title(title, fontsize=12.5); axx.set_xticks([0, 25, 50, 75, 100]); axx.set_xticklabels(["0", "+25%", "+50%", "+75%", "+100%"])
        axx.set_xlabel(T(f"相对 delta 对冲（{Wd['delta_cvar']:.0f} 美元）的差", f"vs the delta hedge ({Wd['delta_cvar']:.0f} USD)"), fontsize=11)
    # distance from delta against tail loss, one point per model family (Kumar window)
    pts = D["btc"]["bias"]["points"]
    col = {"scratch": LOSS, "finetune": "#7a9a3a", "zeroshot": NET}
    lab = {"scratch": T("只用真实数据训练", "real data only"), "finetune": T("预训练 + 微调", "pretrained + fine-tuned"), "zeroshot": T("预训练，不微调", "pretrained, not fine-tuned")}
    for g in ("zeroshot", "finetune", "scratch"):
        q = [p for p in pts if p["group"] == g]
        axs.scatter([p["absdev"] for p in q], [p["pct"] for p in q], s=46, color=col[g], label=lab[g], zorder=3)
    slope = sum(p["absdev"] * p["pct"] for p in pts) / sum(p["absdev"] ** 2 for p in pts)
    axs.plot([0, 0.105], [0, slope * 0.105], "--", color="#777", lw=1, label=T(f"过原点的直线：每 0.01 份 +{slope / 100:.0f} 个百分点", f"line through the origin: +{slope / 100:.0f} points per 0.01"))
    axs.axhline(0, color="#222", lw=1); axs.grid(alpha=0.25); axs.legend(fontsize=10.5, loc="upper left")
    axs.set_xlabel(T("持仓与 BS delta 的平均绝对偏差（份）", "mean absolute deviation of the position from the BS delta (shares)"), fontsize=11)
    axs.set_ylabel(T("相对 delta 对冲的差（%）", "ES 0.95 vs delta hedge (%)"), fontsize=11)
    axs.set_title(T("偏离 delta 越多，尾部损失越高（Kumar 窗口，15 个模型）", "Further from delta, higher tail loss (Kumar window, 15 models)"), fontsize=12.5)
    fig.savefig(os.path.join(out, f"btc_forest_{a.lang}.png"), dpi=170, bbox_inches="tight"); plt.close(fig)

    # ---------------- learning curve on real data ----------------
    LC = D["btc"].get("lcurve")
    if LC:
        P = LC["points"]; xs = [p["days"] for p in P]; kinds = list(LC["labels"]); free = [k for k in kinds if k != "band"]
        fig, ax = plt.subplots(figsize=(8.8, 4.5))
        zs = [r["pct"] for r in LC["zeroshot"].values()]
        ax.axhspan(min(zs), max(zs), color=NET, alpha=0.3, label=T("模拟预训练，不微调（5 种网络的范围）", "simulator-pretrained, not fine-tuned (range of 5 networks)"))
        ft = [[p["finetune"][k]["pct"] for k in kinds if k in p["finetune"]] for p in P]
        ax.fill_between(xs, [min(v) for v in ft], [max(v) for v in ft], color="#7a9a3a", alpha=0.3)
        ax.plot(xs, [sum(v) / len(v) for v in ft], "-", color="#7a9a3a", lw=2, label=T("模拟预训练后微调（5 种网络的均值与范围）", "simulator-pretrained, fine-tuned (mean and range of 5 networks)"))
        for i, k in enumerate(kinds):
            lab = T("只用真实数据训练：区间网络", "real data only: band network") if k == "band" else T("只用真实数据训练：4 种自由形式网络", "real data only: 4 free-form networks") if i == 0 else None
            ax.plot(xs, [p["scratch"][k]["pct"] for p in P], "o--" if k == "band" else "o-", color=LOSS, lw=1.6, ms=4, alpha=0.9, label=lab)
        for j, k in enumerate(free):                      # 95% intervals at the largest training set
            r = P[-1]["scratch"][k]; ax.plot([xs[-1] + 0.9 + 0.55 * j] * 2, [r["lo"], r["hi"]], color=LOSS, lw=1.1)
        ax.axhline(0, color="#222", lw=1.2); ax.set_xticks(xs); ax.set_xlim(xs[0] - 2, xs[-1] + 4); ax.grid(alpha=0.25); ax.legend(fontsize=10.5, loc="upper right")
        ax.set_xlabel(T("训练天数（2024 年 9 月之前最近的 k 个快照日）", "training days (the k most recent snapshot days before September 2024)"), fontsize=11.5)
        ax.set_ylabel(T("相对 delta 对冲的差（%）", "ES 0.95 vs delta hedge (%)"), fontsize=11.5)
        ax.set_title(T(f"测试集：留出窗口 {LC['test']['period']}（{LC['test']['days']} 天，{LC['test']['episodes']} 个回合）", f"Test set: held-out window {LC['test']['period']} ({LC['test']['days']} days, {LC['test']['episodes']:,} episodes)"), fontsize=12.5)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"lcurve_{a.lang}.png"), dpi=170); plt.close(fig)

    # ---------------- replication gaps: experiments 4 and 5 ----------------
    CP, CL = D["repl"].get("cost_power", {}), D["repl"].get("constlr")
    if CL and "paper_inc" in CP.get("bs", {}):
        import math
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
        g = CL["groups"]["b256"]
        groups = [(T("论文图 5", "paper,\nFigure 5"), 5.5137, 6.7446, REF),
                  (T("论文的训练设置\n滑动平均评估", "paper's setup,\nrunning\naverages"), g["true/run0.1"]["median"], g["false/run0.1"]["median"], LOSS),
                  (T("论文的训练设置\n重新估计统计量", "paper's setup,\nstatistics\nre-estimated"), g["true/recal"]["median"], g["false/recal"]["median"], RULE),
                  (T("学习率衰减\n（收敛）", "decaying\nlearning rate\n(converged)"), D["repl"]["position_input"]["true"], D["repl"]["position_input"]["false"], NET)]
        w = 0.36
        for i, (lab, a_, b_, c) in enumerate(groups):
            ax[0].bar([i - w / 2], [a_], w, color=c, edgecolor="white"); ax[0].bar([i + w / 2], [b_], w, color=c, alpha=0.5, edgecolor="white")
            ax[0].text(i - w / 2, a_ + 0.08, f"{a_:.2f}", ha="center", fontsize=10.5); ax[0].text(i + w / 2, b_ + 0.08, f"{b_:.2f}", ha="center", fontsize=10.5)
        ax[0].bar([0], [0], color="#555", label=T("输入上一期持仓", "previous position as input")); ax[0].bar([0], [0], color="#555", alpha=0.5, label=T("不输入", "no position input"))
        ax[0].set_xticks(range(len(groups))); ax[0].set_xticklabels([x[0] for x in groups], fontsize=10.5); ax[0].set_ylim(0, 8.2); ax[0].grid(alpha=0.25, axis="y"); ax[0].legend(fontsize=10.5, loc="upper right")
        ax[0].set_ylabel(T("价格（99% 期望损失）", "price (expected shortfall 0.99)"), fontsize=11.5)
        ax[0].set_title(T("实验 4：成本 1%，\n有与无上一期持仓输入", "Experiment 4: 1% cost,\nwith and without the position input"), fontsize=12.5)
        lx = [math.log(c) for c in CP["bs"]["cost"]]
        for wname, mk, lab in (("bs", "o", "Black–Scholes"), ("heston", "s", "Heston")):
            C = CP[wname]
            ax[1].plot(lx, [math.log(v) for v in C["paper_inc"]], mk, mfc="none", color=REF, ms=9, mew=1.6, label=T(f"论文，{lab}", f"paper, {lab}"))
            ax[1].plot(lx, [math.log(v) for v in C["inc_q"]], mk + "-", color=NET if wname == "bs" else RULE, ms=5, lw=1.4,
                       label=T(f"本项目，{lab}（斜率 {C['slope_q'][0]:.2f}）", f"ours, {lab} (slope {C['slope_q'][0]:.2f})"))
        y0 = math.log(CP["bs"]["paper_inc"][0])
        ax[1].plot([lx[0], lx[-1]], [y0, y0 + (lx[-1] - lx[0]) * 2 / 3], ":", color="#555", lw=1.2, label=T("斜率 2/3", "slope 2/3"))
        ax[1].set_xlabel(T("log ε（ε 从 0.1% 到 1.6%，每次翻倍）", "log ε (ε from 0.1% to 1.6%, doubling)"), fontsize=11.5); ax[1].set_ylabel("log(p_ε − q)", fontsize=11.5)
        ax[1].set_title(T("实验 5：价格增量与成本\n（减去风险中性价格 q）", "Experiment 5: price increment\nagainst cost (q subtracted)"), fontsize=12.5)
        ax[1].grid(alpha=0.25); ax[1].legend(fontsize=10.5, loc="upper left")
        fig.tight_layout(); fig.savefig(os.path.join(out, f"replication_gaps_{a.lang}.png"), dpi=170); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
