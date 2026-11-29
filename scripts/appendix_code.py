"""The files listed in Appendix B of the report: the code that produces the results, in six groups, the core
implementation of the paper's method first.

Each entry is (path, purpose in English, purpose in Chinese). The report builders (build_report_pdf.py,
build_report_docx.py) replace
    [APPENDIX_CODE_INDEX]   by the index table (Table B1)
    [APPENDIX_CODE B.n]     by the listing of group B.n
Tooling that only typesets the report and the slides or assembles the submission (the report, slide and
package builders, the figure scripts, the table filler, the word counter, the job launcher) is not listed;
it is part of the project attachment.

    python scripts/appendix_code.py        # check that every listed file exists, print the totals
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GROUPS = [
    ("B.1", "Core implementation of deep hedging", "深度对冲的核心实现", [
        ("deephedge/sim/heston.py", "Heston model paths with exact sampling of the variance (paper Section 5.2)", "Heston 模型路径，方差按精确转移分布抽样（论文 5.2 节）"),
        ("deephedge/instruments/payoffs.py", "Payoffs of the hedged options", "被对冲期权的到期支付"),
        ("deephedge/instruments/variance_swap.py", "Price process of the variance swap, the second hedging instrument", "方差互换的价格过程（第二个对冲工具）"),
        ("deephedge/risk/measures.py", "Expected shortfall and entropic risk, the training objectives", "训练目标：期望损失（ES）与熵风险"),
        ("deephedge/hedgers/deep.py", "Deep hedging network, one network per hedging date (paper Section 4)", "深度对冲网络，每个调仓日一个网络（论文第 4 节）"),
        ("deephedge/train/loop.py", "Training and evaluation on simulated paths, including re-estimation of the batch-norm statistics", "模拟路径上的训练与评估，含批归一化统计量的重新估计"),
        ("deephedge/run.py", "Command line: train and evaluate one configuration for one seed", "命令行入口：按一个配置、一个随机种子训练并评估"),
        ("experiments/base_heston.yaml", "Paper Section 5.2: Heston, stock and variance swap, ES 0.5; the other replication runs override it", "论文 5.2 节：Heston、股票加方差互换、ES 0.5；其余复现实验在此基础上改参数"),
    ]),
    ("B.2", "Pricing, rule-based hedges and other models", "定价、规则对冲与其他模型", [
        ("deephedge/pricing/bs.py", "Black–Scholes price, delta and gamma", "Black–Scholes 价格、delta 与 gamma"),
        ("deephedge/pricing/heston_cf.py", "Heston call price and delta from the characteristic function (model hedge)", "用特征函数计算 Heston 期权价格与 delta（模型对冲）"),
        ("deephedge/sim/bates.py", "Bates model (Heston with jumps) for the robustness benchmark", "Bates 模型（带跳的 Heston），用于稳健性基准"),
        ("deephedge/hedgers/classical.py", "Rule-based hedges: model, Black–Scholes and minimum-variance deltas, bands, fixed intervals", "规则对冲：模型 delta、Black–Scholes delta、最小方差 delta、调仓带、固定间隔"),
        ("deephedge/hedgers/ntb.py", "No-transaction band network (Imaki et al., 2021)", "无交易带网络（Imaki 等，2021）"),
        ("deephedge/hedgers/sepp.py", "Sepp (2013) analytic framework for discrete delta hedging (Table A1)", "Sepp（2013）离散 delta 对冲的解析框架（表 A1）"),
        ("deephedge/eval/metrics.py", "Evaluation metrics shared by all strategies", "所有策略共用的评估指标"),
        ("deephedge/eval/tables.py", "Markdown tables in the result files", "结果文件中的 Markdown 表格"),
    ]),
    ("B.3", "Simulation experiments (Sections 4.1 to 4.3)", "模拟实验（4.1 至 4.3 节）", [
        ("experiments/base_bs.yaml", "Black–Scholes model for experiment 5", "实验 5 的 Black–Scholes 模型"),
        ("experiments/base_heston_multi.yaml", "Five Heston markets hedged jointly (paper Section 5.4)", "五个 Heston 市场联合对冲（论文 5.4 节）"),
        ("experiments/base_heston_stock.yaml", "Heston model with the stock as the only hedge (benchmark)", "只用股票对冲的 Heston 模型（基准）"),
        ("experiments/base_bates.yaml", "Bates model for the robustness benchmark", "稳健性基准用的 Bates 模型"),
        ("experiments/diag_heston_natural.yaml", "Variance swap in its natural unit (diagnostic)", "方差互换用自然单位（诊断）"),
        ("scripts/make_jobs.py", "Command lists for the replication runs and the simulation diagnosis", "生成复现与模拟诊断的全部运行命令"),
        ("scripts/analyze_replication.py", "Replication results of the five experiments (Figures A1, A2 and A4)", "五个复现实验的结果（图 A1、A2、A4）"),
        ("scripts/analyze_callspread.py", "Call-spread hedge against the model delta (Figure A5)", "价差期权的对冲与模型 delta 对比（图 A5）"),
        ("scripts/bn_check.py", "Batch-norm statistics at evaluation: training mode, evaluation mode, re-estimated", "评估时的批归一化统计量：训练模式、评估模式与重新估计"),
        ("scripts/benchmark_sim.py", "Rules and networks on 500,000 common test paths (Section 4.3)", "规则与网络在 50 万条相同测试路径上的比较（4.3 节）"),
        ("scripts/sepp_tables.py", "Sepp (2013) tables as an implementation check (Table A1)", "复现 Sepp（2013）的表格，作为实现检验（表 A1）"),
        ("scripts/spx_experiment.py", "S&P 500 experiment with a GJR-GARCH market generator (paper Section 5.5, simplified)", "S&P 500 实验，用 GJR-GARCH 生成市场（论文 5.5 节的简化版）"),
    ]),
    ("B.4", "Real Bitcoin data and experiments (Section 4.4)", "真实比特币数据与实验（4.4 节）", [
        ("deephedge/data/tardis.py", "Hourly option-chain snapshots from the Tardis.dev Deribit files", "从 Tardis.dev 的 Deribit 文件提取每小时期权链快照"),
        ("deephedge/data/episodes.py", "Hedging episodes from the hourly snapshots: filters, inputs and P&L", "由每小时快照构造对冲回合：筛选、输入与盈亏"),
        ("deephedge/data/episodes_torch.py", "Episode files as padded tensors for training", "把回合文件读成训练用的张量"),
        ("deephedge/hedgers/shared.py", "Shared-weight networks for the real-data episodes, including Kumar's architectures", "真实数据用的共享权重网络，含 Kumar 的两种结构"),
        ("scripts/tardis_download.sh", "Download of the first-of-month Deribit files from Tardis.dev", "从 Tardis.dev 下载每月首日的 Deribit 数据"),
        ("scripts/build_btc_episodes.py", "Hourly snapshots and hedging episodes for every downloaded day", "为每个已下载日生成每小时快照与对冲回合"),
        ("scripts/build_episodes_kumar.py", "Episodes without our entry filters, as in Kumar (2026)", "不加我们的入场筛选、按 Kumar（2026）方式构造回合"),
        ("scripts/btc_classical_baselines.py", "Rule-based hedges on the real episodes", "真实回合上的规则对冲"),
        ("scripts/btc_sim_pretrain.py", "Pretraining on simulated Bitcoin-like episodes", "在模拟的类比特币回合上预训练"),
        ("scripts/btc_train.py", "Training and evaluation on the real episodes, with paired intervals clustered by day", "真实回合上的训练与评估，按日聚类的配对区间"),
        ("scripts/btc_rerun.sh", "Retrains the main real-data experiment from the included data", "用附带数据重新训练真实数据主实验"),
        ("scripts/btc_recheck.sh", "Re-evaluates the saved models, including the held-out window (Table A8)", "重新评估已保存的模型，含留出窗口（表 A8）"),
        ("scripts/btc_sensitivity.sh", "Sensitivity runs: no fine-tuning, Kumar's architectures, his cost convention (Table A9)", "敏感性运行：不微调、Kumar 的结构、他的成本口径（表 A9）"),
        ("scripts/btc_learning_curve.sh", "Training-days experiment (Figure 3, Table A11)", "训练天数实验（图 3、表 A11）"),
        ("scripts/btc_checks.sh", "Further checks: early stopping that may keep the pretrained start, a longer training set", "补充检查：允许保留预训练起点的早停、更长的训练集"),
        ("scripts/btc_checks_kumar_episodes.sh", "Rerun on episodes built as in Kumar (2026) (Table A12)", "按 Kumar（2026）方式构造回合后重跑（表 A12）"),
    ]),
    ("B.5", "Diagnostics behind the discussion of differences", "差异分析用的诊断脚本", [
        ("scripts/diagnostics/exp4_constant_lr.py", "Experiment 4 under the paper's stated training setup (Table A14)", "按论文所述训练设定重跑实验 4（表 A14）"),
        ("scripts/diagnostics/exp4_summary.py", "Summary of those runs (Table A14)", "汇总上述运行（表 A14）"),
        ("scripts/diagnostics/evalmode_summary.py", "Batch norm left in training mode at evaluation, against re-estimated statistics", "评估时批归一化保持训练模式，与重新估计的统计量对比"),
        ("scripts/diagnostics/exp5_band_rule.py", "Experiment 5 with rule-based no-trade bands", "用规则型无交易带做实验 5"),
        ("scripts/diagnostics/exp5_reference_price.py", "Experiment 5: which price is subtracted before taking logs (Table A15)", "实验 5：取对数前减去的是哪个价格（表 A15）"),
        ("scripts/diagnostics/exp5_training_setup.py", "Experiment 5 under the paper's stated setup", "按论文所述设定重跑实验 5"),
        ("scripts/diagnostics/natural_scale_runs.py", "Runs with the variance swap in its natural unit", "方差互换用自然单位的训练"),
        ("scripts/diagnostics/natural_scale_summary.py", "Those runs against every number the paper reports (Table A17)", "把上述运行与论文报告的每个数字对照（表 A17）"),
        ("scripts/diagnostics/mv_delta_check.py", "Share of the network's edge explained by the minimum-variance delta", "最小方差 delta 能解释网络优势的多少"),
        ("scripts/diagnostics/mv_vs_deep.py", "Networks against minimum-variance rules on the same test paths", "网络与最小方差规则在相同测试路径上的比较"),
        ("scripts/diagnostics/btc_position_bias.py", "Deviation of the real-data networks from the delta (Section 4.4)", "真实数据网络相对 delta 的偏离（4.4 节）"),
        ("scripts/diagnostics/kumar_episode_count.py", "Test-episode counts under different construction rules", "不同构造规则下的测试回合数"),
        ("scripts/diagnostics/kumar_episodes_subsets.py", "Pretrained networks inside and outside the entry filters (Table A13)", "入场筛选范围内外的预训练网络表现（表 A13）"),
    ]),
    ("B.6", "Tests (the checks of Table A1)", "测试（表 A1 的检验）", [
        ("tests/test_sim_pricing.py", "Simulator and pricer against closed forms", "模拟器与定价器对照解析解"),
        ("tests/test_min_variance.py", "Bates pricing and the minimum-variance delta", "Bates 定价与最小方差 delta"),
        ("tests/test_sepp.py", "Sepp (2013) formulas against his tables", "Sepp（2013）公式对照原文表格"),
        ("tests/test_btc_data.py", "Snapshot, episode and P&L logic on synthetic data", "用合成数据检查快照、回合与盈亏逻辑"),
        ("tests/test_pnl_consistency.py", "The two P&L implementations agree on real episodes", "两套盈亏实现在真实回合上一致"),
    ]),
]


def n_lines(path: str) -> int:
    return len(open(os.path.join(ROOT, path), encoding="utf-8").read().splitlines())


def code_files(root: str = ROOT) -> list[str]:
    """Absolute paths of every listed file, in the order of the appendix."""
    return [os.path.join(root, f) for _, _, _, files in GROUPS for f, _, _ in files]


def group(gid: str):
    return next(g for g in GROUPS if g[0] == gid)


def index_md(lang: str = "en") -> str:
    """Table B1 as a Markdown table: group, file, lines, purpose."""
    head = ("| 部分 | 文件 | 行数 | 用途 |" if lang == "zh" else "| Section | File | Lines | Purpose |")
    rows = [head, "|---|---|---|---|"]
    for gid, title_en, title_zh, files in GROUPS:
        for i, (f, en, zh) in enumerate(files):
            sec = f"{gid} {title_zh if lang == 'zh' else title_en}" if i == 0 else ""
            rows.append(f"| {sec} | `{f}` | {n_lines(f)} | {zh if lang == 'zh' else en} |")
    return "\n".join(rows)


if __name__ == "__main__":
    missing = [f for f in code_files() if not os.path.isfile(f) or os.path.getsize(f) == 0]
    if missing:
        raise SystemExit("missing or empty: " + ", ".join(missing))
    for gid, title, _, files in GROUPS:
        print(f"{gid} {title}: {len(files)} files, {sum(n_lines(f) for f, _, _ in files)} lines")
    print(f"total: {len(code_files())} files, {sum(n_lines(os.path.relpath(f, ROOT)) for f in code_files())} lines")
