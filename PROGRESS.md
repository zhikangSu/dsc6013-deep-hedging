# 进度日志（按原周计划分阶段，供回看）

执行模式：2026-10-10 起压缩为两天冲刺。每个阶段的产出放在 `results/<阶段>_<实验>/`，本文件记录每阶段做了什么、对上了哪些标准答案、还有什么没做。

## 基础设施

- 代码仓库：`/Users/meow/MSDS/6013/deep-hedging-project`（Mac，git），同步到 `fuwuqi:/data/users/szk/dh/repo` 与 `bendi:~/dh/repo`。
- 算力：fuwuqi 4–7 号 RTX 4090 跑模拟实验；bendi（5060 Ti）下载并解析 Bitcoin 期权数据。server2 磁盘已满，未使用。
- 环境：uv 虚拟环境，Python 3.10（服务器）/3.12（Mac），PyTorch 2.14。
- 磁盘：Tardis 月初快照实际每天 350–550 MB（压缩），2020-01 至 2026-10 共约 36 GB，放在 bendi `~/dh-data/tardis`；解析后的小时快照与回合表预计 1–3 GB；两台服务器各约 7 GB 的 Python 环境；模拟实验结果约 0.5 GB。合计约 55 GB，建议预留 60–80 GB。

## W1 · 模拟器与标准答案（已完成）

实现：`deephedge/sim/heston.py`（CIR 精确采样 + 简化 Broadie–Kaya），`deephedge/pricing/heston_cf.py`（特征函数定价、delta、对方差的偏导，GPU 向量化），`deephedge/instruments/variance_swap.py`，`deephedge/risk/measures.py`。

对上的答案（`tests/test_sim_pricing.py`，fuwuqi 上 4 项全部通过）：

| 检查项 | 结果 |
|---|---|
| CIR 精确采样的条件均值、方差 | 与闭式公式吻合（1% / 3% 以内），方差永不为负 |
| 方差互换价格是鞅 | 终值均值与初值相差 < 2% |
| 特征函数定价在 vol-of-vol → 0 时退化为 Black–Scholes | 价格与 delta 误差 < 2e-3 |
| 平值看涨期权风险中性价格 | 特征函数 ≈ 1.69，蒙特卡洛与之一致（论文 q = 1.69） |

额外信号：Heston 模型 delta 对冲（股票 + 方差互换）在 CVaR 0.5 下的价格为 1.9485，论文的深度对冲价格是 1.94，两者本应一致，说明基准实现正确。

## W2–W3 · 复现（运行中）

实验矩阵（`scripts/make_jobs.py`，92 次训练，fuwuqi 4 卡并行）：R1 无成本 CVaR 0.5（图 2–4）、R3 CVaR 0.99（图 6–7）、R4 成本 1% 有无持仓输入（图 5）、R5 熵风险下价格对成本的幂律（图 10–11，BS 与 Heston 两个世界）、I1 诊断实验（只用股票对冲、CVaR 0.95、成本网格 × 有无持仓输入）。

与论文的差异（有意为之）：batch 4096 而非 256（GPU 上更稳，尤其 CVaR 0.99 的尾部样本）；每个 batch 现生成新路径；学习率从 0.005 指数衰减到 3e-4；测试集 20 万条路径。

## W4 · 经典基准与 Sepp（进行中）

- Sepp 解析基准由子任务实现中（`deephedge/hedgers/sepp.py`），目标是对上表 2 的 DF 列。
- 经典对冲规则已实现：`deephedge/hedgers/classical.py`（Heston 模型 delta、BS delta、Leland、Whalley–Wilmott 区间、时间频率对冲）；不交易区间网络 `deephedge/hedgers/ntb.py`。

## W5 · Bitcoin 数据管线（进行中）

- Tardis 免费月初快照下载中（已遇到 429 限流，脚本改为每 10 分钟退避重试）。
- 小时快照提取、回合构造、经典基准评估由子任务实现中。

## W6 · 预训练与消融（待开始）

## W7 · 报告与幻灯片（待开始）
