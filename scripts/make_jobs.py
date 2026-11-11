"""Generate the job lists for the replication (W2-W3) and the simulation diagnosis (W4).

    python scripts/make_jobs.py --out jobs_replication.txt --seeds 5
"""
from __future__ import annotations

import argparse

PY = "python -m deephedge.run"
H = "experiments/base_heston.yaml"
B = "experiments/base_bs.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="jobs_replication.txt")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--diag-seeds", type=int, default=3)
    ap.add_argument("--ntb-only", action="store_true", help="only the NTB training jobs for the I2 benchmark")
    ap.add_argument("--bates-only", action="store_true", help="only the Bates-world diagnosis + NTB jobs (I3)")
    ap.add_argument("--spread-only", action="store_true", help="only the call-spread jobs (R6)")
    ap.add_argument("--w8-only", action="store_true", help="only the November ablations: batch size at CVaR 0.99, printed variance-swap formula, band network around the minimum-variance delta")
    args = ap.parse_args()
    jobs = []
    seeds = range(args.seeds)
    # R1: Heston, CVaR 0.5, no cost (Figures 2-4), baselines on the same paths
    for s in seeds:
        jobs.append(f"{PY} --config {H} --seed {s} --set train.n_iter=8000 --out results/W2_R1_cvar50/seed{s}")
    # R3: CVaR 0.99, no cost (Figures 6-7); cross-evaluation uses the saved P&L
    for s in seeds:
        jobs.append(f"{PY} --config {H} --seed {s} --set loss.alpha=0.99 --set train.n_iter=8000 --out results/W3_R3_cvar99/seed{s}")
    # R4: proportional cost 1%, CVaR 0.99, with and without the previous position (Figure 5)
    for s in seeds:
        for prev in ("true", "false"):
            jobs.append(f"{PY} --config {H} --seed {s} --set loss.alpha=0.99 --set cost_eps=0.01 "
                        f"--set model.use_prev={prev} --set train.n_iter=8000 --set test.baselines=[] --out results/W3_R4_cost1pct/prev_{prev}/seed{s}")
    # R5: entropic risk, price as a function of the cost level (Figures 10-11), BS and Heston worlds
    costs = ["0", "0.0009765625", "0.001953125", "0.00390625", "0.0078125", "0.015625"]
    for s in range(args.diag_seeds):
        for c in costs:
            jobs.append(f"{PY} --config {B} --seed {s} --set cost_eps={c} --set test.baselines=[] "
                        f"--out results/W3_R5_entropic_bs/cost_{c}/seed{s}")
            jobs.append(f"{PY} --config {H} --seed {s} --set loss.type=entropic --set loss.lam=1.0 --set cost_eps={c} "
                        f"--set test.baselines=[] --out results/W3_R5_entropic_heston/cost_{c}/seed{s}")
    # I1: Kumar-like setting (stock only, CVaR 0.95), cost grid x previous-position input
    for s in range(args.diag_seeds):
        for c in ("0", "0.0005", "0.001", "0.002", "0.005", "0.01"):
            for prev in ("true", "false"):
                jobs.append(f"{PY} --config {H} --seed {s} --set world.instruments=[stock] --set loss.alpha=0.95 "
                            f"--set cost_eps={c} --set model.use_prev={prev} --set test.baselines=[heston_model,bs_delta] "
                            f"--out results/W4_I1_diagnosis/cost_{c}/prev_{prev}/seed{s}")
    if args.ntb_only:
        jobs = []
        for s in range(args.diag_seeds):
            for c in ("0", "0.0005", "0.001", "0.002", "0.005", "0.01"):
                jobs.append(f"{PY} --config {H} --seed {s} --set world.instruments=[stock] --set loss.alpha=0.95 "
                            f"--set cost_eps={c} --set model.type=ntb --set test.baselines=[] "
                            f"--out results/W4_I1_ntb/cost_{c}/seed{s}")
    if args.bates_only:
        # I3: the same diagnosis grid in the Bates (jumps) world, plus NTB networks
        BT = "experiments/base_bates.yaml"
        jobs = []
        for s in range(args.diag_seeds):
            for c in ("0", "0.0005", "0.001", "0.002", "0.005", "0.01"):
                for prev in ("true", "false"):
                    jobs.append(f"{PY} --config {BT} --seed {s} --set cost_eps={c} --set model.use_prev={prev} "
                                f"--out results/W4_I3_bates/cost_{c}/prev_{prev}/seed{s}")
                jobs.append(f"{PY} --config {BT} --seed {s} --set cost_eps={c} --set model.type=ntb --set test.baselines=[] "
                            f"--out results/W4_I3_bates_ntb/cost_{c}/seed{s}")
    if args.spread_only:
        # R6: call spread K1=100, K2=101 (paper Fig. 8/9), without cost (CVaR 0.5) and with 1% cost (CVaR 0.99)
        jobs = []
        for s in range(args.seeds):
            jobs.append(f"{PY} --config {H} --seed {s} --set world.payoff=call_spread --set world.K2=101.0 "
                        f"--out results/W3_R6_callspread/nocost_cvar50/seed{s}")
            jobs.append(f"{PY} --config {H} --seed {s} --set world.payoff=call_spread --set world.K2=101.0 "
                        f"--set loss.alpha=0.99 --set cost_eps=0.01 --set test.baselines=[heston_model] "
                        f"--out results/W3_R6_callspread/cost1pct_cvar99/seed{s}")
    if args.w8_only:
        jobs = []
        for s in range(args.diag_seeds):
            # batch-size ablation (the paper trains with batch 256): CVaR 0.99 with the same and with a longer budget,
            # with the paper's constant learning rate, and the CVaR 0.5 configuration for reference
            jobs.append(f"{PY} --config {H} --seed {s} --set loss.alpha=0.99 --set train.batch_size=256 --set train.n_iter=8000 "
                        f"--set train.n_val=200000 --out results/W8_batch256/cvar99_steps8000/seed{s}")
            jobs.append(f"{PY} --config {H} --seed {s} --set loss.alpha=0.99 --set train.batch_size=256 --set train.n_iter=30000 "
                        f"--set train.n_val=200000 --set train.eval_every=2500 --out results/W8_batch256/cvar99_steps30000/seed{s}")
            jobs.append(f"{PY} --config {H} --seed {s} --set loss.alpha=0.99 --set train.batch_size=256 --set train.n_iter=30000 "
                        f"--set train.const_frac=1.0 --set train.n_val=200000 --set train.eval_every=2500 --out results/W8_batch256/cvar99_steps30000_constlr/seed{s}")
            jobs.append(f"{PY} --config {H} --seed {s} --set train.batch_size=256 --set train.n_iter=30000 "
                        f"--set train.n_val=200000 --set train.eval_every=2500 --out results/W8_batch256/cvar50_steps30000/seed{s}")
            # the paper's continuous-time variance-swap formula on the left-point grid (not an exact martingale)
            jobs.append(f"{PY} --config {H} --seed {s} --set world.varswap_discrete=false --set train.n_iter=8000 "
                        f"--out results/W8_varswap_continuous/cvar50/seed{s}")
            jobs.append(f"{PY} --config {H} --seed {s} --set world.varswap_discrete=false --set loss.alpha=0.99 --set train.n_iter=8000 "
                        f"--out results/W8_varswap_continuous/cvar99/seed{s}")
            # band network centred on the minimum-variance delta instead of the BS delta
            for c in ("0", "0.0005", "0.001", "0.002", "0.005", "0.01"):
                jobs.append(f"{PY} --config {H} --seed {s} --set world.instruments=[stock] --set loss.alpha=0.95 --set cost_eps={c} "
                            f"--set model.type=ntb --set world.ntb_ref=mv --set test.baselines=[] --out results/W8_ntb_mv/cost_{c}/seed{s}")
    with open(args.out, "w") as f:
        f.write("\n".join(jobs) + "\n")
    print(f"wrote {len(jobs)} jobs to {args.out}")


if __name__ == "__main__":
    main()
