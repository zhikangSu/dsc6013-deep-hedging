#!/bin/bash
# Retrain the main real-data experiment (Table 3 of the report) from the included data, into a new folder.
#   bash scripts/btc_rerun.sh [output folder] [python] [device]          (about 20 minutes on a laptop CPU)
#
#   1. five networks trained on real data only, 3 seeds                    -> btc_paired.csv
#   2. the same networks pretrained on the simulator                       -> pretrain/*_pretrained.pt
#   3. pretrained, then fine-tuned on real data (at least one epoch)       -> btc_paired_pretrained.csv
#   4. pretrained, evaluated without fine-tuning                           -> btc_paired_zeroshot.csv
# Each btc_paired*.csv holds, for every strategy and window (test = Kumar's test days, ext = the held-out days of
# 2025-2026), the difference in CVaR 95% to the hourly delta hedge with its paired day-clustered interval.
# Seeds are fixed, so a rerun on the same machine repeats.  Three of the shipped networks (results/W6_btc_kumar) were
# trained on a GPU and the shipped pretraining is another run, so single rows differ: on a laptop CPU we obtained, in
# Kumar's window, +22% to +71% for the networks trained on real data only (shipped: +22% to +71%, with single networks
# up to 20 points apart), +8% to +18% after fine-tuning (shipped +8% to +10%) and -5% to -2% without fine-tuning
# (shipped -4% to +2%).  The pattern is the same.
set -euo pipefail
OUT=${1:-results/rerun}; PY=${2:-.venv/bin/python}; DEV=${3:-cpu}
ALL=ffn_noprev,ffn_prev,ffn_lb4,lstm,band
SPLIT="--train_end 2022-07-31 --val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --ext_start 2025-01-01 --ext_end 2026-12-31"
T="$PY scripts/btc_train.py --episodes data/episodes --out $OUT $SPLIT --models $ALL --seeds 3 --device $DEV"
mkdir -p "$OUT"
echo "1/4 real data only";            $T > "$OUT/scratch.log" 2>&1
echo "2/4 simulator pretraining";     $PY scripts/btc_sim_pretrain.py --out "$OUT/pretrain" --device $DEV --models $ALL > "$OUT/pretrain.log" 2>&1
echo "3/4 fine-tuning";               $T --init_dir "$OUT/pretrain" --tag _pretrained > "$OUT/finetune.log" 2>&1
echo "4/4 without fine-tuning";       $T --init_dir "$OUT/pretrain" --tag _zeroshot --epochs 0 > "$OUT/zeroshot.log" 2>&1
$PY - "$OUT" <<'PY'
import sys, pandas as pd
out = sys.argv[1]
for name, f in (("real data only", "btc_paired.csv"), ("pretrained, fine-tuned", "btc_paired_pretrained.csv"), ("pretrained, not fine-tuned", "btc_paired_zeroshot.csv")):
    d = pd.read_csv(f"{out}/{f}"); d = d[(d.b == "bs_delta") & d.split.isin(["test", "ext"]) & ~d.a.isin(["no_hedge", "leland"])]
    t = d.pivot(index="a", columns="split", values="rel_diff_pct").round(1)[["test", "ext"]]
    print(f"\n{name}: CVaR 95% against the hourly delta hedge, % (test = Kumar's window, ext = held-out window)\n{t.to_string()}")
PY
