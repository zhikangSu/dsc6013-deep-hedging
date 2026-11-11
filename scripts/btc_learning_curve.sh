#!/usr/bin/env bash
# Learning curve on real data: train on the k most recent snapshot days before 2024-09,
# validate on 2024-09..12, test on the 2025-01..2026-07 window (19 days, 8772 episodes).
#   stage 1: five networks from scratch                      -> k??/btc_paired.csv
#   stage 2: simulator-pretrained networks, fine-tuned       -> k??/btc_paired_pretrained.csv, ..._arch_pretrained.csv
#   stage 3: simulator-pretrained networks, no fine-tuning   -> zeroshot/btc_paired_zeroshot.csv, ..._arch_zeroshot.csv
# Usage: bash scripts/btc_learning_curve.sh [python] [device]      (about 10 minutes on a laptop CPU)
set -euo pipefail
PY=${1:-python}
DEV=${2:-cpu}
OUT=results/W9_learning_curve
SPLIT="--train_end 2024-08-31 --val_start 2024-09-01 --val_end 2024-12-31 --test_start 2025-01-01 --test_end 2026-12-31 --ext_start 2099-01-01 --ext_end 2099-12-31"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$OUT"
start_of() {  # first day of the k most recent snapshot days before 2024-09
  $PY - "$1" <<'PYEOF'
import csv, sys
days = sorted(r["day"] for r in csv.DictReader(open("data/episodes/summary.csv")))
pre = [d for d in days if d < "2024-09-01"]
print(pre[-int(sys.argv[1])])
PYEOF
}
for K in 6 12 24 36 52; do
  D=$(printf "%s/k%02d" "$OUT" "$K"); START=$(start_of "$K")
  (
    T="$PY scripts/btc_train.py --episodes data/episodes --out $D --train_start $START $SPLIT --seeds 5 --device $DEV"
    [ -f "$D/btc_paired.csv" ] || $T --models ffn_noprev,ffn_prev,ffn_lb4,lstm,band > "$D.log" 2>&1
    [ -f "$D/btc_paired_pretrained.csv" ] || $T --models ffn_noprev,ffn_prev,band --tag _pretrained --init_dir results/W6_btc_pretrain --lr 0.0003 > "$D.pretrained.log" 2>&1
    [ -f "$D/btc_paired_arch_pretrained.csv" ] || $T --models ffn_lb4,lstm --tag _arch_pretrained --init_dir results/W8_btc_pretrain_arch --lr 0.0003 > "$D.arch_pretrained.log" 2>&1
  ) &
done
wait
Z="$PY scripts/btc_train.py --episodes data/episodes --out $OUT/zeroshot --train_start 2020-01-01 $SPLIT --epochs 0 --device $DEV"
$Z --models ffn_noprev,ffn_prev,band --tag _zeroshot --init_dir results/W6_btc_pretrain > "$OUT/zeroshot.log" 2>&1
$Z --models ffn_lb4,lstm --tag _arch_zeroshot --init_dir results/W8_btc_pretrain_arch >> "$OUT/zeroshot.log" 2>&1
