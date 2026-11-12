#!/bin/bash
# Checks prompted by the 2026-11-12 audit (results/W10_btc_checks):
#   init/        fine-tuning on the Kumar split with early stopping allowed to keep the pretrained start (--score_init)
#   train2022/   the Kumar split with the training set extended to all snapshot days of 2022 (32 days instead of 27)
#   train2304/   ... and to every day before the validation window (36 days)
set -euo pipefail
PY=.venv/bin/python; EP=data/episodes; OUT=results/W10_btc_checks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
REST="--val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --ext_start 2025-01-01 --ext_end 2026-12-31 --seeds 3 --device cpu"
mkdir -p $OUT
( T="$PY scripts/btc_train.py --episodes $EP --out $OUT/init --train_end 2022-07-31 $REST --score_init --lr 0.0003"
  $T --models ffn_noprev,ffn_prev,band --tag _pretrained --init_dir results/W6_btc_pretrain > $OUT/init.log 2>&1
  $T --models ffn_lb4,lstm --tag _arch_pretrained --init_dir results/W8_btc_pretrain_arch > $OUT/init_arch.log 2>&1 ) &
( $PY scripts/btc_train.py --episodes $EP --out $OUT/train2022 --train_end 2022-12-31 $REST --models ffn_noprev,ffn_prev,ffn_lb4,lstm,band > $OUT/train2022.log 2>&1 ) &
( $PY scripts/btc_train.py --episodes $EP --out $OUT/train2304 --train_end 2023-04-30 $REST --models ffn_noprev,ffn_prev,ffn_lb4,lstm,band > $OUT/train2304.log 2>&1 ) &
wait
echo finished
