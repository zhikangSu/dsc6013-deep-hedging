#!/bin/bash
# Real-data check with episodes built as in Kumar (2026): no entry filters (scripts/build_episodes_kumar.py) and
# quotes above a 50% relative spread dropped.  11,509 test episodes against the 11,546 he reports.
#   a) our cost convention (5 bps per trade, liquidation charged)      -> results/W10_btc_checks/kumar_episodes
#   b) Kumar's cost convention (2.5 bps per trade, no liquidation cost) -> the same folder, tags _kc*
#   bash scripts/btc_checks_kumar_episodes.sh        (about 10 minutes on a laptop CPU)
set -euo pipefail
PY=.venv/bin/python; EP=data/episodes_nofilter; OUT=results/W10_btc_checks/kumar_episodes
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ALL=ffn_noprev,ffn_prev,ffn_lb4,lstm,band
SPLIT="--train_end 2022-07-31 --val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --ext_start 2025-01-01 --ext_end 2026-12-31"
T="$PY scripts/btc_train.py --episodes $EP --out $OUT $SPLIT --spread_mode drop --seeds 3 --device cpu"
KC="--cost 0.00025 --no_exit_cost --ww_k 0.0005"
mkdir -p $OUT
( $T --models $ALL > $OUT/scratch.log 2>&1
  $T --models ffn_noprev,ffn_prev,band --tag _zeroshot --init_dir results/W6_btc_pretrain --epochs 0 > $OUT/zeroshot.log 2>&1
  $T --models ffn_lb4,lstm --tag _arch_zeroshot --init_dir results/W8_btc_pretrain_arch --epochs 0 >> $OUT/zeroshot.log 2>&1 ) &
( $T $KC --models $ALL --tag _kc > $OUT/scratch_kc.log 2>&1
  $T $KC --models $ALL --tag _kc_zeroshot --init_dir results/W8_btc_pretrain_kumarcost --epochs 0 > $OUT/zeroshot_kc.log 2>&1 ) &
wait
echo finished
