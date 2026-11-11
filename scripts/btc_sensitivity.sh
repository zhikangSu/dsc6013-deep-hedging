#!/bin/bash
# November sensitivity runs on the real Bitcoin episodes.
#   1. zero-shot: simulation-pretrained weights evaluated without fine-tuning (all three windows)
#   2. Kumar-style inputs/architectures: 4-step look-back feed-forward and LSTM(32), from scratch and pretrained
#   3. Kumar's cost convention (2.5 bps per trade, no liquidation charge, band width from k = 5 bps)
#   4. the same with wide-spread quotes dropped instead of truncating the episode
#   bash scripts/btc_sensitivity.sh [python] [device]
set -e
PY=${1:-.venv/bin/python}; DEV=${2:-cpu}
EP=data/episodes
KUMAR="--train_end 2022-07-31 --val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --ext_start 2025-01-01 --ext_end 2026-12-31"
ROLL="--train_start 2023-09-01 --train_end 2024-02-29 --val_start 2024-03-01 --val_end 2024-04-30 --test_start 2024-05-01 --test_end 2024-11-30 --ext_start 2099-01-01"
Y2021="--train_end 2021-05-31 --val_start 2021-07-01 --val_end 2021-09-30 --test_start 2021-10-01 --test_end 2021-12-31 --ext_start 2099-01-01"
ALL=ffn_noprev,ffn_prev,band,ffn_lb4,lstm
T="$PY scripts/btc_train.py --episodes $EP --device $DEV"
S=results/W8_btc_sensitivity
mkdir -p $S
# 1. zero-shot
$T $KUMAR --out results/W6_btc_kumar   --init_dir results/W6_btc_pretrain --epochs 0 --tag _zeroshot
$T $ROLL  --out results/W6_btc_rolling --init_dir results/W6_btc_pretrain --epochs 0 --tag _zeroshot
$T $Y2021 --out results/W6_btc_prelim2 --init_dir results/W6_btc_pretrain --epochs 0 --tag _zeroshot
# 2. Kumar-style architectures under our cost convention
$PY scripts/btc_sim_pretrain.py --out results/W8_btc_pretrain_arch --device $DEV --models ffn_lb4,lstm > $S/pretrain_arch.log
$T $KUMAR --out $S --models ffn_lb4,lstm --tag _arch
$T $KUMAR --out $S --models ffn_lb4,lstm --tag _arch_pretrained --init_dir results/W8_btc_pretrain_arch --lr 0.0003
$T $KUMAR --out $S --models ffn_lb4,lstm --tag _arch_zeroshot --init_dir results/W8_btc_pretrain_arch --epochs 0
# 3. Kumar's cost convention
KC="--cost 0.00025 --no_exit_cost --ww_k 0.0005"
$PY scripts/btc_sim_pretrain.py --out results/W8_btc_pretrain_kumarcost --device $DEV --models $ALL --cost 0.00025 --no_exit_cost > $S/pretrain_kumarcost.log
$T $KUMAR $KC --out $S --models $ALL --tag _kc
$T $KUMAR $KC --out $S --models $ALL --tag _kc_pretrained --init_dir results/W8_btc_pretrain_kumarcost --lr 0.0003
$T $KUMAR $KC --out $S --models $ALL --tag _kc_zeroshot --init_dir results/W8_btc_pretrain_kumarcost --epochs 0
# 4. ... and dropping wide-spread quotes instead of truncating
$T $KUMAR $KC --spread_mode drop --out $S --models $ALL --tag _kc_drop
$T $KUMAR $KC --spread_mode drop --out $S --models $ALL --tag _kc_drop_pretrained --init_dir results/W8_btc_pretrain_kumarcost --lr 0.0003
touch $S/.done
