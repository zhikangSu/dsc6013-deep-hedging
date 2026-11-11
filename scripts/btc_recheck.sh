#!/bin/bash
# Re-evaluate the saved real-data models of the three windows with paired day-cluster intervals and,
# for the Kumar window, on the 2025-01..2026-07 extension days that no model or tuning step has seen.
#   bash scripts/btc_recheck.sh [python] [device]
PY=${1:-.venv/bin/python}; DEV=${2:-cpu}
EP=data/episodes
KUMAR="--train_end 2022-07-31 --val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --ext_start 2025-01-01 --ext_end 2026-12-31"
ROLL="--train_start 2023-09-01 --train_end 2024-02-29 --val_start 2024-03-01 --val_end 2024-04-30 --test_start 2024-05-01 --test_end 2024-11-30 --ext_start 2099-01-01"
Y2021="--train_end 2021-05-31 --val_start 2021-07-01 --val_end 2021-09-30 --test_start 2021-10-01 --test_end 2021-12-31 --ext_start 2099-01-01"
run() { $PY scripts/btc_train.py --episodes $EP --device $DEV --seeds 3 --eval_only "$@"; }
run $KUMAR --out results/W6_btc_kumar
run $KUMAR --out results/W6_btc_kumar --tag _pretrained
for t in _recent _recent_pretrained _recentonly _recentonly_pretrained; do run $ROLL --out results/W6_btc_rolling --tag $t; done
for t in "" _pretrained _pretrained_fixed; do run $Y2021 --out results/W6_btc_prelim2 --tag "$t"; done
