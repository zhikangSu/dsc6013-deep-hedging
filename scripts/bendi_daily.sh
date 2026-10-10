#!/bin/bash
# Hands-off loop for the data machine: every 20 minutes build episodes for newly downloaded days,
# and once Kumar's test window (2023-09..2024-12) and the validation months (2023-05..08) are all
# parsed, train the real-data hedgers once (from scratch and simulation-pretrained) into
# results/W6_btc_kumar.  Exits after 60 hours.  Safe to re-run: the episode builder holds a pid lock
# and the training step is guarded by a marker file.
cd ~/dh/repo || exit 1
export PYTHONPATH=~/dh/repo
PY=~/dh/.venv/bin/python
EP=~/dh-data/episodes
MARK=results/W6_btc_kumar/.trained
mkdir -p results/W6_btc_kumar
need="2023-09-01 2023-10-01 2023-11-01 2023-12-01 2024-01-01 2024-02-01 2024-03-01 2024-04-01 2024-05-01 2024-06-01 2024-07-01 2024-08-01 2024-09-01 2024-10-01 2024-11-01 2024-12-01 2023-05-01 2023-06-01 2023-07-01 2023-08-01"
end=$(( $(date +%s) + 60*3600 ))
while [ $(date +%s) -lt $end ]; do
  $PY scripts/build_btc_episodes.py >> ~/dh-data/daily_build.log 2>&1
  missing=0
  for d in $need; do [ -s "$EP/$d.parquet" ] || missing=$((missing+1)); done
  echo "$(date '+%m-%d %H:%M') episodes present: $(ls $EP/*.parquet 2>/dev/null | wc -l), missing for Kumar split: $missing" >> ~/dh-data/daily_build.log
  if [ $missing -eq 0 ] && [ ! -f "$MARK" ]; then
    echo "$(date '+%m-%d %H:%M') Kumar split complete, training" >> ~/dh-data/daily_build.log
    $PY scripts/btc_train.py --episodes $EP --out results/W6_btc_kumar --device cuda:0 --train_end 2022-12-31 \
      --val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --epochs 40 --seeds 3 \
      > results/W6_btc_kumar/run.log 2>&1
    $PY scripts/btc_train.py --episodes $EP --out results/W6_btc_kumar --device cuda:0 --train_end 2022-12-31 \
      --val_start 2023-05-01 --val_end 2023-08-31 --test_start 2023-09-01 --test_end 2024-12-31 --epochs 40 --seeds 3 \
      --init_dir results/W6_btc_pretrain --lr 0.0003 --tag _pretrained > results/W6_btc_kumar/run_pretrained.log 2>&1
    touch "$MARK"
    echo "$(date '+%m-%d %H:%M') training finished" >> ~/dh-data/daily_build.log
  fi
  sleep 1200
done
echo "$(date '+%m-%d %H:%M') daily loop ended" >> ~/dh-data/daily_build.log
