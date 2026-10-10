#!/bin/bash
# Download Tardis.dev free first-of-month Deribit options-chain snapshots (2020-01 .. 2026-10).
# Files are 350-550 MB compressed. Already-present files are skipped. The free endpoint rate-limits
# (HTTP 429); on 429 we back off for 10 minutes and retry the same file, up to 30 times.
cd ~/dh-data/tardis || exit 1
for y in 2020 2021 2022 2023 2024 2025 2026; do
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    f="deribit_options_chain_${y}-${m}-01.csv.gz"
    if [ -s "$f" ]; then echo "SKIP $f"; continue; fi
    url="https://datasets.tardis.dev/v1/deribit/options_chain/$y/$m/01/OPTIONS.csv.gz"
    attempt=0
    while [ $attempt -lt 30 ]; do
      attempt=$((attempt+1))
      code=$(curl -sS -w '%{http_code}' --max-time 3600 -o "$f.part" "$url" 2>/dev/null)
      if [ "$code" = "200" ] && gzip -t "$f.part" 2>/dev/null; then
        mv "$f.part" "$f"; echo "$(date +%H:%M) OK $f $(du -h "$f" | cut -f1)"; break
      fi
      rm -f "$f.part"
      if [ "$code" = "429" ]; then echo "$(date +%H:%M) 429 $y-$m attempt $attempt, sleeping 600s"; sleep 600
      elif [ "$code" = "404" ] || [ "$code" = "403" ]; then echo "$(date +%H:%M) NA $y-$m ($code)"; break
      else echo "$(date +%H:%M) FAIL $y-$m code=$code attempt $attempt, sleeping 60s"; sleep 60; fi
    done
  done
done
echo DOWNLOAD_DONE
