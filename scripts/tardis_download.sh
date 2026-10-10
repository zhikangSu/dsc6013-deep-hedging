#!/bin/bash
# Download Tardis.dev free first-of-month Deribit options-chain snapshots in PRIORITY order:
# Kumar's test window (2023-09..2024-12) first, then 2022, then 2023-01..08, then 2025-26, then gaps.
# Files are 0.4-1.2 GB compressed. A month is skipped when its raw file or its hourly parquet exists.
# The free endpoint enforces a daily quota: on HTTP 429 it returns a Retry-After header (~23 h);
# we sleep for that long (in chunks of at most 1 h, so the log stays informative) and retry.
cd ~/dh-data/tardis || exit 1
MONTHS="2023-09 2023-10 2023-11 2023-12 2024-01 2024-02 2024-03 2024-04 2024-05 2024-06 2024-07 2024-08 2024-09 2024-10 2024-11 2024-12 \
2023-05 2023-06 2023-07 2023-08 \
2022-01 2022-02 2022-03 2022-04 2022-05 2022-06 2022-07 2022-08 2022-09 2022-10 2022-11 2022-12 \
2023-01 2023-02 2023-03 2023-04 \
2025-01 2025-02 2025-03 2025-04 2025-05 2025-06 2025-07 2025-08 2025-09 2025-10 2025-11 2025-12 \
2026-01 2026-02 2026-03 2026-04 2026-05 2026-06 2026-07 2026-08 2026-09 2026-10 \
2020-07 2020-11 2021-02 2021-06 2020-01 2020-02 2020-03 2020-04 2020-05 2020-06 2020-08 2020-09 2020-10 2020-12 \
2021-01 2021-03 2021-04 2021-05 2021-07 2021-08 2021-09 2021-10 2021-11 2021-12"
HDR=$(mktemp)
for ym in $MONTHS; do
  y=${ym%-*}; m=${ym#*-}
  f="deribit_options_chain_${y}-${m}-01.csv.gz"
  if [ -s "$f" ] || [ -s "../hourly/${y}-${m}-01.parquet" ]; then echo "SKIP $ym"; continue; fi
  url="https://datasets.tardis.dev/v1/deribit/options_chain/$y/$m/01/OPTIONS.csv.gz"
  attempt=0
  while [ $attempt -lt 200 ]; do
    attempt=$((attempt+1))
    code=$(curl -sS -w '%{http_code}' --max-time 7200 -D "$HDR" -o "$f.part" "$url" 2>/dev/null)
    if [ "$code" = "200" ] && gzip -t "$f.part" 2>/dev/null; then
      mv "$f.part" "$f"; echo "$(date +%m-%d\ %H:%M) OK $f $(du -h "$f" | cut -f1)"; break
    fi
    rm -f "$f.part"
    if [ "$code" = "429" ]; then
      ra=$(grep -i '^retry-after:' "$HDR" | tr -dc '0-9')
      [ -z "$ra" ] && ra=1800
      ra=$((ra + 120))
      echo "$(date +%m-%d\ %H:%M) 429 $ym attempt $attempt, retry-after ${ra}s"
      while [ $ra -gt 0 ]; do s=$(( ra < 3600 ? ra : 3600 )); sleep $s; ra=$((ra - s)); done
    elif [ "$code" = "404" ] || [ "$code" = "403" ]; then echo "$(date +%m-%d\ %H:%M) NA $ym ($code)"; break
    else echo "$(date +%m-%d\ %H:%M) FAIL $ym code=$code attempt $attempt, sleeping 120s"; sleep 120; fi
  done
done
rm -f "$HDR"
echo DOWNLOAD_DONE
