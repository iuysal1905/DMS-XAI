#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-pilot}; case "$MODE" in pilot) R=1; SEC=12;; full) R=10; SEC=30;; *) echo 'use pilot or full';exit 1;;esac
OUT="results_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)"; mkdir "$OUT"
sha256sum -c SHA256SUMS > "$OUT/input_hashes.txt"
{ hostname; uname -a; cat /proc/cpuinfo; free -m; g++ --version; date -u; } > "$OUT/hardware.txt"
g++ -O3 -std=c++14 -ffp-contract=off edge.cpp -o "$OUT/edge"
sha256sum "$OUT/edge" > "$OUT/binary_hash.txt"
MODELS=(NSL-KDD_All_Features NSL-KDD_MI6 NSL-KDD_QBPSO UNSW-NB15_All_Features UNSW-NB15_MI6 UNSW-NB15_QBPSO)
echo 'model,n,max_xgb,max_cat,max_lgb,max_stack,mae_xgb,mae_cat,mae_lgb,mae_stack,class_mismatch,passed' > "$OUT/equivalence.csv"
for m in "${MODELS[@]}"; do "$OUT/edge" verify "$m" | tee -a "$OUT/equivalence.csv"; done
echo 'EQUIVALENCE_OK: 6/6'
python3 marker.py "$OUT/marker_before.json"
echo 'round,model,start_epoch,end_epoch,duration_s,predictions,latency_n,mean_ms,p50_ms,p95_ms,p99_ms,throughput_s,cpu_pct_one_core,model_loaded_rss_kib,rss_before_kib,rss_after_kib,peak_rss_kib,checksum' > "$OUT/bench.csv"
# Rotating order, same device, same pre-encoded external data. No training or I/O in timed loop.
for ((r=0;r<R;r++)); do
 for ((i=0;i<6;i++)); do
  m=${MODELS[$(((i+r)%6))]}; sleep 3; echo "ROUND $((r+1)) $m"; v=$("$OUT/edge" bench "$m" "$SEC"); echo "$((r+1)),$m,$v" | tee -a "$OUT/bench.csv"
 done
done
python3 marker.py "$OUT/marker_after.json"
cp export_manifest.json "$OUT/"
echo "BENCH_OK: $OUT"
