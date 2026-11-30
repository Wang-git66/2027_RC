#!/usr/bin/env bash
# 生成一次仿真 + 时间线图；--view 会先开 MuJoCo viewer，关窗后再画图。
set -e
cd "$(dirname "$0")/.."
mkdir -p out

if [[ "${1:-}" == "--view" ]]; then
  python3 sim/leg_mpc_trot.py --view --getup 1 --duration 60 \
    --v-cmd -0.12 --distance 0 \
    --trails 1 --trail-leg FL --trail-keep 1 --view-follow 1 \
    --lift 0.08 --duty 0.85 --ref-tau 0.015 \
    --trace-csv out/timeline.csv
else
  python3 sim/leg_mpc_trot.py --getup 1 --duration 10 \
    --v-cmd -0.12 --distance 0 --trails 0 \
    --lift 0.08 --duty 0.85 --ref-tau 0.015 \
    --trace-csv out/timeline.csv
fi

python3 sim/plot_timeline.py
if command -v code >/dev/null 2>&1; then
  code out/timeline.png || true
else
  echo "时间线已生成：$(pwd)/out/timeline.png"
fi
