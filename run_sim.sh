#!/usr/bin/env bash
# 一键：编译（如需要）+ 运行 SDK 步态仿真（MuJoCo 窗口）
#   ./run_sim.sh               一直运行，ESC 或 Alt+F4 关闭
#   ./run_sim.sh --shot --t 1.2  只截图
set -e
cd "$(dirname "$0")/sim"
if [ ! -x ./gait_sim ] || [ gait_sim.cpp -nt ./gait_sim ] || [ build.sh -nt ./gait_sim ]; then
  ./build.sh
fi
exec ./gait_sim "$@"
