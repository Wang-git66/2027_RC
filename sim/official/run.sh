#!/usr/bin/env bash
# 运行官方 simulate 界面 + SDK 步态
#   ./run.sh              用自带的 model/robot_sim.xml
#   ./run.sh other.xml    用其它模型
set -e
OFF=$(cd "$(dirname "$0")" && pwd)
MODEL="${1:-$OFF/model/robot_sim.xml}"
exec "$OFF/official_sim" "$MODEL"
