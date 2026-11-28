#!/usr/bin/env bash
# 编译官方 MuJoCo simulate（含 SDK 步态），全部代码/依赖都在这个 sim/official 目录里
set -euo pipefail

OFF=$(cd "$(dirname "$0")" && pwd)
SDK=$(cd "$OFF/../.." && pwd)                  # unitree_actuator_sdk 根目录
MJ="${MUJOCO_DIR:-$HOME/.local/lib/python3.10/site-packages/mujoco}"

[ -f "$MJ/include/mujoco/mujoco.h" ] || { echo "找不到 MuJoCo: $MJ" >&2; exit 1; }
[ -f "$SDK/lib/libUnitreeMotorSDK_Linux64.so" ] || { echo "找不到 SDK 库" >&2; exit 1; }

g++ -std=c++17 -O2 -w -DGLFW_INCLUDE_NONE=1 \
    -I"$MJ/include" -I"$OFF/src" -I"$OFF/glfw_include" -I"$SDK/include" \
    "$OFF/src/main.cc" \
    "$OFF/src/simulate.cc" \
    "$OFF/src/platform_ui_adapter.cc" \
    "$OFF/src/glfw_adapter.cc" \
    "$OFF/src/glfw_dispatch.cc" \
    "$OFF/src/lodepng.cpp" \
    "$OFF/src/gait_hook.cc" \
    "$MJ/libmujoco.so.3.3.7" \
    "$SDK/lib/libUnitreeMotorSDK_Linux64.so" \
    "$OFF/libs/libglfw.so" \
    -Wl,-rpath,"$MJ:$OFF/libs:$SDK/lib" \
    -lpthread -ldl -lm \
    -o "$OFF/official_sim"

echo "编译完成: $OFF/official_sim"
