#!/usr/bin/env bash
# 编译 gait_sim.cpp：
#   步态写在 SDK 的 MotorCmd 上，用 MuJoCo 做物理仿真 + 3D 显示
set -euo pipefail

SIM_DIR=$(cd "$(dirname "$0")" && pwd)
SDK_DIR=$(cd "$SIM_DIR/.." && pwd)

MJ="${MUJOCO_DIR:-$HOME/.local/lib/python3.10/site-packages/mujoco}"
GLFW_LIB="${GLFW_DIR:-$HOME/.local/lib/python3.10/site-packages/glfw/x11}/libglfw.so"
MODEL="${SIM_MODEL:-$HOME/文档/deepseek-harness/default-workspace/mujoco/robot/robot_sim.xml}"

[ -f "$MJ/include/mujoco/mujoco.h" ] || { echo "找不到 MuJoCo: $MJ" >&2; exit 1; }
[ -f "$GLFW_LIB" ] || { echo "找不到 libglfw.so: $GLFW_LIB" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "找不到模型: $MODEL" >&2; exit 1; }

# libglfw 的 SONAME 是 libglfw.so.3，建个本地软链方便运行时加载
mkdir -p "$SIM_DIR/.libs"
ln -sf "$GLFW_LIB" "$SIM_DIR/.libs/libglfw.so.3"
ln -sf "$GLFW_LIB" "$SIM_DIR/.libs/libglfw.so"

set -x
g++ -std=c++17 -O2 -Wall -Wextra \
    -I"$SDK_DIR/include" -I"$MJ/include" \
    -DSIM_MODEL_PATH="\"$MODEL\"" \
    "$SIM_DIR/gait_sim.cpp" \
    "$SDK_DIR/lib/libUnitreeMotorSDK_Linux64.so" \
    "$MJ/libmujoco.so.3.3.7" \
    "$GLFW_LIB" \
    -Wl,-rpath,"$SDK_DIR/lib:$MJ:$SIM_DIR/.libs" \
    -o "$SIM_DIR/gait_sim"
set +x
echo "编译完成: $SIM_DIR/gait_sim"
