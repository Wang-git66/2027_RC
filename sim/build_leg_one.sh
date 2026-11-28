#!/usr/bin/env bash
# 编译一条腿的两个程序：
#   leg_one         命令行版（打印/自检/导出 CSV，纯 C++，不需要 MuJoCo）
#   leg_one_mjview  MuJoCo 窗口版（用 ~/.local/dog-deps 里的 GLFW/GL 头文件）
set -euo pipefail

SIM_DIR=$(cd "$(dirname "$0")" && pwd)
MJ="${MUJOCO_DIR:-$HOME/.local/lib/python3.10/site-packages/mujoco}"
DEPS="${GL_DEPS:-$HOME/.local/dog-deps/usr}"

echo "== 命令行版 leg_one =="
g++ -std=c++17 -O2 -Wall -Wextra "$SIM_DIR/leg_one.cpp" -o "$SIM_DIR/leg_one"

echo "== MuJoCo 窗口版 leg_one_mjview =="
[ -f "$MJ/include/mujoco/mujoco.h" ] || { echo "找不到 MuJoCo: $MJ" >&2; exit 1; }
[ -f "$DEPS/include/GLFW/glfw3.h" ] || {
    echo "找不到 GLFW 头文件: $DEPS/include/GLFW/glfw3.h" >&2
    echo "（需要 libglfw3-dev 的 headers；没有 sudo 时可以：" >&2
    echo "  cd /tmp && apt-get download libglfw3 libglfw3-dev libgl-dev libglx-dev libglvnd-dev libglvnd0" >&2
    echo "  for f in *.deb; do dpkg -x \$f \$HOME/.local/dog-deps/; done )" >&2
    exit 1
}

g++ -std=c++17 -O2 -Wall -Wextra \
    -I"$SIM_DIR" -I"$MJ/include" -I"$DEPS/include" \
    -DLEG_MODEL_PATH="\"$SIM_DIR/leg_one_leg.xml\"" \
    "$SIM_DIR/leg_one_mjview.cpp" \
    "$MJ/libmujoco.so.3.3.7" \
    -L"$DEPS/lib/x86_64-linux-gnu" -lglfw /lib/x86_64-linux-gnu/libGL.so.1 \
    -Wl,-rpath,"$MJ" -Wl,-rpath,"$DEPS/lib/x86_64-linux-gnu" \
    -lpthread -ldl \
    -o "$SIM_DIR/leg_one_mjview"

echo "✅ 完成：$SIM_DIR/leg_one, $SIM_DIR/leg_one_mjview"
