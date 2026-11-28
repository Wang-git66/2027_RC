#!/usr/bin/env bash
# 保存一个版本：编译 -> 备份可执行程序（带时间戳）-> git 提交
# 用法：./save_version.sh "这次改了什么"
set -e
cd "$(dirname "$0")"
MSG="${1:-未命名版本}"

echo "== 1) 编译 =="
cmake --build build --target leg_gait_real -j"$(nproc)" | tail -2

echo "== 2) 备份可执行程序 =="
mkdir -p versions
STAMP=$(date +%Y%m%d_%H%M%S)
cp build/leg_gait_real "versions/leg_gait_real_${STAMP}"
echo "   -> versions/leg_gait_real_${STAMP}"

echo "== 3) git 提交 =="
git add -A
git -c user.name="${USER:-wh}" -c user.email="${USER:-wh}@local" commit -q -m "${MSG} (${STAMP})" || echo "   （没有改动，跳过提交）"
git log --oneline -1

echo
echo "完成。恢复方法："
echo "  查看历史:  git log --oneline"
echo "  恢复源码:  git checkout <commit> -- example/leg_gait_real.cpp && cmake --build build --target leg_gait_real -j4"
echo "  直接用旧程序: ./versions/leg_gait_real_${STAMP}"
