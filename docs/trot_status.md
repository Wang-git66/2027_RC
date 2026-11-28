# 四足步态现状（2026-11-28）

## 可用：标准步态模式 `--hold-body`

```bash
python3 sim/leg_trot.py --free --friction 2.5 --home-from-gait \
  --hold-body --base-z 0.36 --target-z 0.36 --speed 0.2 --v-base 0.05 --amp 0.6 \
  --step-height 0.08 --rotate-deg 270 \
  --home-time 4 --pre-tuck-time 1.0 --forward-time 1.2 --distance 3.0 --view
```

实测：3.00 m / 66.2 s，机身高度 0.360 恒定，roll/pitch ≈ 0°，
足端最低 +8 mm（不穿地），步态周期 5 s。

## 已验证的起步顺序

HOME → 四腿抬起（对角 A 屈伸）→ 对角 A 前迈 / 对角 B 后撑 → 对角步态（相位差 0.5）

## 未完成：真正的动力学行走

目标：自由基座 + 支撑相锁脚（落地点固定在世界坐标）+ Raibert 落点 + VMC 机身控制。

试过的版本及问题：
- 纯开环关节轨迹：脚严重打滑（滑移 0.4~2.6 m），机身被"蹭"着走；
- 强行锁脚（anchor 固定）：机身飞出（高度 0.99 m、pitch −47°），IK 目标超出工作空间；
- VMC + 锁脚第一版：6 秒前进 16 m、滑移 1.4 m，不稳定（已删除）。

结论：需要把"落点—支撑时间—机身速度"三者做成闭环（速度反馈 + 落点修正），
并限制 IK 目标在工作空间内，才能稳定。
