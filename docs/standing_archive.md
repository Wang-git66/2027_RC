# 站立版本存档（2026-11-28 18:05）

## 1) 蹲起站立（运动学 + 物理混合）

文件：`sim/leg_standup.py`
```
python3 sim/leg_standup.py --hold-time 1.5 --stand-time 10 --end-hold 3 \
  --damping 4.0 --kp 25 --kv 3 --view
```
指标：0.164 → 0.271 m，站定抖动 0.00 mm，单步跳变 0.1 mm，水平位移 0。

## 2) VMC 力矩站立（下层控制器）

文件：`sim/leg_vmc.py`
```
python3 sim/leg_vmc.py --duration 20 --view
```
指标：机身 0.282 m，roll/pitch ≈ 0°，力矩峰值 1.5 N·m
原理：力分配（Fz≥0、摩擦锥）→ τ = −Jᵀ F → 力矩执行器

## 注意
- `τ = Jᵀ F` 的符号必须取负（否则机身塌到 0.09 m）；
- 本模型腿只有 2 自由度（y-z 平面），只能控 Fy/Fz/Mx/My。

## 回退
git log --oneline | grep 站立
git checkout <commit> -- sim/

## 分层控制进度（2026-11-28 18:20）

| 层级 | 文件 | 状态 | 实测 |
|---|---|---|---|
| 下层 VMC（力矩站立） | `sim/leg_vmc.py` | ✅ 可用 | z=0.282 m，τ 峰值 1.5 N·m，30 N 推力 0.53 s 恢复，60 N 0.87 s，100 N 翻倒 |
| 松耦合 MPC（速度参考+ZMP） | `sim/leg_vmc.py --v-cmd` | ✅ 域内可用 | 0.05 m/s 平移 46 mm 后停住（受支撑域限制）；0.10 m/s 越界翻倒 |
| 紧耦合 MPC（落脚点+支撑） | `sim/leg_mpc_walk.py` | ❌ 未通过 | 5 秒内 roll 到 −86°、高度到 2.1 m，机身翻滚 |

结论：站立与抗扰已达标；行走还缺「双腿支撑下的 roll 力矩可行域」处理，
需要把接触力约束（摩擦锥）真正放进 QP，并限制摆动腿落地冲击。
