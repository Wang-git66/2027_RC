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
