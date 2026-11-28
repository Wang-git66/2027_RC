# 第 1 轮：单刚体 MPC（站立验证）

目标：先证明「A/B 矩阵 + 接触力 QP」本身是对的，不掺接触时序和摆动腿。
本轮只做四脚着地的站立/抗扰，不做行走。

## 1. 文件

| 文件 | 内容 | 行数 |
|---|---|---|
| `sim/qp_solve.py` | 稠密 QP：可行点主动集（Cholesky + ratio test），自测对照穷举解 | 196 |
| `sim/srb_mpc.py` | 单刚体 A/B、ZOH 离散化（增广 expm）、DARE 终端代价、condensed QP | 323 |
| `sim/leg_mpc_stand.py` | 站立测试台：MPC → 接触力 → τ = −Jᵀf → MuJoCo | 396 |

## 2. 模型

状态 8 维，不是 MIT 的 13 维——因为本模型每条腿只有 2 个自由度（y-z 平面）：

```
x = [y, z, roll, pitch, vy, vz, wx, wy]        u = [fy_i, fz_i]  (i = FL/FR/RL/RR)
```

- x 方向平动、yaw 不可控（腿平面里没有横向力），所以不进状态；它们只受接触约束。
- 能控的正好是站立/行走要用的四个量：前后、高度、roll、pitch。

```
ẏ = vy, ż = vz, θ̇x = wx, θ̇y = wy
m·v̇y = Σ fy_i
m·v̇z = Σ fz_i − m g
Ixx·ẇx = Σ (ry_i·fz_i − rz_i·fy_i)
Iyy·ẇy = Σ (−rx_i·fz_i)              (fx = 0)
```

离散化：把 `[A c B; 0 0 0; 0 0 0]` 一起做矩阵指数，一次拿到 `Ad, cd, Bd`（ZOH）。
终端代价用离散 Riccati（DARE）解 P —— 等价于把 0.3 s 的有限视野接到无限视野 LQR 上，
这是站立能稳在 0.1 mm 的关键。

## 3. QP

```
min  Σ ‖x_k − x_ref‖²_Q + ‖u_k − u_nom‖²_R + ‖x_N − x_ref‖²_P
s.t. |fy_i| ≤ μ fz_i,   fz_min ≤ fz_i ≤ fz_max        （每脚每步）
```

- 决策变量 8N（N=15 → 120 个），约束 16N（240 条），condensed 形式，H 常数、每步只换 g。
- `u_nom` = 四足均分重力（19.88 N/脚）：既是 QP 的严格可行起点，也让 R 惩罚"偏离支撑力"而不是绝对力，调参直观。
- 求解器：可行点主动集。每次迭代都在可行域内，典型的解只要 2 次迭代。

自测（`python3 sim/qp_solve.py --selftest`）：400 组随机 QP 对照穷举积极集，
目标函数相对误差 **3.8e-15**，约束违反 2.6e-15。

## 4. 结果

模型：m = 8.108 kg，Ixx = 0.3677，Iyy = 0.2204 kg·m²，质心在 base 下方 1.1 cm。

| 测试 | 指标 |
|---|---|
| 站立 10 s | z 0.2950~0.2951（RMS 误差 **0.08 mm**，抖动 0.01 mm），roll 0.04°，pitch 0.16°，y 漂移 0.5 mm |
| 站立 30 s | RMS 0.23 mm，无发散 |
| 关节力矩 | 峰值 1.5 N·m（限幅 60，未触发） |
| 接触力 | ΣFz = 79.6 N（mg = 79.5），Fz 19.4~20.4 N，Fy ≈ 0 |
| 约束 | 摩擦锥 / 力限 100% 满足 |
| QP | 平均 **0.24 ms**、2.0 次迭代，1500 步 0 次未收敛 |

→ **MPC 本体是对的，站立不发散。**

## 5. 踩到的两个坑（值得记）

### (1) `τ = −Jᵀf` 的力传递有 8.9% 增益误差

直接命令 ΣFz = mg，机身却会往上飘 5 mm 才稳。原因是力矩到足端力的传函不是 1：

```
施加 ΣFz=79.5 N 的力矩指令，读机身初始竖直加速度 az
  az = +0.861 m/s²  ->  k = (az+g)·m/ΣFz = 1.088
  ΣFz=91.5 N 时 k = 1.090      （与负载无关，是常数增益）
```

所以实际足端力比指令大 8.9%，MPC 只能靠"抬高 5 mm"把指令力降到 73 N 来配平。

补偿：`--force-gain 0.92`（= 1/1.089），高度误差 5.4 mm → **0.08 mm**。
`--check-model` 会在启动时做上面这个标定并打印建议值。
**注意：稳态下地面反力恒等于 mg，用稳态反力/指令力是测不出传函的，必须在力阶跃瞬间读加速度。**

增益误差的来源应该是闭链（calf 自接触 + connect 约束）在受力时的柔性——
关节几何 FK 与真实足端在 y-z 平面只差 0.5 mm，但力臂差 8.9%，说明是传力路径而不是几何。
下一轮如果换真机，这个常数必须重新标。

### (2) 抗扰上限 ≈ 65 N，不是调参问题

| 推力（0.2 s，+y） | 结果 |
|---|---|
| 60 N | 未翻倒 ✅ 最大侧移 88.5 mm、roll 2.81°，高度立即恢复 |
| 70 N | 翻倒 ❌ roll 76.7° |
| 80~90 N | 翻倒（VMC 分配器能撑到 80 N，因为它是比例分配、响应更"硬"） |

原因很干净：推力 F 产生的 roll 力矩 F·h（h≈0.28 m），ZMP 偏移
`F·h/(mg)`。F = 65 N 时正好 0.23 m ≈ 支撑域半长（前后足距 ±0.235 m）。
**所以这是支撑域限制，不是 MPC 不行——必须迈步才能上 80 N。**
（把 `--mu` 从 0.6 抬到 1.0 反而更容易翻：QP 会给出很大的 fy，绕 x 的力矩把它掀翻。）

## 6. 用法

```bash
# 自测
python3 sim/qp_solve.py --selftest
python3 sim/srb_mpc.py --selftest

# 站立（默认 10 s，力标定 0.92）
python3 sim/leg_mpc_stand.py

# 看力传递标定
python3 sim/leg_mpc_stand.py --check-model --duration 1

# 不补偿，看 5 mm 静态偏差的来源
python3 sim/leg_mpc_stand.py --force-gain 1.0 --duration 6

# 抗扰
python3 sim/leg_mpc_stand.py --push-force 60 --push-time 0.2 --duration 8

# 可视化
MUJOCO_GL=glfw python3 sim/leg_mpc_stand.py --view --duration 20
python3 sim/leg_mpc_stand.py --duration 4 --push-force 50 --push-start 2 --gif out/mpc_stand_push.gif
```

## 7. 下一轮

1. **接触时序**：相位 → 支撑/摆动集合，MPC 里每步的可行脚集合随相位变化
   （等价于把 A_ineq 的 fz_min/fz_max 换成"该脚在此步不可用"）。
2. **摆动腿**：五次多项式足端轨迹 + 落地时间同步（现在 `leg_mpc_walk.py` 里的那套可以复用）。
3. **落脚点**：Raibert 启发式给 x_ref 的 y 参考，roll/pitch 参考取 0。
4. 已知待办：QP 在极端状态（快翻倒时）会打满 40 次迭代仍报"未收敛"，
   虽然仍返回可行解，但应该加"松弛变量/可行性恢复"，避免 `fz_max` 硬约束导致 QP 无解。
