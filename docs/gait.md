# 低速低频直线步态（仿真）

本文档说明 SDK 仓库里的**八足机器人低速直线步态**：用 SDK 的 `MotorCmd` 写控制量，
在 MuJoCo 里做物理仿真并显示。可以看成"真机步态代码 + 仿真后端"的组合，
换取真机时只需把仿真后端替换成 `SerialPort::sendRecv()`。

## 1. 文件位置

| 文件 | 说明 |
| --- | --- |
| `sim/gait_sim.cpp` | **低速直线步态主程序**（自绘 3D 窗口 + mjui 控制面板） |
| `sim/build.sh` | 编译上面这个程序 |
| `run_sim.sh` | 一键编译 + 运行（项目根目录） |
| `sim/official/src/gait_hook.cc` | 同一套步态，注入**官方 simulate** 界面（完整 File/Option/Simulation 面板） |
| `sim/official/run.sh` | 运行官方 simulate 版本 |
| `sim/official/model/robot_sim.xml` | 八足机器人模型（含地面/灯光，无执行器） |

## 2. 参数

`sim/gait_sim.cpp` 第 88 行附近：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `kGaitFreq` | `0.5` Hz | 步频（低频：2 秒一个完整步态周期） |
| `kSpeed` | `0.05` m/s | 直线前进速度（低速：约 5 cm/s） |
| `kRampTime` | `2.0` s | 起步加速斜坡，避免突然起步 |
| `kThighAmp` | `0.30` rad | 大腿前后摆幅 |
| `kKneeBase` | `0.15` rad | 小腿基础弯曲角 |
| `kKneeAmp` | `0.22` rad | 抬脚幅度 |
| `kBaseHeight` | `0.30` m | 机身目标高度（虚拟吊架） |
| `kKp` / `kKd` | `40` / `3` | 电机位置/阻尼增益（写进 `cmd.kp` / `cmd.kd`） |

`sim/official/src/gait_hook.cc` 里是同名参数（`kFreq`、`kVx`、`kThighAmp`…），两组保持一致。

## 3. 运行

```bash
# 自绘窗口版（sim/gait_sim.cpp）
cd unitree_actuator_sdk
./run_sim.sh

# 官方 simulate 界面版（sim/official）
cd unitree_actuator_sdk/sim/official
./build.sh && ./run.sh
```

VS Code 任务：

- 「步态仿真：编译并运行（SDK -> MuJoCo）」
- 「一键：编译并运行（官方 simulate）」（默认构建任务，`Ctrl+Shift+B`）

关闭窗口：`Alt+F4`（Wayland 无标题栏）或界面 `File → Quit`。

## 4. 实现原理

```
每个控制周期：
  ① 步态：给每条腿的 thigh / calf 写 MotorCmd
        cmd.motorType = A1, cmd.id = i
        cmd.kp = 40, cmd.kd = 3
        cmd.q  = A·sin(2πft + phase)        （大腿）
        cmd.q  = K0 + Ak·max(0, cos(...))   （小腿抬脚）
  ② 仿真后端：MotorCmd → 关节力矩
        tau = kp·(cmd.q - q) + kd·(cmd.dq - dq) + cmd.tau
        d->qfrc_applied[joint_dof] = tau
        data.q/data.dq/data.tau = 模型状态（相当于电机反馈）
  ③ 机身"虚拟吊架"（xfrc_applied PD）
        x: 按 kSpeed 匀速前进（带 kRampTime 斜坡）
        y: 固定 0        → 走直线
        高度 0.30 m、姿态水平、yaw 锁 0 → 不会跑偏/侧滑
  ④ mj_step + 渲染（每帧 mjv_updateScene → mjr_render）
```

相位分配：相邻腿相位差 π（trot 式交替），8 条腿分两组轮换支撑。

## 5. 实测结果

`2026-11-23` 在本机（Ubuntu 22.04 / MuJoCo 3.3.7）实测：

```
./gait_sim --shot --t 8
结束: 仿真 8.00s, 4000 帧, x=0.353 y=0.001 高度=0.307
```

- 前进速度 ≈ 0.05 m/s（8 秒 0.35 m）
- 横向漂移 1 mm，基本是直线
- 机身高度 0.28~0.35 m 波动（落脚冲击）

官方 simulate 版对应日志（每 2 秒打印）：

```
[SDK gait] t=12.00s  x=0.558 y=-0.007 高度=0.318 腿数=8
```

## 6. 迁移到真机

1. 把 `sim/gait_sim.cpp` 的"仿真后端"段（②）替换为：

```cpp
SerialPort serial("/dev/ttyUSB0");          // 每个电机一个 id
serial.sendRecv(&cmd, &data);               // 发指令 + 收反馈
```

2. 注意真机上 `cmd.q` / `cmd.dq` 是**转子侧**量：
   - `cmd.q_rotor  = q_output  * queryGearRatio(MotorType::A1)`
   - `cmd.dq_rotor = dq_output * queryGearRatio(MotorType::A1)`
   - 位置增益换算：`kp_rotor = kp_output / r²`，`kd_rotor = kd_output / r²`
3. 真机上**不需要**机身"虚拟吊架"（③），那段仅用于仿真展示；
4. 需要 root/dialout 权限访问串口（见 README "Run" 章节）。

## 7. 常见问题

| 问题 | 处理 |
| --- | --- |
| 窗口没弹出 | 检查 `DISPLAY`；本机由 `run_sim.sh` 自动处理 |
| 机器人原地不动 | 确认 `kSpeed > 0`；检查 `sim/gait_sim.cpp` 编译是否成功 |
| 走不直 | 增大机身姿态 PD 的 `kp_r`，或检查 y 方向 PD 是否被注释 |
| 想更慢 | `kFreq` 调到 0.3、`kSpeed` 调到 0.02 |
| 想看完整面板 | 用 `sim/official/run.sh`（官方 simulate 界面） |
