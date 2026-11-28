# 在 Unitree 执行器 SDK 里写步态，用 MuJoCo 显示

`gait_sim.cpp` 把**步态逻辑写在 SDK 的 `MotorCmd` 上**（和真机代码同一套写法），
再用一个"仿真后端"代替 `SerialPort`，把指令作用到 MuJoCo 模型并显示 3D 画面。

```
gait_sim.cpp
 ├── 步态：每条腿 2 个 MotorCmd（thigh / calf），写 kp/kd/q/dq/tau
 ├── 仿真后端：MotorCmd → 关节力矩 → mj_step → 回填 MotorData(q/dq/tau)
 └── 显示：MuJoCo mjv_updateScene + mjr_render（GLFW 窗口）
```

## 左侧控制面板（mjui）

窗口左侧是一块 MuJoCo `mjui` 面板（和官方 simulate 同款样式），可以直接用鼠标操作：

| 控件 | 作用 |
| --- | --- |
| `Pause / Run` | 暂停/继续步态 |
| `Reset` | 重置到初始姿态 |
| `Step freq [Hz]` | 步频 |
| `Thigh amp [rad]` | 大腿摆幅 |
| `Knee base / Knee amp` | 小腿基础角 / 抬脚幅度 |
| `Body height [m]` | 机身目标高度（虚拟吊架） |

> 官方 simulate 的完整面板（File/Option/Simulation/Watch + 右侧 Rendering/Camera 等）是整个应用
> 的一套功能；这里用 mjui 只做了步态需要的那几项，想要完整版可以用 Python 的
> `mujoco/robot/gait_viewer.py`（`launch_passive` 打开的就是官方 simulate）。

## 编译运行

```bash
cd ~/code/unitree_actuator_sdk/sim
./build.sh
./gait_sim                 # 打开窗口，8 条腿交替踏步（ESC 退出）
./gait_sim --shot --t 1.2  # 不开窗，保存 out_gait_sim.ppm
```

模型默认读
`~/文档/deepseek-harness/default-workspace/mujoco/robot/robot_sim.xml`
（原始 `robot.xml` + 地面/灯光，**没有执行器**，因为驱动完全由我们的 MotorCmd 仿真后端负责）。
可用 `SIM_MODEL=/path/to/model.xml ./build.sh` 换模型。

## 步态参数

`gait_sim.cpp` 顶部：

| 参数 | 含义 |
| --- | --- |
| `kGaitFreq` | 步频 Hz |
| `kThighAmp` | 大腿摆幅 rad |
| `kKneeBase` / `kKneeAmp` | 小腿基础角 / 抬脚幅度 |
| `kKp` / `kKd` | 电机位置/阻尼增益（写进 `cmd.kp` / `cmd.kd`） |
| `kBaseHeight` | 机身目标高度（仿真用"虚拟吊架"，真机不需要） |

## 换成真机

把主循环里"仿真后端"那一段换成 SerialPort 收发即可，步态代码一行不用改：

```cpp
SerialPort serial("/dev/ttyUSB0");
MotorCmd cmd; MotorData data;
cmd.motorType = MotorType::A1;
cmd.id = 0;
cmd.mode = queryMotorMode(MotorType::A1, MotorMode::FOC);
// ... 填 cmd.q / kp / kd ...
serial.sendRecv(&cmd, &data);   // 用返回的 data.q / data.dq 做反馈
```

注意真机上 `cmd.q`/`cmd.dq` 是**转子侧**量，要乘/除 `queryGearRatio(MotorType::A1)` 做减速比换算；
本仿真里为了方便演示直接按输出侧（关节侧）角度处理。
