# 官方 MuJoCo simulate（C++）+ SDK 步态 —— 全部在本目录内

这个目录自带：
- `src/`：MuJoCo 3.3.7 的 simulate 应用源码（main.cc、simulate.cc、GLFW 适配器、lodepng）
- `src/gait_hook.cc`：**步态控制器**（用 SDK 的 `MotorCmd` 写，注入 simulate 物理循环）
- `glfw_include/GLFW/glfw3.h`：GLFW 头文件（运行时用 pip 包里的 libglfw.so）
- `libs/`：`libglfw.so` / `libglfw.so.3` 软链
- `model/`：八足机器人模型 `robot_sim.xml` + `meshes/`
- `build.sh` / `run.sh`

## 编译 & 运行

```bash
cd ~/code/unitree_actuator_sdk/sim/official
./build.sh
./run.sh                      # 打开官方 simulate 界面（File/Option/Simulation/Watch + 右侧面板）
./run.sh /path/to/model.xml   # 指定其它模型
```

VS Code 任务：
- 「官方 simulate：编译（SDK 步态）」
- 「官方 simulate：运行（SDK 步态）」

## 步态参数（低速低频直线前进）

改 `src/gait_hook.cc` 顶部：

```cpp
constexpr double kFreq = 0.5;        // 步频 Hz（低频）
constexpr double kThighAmp = 0.30;   // 大腿摆幅 rad
constexpr double kKneeBase = 0.15;   // 小腿基础角
constexpr double kKneeAmp = 0.22;    // 抬脚幅度
constexpr double kVx = 0.05;         // 前进速度 m/s（低速）
constexpr double kRampTime = 2.0;    // 起步加速时间 s
```

机身控制：x 按 `kVx` 匀速前进（带 2 秒斜坡），y 固定在 0（走直线），
高度 0.30 m、姿态保持水平（yaw 也锁 0，所以不会跑偏）。
实测：12 秒走 0.56 m，横向漂移 < 2 cm。

然后 `./build.sh` 重新编译再运行。

终端里每 2 秒打印一行：`[SDK gait] t=.. 机身高度=.. 腿数=8`。

关闭：`File → Quit` 或 `Alt+F4`。
