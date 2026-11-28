# 从一条腿开始写步态（leg_one.cpp）

这份文档对应 [sim/leg_one.cpp](../sim/leg_one.cpp)：**只做一条腿**的完整步态闭环——
足端轨迹 → 逆解 → 关节角速度 → 电机指令。四条腿、机身、真机都是在这条腿的基础上往外扩。

配套：`sim/render_leg_frames.py` 把导出的 CSV 画成动画（`leg_one.gif`）和关键姿态图（`leg_one_poses.png`）。

```bash
cd ~/code/unitree_actuator_sdk/sim
g++ -std=c++17 -O2 -Wall -Wextra leg_one.cpp -o leg_one

./leg_one                 # 一个周期，每 50 ms 一行的表
./leg_one --check         # 自检（几何闭链 / 相位连续 / 解析速度 / 限幅）
./leg_one --ascii         # 终端里画足端轨迹

./leg_one --csv leg_one.csv --hz 50 --cycles 1
python3 render_leg_frames.py leg_one.csv leg_one.gif leg_one_poses.png
```

---

## 1. 为什么先写一条腿

步态的难点不在"四条腿"——四条腿只是**相位偏移**；难点在一条腿的**轨迹 → 关节角**这一段：

| 层次 | 一条腿要解决的问题 | 四条腿多出来的事 |
|---|---|---|
| 轨迹 | 脚在地上怎么走、抬起来怎么摆 | 相位错开 0 / 0.5 |
| 运动学 | 足端 (y,z) → 两个关节角 | 每腿一套髋部偏置、不同的方向符号 |
| 速度 | 足端速度 → 关节角速度 | 同上 |
| 控制 | 角度/角速度 → 电机 q/dq/kp/kd | 机身高度、姿态、落地检测 |
| 物理 | 支撑相不能打滑、摆动相不能碰地 | 重心转移、稳定判据 |

一条腿对了，剩下的是"复制 + 错相位"。

## 2. 三个公式

### 2.1 支撑相：脚踩地不动，所以足端相对机身匀速后移

$$
y(u)=\frac{S}{2}-S\,u,\qquad z=-H,\qquad \dot y=-\frac{S}{T_{sp}},\qquad \dot z=0
$$

$S$ = 步长 0.14 m，$H$ = 站立高度 0.274 m，$T_{sp}$ = 支撑相时长 = 周期 × 60%。

### 2.2 摆动相：五次多项式 + sin² 抬脚

$$
\begin{aligned}
y(u) &= -\frac{S}{2}-v_{sp}T_{sw}u+\left(S+v_{sp}T_{sw}\right)\left(10u^3-15u^4+6u^5\right)\\
\dot y(u) &= -v_{sp}+\frac{S+v_{sp}T_{sw}}{T_{sw}}\,30u^2(1-u)^2\\
z(u) &= -H+h\sin^2(\pi u),\qquad \dot z = \frac{\pi h}{T_{sw}}\sin(2\pi u)
\end{aligned}
$$

其中 $v_{sp}=S/T_{sp}$ 是支撑相的后退速度，$T_{sw}$ 是摆动相时长。

> 为什么用五次多项式：三次多项式只能保证位置、速度连续，落地瞬间加速度会突变（看起来"顿一下"、
> 电机电流会跳）。五次多项式让位置/速度/加速度都连续，起止点速度还正好等于支撑相速度，
> 所以支撑↔摆动切换时足端速度是连续的（`--check` 第 3 项验证的就是这一点）。

### 2.3 逆解：五连杆闭链腿（两条支链）

髋 $O$、两个膝 $E_1/E_2$、足端闭链点 $C$，$\lVert OE\rVert=L_1=0.135$ m，$\lVert EC\rVert=L_2=0.260$ m：

$$
r=\lVert OC\rVert,\quad \eta=\operatorname{atan2}(z,y),\quad
\alpha=\arccos\!\left(\frac{L_1^2+r^2-L_2^2}{2L_1r}\right)
$$

$$
\theta_1=\eta+\alpha,\qquad \theta_2=\eta-\alpha
$$

角速度用隐函数微分（不是数值差分，真机控制周期里更稳）：

$$
\dot\theta_i=\frac{(y-L_1\cos\theta_i)\dot y+(z-L_1\sin\theta_i)\dot z}{L_1\,(z\cos\theta_i-y\sin\theta_i)}
$$

最后限幅到 ±28 rad/s（对应电机空载转速），避免接近奇异位形时指令飞掉。

## 3. 在 MuJoCo 里看（3D 窗口）

命令行版只能看到数字，`leg_one_mjview` 把同一条腿放进 MuJoCo 里：

```bash
cd ~/code/unitree_actuator_sdk/sim
./build_leg_one.sh          # 编译 leg_one（命令行）和 leg_one_mjview（窗口）

./leg_one_mjview            # 打开窗口：空格暂停/R 重置/Esc 退出
./leg_one_mjview --speed 0.5    # 慢放
./leg_one_mjview --shot shot.ppm --phase 0.30   # 不开窗，渲染一帧（检查用）
```

![MuJoCo 里的单腿](../sim/leg_one_mjview_shot.png)

窗口里你看到的是：

| 元素 | 对应什么 |
|---|---|
| 上方深色方块 | 髋（固定不动，相当于 ROBOCON 的 kinematic 预览） |
| 四条胶囊 | 两条大腿 L1=0.135 m + 两条小腿 L2=0.260 m |
| 两条腿在底部汇合 | 闭链点 C（足端），就是逆解算出来的 $(y,z)$ |
| 地面上绿/橙小点 | 一个周期的足端轨迹：绿=支撑相（直线后移），橙=摆动相（抬起前摆） |
| 左下角文字 | 当前相位、支撑/摆动、$	heta_1,	heta_2$、足端坐标 |

实现方式很直接（[leg_one_mjview.cpp](../sim/leg_one_mjview.cpp)）：

```cpp
const LegSample s = sampleAt(phase);          // 同一条腿的数学
d->qpos[hip1]  = s.theta1;                    // 两个髋关节 = 两条支链角
d->qpos[knee1] = kneeAngle(s.theta1, s.pos);  // 两个膝关节让小腿落到闭链点
d->qpos[hip2]  = s.theta2;
d->qpos[knee2] = kneeAngle(s.theta2, s.pos);
mj_forward(m, d);                             // 前向运动学 -> 渲染
mjr_render(viewport, &scn, &con);
```

模型是 [make_leg_model.py](../sim/make_leg_model.py) 生成的 [leg_one_leg.xml](../sim/leg_one_leg.xml)：
髋固定、四个 hinge（`hip1/knee1/hip2/knee2`，都绕 +x 轴），外加 120 个轨迹小球。

> 注意：这一版是**运动学预览**（直接写 qpos，没有物理）。
> 想看"这条腿会不会打滑/倒"，要给它加 `<actuator>`（按 $\theta$ 给力矩）和闭链
> `<equality><connect>`，那属于第 7 节第 3 步的事。

## 4. 代码对照表

| 本文件函数 | 在做什么 | ROBOCON 狗里对应的 |
|---|---|---|
| `supportTarget()` | 支撑相轨迹 | `leg::step_support()` |
| `swingTarget()` | 摆动相轨迹 | `leg::step_swing()` |
| `targetAt(phase)` | 按相位选轨迹 | `leg::onestep()` 里的相位分段 |
| `solveLeg()` | 逆解 + 角速度 + 限幅 | `leg::ik()` + `leg::getMotorPV()` |
| `runChecks()` | 自检 | 无（建议你自己加） |
| `--csv` | 导出给画图 | 无 |

参数（`leg_one.cpp` 顶部）：`kL1`、`kL2`、`kStandZ`、`kStepLen`、`kStepHeight`、
`kSupportRatio`、`kPeriod`。

## 5. 从一条腿到四条腿

### 5.1 相位偏移

```cpp
const double phase_fl = std::fmod(t / period, 1.0);
const double phase_fr = std::fmod(phase_fl + 0.5, 1.0);   // 对角腿错开半个周期
// FL 和 RR 同相，FR 和 RL 同相
```

| 腿 | 相位 | 说明 |
|---|---|---|
| FL（左前） | `phase` | 和 RR 同相 |
| RR（右后） | `phase` | 腿对脚，对角同步 |
| FR（右前） | `phase + 0.5` | 和 RL 同相 |
| RL（左后） | `phase + 0.5` | |

这样任意时刻至少两条腿在支撑相（支撑占 60%、摆动 40%），机器人才不会翻。

### 5.2 每条腿的差别只在"髋部原点 + 方向/零偏"

`leg_one.cpp` 里的 $(y,z)$ 是**相对髋关节**的坐标，所以四条腿的轨迹公式完全一样；
不一样的是每条腿的安装位置（前/后、左/右）和电机的方向、零偏——这些是标定量，写在一个小的
`LegConfig` 结构里，四条腿各一份：

```cpp
struct LegConfig {
    double hip_y;      // 髋关节在机身坐标系里的前后位置
    double hip_x;      // 左右位置
    int    sign[2];    // 两个电机的方向（+1/-1）
    double offset[2];  // 两个电机的零偏（rad）
};
```

### 5.3 接真机：一条腿 = 两个 MotorCmd

```cpp
#include "serialPort/SerialPort.h"
#include "unitreeMotor/unitreeMotor.h"

SerialPort serial("/dev/ttyUSB0");
MotorCmd  cmd[2];
MotorData data[2];

for (auto& c : cmd) {
    c.motorType = MotorType::A1;
    c.mode      = queryMotorMode(MotorType::A1, MotorMode::FOC);
    c.kp        = 0.4f;   // 先用小增益、悬空试
    c.kd        = 0.2f;
    c.tau       = 0.0f;
}
cmd[0].id = 0;            // 支链 1
cmd[1].id = 1;            // 支链 2

// 控制周期里：
const LegSample s = sampleAt(phase);
cmd[0].q  = sign1 * static_cast<float>(s.theta1) + offset1;
cmd[0].dq = sign1 * static_cast<float>(s.dtheta1);
cmd[1].q  = sign2 * static_cast<float>(s.theta2) + offset2;
cmd[1].dq = sign2 * static_cast<float>(s.dtheta2);
serial.sendRecv(&cmd[0], &data[0]);
serial.sendRecv(&cmd[1], &data[1]);
```

**三个必须注意的地方：**

1. **减速比**：A1 的 `q/dq` 是**转子侧**的量，减速比约 6.33（`queryGearRatio(MotorType::A1)`）。
   想按输出轴角度控制，要把角度乘回去、`kp/kd` 除以减速比平方（见仓库 README 顶部公式）。
2. **方向 / 零偏**：`sign` 和 `offset` 必须逐台标定，不能照抄——`leg_one` 里算出来的是
   "数学角"，真机上同一根连杆可能装反、零位也可能偏。
3. **第一次一定要悬空**：`kp=0, kd` 小，手托着 leg 空转；确认两个电机方向与 `theta1/theta2`
   对得上、限位内不撞结构，再落地。

## 6. 怎么调（按影响从大到小）

| 参数 | 变大以后 | 注意 |
|---|---|---|
| `kStepLen` 步长 | 走得快 | 关节角速度变大，可能碰到限位；>0.20 m 时先看 `--check` 的角度范围 |
| `kStepHeight` 抬脚 | 不容易碰地 | 太大会让摆动相关节速度尖峰变大 |
| `kPeriod` 周期 | 走得慢、更稳 | 1.0 s 比较保守；0.6 s 以内要重新看力矩 |
| `kSupportRatio` 支撑比 | 更稳，但走得慢 | 必须 > 0.5，否则会出现"只有一条腿支撑"的瞬间 |
| `kStandZ` 站高 | 越高越容易够不着 | 范围受 `kMinReach/kMaxReach` 约束 |

改完参数，跑一遍：

```bash
./leg_one --check     # 先保证数学没问题
./leg_one --ascii     # 再看轨迹形状对不对
```

## 7. 下一步

1. **四条腿**：把 `LegConfig` × 4，按 5.1 的相位错开，先只做 `--headless` 的足端轨迹检查；
2. **机身**：四条腿的足端轨迹要叠加机身高度/俯仰补偿（$z_{foot} = z_{stand} + \Delta z_{body}$）；
3. **物理**：接 `sim/gait_sim.cpp` 那套 MuJoCo 后端，看会不会倒、打滑；
4. **真机**：先悬空、再落地、最后加前馈和落地检测。

仓库里已有的 `sim/gait_sim.cpp`（正弦摆腿 + 机身吊架）是另一条路线，适合看"会不会倒"；
`leg_one.cpp` 这条路线（足端轨迹 + 闭链逆解）更接近 ROBOCON 狗的真实步态，两条可以对照着看。
