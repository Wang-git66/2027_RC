# 问题记录 / Troubleshooting

> 用途：记录调试过程中遇到的报错、根因、改了哪里、怎么验证。
> 追加规则：每次遇到新问题，在「问题清单」里加一行，再在下面补一节详细说明（现象 / 报错原文 / 原因 / 修改 / 验证）。
> 最后更新：2026-11-26

---

## 0. 环境速查（出问题先对一遍）

| 项目 | 值 |
|---|---|
| 系统 / 会话 | Ubuntu 22.04，X11（Xorg 会话） |
| 电机 | **GO-M8010-6 × 2**（**不是 A1**） |
| 电机 ID | 0 / 1 |
| 串口 | `/dev/ttyUSB3`（FT4232H 四路，只有第 4 路接了电机总线） |
| 波特率 | **4 000 000（4 M）** |
| 减速比 | **6.33**（A1 是 9.1，B1 是 8.66） |
| MuJoCo | Python 3.3.7（`~/.local/lib/python3.10/site-packages/mujoco`） |
| 模型 | `models/generated_robot-mjcf_realModel/robot.xml`（17 刚体 / 16 铰链 / 4 闭链腿） |
| 工程根 | `~/code/unitree_actuator_sdk` |

---

## 1. 问题清单（速查表）

| # | 现象 | 根因 | 改哪里 |
|---|---|---|---|
| 1 | `git clone` / 下载 GitHub 超时 | 直连慢（~50 KB/s），codeload 不支持断点续传 | 换 `gh-proxy.com` 镜像 |
| 2 | 两个 MuJoCo 窗口，速度一快一慢 | 同时跑了两个不同程序 | 关掉多余的：`pgrep -af` 后 `kill` |
| 3 | `scan_motor_id` 报 `Permission denied` | `/dev/ttyUSB*` 是 `root:dialout 660` | `sudo chmod 666` 或加入 `dialout` 组 |
| 4 | 扫描不到电机 | 用了 A1/4.8M + `ttyUSB0` | 改 GO-M8010-6 / 4M / `ttyUSB3` |
| 5 | `swboot` 只列出 1 个电机 | 广播回包在 RS-485 上撞车 | **连跑两次 `swboot`** |
| 6 | 查完 ID 电机不转 | `swboot` 把电机切到工厂模式 | `./swmotor /dev/ttyUSB3` 切回 |
| 7 | 电机高速乱转 / 失控 | 速度模式增益太大（`kd=20`） | 用位置斜坡 + `kp=40 kv=2` 量级 |
| 8 | 电机嗡嗡振动 | 阻尼太小（`kd=0.01`） | `kd` 提到 3~5，或降 `kp` |
| 9 | MuJoCo 报 `keyframe 'home': invalid qpos size (23 vs 16)` | 删了 `freejoint`，qpos 少 7 个 | keyframe 改成 16 个 0 |
| 10 | `from_xml_string` 报找不到 `meshes/*.stl` | 相对路径按当前目录解析 | 生成的文件写回模型目录，用 `from_xml_path` |
| 11 | `Renderer` 没有 `save` 方法 | MuJoCo 3.3 API 变化 | `PIL.Image.fromarray(r.render()).save(...)` |
| 12 | 站立时会往前“滑走”（6 秒 38 cm） | 地面摩擦 0.9 太小 | 摩擦 ≥ 1.2（脚本 `--friction 1.5`） |
| 13 | 逆解残差 0 但仿真足端偏 100 mm | 正解用 2D 圆交点，膝盖有 x 偏移 | 改成 3D 两球面交点 |
| 14 | 逆解报 `LinAlgError` / 关节角全 0 | 残差 2 维、雅可比 3×2 | 全部用 `f[1:3]` |
| 15 | 指令 0、关节停在 0.524 rad | PD `kp=600` 太硬，一直打力矩限幅 | `kp=40 kv=2` |
| 16 | `pkill -f leg_gait_track` 把自己的 shell 杀了 | 模式匹配到自身命令行 | 用 `^python3` 锚定，或先 `pgrep` 再按 PID kill |
| 17 | `/dev/ttyUSB*` 全消失 | USB 适配器被拔/掉电 | 重新插拔，`ls /dev/ttyUSB*` 确认 |

---

## 2. 详细记录

### #1 GitHub 下载超时

- **现象**：`git ls-remote` 超时；`curl codeload` 只有 ~50 KB/s，16 MB 的包下到 5.5 MB 就断；`curl -C -` 续传报 `HTTP server doesn't seem to support byte ranges`。
- **原因**：codeload 的下载 URL 是带签名的临时地址，不支持 Range；直连带宽被限。
- **解决**：

```bash
curl -L -o repo.tar.gz \
  "https://gh-proxy.com/https://github.com/<owner>/<repo>/archive/refs/heads/main.tar.gz"
```

- **验证**：速度从 50 KB/s → 947 KB/s，17 秒下完。

### #2 两个 MuJoCo 窗口

- **现象**：屏幕上有两个 MuJoCo 窗口，一个快一个慢。
- **原因**：两个不同的进程（`walk_sim_viewer` 狗 / `leg_one_mjview` 单腿 / `gait_sim` 四腿），或者同一个程序跑了两份。
- **解决**：

```bash
pgrep -af "mjview|walk_sim|gait_sim"     # 先看
kill <pid>                               # 按 PID 关
```

- **注意**：窗口标题可以区分：`一条腿的步态 - MuJoCo` / `Dog walk simulation` / `Unitree SDK gait -> MuJoCo`。

### #3 串口权限

- **报错**：`IO Exception (13): Permission denied`
- **原因**：`/dev/ttyUSB0` 是 `crw-rw---- root dialout`，当前用户不在 `dialout` 组。
- **解决**：

```bash
sudo chmod 666 /dev/ttyUSB3          # 临时
sudo usermod -aG dialout $USER       # 永久（之后要重新登录）
```

### #4 扫描不到电机（型号/端口/波特率都不对）

- **现象**：`scan_motor_id` 四个口全无响应。
- **原因**：示例写死 **A1 + 4.8 M + `/dev/ttyUSB0`**，实际是 **GO-M8010-6 + 4 M + `/dev/ttyUSB3`**。
- **解决**：

```cpp
SerialPort serial("/dev/ttyUSB3");                       // 端口
cmd.motorType = MotorType::GO_M8010_6;                   // 型号
cmd.mode = queryMotorMode(MotorType::GO_M8010_6, MotorMode::FOC);
```

- **验证**：`./build/scan_motor_id /dev/ttyUSB3 15 go` → 找到 ID 0 / ID 1。

### #5 `swboot` 只列出 1 个电机

- **现象**：`swboot` 有时列 2 个、多数时候只列 1 个（ID 1）。
- **原因**：`swboot` 用广播（ID 15）让总线上所有电机同时切工厂模式并回包，RS-485 半双工 → 两台同时回包会撞车，工具只接到一个。
- **解决**：**连跑两次** `swboot`（第二次电机已在工厂模式，列举不会和模式切换同时发生）：

```bash
cd ~/code/unitree_actuator_sdk/motor_tools/Unitree_MotorTools_v1.2.4_x86_64_Linux
./swboot  /dev/ttyUSB3     # 第 1 次，可能只显示 1 个
./swboot  /dev/ttyUSB3     # 第 2 次，两个都出来
./swmotor /dev/ttyUSB3     # 记得切回
```

### #6 查完 ID 电机不响应

- **原因**：`swboot` 把电机留在工厂/bootloader 模式（绿灯每秒快闪 3 下），此状态不响应普通控制指令。
- **解决**：`./swmotor /dev/ttyUSB3`（绿灯变慢闪）。极少数情况用 `./cancelboot /dev/ttyUSB3` 救砖。

### #7 电机高速乱转 / 失控

- **现象**：`--kd 20` 时角度从 +0.3 rad 瞬间冲到 +34 rad。
- **原因**：速度控制（`kd·dq`）在高增益下对噪声和齿隙非常敏感，容易自激。
- **解决**：
  1. 用**位置斜坡**（`example_go_slow_spin.cpp` 的 `--mode pos`，默认）；
  2. 增益用 `kp=40 / kv=2` 量级，不要超过 `kp=80`；
  3. 加 `--speed 0.05` 这类低速 + 斜坡 `--ramp 2`。

### #8 电机嗡嗡振动（抖）

- **现象**：`kd=0.01` 时电机持续高频振动。
- **原因**：几乎没有阻尼，位置环欠阻尼自激。
- **解决**：`--kd 5`（或 3~8），必要时 `--kp 1~2`；仍抖就降 `--speed`。

### #9 keyframe qpos 尺寸不匹配

- **报错**：`ValueError: Error: keyframe 'home': invalid qpos size, expected 16, got 23`
- **原因**：删掉 `<freejoint>` 后 qpos 从 23（7 自由 + 16 铰链）变成 16，但 keyframe 还是 23 个值。
- **解决**：

```python
src = re.sub(r'<key name="home" qpos="[^"]*"/>',
             '<key name="home" qpos="' + ' '.join(['0'] * 16) + '"/>', src)
```

### #10 找不到 meshes/*.stl

- **报错**：`Error opening file 'meshes/part_601_solid_601.stl'`
- **原因**：`MjModel.from_xml_string()` 的相对资源路径按**当前工作目录**解析。
- **解决**：把生成的 XML 写回模型所在目录，再用 `from_xml_path` 加载：

```python
out = os.path.join(os.path.dirname(MODEL), "_generated.xml")
open(out, "w").write(xml)
m = mujoco.MjModel.from_xml_path(out)
```

### #11 Renderer 没有 save

- **报错**：`AttributeError: 'Renderer' object has no attribute 'save'`
- **解决**：

```python
from PIL import Image
Image.fromarray(r.render()).save(path)
```

### #12 站立的狗会慢慢“滑走”

- **现象**：PD 保持站立，机身 z 稳定但 6 秒内水平漂了 384 mm。
- **原因**：地面摩擦 `0.9` 不够（脚是网格碰撞，接触点多、容易蠕滑）。
- **解决**：地面摩擦提到 **1.2~2.0**（`sim/stand_ctrl.py --friction 1.5`），实测漂移 0.00 mm。

### #13 逆解残差 0 但足端偏 100 mm

- **现象**：`foot_of()` 用 2D 圆交点算足端，逆解残差 0.00 mm，但仿真里足端偏 60~120 mm。
- **原因**：两个膝盖的 **x 坐标相差 3 cm**，把三维问题投影到 y-z 平面会算错。
- **解决**：改成 **3D 两球面交点**（取两个解里 z 更低的那个）：

```python
u  = (k2 - k1) / dist
a  = (R1² - R2² + dist²) / (2·dist)
c  = k1 + a·u
e  = normalize([0,0,1] - ([0,0,1]·u)u)      # 与 u 垂直的方向
p  = c ± h·e,  h = sqrt(R1² - a²)
```

小腿长度用实测值：`R1=0.2608, R2=0.2603`。

### #14 逆解不收敛 / 关节角全 0

- **原因**：残差是 2 维 `(y,z)`，但雅可比用了 3 维向量，`np.linalg.solve` 直接抛异常 → 循环 break。
- **解决**：雅可比和残差都只用 `f[1:3]`：

```python
J = np.column_stack(((f1[1:3] - f[1:3]) / eps, (f2[1:3] - f[1:3]) / eps))
```

### #15 指令为 0、关节却停在 0.524 rad

- **现象**：`ctrl=(0,0)`，静置后 `qpos=(+0.524, +0.018)`，跟踪误差 60~120 mm。
- **原因**：执行器 `kp=600` 对这么轻的腿属于**过刚**，一个小误差就打出满力矩（`±60 N·m`），变成极限环振荡。
- **解决**：把增益降到 `kp=40 / kv=2`。实测：

| kp/kv | ctrl=0 → q | ctrl=0.3 → q | ctrl=0.6 → q |
|---|---|---|---|
| 600 / 25 | 0.57 ❌ | 0.86 | 0.38 |
| 80 / 4 | 0.30 ❌ | 0.51 | 0.57 |
| **40 / 2** | **0.00** ✅ | **0.30** ✅ | **0.56** ✅ |

- **验证**：足端跟踪误差从 60~120 mm 降到 0.7~24 mm。

### #16 pkill 把自己杀了

- **现象**：`pkill -f leg_gait_track` 之后当前 shell 直接 `SIGTERM` 退出（因为命令行里也含这个字符串）。
- **解决**：

```bash
PIDS=$(pgrep -f "^python3 -u leg_gait_track"); [ -n "$PIDS" ] && kill $PIDS
```

### #17 `/dev/ttyUSB*` 全部消失

- **现象**：`ls /dev/ttyUSB*` → `No such file`，`lsusb` 里也没有 FT4232H。
- **原因**：USB 适配器被拔掉 / 掉电 / 换口。
- **解决**：重新插好 → `ls -l /dev/ttyUSB*` → 重新 `sudo chmod 666 /dev/ttyUSB3`。

---

## 3. 常用自检命令

```bash
# --- 硬件 ---
lsusb | grep -i ftdi
ls -l /dev/ttyUSB*
sudo chmod 666 /dev/ttyUSB3
sudo ./build/scan_motor_id /dev/ttyUSB3 15 go          # 找电机 ID

# --- 官方工具查 ID ---
cd ~/code/unitree_actuator_sdk/motor_tools/Unitree_MotorTools_v1.2.4_x86_64_Linux
./swboot /dev/ttyUSB3 && ./swboot /dev/ttyUSB3 && ./swmotor /dev/ttyUSB3

# --- 单腿步态（离线） ---
cd ~/code/unitree_actuator_sdk/sim
./leg_one --check                # 闭链 / 相位连续 / 角速度
./leg_one --ascii                # 终端画足端轨迹
python3 leg_gait_track.py --leg FL --check          # 逆解残差 + 跟踪误差
python3 leg_gait_track.py --leg FL --stand --view   # MuJoCo 里看单腿

# --- 真机（先 dry，再标定，再小幅） ---
cd ~/code/unitree_actuator_sdk
./build/leg_gait_real --dry --amp 0.3 --duration 2
./build/leg_gait_real --calib 1
./build/leg_gait_real --calib 2
./build/leg_gait_real --amp 0.2 --slow 0.2 --duration 10
```
