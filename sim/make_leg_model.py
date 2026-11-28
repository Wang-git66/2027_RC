#!/usr/bin/env python3
"""生成一条腿的 MuJoCo 模型：leg_one_leg.xml

骨架是五连杆单腿（髋固定）：两条大腿（L1=0.135）+ 两条小腿（L2=0.260），
四个 hinge 绕 +x 轴，qpos 顺序 = [hip1, knee1, hip2, knee2]。
另外把整个周期的足端轨迹画成一串小圆点（绿=支撑相、橙=摆动相），放在 x=-0.10 侧面，
方便在 3D 窗口里看到"这条腿在走什么轨迹"。

用法：
    python3 make_leg_model.py            # 生成 leg_one_leg.xml
改参数后重新跑一次即可（C++ 里的数学参数在 leg_one_math.hpp）。
"""
import math

L1, L2 = 0.135, 0.260
STAND_Z = -0.274
STEP_LEN = 0.14
STEP_HEIGHT = 0.03
SUPPORT_RATIO = 0.6
PERIOD = 1.0
TRAIL_X = -0.10
TRAIL_N = 120

TSP = PERIOD * SUPPORT_RATIO
TSW = PERIOD * (1.0 - SUPPORT_RATIO)


def support_target(u):
    return STEP_LEN / 2.0 - STEP_LEN * u, STAND_Z


def swing_target(u):
    uu, uuu = u * u, u * u * u
    uuuu, uuuuu = uuu * u, uuu * u * u
    vsp = STEP_LEN / TSP
    y = -STEP_LEN / 2.0 - vsp * TSW * u + (STEP_LEN + vsp * TSW) * (
        10.0 * uuu - 15.0 * uuuu + 6.0 * uuuuu
    )
    z = STAND_Z + STEP_HEIGHT * math.sin(math.pi * u) ** 2
    return y, z


def foot_at(phase):
    if phase < SUPPORT_RATIO:
        return support_target(phase / SUPPORT_RATIO), True
    return swing_target((phase - SUPPORT_RATIO) / (1.0 - SUPPORT_RATIO)), False


def trail_xml():
    lines = []
    for i in range(TRAIL_N):
        phase = i / TRAIL_N
        (y, z), support = foot_at(phase)
        color = "0.25 0.65 0.3 0.9" if support else "0.95 0.55 0.1 0.9"
        lines.append(
            f'    <geom name="trail{i}" type="sphere" pos="{TRAIL_X:.4f} {y:.4f} {z:.4f}" '
            f'size="0.0022" rgba="{color}" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


TEMPLATE = """<mujoco model="leg_one_5bar">
  <!-- 由 make_leg_model.py 生成：单腿五连杆 + 足端轨迹点 -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1280" offheight="800"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.90 0.93" rgb2="0.78 0.81 0.86"
             width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <material name="metal" rgba="0.62 0.68 0.76 1"/>
    <material name="dark" rgba="0.17 0.21 0.27 1"/>
  </asset>
  <worldbody>
    <light name="key" directional="true" pos="0.5 -0.6 1.5" dir="-0.3 0.4 -1"
           diffuse="0.75 0.75 0.75"/>
    <light name="fill" directional="true" pos="-0.8 0.6 1.0" dir="0.5 -0.4 -0.8"
           diffuse="0.25 0.25 0.28"/>
    <geom name="floor" type="plane" size="1.5 1.5 0.02" pos="0 0 {floor_z}" material="grid"/>

    <!-- 髋：固定不动（运动学预览，和 ROBOCON 的 kinematic 模式一样） -->
    <body name="hip" pos="0 0 0">
      <geom name="hip_mount" type="box" size="0.05 0.09 0.035" material="dark"/>
      <site name="hip_site" pos="0 0 0" size="0.01" rgba="1 0.85 0.2 1"/>

      <!-- 支链 1：大腿 -> 小腿 -->
      <body name="thigh1" pos="0 0 0">
        <joint name="hip1" type="hinge" axis="1 0 0" pos="0 0 0"/>
        <geom name="thigh1_geom" type="capsule" fromto="0 0 0 0 {l1} 0" size="0.016" material="metal"/>
        <body name="calf1" pos="0 {l1} 0">
          <joint name="knee1" type="hinge" axis="1 0 0" pos="0 0 0"/>
          <geom name="calf1_geom" type="capsule" fromto="0 0 0 0 {l2} 0" size="0.012" material="metal"/>
          <site name="foot1" pos="0 {l2} 0" size="0.011" rgba="0.95 0.3 0.2 1"/>
        </body>
      </body>

      <!-- 支链 2：大腿 -> 小腿（和支链 1 共面，足端在闭链点汇合） -->
      <body name="thigh2" pos="0 0 0">
        <joint name="hip2" type="hinge" axis="1 0 0" pos="0 0 0"/>
        <geom name="thigh2_geom" type="capsule" fromto="0 0 0 0 {l1} 0" size="0.016" material="metal"/>
        <body name="calf2" pos="0 {l1} 0">
          <joint name="knee2" type="hinge" axis="1 0 0" pos="0 0 0"/>
          <geom name="calf2_geom" type="capsule" fromto="0 0 0 0 {l2} 0" size="0.012" material="metal"/>
          <site name="foot2" pos="0 {l2} 0" size="0.011" rgba="0.2 0.5 0.95 1"/>
        </body>
      </body>
    </body>

    <!-- 一个周期的足端轨迹（绿=支撑相，橙=摆动相） -->
{trail}
  </worldbody>
</mujoco>
"""

if __name__ == "__main__":
    xml = TEMPLATE.format(
        l1=L1,
        l2=L2,
        floor_z=STAND_Z - 0.004,
        trail=trail_xml(),
    )
    with open("leg_one_leg.xml", "w", encoding="utf-8") as f:
        f.write(xml)
    print("已写出 leg_one_leg.xml")
