#!/usr/bin/env python3
"""第 2 轮：接触时序 + 摆动腿 → MPC 行走

和腿式控制经典结构一致：
    支撑相：MPC 出接触力（每步只对"该时刻在支撑"的脚分配）
    摆动相：五次多项式足端轨迹 + Raibert 落脚点 + 关节 PD
    接触时序：进 MPC 的 horizon（不是只在当前时刻判断），所以迈步前
               MPC 就知道"下一步只有对角两只脚能出力"

用法：
  python3 sim/leg_mpc_trot.py --v-cmd 0 --duration 6            # 原地踏步
  python3 sim/leg_mpc_trot.py --v-cmd 0.05 --duration 10        # 慢走
  python3 sim/leg_mpc_trot.py --v-cmd 0.1 --duration 10 --view
"""
import argparse
import os
from collections import deque
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK            # noqa: E402
from srb_mpc import SRB, SRBMPC, G, composite_inertia  # noqa: E402

# 侧序 crawl：LF -> RR -> RF -> LR，任意时刻 3 脚支撑
PHASE_WALK = {"FL": 0.0, "RR": 0.25, "FR": 0.5, "RL": 0.75}
# 对角 trot：任意时刻 2 脚支撑
PHASE_TROT = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}


def trail_color(f):
    """old -> light blue, new -> orange (shows direction, never hides old points)."""
    f = float(np.clip(f, 0.0, 1.0))
    a = np.array([0.55, 0.72, 0.92])
    b = np.array([0.95, 0.25, 0.10])
    c = a + (b - a) * f
    return np.array([c[0], c[1], c[2], 0.95], np.float32)


def draw_trails(scn, pts, clear=False, limit=0):
    """把一条腿的足端轨迹画成 capsule 线段（GIF 主 scene）。"""
    import mujoco
    if clear:
        scn.ngeom = 0
    arr = list(pts)
    if limit and len(arr) > limit:
        arr = arr[-limit:]
    if len(arr) > 4000:
        arr = arr[:: max(1, len(arr) // 4000)]
    if len(arr) < 2:
        return
    n = len(arr)
    for i, (a, b) in enumerate(zip(arr[:-1], arr[1:])):
        if scn.ngeom >= scn.maxgeom:
            return
        col = trail_color(i / max(1, n - 1))
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE,
                            np.zeros(3), np.zeros(3), np.eye(3).ravel(), col)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006,
                             np.asarray(a, np.float64), np.asarray(b, np.float64))
        g.rgba[:] = col
        scn.ngeom += 1
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.010, 0.0, 0.0]), np.asarray(arr[-1], np.float64),
                            np.eye(3).ravel(), trail_color(1.0))
        g.rgba[:] = trail_color(1.0)
        scn.ngeom += 1


def draw_trail_points(scn, pts):
    """viewer.user_scn：单腿轨迹用小球画，保留整段，不清窗口。"""
    import mujoco
    scn.ngeom = 0
    arr = list(pts)
    n = len(arr)
    if n == 0:
        return
    step = max(1, n // 4000)          # 超长时抽稀，保证 viewer 帧率
    for i in range(0, n, step):
        if scn.ngeom >= scn.maxgeom:
            return
        col = trail_color(i / max(1, n - 1))
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.0045, 0.0, 0.0]), np.asarray(arr[i], np.float64),
                            np.eye(3).ravel(), col)
        g.rgba[:] = col
        scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-target", type=float, default=None)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--distance", type=float, default=1.0,
                    help="走到这个距离就自动减速停下（0=按 duration 跑满）")
    ap.add_argument("--v-cmd", type=float, default=-0.12,
                    help="期望速度 m/s。注意：本模型前腿 FL/FR 在 y=-0.235，"
                         "车头朝 -y —— 负值才是朝车头方向前进（正值是倒着走）")
    ap.add_argument("--gait", default="trot", choices=["walk", "trot"])
    ap.add_argument("--cycle", type=float, default=None,
                    help="步态周期 s（默认 walk 1.2 / trot 0.8；慢走：周期长、duty 高，摆动时间不变）")
    ap.add_argument("--duty", type=float, default=None,
                    help="支撑相占比（默认 walk 0.75 / trot 0.90：周期拉长时必须配高 duty，"
                         "否则单支撑时间变长会侧翻）")
    ap.add_argument("--lift", type=float, default=0.04,
                    help="抬腿高度 m")
    ap.add_argument("--kp-hold", type=float, default=0.0,
                    help="支撑脚水平钉住刚度 N/m（实测：开启反而滑得更多，别用）")
    ap.add_argument("--kd-hold", type=float, default=30.0, help="支撑脚水平阻尼 N·s/m")
    ap.add_argument("--t-hold", type=float, default=0.8,
                    help="起步前先原地静止这么久（四脚着地，速度 0）")
    ap.add_argument("--getup", type=int, default=1, help="从趴卧开始（0=直接站立起步）")
    ap.add_argument("--lie-foot", type=float, default=0.13,
                    help="趴卧时足端到髋的竖直距离（越小越趴）")
    ap.add_argument("--t-rise", type=float, default=2.0, help="起身用时 s")
    ap.add_argument("--t-accel", type=float, default=1.2, help="起步加速用时 s")
    ap.add_argument("--force-gain-static", type=float, default=0.92,
                    help="腿不动时的力增益（站立标定值）；腿一动阻尼吃掉力矩，"
                         "需要升到 --force-gain")
    ap.add_argument("--sway", type=float, default=0.0,
                    help="固定侧倾角 rad（旧做法；0=按抬腿腿自动算重心偏移）")
    ap.add_argument("--sway-gain", type=float, default=0.0,
                    help="抬腿时质心朝对侧挪多少（trot 两腿抵消，默认 0；仅 crawl 实验用）")
    ap.add_argument("--sway-tau", type=float, default=0.25,
                    help="sway 目标低通时间常数 s（换腿时抹平参考跳变）")
    ap.add_argument("--k-raibert", type=float, default=0.08)
    ap.add_argument("--swing-curve", default="bezier", choices=["bezier", "quintic", "csv"],
                    help="摆动足端轨迹：bezier（默认）/ quintic（旧）/ csv（leg_one.csv 的真实弧线）")
    ap.add_argument("--cock", type=float, default=0.02,
                    help="摆动前半段足端先往后兜多少 m（增大膝关节扫角，不改变步长）")
    ap.add_argument("--tuck", type=float, default=0.04,
                    help="摆动中段把足端朝髋部收多少 m（相当于小臂收缩/收腿）")
    ap.add_argument("--bz-ctrl", type=float, default=0.30,
                    help="贝塞尔控制点的纵向提前量（占步长比例）")
    ap.add_argument("--bz-height", type=float, default=1.35,
                    help="贝塞尔控制点高度 = 抬腿高度 × 该系数（顶点约 0.75 倍）")
    ap.add_argument("--raibert-cmd", type=float, default=0.0,
                    help="落脚点前馈用 v_cmd 的比例 (0=用实测 v，1=用 v_cmd)")
    ap.add_argument("--ki-v", type=float, default=0.6,
                    help="速度积分增益（消掉 MPC 无积分造成的稳态速度偏差）")
    ap.add_argument("--ki-z", type=float, default=0.6,
                    help="高度积分增益（消掉稳态高度偏差）")
    ap.add_argument("--kp-swing", type=float, default=80.0)
    ap.add_argument("--kd-swing", type=float, default=4.0)
    ap.add_argument("--tau-slew", type=float, default=0.5,
                    help="力矩指令斜率上限 N·m/ms（0=不限；默认 0.5）")
    ap.add_argument("--blend-ms", type=float, default=30.0,
                    help="stance/swing 力矩 crossfade 时间 ms（0=硬切）")
    ap.add_argument("--ref-tau", type=float, default=0.030,
                    help="摆动 q 参考一阶低通时间常数 s（0=不滤；默认 30 ms）")
    ap.add_argument("--land-ramp", type=float, default=0.04, help="落地力渐变时间 s")
    ap.add_argument("--contact-override", type=int, default=3,
                    help="用实测接触状态覆盖 horizon 前几步（0=关闭）")
    ap.add_argument("--contact-tol", type=float, default=0.010,
                    help="接触门宽度 m：足端高度在这个范围内时支撑力按比例过渡（0=不用）")
    
    ap.add_argument("--push-down", type=float, default=0.002,
                    help="落点下压量：保证脚踩实，而不是悬空到相位末")
    ap.add_argument("--mpc-hz", type=float, default=50.0)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--mu", type=float, default=0.8, help="MPC 摩擦锥系数（应 ≤ 地面摩擦）")
    ap.add_argument("--friction", type=float, default=1.2, help="地面摩擦系数")
    ap.add_argument("--push-y", type=float, default=0.0, help="前后方向阶跃推力 N")
    ap.add_argument("--push-x", type=float, default=0.0, help="横向阶跃推力 N（x 不可控，最狠的测试）")
    ap.add_argument("--push-start", type=float, default=3.0)
    ap.add_argument("--push-time", type=float, default=0.2)
    ap.add_argument("--fz-min", type=float, default=1.0)
    ap.add_argument("--fz-max", type=float, default=120.0)
    ap.add_argument("--tau-max", type=float, default=60.0)
    # 站立位形实测传函 1.089（第1轮标定），但行走时腿在动、关节阻尼吃掉一部分，
    # 实测 1.25 才配平；0.92 会让机身矮 3~4 cm
    ap.add_argument("--force-gain", type=float, default=1.25)
    ap.add_argument("--w-pos", type=float, nargs=2, default=[60.0, 800.0])
    ap.add_argument("--w-att", type=float, nargs=2, default=[600.0, 600.0])
    ap.add_argument("--w-vel", type=float, nargs=2, default=[15.0, 40.0])
    ap.add_argument("--w-rate", type=float, nargs=2, default=[8.0, 8.0])
    ap.add_argument("--w-force", type=float, default=1e-3)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--gif", default="")
    ap.add_argument("--gif-fps", type=float, default=50.0,
                    help="GIF 帧率（默认 50；旧的每 40 步/40ms 约 12.5fps 且 2 倍速）")
    ap.add_argument("--gif-speed", type=float, default=1.0,
                    help="GIF 播放速度倍数（1=实时；0.5=慢动作）")
    ap.add_argument("--gif-start", type=float, default=0.0,
                    help="从第几秒开始录（跳过起身/起步）")
    ap.add_argument("--view-fps", type=float, default=60.0,
                    help="viewer 刷新帧率（默认 60；旧版每 10 步约 30fps）")
    ap.add_argument("--trails", type=int, default=1,
                    help="viewer/GIF 里画一条腿的足端轨迹（0=关闭）")
    ap.add_argument("--trail-leg", default="FL", choices=["FL", "FR", "RL", "RR"],
                    help="画哪条腿的轨迹（默认 FL）")
    ap.add_argument("--trail-keep", type=int, default=1,
                    help="1=保留整段轨迹（默认，不消失）；0=只保留 --trail-sec")
    ap.add_argument("--trail-sec", type=float, default=2.0,
                    help="trail-keep=0 时的保留时长 s")
    ap.add_argument("--view-follow", type=int, default=1,
                    help="viewer 相机跟随机身（1=是，0=固定在世界原点）")
    ap.add_argument("--cam-distance", type=float, default=1.6, help="GIF 相机距离 m")
    ap.add_argument("--cam-elevation", type=float, default=-14.0, help="GIF 相机俯仰")
    ap.add_argument("--cam-azimuth", type=float, default=125.0, help="GIF 相机方位")
    ap.add_argument("--cam-lookat-z", type=float, default=0.25, help="GIF 相机看向的高度")
    ap.add_argument("--trace-csv", default="", help="导出单腿轨迹 CSV（足端/髋/机身系）")
    ap.add_argument("--trace-leg", default="FL", choices=["FL", "FR", "RL", "RR"],
                    help="要导出的腿（默认 FL）")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    import mujoco

    z0 = 0.28 if args.z_target is None else args.z_target
    path = build(z0, False, free=True, friction=args.friction)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_bid < 0:
        base_bid = 1
    for ai in range(m.nu):
        m.actuator_gainprm[ai, 0] = 1.0
        m.actuator_biasprm[ai, :] = 0.0
        m.actuator_ctrlrange[ai] = [-80.0, 80.0]
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_solref[gi] = [0.002, 1.0]
    d.qpos[0:3] = [0, 0, z0]
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    dt = float(m.opt.timestep)
    gif_stride = max(1, int(round(1.0 / (max(args.gif_fps, 1.0) * dt))))
    view_stride = max(1, int(round(1.0 / (max(args.view_fps, 1.0) * dt))))
    trail_stride = max(1, int(round(0.01 / dt)))          # 100 Hz 采样
    trail_len = max(2, int(round(args.trail_sec / (dt * trail_stride))))

    legs = {L: LegIK(m, d, L) for L in LEGS}
    # LegIK.foot()/ik() 会临时改写 d.qpos 做 FK/数值雅可比；直接用主 d 会把
    # 仿真状态留在最后一次试探 q 上，闭链约束随后被拉断（实测 70~80 mm）。
    # 给每条腿一个私有的 MjData，只用于运动学，不再碰主仿真状态。
    for L in LEGS:
        legs[L].d = mujoco.MjData(m)
        legs[L].d.qpos[:] = d.qpos
        mujoco.mj_forward(m, legs[L].d)
    site_ids = [i for i in range(m.nsite)
                if "closure" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "")]
    for _ in range(len(LEGS)):
        best = None
        for L in LEGS:
            if legs[L].site is not None:
                continue
            for si in site_ids:
                dd = np.linalg.norm(d.site_xpos[si] - legs[L].hip)
                if best is None or dd < best[0]:
                    best = (dd, L, si)
        if best is None:
            break
        _, L, si = best
        legs[L].site = si
        site_ids.remove(si)

    jid_hip = {}
    for L in LEGS:
        jid_hip[L] = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{L}_thigh_rear_joint"),
                      mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{L}_thigh_front_joint"))

    def hip_now(L):
        """LegIK.hip 是初始化时的世界坐标，机身移动后必须刷新，
        否则 foot()/ik() 的参考系会漂走"""
        a, b = jid_hip[L]
        h = 0.5 * (d.xanchor[a] + d.xanchor[b])
        legs[L].hip = h
        return h

    def act(L, k):
        return LEGS.index(L) * 2 + (0 if k == "rear" else 1)

    q_stand = {}
    for L in LEGS:
        legs[L].last = None
        q_stand[L] = legs[L].ik(np.array([0.0, -z0]), np.zeros(2))
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)

    for _ in range(600):
        for L in LEGS:
            for k, ref in (("rear", q_stand[L][0]), ("front", q_stand[L][1])):
                ai, jid = act(L, k), m.actuator_trnid[act(L, k), 0]
                d.ctrl[ai] = 40.0 * (ref - d.qpos[m.jnt_qposadr[jid]]) \
                             - 2.0 * d.qvel[m.jnt_dofadr[jid]]
        mujoco.mj_step(m, d)

    # ---- 趴卧起始位形：关节目标从站姿平滑插值到趴姿（不能直接重置，
    #      闭链会弹；插值下去机身自然落到地面，和 leg_standup.py 一个路子）----
    z_stand = float(d.qpos[2])
    z_lie = z_stand
    if args.getup:
        q_lie = {}
        for L in LEGS:
            legs[L].last = None
            q_lie[L] = legs[L].ik(np.array([0.0, -args.lie_foot]),
                                  np.array(q_stand[L]))
        t_down, t_settle_lie = 1.0, 0.4
        n1 = int(t_down / dt)
        for i in range(n1):
            u = i / max(n1 - 1, 1)
            u = u * u * (3.0 - 2.0 * u)
            for L in LEGS:
                q = (1.0 - u) * np.array(q_stand[L]) + u * np.array(q_lie[L])
                for k, ref in (("rear", q[0]), ("front", q[1])):
                    ai, jid = act(L, k), m.actuator_trnid[act(L, k), 0]
                    d.ctrl[ai] = 40.0 * (ref - d.qpos[m.jnt_qposadr[jid]]) \
                                 - 2.0 * d.qvel[m.jnt_dofadr[jid]]
            mujoco.mj_step(m, d)
        for _ in range(int(t_settle_lie / dt)):
            for L in LEGS:
                for k, ref in (("rear", q_lie[L][0]), ("front", q_lie[L][1])):
                    ai, jid = act(L, k), m.actuator_trnid[act(L, k), 0]
                    d.ctrl[ai] = 40.0 * (ref - d.qpos[m.jnt_qposadr[jid]]) \
                                 - 2.0 * d.qvel[m.jnt_dofadr[jid]]
            mujoco.mj_step(m, d)
        z_lie = float(d.qpos[2])

    def foot_jac(L):
        leg = legs[L]
        leg.d.qpos[:] = d.qpos          # 私有 FK 数据同步当前机身位姿
        q1, q2 = d.qpos[leg.adr[0]], d.qpos[leg.adr[1]]
        f0 = leg.foot(q1, q2)
        J = np.zeros((2, 2))
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = 1e-4
            f1 = leg.foot(q1 + dq[0], q2 + dq[1])
            if f0 is None or f1 is None:
                return np.eye(2)
            J[:, i] = (f1[1:3] - f0[1:3]) / 1e-4
        return J

    mass, com, I = composite_inertia(m, d)
    feet = np.array([d.site_xpos[legs[L].site] for L in LEGS])
    srb = SRB(mass, com, I, feet, g=G)
    z_ref = args.z_target if args.z_target is not None else z_stand
    foot_z0 = np.array([d.site_xpos[legs[L].site][2] for L in LEGS])
    z_ground = float(foot_z0.mean())
    x_ref0 = np.array([0.0, z_ref, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], float)

    mpc = SRBMPC(N=args.horizon, dt=1.0 / args.mpc_hz,
                 q_pos=tuple(args.w_pos), q_att=tuple(args.w_att),
                 q_vel=tuple(args.w_vel), q_rate=tuple(args.w_rate),
                 r_force=args.w_force, mu=args.mu,
                 fz_min=args.fz_min, fz_max=args.fz_max,
                 mass=mass, g=G, n_feet=len(LEGS))
    mpc.build(srb, x_ref0)

    # ---- 读取真机单腿记录（leg_one.csv）里的摆动弧线 ----
    csv_swing = None
    if args.swing_curve == "csv":
        import csv as _csv
        fp = os.path.join(HERE, "leg_one.csv")
        rows = []
        with open(fp, newline="") as f:
            for row in _csv.DictReader(f):
                rows.append({k: float(v) for k, v in row.items()})
        sw = [r for r in rows if r["support"] < 0.5]
        if len(sw) > 4:
            y0c, y1c = sw[0]["y"], sw[-1]["y"]
            zz = [r["z"] for r in sw]
            zmin, zmax = min(zz), max(zz)
            uu = [i / (len(sw) - 1) for i in range(len(sw))]
            yy = [(r["y"] - y0c) / max(y1c - y0c, 1e-9) for r in sw]
            zr = [(r["z"] - zmin) / max(zmax - zmin, 1e-9) for r in sw]
            csv_swing = (np.array(uu), np.array(yy), np.array(zr))
            print(f"  摆动轨迹取自 leg_one.csv：{len(sw)} 点，"
                  f"单腿步长 {abs(y1c-y0c)*1000:.0f}mm，抬腿 {(zmax-zmin)*1000:.0f}mm")

    if args.gait == "walk":
        PHASE0 = PHASE_WALK
        T = 1.2 if args.cycle is None else args.cycle
        duty = 0.75 if args.duty is None else args.duty
    else:
        PHASE0 = PHASE_TROT
        T = 0.8 if args.cycle is None else args.cycle
        duty = 0.90 if args.duty is None else args.duty
    T_st = duty * T
    T_sw = (1.0 - duty) * T

    def phase_of(L, tt):
        return (tt / T + PHASE0[L]) % 1.0

    def stance_of(L, tt):
        return phase_of(L, tt) < duty

    print(f"{args.gait}: 周期 {T:.2f}s 支撑 {duty*100:.0f}% / 摆动 {T_sw*1000:.0f}ms  "
          f"抬腿 {args.lift*1000:.0f}mm  v_cmd={args.v_cmd} m/s")
    print(f"MPC: N={args.horizon} dt={1000/args.mpc_hz:.0f}ms  视野 "
          f"{args.horizon/args.mpc_hz:.2f}s  z_ref={z_ref:.4f}")

    floor_ids = [gi for gi in range(m.ngeom)
                 if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE]

    def ground_fz():
        tot, f6 = 0.0, np.zeros(6)
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 in floor_ids or c.geom2 in floor_ids:
                mujoco.mj_contactForce(m, d, ci, f6)
                tot += f6[0]
        return tot

    decim = max(1, int(round(1.0 / (args.mpc_hz * dt))))
    viewer = None
    renderer = cam = None
    frames = []
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)
    if args.gif:
        renderer = mujoco.Renderer(m, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = args.cam_azimuth
        cam.elevation = args.cam_elevation
        cam.distance = args.cam_distance
        cam.lookat[:] = [0.0, 0.0, args.cam_lookat_z]

    swing_dbg = {}
    # ---- 指令平滑状态（电机可执行化）----
    tau_prev = np.zeros(m.nu)
    blend_left = {L: 0 for L in LEGS}
    last_mode = {L: stance_of(L, 0.0) for L in LEGS}
    qref_f = {L: None for L in LEGS}
    qref_cmd = {L: None for L in LEGS}
    qref_prev = {L: None for L in LEGS}
    dqref_prev = {L: None for L in LEGS}
    max_dtau = max_dq = max_ddq = 0.0
    prev_stance = {L: stance_of(L, 0.0) for L in LEGS}
    v_trim, z_trim = 0.0, 0.0
    sway_tilt, sway_dy = 0.0, 0.0              # 慢积分：补 MPC 没有积分造成的稳态误差
    t_contact = {L: -1.0 for L in LEGS}     # 真正踩到地的时刻
    # 支撑脚滑动统计：世界系下足端每步位移（理想应≈0）
    slip_acc = {L: 0.0 for L in LEGS}
    slip_hist = []
    slip_cnt = {L: 0 for L in LEGS}
    step_disp = []                          # 每次落脚到离地的净位移（正=向前）
    prev_foot = {L: d.site_xpos[legs[L].site].copy() for L in LEGS}
    trail_maxlen = None if args.trail_keep else trail_len
    trail = {L: deque(maxlen=trail_maxlen) for L in LEGS}
    hip_local = {L: legs[L].hip - np.array([0.0, 0.0, z0]) for L in LEGS}
    trace = []
    closure_pairs = [("closure_002_a_site", "closure_002_b_site"),
                     ("closure_003_a_site", "closure_003_b_site"),
                     ("closure_003_003_a_site", "closure_003_003_b_site"),
                     ("closure_004_a_site", "closure_004_b_site")]
    closure_ids = [(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, a),
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, b))
                   for a, b in closure_pairs]
    max_closure = 0.0
    closure_max = [0.0] * len(closure_ids)
    td_foot = {L: None for L in LEGS}
    hold_y = {L: None for L in LEGS}       # 支撑脚"钉住"的目标位置（世界 y,z）
    prev_ct = {L: None for L in LEGS}      # 上一帧的足端 y,z（算足端速度）
    ct_first = {L: None for L in LEGS}     # 首次真实接触时的 y（用于量净滑移）
    last_contact = {L: False for L in LEGS}
    p0 = {L: None for L in LEGS}          # 离地点
    p1 = {L: None for L in LEGS}          # 落地点
    t_td = {L: -1.0 for L in LEGS}        # 落地后经过的时间
    f = np.zeros((len(LEGS), 2))
    f[:, 1] = mpc.fz_nom

    y0 = float(d.qpos[1])
    arrived_at = None
    n_steps = int(round(args.duration / dt))
    z_h, y_h, rp_h, x_h = [], [], [], []
    cmd_h, solve_ms, iters, n_bad = [], [], [], 0
    gz_h = []
    v_hist = []
    t_gait_end = 0.0
    t = 0.0
    fallen = False
    t_wall0 = time.perf_counter()

    for step in range(n_steps):
        w, xq, yq, zq = d.qpos[3:7]
        # 阶跃扰动（作用在机身上）
        d.xfrc_applied[:] = 0.0
        if args.push_start <= t < args.push_start + args.push_time:
            if args.push_y:
                d.xfrc_applied[base_bid, 1] = args.push_y
            if args.push_x:
                d.xfrc_applied[base_bid, 0] = args.push_x

        roll = np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq))
        pitch = np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1))

        # 起步序列：趴卧 -> 起身 -> 站定 0.5s -> 平滑加速 -> 行走
        def _smooth(x):
            x = float(np.clip(x, 0.0, 1.0))
            return x * x * (3.0 - 2.0 * x)

        t_hold = args.t_hold                  # 趴着不动
        t2 = t_hold + args.t_rise             # 站起来
        t3 = t2 + 0.5                         # 站定
        if t < t_hold:
            z_cmd = z_lie
        elif t < t2:
            z_cmd = z_lie + (z_ref - z_lie) * _smooth((t - t_hold) / max(args.t_rise, 1e-6))
        else:
            z_cmd = z_ref
        t_gait = max(0.0, t - t3)
        vr = float(np.clip(t_gait / max(args.t_accel, 1e-6), 0.0, 1.0))
        vr = vr * vr * (3.0 - 2.0 * vr)

        v_now = float(d.qvel[1])
        if t_gait > 0.0:
            v_trim = float(np.clip(v_trim + args.ki_v * (args.v_cmd - v_now) * dt,
                                   -0.10, 0.10))
            z_trim = float(np.clip(z_trim + args.ki_z * (z_ref - float(d.qpos[2])) * dt,
                                   -0.03, 0.03))
        # 到点自动减速停下
        if arrived_at is None and args.distance > 0 and t_gait > 0.5 \
                and abs(float(d.qpos[1]) - y0) >= args.distance:
            arrived_at = t
            print(f"  到达 {args.distance:.2f} m（t={t:.2f}s），开始减速")
        if arrived_at is not None:
            k_dec = max(0.0, 1.0 - (t - arrived_at) / 0.8)
            vr *= k_dec
            if t > arrived_at + 1.6:
                break
        v_eff = (args.v_cmd + v_trim) * vr
        # 力增益随“腿是否在动”调度：静止 0.92，走起来升到 1.25
        fg = args.force_gain_static + (args.force_gain - args.force_gain_static) * vr
        z_eff = z_cmd + z_trim

        # ---------- MPC：horizon 内的接触时序 ----------
        if step % decim == 0:
            sched = np.zeros((args.horizon, len(LEGS)), bool)
            for k in range(args.horizon):
                tk = t_gait + k / args.mpc_hz
                for i, L in enumerate(LEGS):
                    sched[k, i] = stance_of(L, tk)
            # 前几步用实测接触状态覆盖：腾空时绝不能假设脚下有支撑，
            # 否则 MPC 会一直"推空气"，把机身弹起来（实测腾空段地面反力=0）
            for k in range(min(args.contact_override, args.horizon)):
                for i, L in enumerate(LEGS):
                    zf = float(d.site_xpos[legs[L].site][2])
                    sched[k, i] = bool(zf <= z_ground + args.contact_tol
                                       and stance_of(L, t_gait))
            x0 = np.array([d.qpos[1], d.qpos[2], roll, pitch,
                           d.qvel[1], d.qvel[2], d.qvel[3], d.qvel[4]])
            xref = np.zeros((args.horizon + 1, 8))
            # 重心偏移：抬哪条腿，就把质心朝"对侧"挪开
            # 矩形站姿下抬一条腿，质心正好压在剩下的支撑三角形对角线上
            # （第 2 轮算过裕度 0.3mm），必须用参考把质心挪进三角形才有裕度。
            #   x 方向 -> 绕 y 轴倾（pitch 状态）；y 方向 -> 直接挪参考位置
            # 换腿瞬间目标会跳，先用一阶低通把 sway 目标抹平
            tilt_t, dy_t, nsw = 0.0, 0.0, 0
            for i, L in enumerate(LEGS):
                if not stance_of(L, t_gait):
                    # 注意：trot 是两条对角腿同时摆，必须"取平均"而不是"最后一条覆盖"，
                    # 否则对角线两条腿的贡献（±rx、±ry）会互相抵消不掉，
                    # 参考里凭空多出 6° 侧倾 + 4.7cm 纵向偏移（看起来像一直在滑）
                    rx, ry = float(mpc.r[i][0]), float(mpc.r[i][1])
                    tilt_t += -args.sway_gain * rx / max(z_eff, 1e-3)
                    dy_t += -args.sway_gain * ry
                    if args.sway > 0:
                        tilt_t += (-args.sway if L in ("FL", "RL") else args.sway)
                    nsw += 1
            if nsw:
                tilt_t /= nsw
                dy_t /= nsw
            alpha = min(1.0, dt / max(args.sway_tau, 1e-3))
            sway_tilt += alpha * (tilt_t - sway_tilt)
            sway_dy += alpha * (dy_t - sway_dy)
            for k in range(args.horizon + 1):
                tk = t_gait + k / args.mpc_hz
                tilt, dy = sway_tilt, sway_dy
                xref[k] = [d.qpos[1] + v_eff * (k + 1) / args.mpc_hz + dy,
                           z_eff, 0.0, tilt, v_eff, 0.0, 0.0, 0.0]
            t0 = time.perf_counter()
            u, info = mpc.solve(x0, x_ref=xref, sched=sched)
            solve_ms.append((time.perf_counter() - t0) * 1e3)
            iters.append(info["iters"])
            if not info.get("converged", True):
                n_bad += 1
            f_new = u.reshape(len(LEGS), 2)
            srb.set_feet(np.array([d.site_xpos[legs[L].site] for L in LEGS]))

        for L in LEGS:
            hip_now(L)


        # ---------- 相位推进 + 落地/离地事件 ----------
        for i, L in enumerate(LEGS):
            st = stance_of(L, t_gait)
            if prev_stance[L] and not st:            # 离地
                hold_y[L] = None
                if td_foot[L] is not None:
                    slip_hist.append(slip_acc[L])
                    if ct_first[L] is not None:
                        step_disp.append(float(d.site_xpos[legs[L].site][1]
                                               - ct_first[L]))
                        ct_first[L] = None
                    td_foot[L] = None
                slip_acc[L] = 0.0
                slip_cnt[L] = 0
                p0[L] = d.site_xpos[legs[L].site].copy()
                v = float(d.qvel[1])
                v_ref = v + args.raibert_cmd * (v_eff - v)
                p1[L] = np.array([hip_now(L)[0],
                                  hip_now(L)[1] + v_ref * T_st * 0.5
                                  + args.k_raibert * (v - v_eff),
                                  z_ground])
                t_td[L] = -1.0
            elif (not prev_stance[L]) and st:        # 落地
                t_td[L] = 0.0
                td_foot[L] = d.site_xpos[legs[L].site].copy()
                hold_y[L] = np.array(td_foot[L][1:3])
                prev_ct[L] = np.array(td_foot[L][1:3])
            if t_td[L] >= 0:
                t_td[L] += dt
            prev_stance[L] = st

        # ---------- 出力 ----------
        for i, L in enumerate(LEGS):
            qref_cmd[L] = None
            st = stance_of(L, t_gait)
            zf = float(d.site_xpos[legs[L].site][2])
            gate = float(np.clip((z_ground + args.contact_tol - zf)
                                 / max(args.contact_tol, 1e-6), 0.0, 1.0))
            contact = gate > 0.0

            # 真实落地时刻 = 进入支撑相后第一次判定为接触（不是相位切换时刻）
            if contact and not last_contact[L]:
                ct_first[L] = float(d.site_xpos[legs[L].site][1])
            if hold_y[L] is not None:
                prev_ct[L] = np.array(d.site_xpos[legs[L].site][1:3])
            if st and contact and not last_contact[L]:
                t_contact[L] = t
            if not st:
                t_contact[L] = -1.0
            last_contact[L] = bool(st and contact)

            if st and contact:
                age = (t - t_contact[L]) if t_contact[L] >= 0 else 0.0
                blend = 1.0 if args.land_ramp <= 0 else min(1.0, age / args.land_ramp)
                blend *= gate
                ff = f_new[i] * blend
                # 水平"钉住"：支撑脚被拖着滑 ~19mm/步，就是脚上没有真正的约束。
                # 在世界 y 方向加一个 PD（只修水平，不碰竖直，免得和地面弹簧打架），
                # 修正量限制在摩擦锥的一半以内。
                if args.kp_hold > 0 and hold_y[L] is not None:
                    # 足端阻抗：钉住落地点（y-z），MPC 的力只做前馈
                    p_now = np.array(d.site_xpos[legs[L].site][1:3])
                    v_foot = (p_now - prev_ct[L]) / max(dt, 1e-6)
                    ff = np.array(ff) + args.kp_hold * (hold_y[L] - p_now) \
                        - args.kd_hold * v_foot
                J = foot_jac(L)
                tau = J.T @ ff
                for j, k in enumerate(("rear", "front")):
                    val = -tau[j] * fg
                    d.ctrl[act(L, k)] = float(np.clip(val, -args.tau_max, args.tau_max))
                swing_dbg.pop(L, None)
            else:
                if (not st) and p0[L] is None:   # 启动瞬间就处在摆动相
                    p0[L] = d.site_xpos[legs[L].site].copy()
                    v = float(d.qvel[1])
                    hp = hip_now(L)
                    p1[L] = np.array([hp[0], hp[1]
                                      + (v + args.raibert_cmd * (args.v_cmd - v)) * T_st * 0.5
                                      + args.k_raibert * (v - v_eff), z_ground])
                if st:
                    # 相位已进支撑相但脚还在空中：压向落点，绝不施力
                    p = (np.array(p1[L]) if p1[L] is not None
                         else d.site_xpos[legs[L].site].copy())
                    p[2] = z_ground - args.push_down
                    u_ph = 1.0
                else:
                    u_ph = (phase_of(L, t_gait) - duty) / (1.0 - duty)
                    u_ph = min(max(u_ph, 0.0), 1.0)
                    # 时间参数：五次 smoothestep，保证首末速度/加速度为 0
                    s5 = 10 * u_ph ** 3 - 15 * u_ph ** 4 + 6 * u_ph ** 5
                    a, b = np.array(p0[L], float), np.array(p1[L], float)
                    if args.swing_curve == "csv" and csv_swing is not None:
                        uu, yy, zz = csv_swing
                        yr = float(np.interp(u_ph, uu, yy))
                        zr = float(np.interp(u_ph, uu, zz))
                        p = np.array([a[0], a[1] + (b[1] - a[1]) * yr,
                                      z_ground + args.lift * zr])
                    elif args.swing_curve == "bezier":
                        # 三次贝塞尔（顶点 = 抬腿高度）：
                        #   水平控制点放在 1/3、2/3 处 -> 水平近似匀速，不会甩
                        #   竖直控制点抬到 4/3·lift   -> 曲线顶点 = 3/4·hc = lift
                        hc = args.lift * 4.0 / 3.0
                        P0 = np.array([a[0], a[1], a[2]])
                        P3 = np.array([b[0], b[1], z_ground])
                        P1 = np.array([a[0], a[1] + (b[1] - a[1]) * 0.3333,
                                       z_ground + hc])
                        P2 = np.array([b[0], b[1] - (b[1] - a[1]) * 0.3333,
                                       z_ground + hc])
                        t1 = 1.0 - s5
                        p = (t1 ** 3) * P0 + 3 * (t1 ** 2) * s5 * P1 \
                            + 3 * t1 * (s5 ** 2) * P2 + (s5 ** 3) * P3
                    else:
                        p = a + (b - a) * s5
                        p[2] = (1 - s5) * a[2] + s5 * z_ground \
                            + args.lift * np.sin(np.pi * u_ph) ** 2
                # 先往后兜：只有前半段，u=0.25 处最大，u=0.5 回到 0
                if args.cock > 0 and u_ph < 0.5:
                    # 后兜是"朝行进反方向先兜一下"，倒退时要镜像
                    sgn = 1.0 if (args.v_cmd + v_trim) >= 0 else -1.0
                    p = np.array(p, float)
                    p[1] -= sgn * args.cock * np.sin(2.0 * np.pi * u_ph)
                # 收腿：中段把足端朝髋正下方收 tuck（4u(1-u) 是 0→1→0 的钟形）
                if args.tuck > 0:
                    bell = 4.0 * u_ph * (1.0 - u_ph)
                    p = np.array(p, float)
                    p[1] += (hip_now(L)[1] - p[1]) * args.tuck * bell / 0.05
                swing_dbg[L] = (float(p[1]), float(p[2]), float(u_ph))
                hip = legs[L].hip
                legs[L].d.qpos[:] = d.qpos   # 同步当前机身位姿再解 IK
                qref_raw = np.array(legs[L].ik(
                    np.array([p[1] - hip[1], p[2] - hip[2]]), q_stand[L]), float)
                if args.ref_tau > 0:
                    if qref_f[L] is None:
                        qref_f[L] = qref_raw.copy()
                    else:
                        qref_f[L] += (qref_raw - qref_f[L]) * dt / (args.ref_tau + dt)
                    qref = qref_f[L]
                else:
                    qref = qref_raw
                qref_cmd[L] = qref.copy()
                for j, k in enumerate(("rear", "front")):
                    jid = act(L, k)
                    qq = d.qpos[m.jnt_qposadr[m.actuator_trnid[jid, 0]]]
                    dq = d.qvel[m.jnt_dofadr[m.actuator_trnid[jid, 0]]]
                    d.ctrl[jid] = float(np.clip(
                        args.kp_swing * (qref[j] - qq) - args.kd_swing * dq,
                        -args.tau_max, args.tau_max))

        # ---------- 指令平滑：ref 低通 + 模式 crossfade + tau slew ----------
        dtau_step = args.tau_slew * dt * 1000.0 if args.tau_slew > 0 else 1e9
        blend_steps = max(1, int(round(args.blend_ms / (dt * 1000.0))))
        for i, L in enumerate(LEGS):
            st = stance_of(L, t_gait)
            if st != last_mode[L]:
                blend_left[L] = blend_steps
            last_mode[L] = st
            for j, k in enumerate(("rear", "front")):
                ai = act(L, k)
                target = float(d.ctrl[ai])
                prev = float(tau_prev[ai])
                if blend_left[L] > 0:
                    w = (blend_steps - blend_left[L] + 1) / blend_steps
                    val = prev + (target - prev) * w
                    blend_left[L] -= 1
                else:
                    val = target
                if args.tau_slew > 0:
                    val = min(max(val, prev - dtau_step), prev + dtau_step)
                d.ctrl[ai] = float(val)
                max_dtau = max(max_dtau, abs(val - prev) / (dt * 1000.0))
                tau_prev[ai] = float(val)
            if qref_cmd[L] is None:
                qref_prev[L] = None
                dqref_prev[L] = None
            else:
                q = np.asarray(qref_cmd[L], float)
                if qref_prev[L] is not None:
                    dq = (q - qref_prev[L]) / dt
                    max_dq = max(max_dq, float(np.max(np.abs(q - qref_prev[L]))) / (dt * 1000.0))
                    if dqref_prev[L] is not None:
                        max_ddq = max(max_ddq, float(np.max(np.abs(dq - dqref_prev[L]))) / (dt * 1000.0))
                    dqref_prev[L] = dq
                qref_prev[L] = q.copy()

        for L in LEGS:
            fp = d.site_xpos[legs[L].site]
            zf = float(fp[2])
            in_ct = zf <= z_ground + args.contact_tol * 0.5
            if stance_of(L, t_gait) and in_ct and td_foot[L] is not None:
                slip_acc[L] += float(np.linalg.norm(fp - prev_foot[L]))
                slip_cnt[L] += 1
            prev_foot[L] = fp.copy()

        mujoco.mj_step(m, d)
        gap_now = 0.0
        if closure_ids:
            for pi, (a, b) in enumerate(closure_ids):
                g = float(np.linalg.norm(d.site_xpos[a] - d.site_xpos[b]))
                closure_max[pi] = max(closure_max[pi], g)
                gap_now = max(gap_now, g)
            max_closure = max(max_closure, gap_now)
        if args.trace_csv and step % 4 == 0:
            L = args.trace_leg
            R = d.xmat[base_bid].reshape(3, 3)
            hip_w = np.array(d.qpos[0:3], float) + R @ hip_local[L]
            foot_w = d.site_xpos[legs[L].site].copy()
            rel = R.T @ (foot_w - hip_w)
            st_all = [1.0 if stance_of(K, t_gait) else 0.0 for K in LEGS]
            trace.append([t, t_gait, phase_of(L, t_gait), 1.0 if stance_of(L, t_gait) else 0.0,
                          foot_w[0], foot_w[1], foot_w[2], hip_w[0], hip_w[1], hip_w[2],
                          rel[1], rel[2], d.qpos[1], d.qpos[2], roll, pitch] + st_all)
        if args.trails and step % trail_stride == 0:
            L = args.trail_leg
            trail[L].append(d.site_xpos[legs[L].site].copy())
        z_h.append(float(d.qpos[2]))
        y_h.append(float(d.qpos[1]))
        x_h.append(float(d.qpos[0]))
        rp_h.append((float(roll), float(pitch)))
        cmd_h.append(float(f_new[:, 1].sum()))
        gz_h.append(ground_fz())
        if stance_of("FL", t_gait):        # 只在步态阶段统计
            v_hist.append(float(d.qvel[1]))
            t_gait_end = max(t_gait_end, t_gait)
        t += dt

        if renderer is not None and step % gif_stride == 0 and t >= args.gif_start:
            cam.lookat[:] = [d.qpos[0], d.qpos[1], args.cam_lookat_z]   # 相机跟随机身
            renderer.update_scene(d, camera=cam)
            if args.trails:
                draw_trails(renderer.scene, trail[args.trail_leg], clear=False, limit=600)
            frames.append(renderer.render().copy())
        if viewer is not None and step % view_stride == 0:
            if args.view_follow:
                viewer.cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.15]
            if args.trails:
                draw_trails(viewer.user_scn, trail[args.trail_leg], clear=True)
            viewer.sync()
            if not viewer.is_running():
                break
        if (d.qpos[2] < 0.15) or abs(roll) > np.radians(60) or abs(pitch) > np.radians(60):
            fallen = True
            print(f"  !! 翻倒 t={t:.2f}s z={d.qpos[2]:.3f} roll={np.degrees(roll):.0f}°")
            break
        if args.verbose and step % 5 == 0:
            for L in LEGS:
                if not stance_of(L, t_gait):
                    hp = hip_now(L)
                    fp = d.site_xpos[legs[L].site]
                    ext = float(np.linalg.norm(fp[1:3] - hp[1:3]))
                    u = (phase_of(L, t_gait) - duty) / (1.0 - duty)
                    q1 = d.qpos[legs[L].adr[0]]; q2 = d.qpos[legs[L].adr[1]]
                    print(f"      SW {L} u={u:4.2f} 伸腿长度={ext*1000:5.1f}mm "
                          f"足端z={fp[2]*1000:5.1f} q1-q2={np.degrees(q1-q2):+6.1f}°")
        if args.verbose and step % 10 == 0:
            L0 = "FL"
            print(f"    t={t:5.2f} FL{'S' if stance_of(L0,t_gait) else 'w'} "
                  f"y={d.site_xpos[legs[L0].site][1]*1000:+7.1f}mm "
                  f"z={d.site_xpos[legs[L0].site][2]*1000:+6.1f}mm "
                  f"body_y={d.qpos[1]*1000:+7.1f}")
        if args.verbose and step % 25 == 0:
            print(f"  t={t:5.2f} v={d.qvel[1]:+.2f} vz={d.qvel[2]:+.2f} "
                  f"roll={np.degrees(roll):+5.1f} pitch={np.degrees(pitch):+5.1f} "
                  f"it={iters[-1] if iters else 0} " +
                  " ".join(f"{L}:{'S' if stance_of(L,t) else 'w'}"
                           f"({d.site_xpos[legs[L].site][1]:+.2f},"
                           f"{d.site_xpos[legs[L].site][2]:.3f})" for L in LEGS) +
                  f" fy={np.round(f_new[:,0],1)} fz={np.round(f_new[:,1],1)}" +
                  " | " + " ".join(f"{L}->({v[0]:+.2f},{v[1]:.3f})u={v[2]:.2f}"
                                    for L, v in swing_dbg.items()))
        if step % int(round(0.5 / dt)) == 0:
            print(f"  t={t:5.2f}s y={d.qpos[1]:+.3f} z={d.qpos[2]:.3f} "
                  f"v={d.qvel[1]:+.2f} roll={np.degrees(roll):+5.1f}° "
                  f"pitch={np.degrees(pitch):+5.1f}° "
                  f"ΣFz={f_new[:,1].sum():5.1f}/实测{ground_fz():5.1f}  闭链={gap_now*1000:5.2f}mm")

    z = np.array(z_h); y = np.array(y_h); rp = np.array(rp_h)
    n_tail = min(len(z), int(2.0 / dt))
    print("\n=== 结果 ===")
    print(f"位移 {y[-1]-y[0]:+.3f} m（负=朝车头方向）   "
          f"平均速度 {(y[-1]-y[0])/max(t,1e-6):+.3f} m/s")
    print(f"高度 {z.min():.3f}~{z.max():.3f} m（末段均值 {z[-n_tail:].mean():.3f}，"
          f"目标 {z_ref:.3f}）")
    z_tail, rp_tail = z[-n_tail:], rp[-n_tail:]
    print(f"末段 2s：高度峰峰 {(z_tail.max()-z_tail.min())*1000:.1f} mm，"
          f"roll RMS {np.degrees(np.sqrt(np.mean(rp_tail[:,0]**2))):.1f}°，"
          f"pitch RMS {np.degrees(np.sqrt(np.mean(rp_tail[:,1]**2))):.1f}°")
    if args.push_x or args.push_y:
        xa = np.array(x_h); ya = np.array(y_h)
        print(f"扰动：push_x={args.push_x:+g} N  push_y={args.push_y:+g} N，"
              f"持续 {args.push_time}s")
        print(f"  横向偏移 max {np.abs(xa-xa[0]).max()*1000:.1f} mm，"
              f"残余 {(xa[-1]-xa[0])*1000:+.1f} mm；"
              f"纵向：扰动前后速度 {np.abs(np.mean(np.diff(ya[int(0.5/dt):int(args.push_start/dt)]))/dt):.2f}"
              f" -> {np.abs(np.mean(np.diff(ya[-int(0.5/dt):]))/dt):.2f} m/s")
    print(f"姿态 |roll|max {np.degrees(np.abs(rp[:,0]).max()):.1f}°  "
          f"|pitch|max {np.degrees(np.abs(rp[:,1]).max()):.1f}°")
    print(f"闭链最大间隙 {max_closure*1000:.3f} mm  "
          f"（各腿 {', '.join(f'{x*1000:.1f}' for x in closure_max)} mm）")
    print(f"QP 平均 {np.mean(solve_ms):.2f} ms，{np.mean(iters):.1f} 次迭代，"
          f"未收敛 {n_bad}/{len(iters)}")
    print(f"指令平滑：max|Δτ|/ms {max_dtau:.4f} N·m/ms   "
          f"max|Δq|/ms {max_dq:.5f} rad/ms   max|Δdq|/ms {max_ddq:.5f} (rad/s)/ms")
    print(f"            tau_slew={args.tau_slew:g} N·m/ms  blend={args.blend_ms:g} ms  "
          f"ref_tau={args.ref_tau*1000:g} ms")
    gz = np.array(gz_h)
    fly = float(np.mean(gz < 5.0)) if len(gz) else 0.0
    print(f"地面反力：均值 {gz.mean():.1f} N，腾空占比 {fly*100:.1f}%"
          f"（指令均值 {np.mean(cmd_h):.1f} N）")
    if t_gait_end > 0:
        vv = np.array(v_hist)
        # 车头朝 -y：前进 v<0，"倒退"是 v>+0.02。
        back = float(np.mean(vv > 0.02)) if len(vv) else 0.0
        print(f"纵向：迈步中倒退时间占比 {back*100:.1f}%（v>+0.02 m/s），"
              f"速度 {vv.mean():+.3f} m/s")
    if step_disp:
        sd = np.array(step_disp) * 1000
        jit = np.array(slip_hist) / np.maximum(np.array(
            [1] * len(slip_hist)), 1) if False else None
        print(f"支撑脚：整步净滑移 {sd.mean():+.1f} mm/步"
              f"（最大 {np.abs(sd).max():.1f}，正=朝前进方向滑）")

    print(f"实时率 {(time.perf_counter()-t_wall0)/max(t,1e-6):.2f}×")
    print("判定：", "翻倒 ❌" if fallen else "未翻倒 ✅")
    if frames:
        from PIL import Image
        import os as _os
        _d = _os.path.dirname(_os.path.abspath(args.gif))
        _os.makedirs(_d, exist_ok=True)
        imgs = [Image.fromarray(fr) for fr in frames]
        duration_ms = max(1, int(round(1000.0 / (max(args.gif_fps, 1.0) * max(args.gif_speed, 1e-6)))))
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:],
                     duration=duration_ms, loop=0)
        print(f"GIF: {args.gif}（{len(imgs)} 帧，{args.gif_fps*args.gif_speed:.0f} fps，"
              f"{duration_ms} ms/帧）")

    if args.trace_csv and trace:
        np.savetxt(args.trace_csv, np.array(trace), delimiter=",",
                   header="t,t_gait,phase,stance,foot_x,foot_y,foot_z,hip_x,hip_y,hip_z,bfy,bfz,body_y,body_z,roll,pitch,st_FL,st_FR,st_RL,st_RR",
                   comments="")
        print(f"TRACE: {args.trace_csv}（{len(trace)} 点，{args.trace_leg}）")

    # 这个环境的 Mesa/llvmpipe 在 viewer 退出时偶尔会在 GLFW teardown 里 139；
    # 结果/GIF 都已落盘，直接 os._exit(0) 绕开解释器和 GL 上下文的析构。
    if viewer is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
