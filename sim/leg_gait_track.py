#!/usr/bin/env python3
"""leg_gait_track.py —— 让整机模型里的一条腿**精确**走 leg_one 的足端轨迹

和前面两个脚本的区别：
  leg_gait_wholebody.py  只给关节发"轨迹形状"，足端位置是近似的
  leg_gait_calib.py      用大腿角做映射，足端还差 ~100 mm
  这个脚本               直接对**足端位置**做逆解：给定期望的 (y,z)，
                         用模型自己的正运动学 + 五连杆圆交点，Newton 迭代求两个关节角
                         -> 足端严格落在 leg_one 画的轨迹上（残差 < 1 mm）

轨迹来源：sim/leg_one 导出的 CSV（支撑相直线 + 摆动相五次多项式，和图片里那条虚线一致）

用法：
    python3 leg_gait_track.py --leg FL --view --speed 0.3
    python3 leg_gait_track.py --leg FL --check          # 只算残差，不开窗
"""
import argparse
import csv
import os
import subprocess
import tempfile
from collections import deque

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "models", "generated_robot-mjcf_realModel", "robot_floor.xml")
R1, R2 = 0.2608, 0.2603   # 两条小腿（膝 -> 闭链点）的实测长度
TRAIL_N = 400


def gait_rows(hz=300, v_base=0.0, step_height=0.08):
    exe = os.path.join(HERE, "leg_one")
    path = os.path.join(tempfile.gettempdir(), "leg_track.csv")
    cmd = [exe, "--csv", path, "--hz", str(hz), "--cycles", "1"]
    if v_base > 0:
        cmd += ["--v-base", str(v_base)]
    cmd += ["--step-height", str(step_height)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def build(leg, base_z, stand, trail=True):
    src = open(MODEL, encoding="utf-8").read()
    src = src.replace('<freejoint name="stackforce_free_root_0"/>', "")
    src = src.replace('<body name="base_link" pos="0 0 0">',
                      f'<body name="base_link" pos="0 0 {base_z}">', 1)
    import re
    src = re.sub(r'<joint name="([^"]*)" type="hinge"',
                 lambda m: f'<joint name="{m.group(1)}" type="hinge" damping="0.4"', src)
    j1 = f"{leg}_thigh_rear_joint"
    j2 = f"{leg}_thigh_front_joint"
    for jn in (j1, j2):
        src = re.sub(rf'(<joint name="{jn}"[^>]*)actuatorfrcrange="-?[0-9.]+ -?[0-9.]+"',
                     r'\1actuatorfrcrange="-60 60"', src)
    acts = (f'  <actuator>\n'
            f'    <position name="act1" joint="{j1}" kp="40" kv="2" forcerange="-60 60"/>\n'
            f'    <position name="act2" joint="{j2}" kp="40" kv="2" forcerange="-60 60"/>\n'
            f'  </actuator>\n')
    src = re.sub(r'<key name="home" qpos="[^"]*"/>',
                 '<key name="home" qpos="' + ' '.join(['0'] * 16) + '"/>', src)
    if stand:
        plate_z = base_z - 0.095
        post_h = max(plate_z - 0.02, 0.02)
        src = src.replace('<worldbody>', (
            f'<worldbody>\n'
            f'    <geom name="stand_post" type="cylinder" size="0.045 {post_h/2:.4f}" '
            f'pos="0 0 {post_h/2:.4f}" rgba="0.35 0.40 0.46 1" contype="0" conaffinity="0"/>\n'
            f'    <geom name="stand_plate" type="box" size="0.13 0.19 0.012" '
            f'pos="0 0 {plate_z:.4f}" rgba="0.45 0.50 0.56 1" contype="0" conaffinity="0"/>\n'), 1)
    if trail:
        balls = "\n".join(
            f'    <geom name="trail{i}" type="sphere" size="0.004" pos="0 -5 0" '
            f'rgba="0.15 0.75 0.85 1" contype="0" conaffinity="0"/>' for i in range(TRAIL_N))
        src = src.replace('<worldbody>', '<worldbody>\n' + balls, 1)
    src = src.replace("</mujoco>", acts + "</mujoco>")
    out = os.path.join(os.path.dirname(MODEL), "_leg_gait_track.xml")
    open(out, "w", encoding="utf-8").write(src)
    return out, j1, j2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="FL", choices=["FL", "FR", "RL", "RR"])
    ap.add_argument("--base-z", type=float, default=0.274, help="机身高度：0.274 时支撑相足端正好踩地")
    ap.add_argument("--stand", action="store_true")
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--amp", type=float, default=0.15, help="步态幅度（0.15 = 15%%，和真机默认一致）")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--check", action="store_true", help="只算残差")
    ap.add_argument("--kinematic", action="store_true", help="纯运动学播放（不靠 PD 跟踪）")
    ap.add_argument("--reverse", action="store_true", help="反转步态方向（前进/后退互换）")
    ap.add_argument("--v-base", type=float, default=0.0,
                    help="机身速度 m/s：动态算落点 S=v·T_stance（0=用名义步长 0.14 m）")
    ap.add_argument("--delay", type=float, default=3.0,
                    help="打开窗口后先静止多少秒再开始运动（默认 3 s）")
    ap.add_argument("--prepose-phase", type=float, default=0.70,
                    help="预备姿态对应的轨迹相位（默认 0.70 = 摆动相抬起、略靠前）")
    ap.add_argument("--prepose-time", type=float, default=2.0,
                    help="从当前姿态移动到预备姿态用多少秒（默认 2 s）")
    ap.add_argument("--tuck-z", type=float, default=-0.20,
                    help="收腿姿态：足端相对髋的高度（>-0.17 会抖）")
    ap.add_argument("--land-time", type=float, default=2.0,
                    help="从收腿姿态放到落地姿态用多少秒（默认 2 s）")
    ap.add_argument("--reach-time", type=float, default=1.5,
                    help="从落地姿态向前上方伸推到位用多少秒")
    ap.add_argument("--reach-z", type=float, default=-0.254,
                    help="伸推目标的足端高度（相对髋，默认 -0.254 = 离地 2 cm）")
    ap.add_argument("--rotate-sign", type=int, default=-1,
                    help="旋转方向：-1 = 顺时针（和真机一致），+1 = 逆时针")
    ap.add_argument("--step-height", type=float, default=0.08,
                    help="抬脚高度（和真机 --step-height 一致）")
    ap.add_argument("--rotate-deg", type=float, default=270.0,
                    help="把整个 D 形轨迹在平面内旋转（和真机一致，默认 270）")
    ap.add_argument("--pretuck-scale", type=float, default=1.15,
                    help="收腿幅度倍数（相对 config/pretuck.txt 的实测姿态）")
    ap.add_argument("--home-time", type=float, default=3.0, help="回 home 用时")
    ap.add_argument("--gif", default="", help="渲染成 GIF（给路径）")
    ap.add_argument("--duration", type=float, default=0.0, help="仿真总时长（秒，0=不限）")
    ap.add_argument("--pre-tuck-time", type=float, default=0.6, help="收腿用时")
    ap.add_argument("--forward-time", type=float, default=0.8, help="前伸用时")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="到位后保持多少秒再开始步态（默认 1 s）")
    args = ap.parse_args()

    rows = gait_rows(v_base=args.v_base, step_height=args.step_height)
    ph = np.array([r["phase"] for r in rows])
    ty = np.array([r["y"] for r in rows])
    tz = np.array([r["z"] for r in rows])
    if args.reverse:          # 前后镜像：支撑相变成向前、摆动相向后
        ty = -ty

    path, j1, j2 = build(args.leg, args.base_z, args.stand)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    jid1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j1)
    jid2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j2)
    adr1, adr2 = m.jnt_qposadr[jid1], m.jnt_qposadr[jid2]

    def knee_body(jid):
        b = m.jnt_bodyid[jid]
        return [i for i in range(m.nbody) if m.body_parentid[i] == b][0]

    kb1, kb2 = knee_body(jid1), knee_body(jid2)
    mujoco.mj_forward(m, d)
    hip = 0.5 * (d.xanchor[jid1] + d.xanchor[jid2])

    # ---- 正运动学：给定两个大腿角，返回足端 (y,z)（圆-圆交点，取下方那个）----
    def fk_candidates(q1, q2):
        """三维两圆交点：两条小腿（膝为球心、R 为半径）的交线，取上下两个点"""
        d.qpos[adr1], d.qpos[adr2] = q1, q2
        mujoco.mj_kinematics(m, d)
        k1 = d.xpos[kb1] - hip
        k2 = d.xpos[kb2] - hip
        dv = k2 - k1
        dist = np.linalg.norm(dv)
        if dist < 1e-9 or dist > R1 + R2:
            return []
        u = dv / dist
        a = (R1 * R1 - R2 * R2 + dist * dist) / (2 * dist)
        h2 = R1 * R1 - a * a
        if h2 < 0:
            return []
        h = np.sqrt(h2)
        c = k1 + a * u
        e = np.array([0.0, 0.0, 1.0])
        e = e - np.dot(e, u) * u
        n = np.linalg.norm(e)
        if n < 1e-6:
            e = np.array([0.0, 1.0, 0.0])
            e = e - np.dot(e, u) * u
            n = np.linalg.norm(e)
        e /= n
        return [c + h * e, c - h * e]

    branch = {"pick": None}

    def foot_of(q1, q2):
        cands = fk_candidates(q1, q2)
        if not cands:
            return None
        if branch["pick"] is None:
            branch["pick"] = int(np.argmin([c[2] for c in cands]))  # 取更靠下的（脚那侧）
        return cands[branch["pick"]]

    # ---- Newton 逆解：求 (q1,q2) 使足端到达 (y,z) ----
    def ik(target, q0, iters=40):
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            f = foot_of(q[0], q[1])
            if f is None:
                break
            res = f[1:3] - target
            if np.linalg.norm(res) < 1e-6:
                break
            eps = 1e-4
            f1 = foot_of(q[0] + eps, q[1])
            f2 = foot_of(q[0], q[1] + eps)
            if f1 is None or f2 is None:
                break
            J = np.column_stack(((f1[1:3] - f[1:3]) / eps, (f2[1:3] - f[1:3]) / eps))
            try:
                dq = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                break
            q += np.clip(dq, -0.3, 0.3)
        return q

    # 足端闭链点（离髋最近的那个 site）
    foot_sites = [i for i in range(m.nsite)
                  if "closure" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "")]
    foot_sites.sort(key=lambda i: np.linalg.norm(d.site_xpos[i] - hip))
    foot_site = foot_sites[0]

    # ---- 先确定分支：用 q=0 的构型 ----
    foot_of(0.0, 0.0)

    # ---- 与真机一致的平面内旋转（绕支撑线中点 (0, kStandZ)）----
    rot = args.rotate_sign * args.rotate_deg * np.pi / 180.0
    cr, sr = np.cos(rot), np.sin(rot)
    KSTAND = -0.274
    dy0 = ty.copy()
    dz0 = tz.copy() - KSTAND
    ty = cr * dy0 - sr * dz0
    tz = KSTAND + (sr * dy0 + cr * dz0)

    # ---- 对整个周期做逆解（用上一帧做初值，保证连续）----
    q = np.array([0.0, 0.0])
    Q = np.zeros((len(rows), 2))
    errs = []
    for i in range(len(rows)):
        tgt = np.array([ty[i], tz[i]])
        q = ik(tgt, q)
        Q[i] = q
        f = foot_of(q[0], q[1])
        errs.append(np.linalg.norm(f[1:3] - tgt) if f is not None else np.nan)
    errs = np.array(errs)
    print(f"轨迹 {len(rows)} 帧，逆解残差：最大 {np.nanmax(errs)*1000:.2f} mm，"
          f"平均 {np.nanmean(errs)*1000:.2f} mm")

    # ---- 幅度缩放：和真机完全相同的规则 ----
    # 真机: theta_cmd = theta_stand + amp*(theta_traj - theta_stand)
    # 这里在关节角空间做同样的缩放（绕相位 0.30 的姿态）
    idx_stand = int(0.30 * len(rows)) % len(rows)
    q_stand = Q[idx_stand].copy()
    Q = q_stand + args.amp * (Q - q_stand)
    # 用缩放后的关节角反算足端，后续校验/轨迹线都用真实足端
    for i in range(len(rows)):
        f = foot_of(Q[i, 0], Q[i, 1])
        if f is not None:
            ty[i], tz[i] = f[1], f[2]
    print(f"幅度 {args.amp*100:.0f}%：q1 {np.degrees(Q[:,0]).min():+.1f}..{np.degrees(Q[:,0]).max():+.1f}°  "
          f"q2 {np.degrees(Q[:,1]).min():+.1f}..{np.degrees(Q[:,1]).max():+.1f}°")
    print(f"q(相位0) = ({np.degrees(Q[0][0]):+.1f}°, {np.degrees(Q[0][1]):+.1f}°)")
    print(f"关节角范围：q1 {np.degrees(Q[:,0]).min():+.1f}..{np.degrees(Q[:,0]).max():+.1f}°  "
          f"q2 {np.degrees(Q[:,1]).min():+.1f}..{np.degrees(Q[:,1]).max():+.1f}°")

    # ---- 纯运动学播放需要的：小腿关节角 ----
    calf_j1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{args.leg}_calf_rear_joint")
    calf_j2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{args.leg}_calf_front_joint")
    ca1, ca2 = m.jnt_qposadr[calf_j1], m.jnt_qposadr[calf_j2]

    def ang(v):  # y-z 平面方向角
        return np.arctan2(v[2], v[1])

    d.qpos[adr1] = d.qpos[adr2] = 0.0
    d.qpos[ca1] = d.qpos[ca2] = 0.0
    mujoco.mj_forward(m, d)
    h0_th1 = ang(d.xpos[kb1] - hip)
    h0_th2 = ang(d.xpos[kb2] - hip)
    h0_ca1 = ang(d.site_xpos[foot_site] - d.xpos[kb1])
    h0_ca2 = ang(d.site_xpos[foot_site] - d.xpos[kb2])

    def wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def leg_qpos(q1, q2):
        """给定两个大腿角，返回 4 个关节角，使闭链点精确落在轨迹上"""
        d.qpos[adr1], d.qpos[adr2] = q1, q2
        mujoco.mj_kinematics(m, d)
        c = foot_of(q1, q2)
        if c is None:
            return None
        k1 = d.xpos[kb1] - hip
        k2 = d.xpos[kb2] - hip
        cw1 = ang(np.array([0, c[1] - k1[1], c[2] - k1[2]]))
        cw2 = ang(np.array([0, c[1] - k2[1], c[2] - k2[2]]))
        # 小腿世界角 = 零位小腿角 + 大腿转角 + 小腿关节角
        return (q1, q2, wrap(cw1 - h0_ca1 - q1), wrap(cw2 - h0_ca2 - q2))

    QK = [leg_qpos(Q[i, 0], Q[i, 1]) for i in range(len(Q))]

    def theta_to_foot(t1_deg, t2_deg):
        """真机的关节角(deg) -> 足端坐标(y,z)，基于理想五连杆 L1=0.135 L2=0.260"""
        L1, L2 = 0.135, 0.260
        t1, t2 = np.radians(t1_deg), np.radians(t2_deg)
        a = 0.5 * (t2 - t1)
        eta = 0.5 * (t1 + t2)
        r = L1 * np.cos(a) + np.sqrt(max(L2 * L2 - (L1 * np.sin(a)) ** 2, 0.0))
        return np.array([r * np.cos(eta), r * np.sin(eta)])

    def load_pose(path, default):
        try:
            vals = [float(x) for x in open(path).read().split()[:2]]
            return np.array(vals)
        except Exception:
            return np.array(default)

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    th_home = load_pose(os.path.join(repo, "config", "home.txt"), [-25.5, -162.6])
    th_pre = load_pose(os.path.join(repo, "config", "pretuck.txt"), [-50.3, -188.3])
    p_home = theta_to_foot(*th_home)
    p_pre_raw = theta_to_foot(*th_pre)
    p_pre = p_home + args.pretuck_scale * (p_pre_raw - p_home)

    q0 = np.zeros(2)
    q_home = ik(p_home, q0)
    q_pre = ik(p_pre, q_home)
    idx_reach = int(0.90 * len(rows)) % len(rows)
    q_reach = Q[idx_reach]
    period_wall = 1.0 / max(args.speed, 1e-6)

    print(f"home   足端 ({p_home[0]:+.3f},{p_home[1]:+.3f})  q=({np.degrees(q_home[0]):+.1f}°,{np.degrees(q_home[1]):+.1f}°)")
    print(f"收腿   足端 ({p_pre[0]:+.3f},{p_pre[1]:+.3f})  q=({np.degrees(q_pre[0]):+.1f}°,{np.degrees(q_pre[1]):+.1f}°)  x{args.pretuck_scale}")
    print(f"前伸   相位0.90 q=({np.degrees(q_reach[0]):+.1f}°,{np.degrees(q_reach[1]):+.1f}°)")

    if args.check:
        # 物理验证：给关节 PD 目标，静置后量实际足端
        for name, qq, tgt_pt in (("home", q_home, p_home),
                                 ("收腿", q_pre, p_pre),
                                 ("前伸", q_reach, np.array([ty[idx_reach], tz[idx_reach]]))):
            d.qpos[:] = 0.0
            for _ in range(2000):
                d.ctrl[0], d.ctrl[1] = qq
                mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            got = (d.site_xpos[foot_site] - hip)[1:3]
            print(f"  [{name}] PD 实际({got[0]:+.3f},{got[1]:+.3f}) 目标({tgt_pt[0]:+.3f},{tgt_pt[1]:+.3f}) "
                  f"误差 {np.linalg.norm(got-tgt_pt)*1000:5.2f} mm")
        for p0 in (0.0, 0.3, 0.6, 0.8):
            idx = int(p0 * len(rows)) % len(rows)
            for _ in range(1500):
                d.ctrl[0], d.ctrl[1] = Q[idx]
                mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            got = (d.site_xpos[foot_site] - hip)[1:3]
            tgt = np.array([ty[idx], tz[idx]])
            print(f"  相位 {p0:.1f}: PD 实际({got[0]:+.3f},{got[1]:+.3f}) "
                  f"目标({tgt[0]:+.3f},{tgt[1]:+.3f}) 误差 {np.linalg.norm(got-tgt)*1000:5.2f} mm")
            kq = QK[idx]
            if kq is not None:
                d.qpos[adr1], d.qpos[adr2], d.qpos[ca1], d.qpos[ca2] = kq
                mujoco.mj_forward(m, d)
                gk = (d.site_xpos[foot_site] - hip)[1:3]
                print(f"            运动学 实际({gk[0]:+.3f},{gk[1]:+.3f}) "
                      f"误差 {np.linalg.norm(gk-tgt)*1000:5.2f} mm")
        return

    import mujoco.viewer as mjv

    # 复位到第一帧
    d.qpos[adr1], d.qpos[adr2] = Q[0]
    mujoco.mj_forward(m, d)
    viewer = mjv.launch_passive(m, d) if args.view else None
    trail_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"trail{i}") for i in range(TRAIL_N)]
    trail = deque(maxlen=TRAIL_N)

    import time as _time

    def smooth(k):
        k = min(max(k, 0.0), 1.0)
        return k * k * (3 - 2 * k)

    # ---------- 状态机 ----------
    STATE = "GOTO_HOME"
    q_start = np.zeros(2)
    print("状态机：GOTO_HOME -> PRE_TUCK(收腿) -> FORWARD(前伸) -> GAIT")
    print(f"  home {args.home_time:.1f}s / 收腿 {args.pre_tuck_time:.1f}s / 前伸 {args.forward_time:.1f}s / 周期 {period_wall:.1f}s")

    renderer = None
    frames = []
    cam = None
    if args.gif:
        import mujoco as _mj
        renderer = _mj.Renderer(m, height=480, width=640)
        cam = _mj.MjvCamera()
        cam.type = _mj.mjtCamera.mjCAMERA_FREE
        cam.azimuth = 120.0
        cam.elevation = -6.0
        cam.distance = 0.75
        cam.lookat[:] = [0.20, 0.12, 0.34]

    t_virtual = 0.0
    dt_sim = float(m.opt.timestep)
    t_now = 0.0 if args.gif else _time.monotonic()
    t_state = t_now
    phase_now = 0.0
    k = 0

    while True:
        if args.gif:
            t_now = t_virtual
            t_virtual += dt_sim
        else:
            t_now = _time.monotonic()
        if args.duration > 0 and t_now > args.duration:
            break
        el = t_now - t_state

        if STATE == "GOTO_HOME":
            u = smooth(el / max(args.home_time, 1e-3))
            q_cmd = (1 - u) * q_start + u * q_home
            if el >= args.home_time:
                STATE = "PRE_TUCK"; t_state = t_now
                print("[状态] GOTO_HOME -> PRE_TUCK（收腿）")

        elif STATE == "PRE_TUCK":
            u = smooth(el / max(args.pre_tuck_time, 1e-3))
            q_cmd = (1 - u) * q_home + u * q_pre
            if el >= args.pre_tuck_time:
                STATE = "FORWARD"; t_state = t_now
                print("[状态] PRE_TUCK -> FORWARD（前伸）")

        elif STATE == "FORWARD":
            u = smooth(el / max(args.forward_time, 1e-3))
            q_cmd = (1 - u) * q_pre + u * q_reach
            if el >= args.forward_time:
                STATE = "GAIT"; t_state = t_now
                print("[状态] FORWARD -> GAIT（进入步态，相位 0.90 起）")

        else:  # GAIT
            phase_now = (0.90 + el / period_wall) % 1.0
            idx = int(phase_now * len(rows)) % len(rows)
            q_cmd = Q[idx]

        if args.kinematic:
            kq = leg_qpos(q_cmd[0], q_cmd[1])
            if kq is not None:
                d.qpos[adr1], d.qpos[adr2] = kq[0], kq[1]
                d.qpos[ca1], d.qpos[ca2] = kq[2], kq[3]
            mujoco.mj_forward(m, d)
        else:
            d.ctrl[0], d.ctrl[1] = q_cmd
            mujoco.mj_step(m, d)

        if k % 3 == 0:
            trail.append(d.site_xpos[foot_site].copy())
            for i, gid in enumerate(trail_ids):
                m.geom_pos[gid] = trail[i] if i < len(trail) else [0, -5, 0]
        if renderer is not None and k % 20 == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
        if viewer is not None and k % 20 == 0:
            viewer.sync()
            if not viewer.is_running():
                break
        k += 1

    if renderer is not None and frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"GIF 已保存：{args.gif}（{len(imgs)} 帧）")


if __name__ == "__main__":
    main()
