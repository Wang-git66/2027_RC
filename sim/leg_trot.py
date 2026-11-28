#!/usr/bin/env python3
"""四条腿对角步态（trot）：FL+RR 同相，FR+RL 反相（相位差 0.5，支撑/摆动互换）。

与真机单腿程序共用同一套足端轨迹（sim/leg_one --csv），并对每条腿做独立的逆解，
所以四条腿的运动在各自腿平面内是同一形状，只是相位错开——对角腿同步、
另外一对正好处于支撑相、足端朝相反方向移动。

用法：
  python3 sim/leg_trot.py --base-z 0.34 --speed 0.5 --v-base 0.20 --amp 0.7 \
      --step-height 0.08 --rotate-deg 270 --view
  python3 sim/leg_trot.py ... --gif /tmp/trot.gif --duration 6
  python3 sim/leg_trot.py ... --check
"""
import argparse
import csv
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "models", "generated_robot-mjcf_realModel", "robot_floor.xml")
R1, R2 = 0.2608, 0.2603
LEGS = ["FL", "FR", "RL", "RR"]
PHASE_OFFSET = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}
# 髋部在机身坐标系中的大致位置（用于姿态反馈）
LEGPOS = {"FL": (0.15, -0.235), "FR": (-0.15, -0.235), "RL": (0.15, 0.235), "RR": (-0.15, 0.235)}


def gait_rows(hz=300, v_base=0.2, step_height=0.08):
    exe = os.path.join(HERE, "leg_one")
    path = os.path.join(tempfile.gettempdir(), "leg_trot.csv")
    cmd = [exe, "--csv", path, "--hz", str(hz), "--cycles", "1",
           "--v-base", str(v_base), "--step-height", str(step_height)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def build(base_z, stand, free=False, friction=1.0):
    src = open(MODEL, encoding="utf-8").read()
    if not free:
        src = src.replace('<freejoint name="stackforce_free_root_0"/>', "")
    else:
        import re as _re
        src = _re.sub(r'(<geom name="floor"[^>]*friction=")[^"]*(")',
                      lambda m: m.group(1) + f"{friction} 0.005 0.0001" + m.group(2), src)
    src = src.replace('<body name="base_link" pos="0 0 0">',
                      f'<body name="base_link" pos="0 0 {base_z}">', 1)
    import re
    src = re.sub(r'<joint name="([^"]*)" type="hinge"',
                 lambda m: f'<joint name="{m.group(1)}" type="hinge" damping="0.4"', src)
    acts = ["  <actuator>"]
    for leg in LEGS:
        for k in ("rear", "front"):
            jn = f"{leg}_thigh_{k}_joint"
            src = re.sub(rf'(<joint name="{jn}"[^>]*)actuatorfrcrange="-?[0-9.]+ -?[0-9.]+"',
                         r'\1actuatorfrcrange="-60 60"', src)
            acts.append(f'    <position name="act_{leg}_{k}" joint="{jn}" kp="40" kv="2" forcerange="-60 60"/>')
    acts.append("  </actuator>")
    # 棋盘格地面，便于观察位移/打滑
    src = src.replace('<asset>', (
        '<asset>\n'
        '    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.72 0.76 0.80" '
        'rgb2="0.50 0.55 0.60" width="512" height="512"/>\n'
        '    <material name="grid_mat" texture="grid_tex" texrepeat="12 12" reflectance="0.05"/>'), 1)
    src = src.replace('<geom name="floor" type="plane" size="3 3 0.05" pos="0 0 0"',
                      '<geom name="floor" type="plane" size="3 3 0.05" pos="0 0 0" material="grid_mat"')
    src = re.sub(r'<key name="home" qpos="[^"]*"/>', '<key name="home" qpos="' + ' '.join(['0'] * 16) + '"/>', src)
    if stand:
        plate_z = base_z - 0.095
        post_h = max(plate_z - 0.02, 0.02)
        src = src.replace('<worldbody>', (
            f'<worldbody>\n'
            f'    <geom name="stand_post" type="cylinder" size="0.045 {post_h/2:.4f}" '
            f'pos="0 0 {post_h/2:.4f}" rgba="0.35 0.40 0.46 1" contype="0" conaffinity="0"/>\n'
            f'    <geom name="stand_plate" type="box" size="0.13 0.19 0.012" '
            f'pos="0 0 {plate_z:.4f}" rgba="0.45 0.50 0.56 1" contype="0" conaffinity="0"/>\n'), 1)
    src = src.replace("</mujoco>", "\n".join(acts) + "\n</mujoco>")
    out = os.path.join(os.path.dirname(MODEL), "_leg_trot.xml")
    open(out, "w", encoding="utf-8").write(src)
    return out


class LegIK:
    def __init__(self, m, d, name):
        import mujoco
        self.m, self.d = m, d
        self.name = name
        j1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_thigh_rear_joint")
        j2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_thigh_front_joint")
        self.adr = [m.jnt_qposadr[j1], m.jnt_qposadr[j2]]
        self.kb = []
        for jid in (j1, j2):
            b = m.jnt_bodyid[jid]
            self.kb.append([i for i in range(m.nbody) if m.body_parentid[i] == b][0])
        mujoco.mj_forward(m, d)
        self.hip = 0.5 * (d.xanchor[j1] + d.xanchor[j2])
        self.site = None
        self.last = None

    def cands(self, q1, q2):
        import mujoco
        self.d.qpos[self.adr[0]], self.d.qpos[self.adr[1]] = q1, q2
        mujoco.mj_kinematics(self.m, self.d)
        k1 = self.d.xpos[self.kb[0]] - self.hip
        k2 = self.d.xpos[self.kb[1]] - self.hip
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
        e = np.array([0.0, 0.0, 1.0]) - np.dot([0.0, 0.0, 1.0], u) * u
        n = np.linalg.norm(e)
        if n < 1e-6:
            e = np.array([0.0, 1.0, 0.0]) - np.dot([0.0, 1.0, 0.0], u) * u
            n = np.linalg.norm(e)
        e /= n
        return [c + h * e, c - h * e]

    def foot(self, q1, q2):
        cs = self.cands(q1, q2)
        if not cs:
            return None
        if self.last is None:
            return cs[int(np.argmin([c[2] for c in cs]))]
        return cs[int(np.argmin([np.linalg.norm(c - self.last) for c in cs]))]

    def ik(self, target, q0, iters=40):
        q = np.array(q0, float)
        for _ in range(iters):
            f = self.foot(q[0], q[1])
            if f is None:
                return q
            self.last = f
            res = f[1:3] - target
            if np.linalg.norm(res) < 1e-6:
                break
            J = np.zeros((2, 2))
            for i in range(2):
                dq = np.zeros(2); dq[i] = 1e-4
                f2 = self.foot(q[0] + dq[0], q[1] + dq[1])
                if f2 is None:
                    return q
                J[:, i] = (f2[1:3] - f[1:3]) / 1e-4
            try:
                step = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                break
            q += np.clip(step, -0.3, 0.3)
        return q


def theta_to_foot(t1_deg, t2_deg):
    L1, L2 = 0.135, 0.260
    t1, t2 = np.radians(t1_deg), np.radians(t2_deg)
    a = 0.5 * (t2 - t1)
    eta = 0.5 * (t1 + t2)
    r = L1 * np.cos(a) + np.sqrt(max(L2 * L2 - (L1 * np.sin(a)) ** 2, 0.0))
    return np.array([r * np.cos(eta), r * np.sin(eta)])


def load_pose(path, default):
    try:
        return np.array([float(x) for x in open(path).read().split()[:2]])
    except Exception:
        return np.array(default, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-z", type=float, default=0.341)
    ap.add_argument("--stand", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--amp", type=float, default=0.7)
    ap.add_argument("--v-base", type=float, default=0.20)
    ap.add_argument("--step-height", type=float, default=0.08)
    ap.add_argument("--reverse", action="store_true", help="步态方向取反")
    ap.add_argument("--rotate-deg", type=float, default=270.0)
    ap.add_argument("--rotate-sign", type=int, default=-1)
    ap.add_argument("--pretuck-scale", type=float, default=1.15)
    ap.add_argument("--config-dir", default="", help="放 home.txt / pretuck.txt 的目录")
    ap.add_argument("--kinematic-walk", action="store_true",
                    help="机身按步长/周期匀速平移（支撑脚不打滑，视觉上是真走）")
    ap.add_argument("--home-from-gait", action="store_true",
                    help="用步态站立相的姿态作为 home（仿真里不会一开始就下蹲）")
    ap.add_argument("--home-theta", type=float, nargs=2, default=None,
                    help="直接指定 home 关节角（度），覆盖文件")
    ap.add_argument("--pretuck-theta", type=float, nargs=2, default=None,
                    help="直接指定收腿关节角（度），覆盖文件")
    ap.add_argument("--home-time", type=float, default=3.0)
    ap.add_argument("--pre-tuck-time", type=float, default=0.6)
    ap.add_argument("--forward-time", type=float, default=0.8)
    ap.add_argument("--gif", default="")
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--distance", type=float, default=0.0, help="走出多少米后停止（0=不限）")
    ap.add_argument("--hold-body-factor", type=float, default=1.0, help="机身速度系数（1.0 对应步态速度）")
    ap.add_argument("--hold-body", action="store_true",
                    help="机身按步态速度匀速前进（支撑相脚不打滑，动作最标准）")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-trot", action="store_true", help="四条腿同相（不是对角步态）")
    ap.add_argument("--free", action="store_true", help="去掉支撑架和固定基座，让四足自己走")
    ap.add_argument("--target-z", type=float, default=0.341, help="期望机身高度")
    ap.add_argument("--kz", type=float, default=1.5, help="高度反馈 P（关节角/米）")
    ap.add_argument("--kdz", type=float, default=0.3, help="高度反馈 D")
    ap.add_argument("--katt", type=float, default=0.0, help="姿态反馈（roll/pitch -> 关节角）")
    ap.add_argument("--krate", type=float, default=0.25, help="角速度阻尼")
    ap.add_argument("--friction", type=float, default=1.0, help="地面摩擦系数")
    args = ap.parse_args()

    import mujoco

    rows = gait_rows(v_base=args.v_base, step_height=args.step_height)
    ty0 = np.array([r["y"] for r in rows])
    tz0 = np.array([r["z"] for r in rows])

    rot = args.rotate_sign * args.rotate_deg * np.pi / 180.0
    c, s = np.cos(rot), np.sin(rot)
    K = -0.274
    dy, dz = ty0.copy(), tz0.copy() - K
    ty = c * dy - s * dz
    tz = K + (s * dy + c * dz)
    if args.reverse:
        ty = -ty

    path = build(args.base_z, args.stand, free=args.free, friction=args.friction)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_bid < 0:
        base_bid = 1
    if args.free:
        # 地面接触调硬一点，减少"陷进地面"的视觉穿透
        for gi in range(m.ngeom):
            if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
                m.geom_solref[gi] = [0.002, 1.0]
                m.geom_solimp[gi] = [0.95, 0.99, 0.001, 0.5, 2.0]
        d.qpos[0:3] = [0.0, 0.0, args.base_z]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    legs = {L: LegIK(m, d, L) for L in LEGS}
    # 闭链点 site 没有腿名前缀：按“离哪条腿的髋最近”分配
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

    # 每条腿的轨迹逆解
    Q = {}
    for L, leg in legs.items():
        q = np.zeros(2)
        QQ = np.zeros((len(rows), 2))
        for i in range(len(rows)):
            q = leg.ik(np.array([ty[i], tz[i]]), q)
            QQ[i] = q
        idx_stand = int(0.30 * len(rows)) % len(rows)
        qs = QQ[idx_stand].copy()
        Q[L] = qs + args.amp * (QQ - qs)
        print(f"{L}: q1 {np.degrees(QQ[:,0]).min():+.1f}..{np.degrees(QQ[:,0]).max():+.1f}°  "
              f"q2 {np.degrees(QQ[:,1]).min():+.1f}..{np.degrees(QQ[:,1]).max():+.1f}°")

    cfg_dir = args.config_dir or os.path.join(os.path.dirname(HERE), "config")
    th_home = load_pose(os.path.join(cfg_dir, "home.txt"), [-25.5, -162.6])
    th_pre = load_pose(os.path.join(cfg_dir, "pretuck.txt"), [-50.3, -188.3])
    if args.home_theta:
        th_home = np.array(args.home_theta, float)
    if args.pretuck_theta:
        th_pre = np.array(args.pretuck_theta, float)
    p_home = theta_to_foot(*th_home)
    p_pre = p_home + args.pretuck_scale * (theta_to_foot(*th_pre) - p_home)

    q_home, q_pre, q_fwd = {}, {}, {}
    for L, leg in legs.items():
        leg.last = None
        if args.home_from_gait:
            q_home[L] = Q[L][int(0.30 * len(rows)) % len(rows)].copy()
        else:
            q_home[L] = leg.ik(p_home, np.zeros(2))
        q_pre[L] = leg.ik(p_pre, q_home[L])
        q_fwd[L] = Q[L][int(0.90 * len(rows)) % len(rows)]

    # 站立位附近的足端雅可比（用于把"足端修正量"快速映射成关节修正量）
    JINV = {}
    for L, leg in legs.items():
        q = q_home[L]
        f0 = leg.foot(q[0], q[1])
        Jm = np.zeros((2, 2))
        for i in range(2):
            dq = np.zeros(2); dq[i] = 1e-4
            f1 = leg.foot(q[0] + dq[0], q[1] + dq[1])
            if f0 is None or f1 is None:
                Jm = np.eye(2); break
            Jm[:, i] = (f1[1:3] - f0[1:3]) / 1e-4
        try:
            JINV[L] = np.linalg.inv(Jm)
        except np.linalg.LinAlgError:
            JINV[L] = np.eye(2)

    print(f"home 足端 ({p_home[0]:+.3f},{p_home[1]:+.3f})   收腿 ({p_pre[0]:+.3f},{p_pre[1]:+.3f})")
    print("相位：FL/RR = 0.0   FR/RL = 0.5（对角同步，另一对支撑相）")

    if args.check:
        def measure(qq_map, tgt):
            # 四条腿同时给目标，跑 1500 步后读实际 footprint site
            for _ in range(1500):
                for L in LEGS:
                    d.ctrl[act(L, "rear")] = qq_map[L][0]
                    d.ctrl[act(L, "front")] = qq_map[L][1]
                mujoco.mj_step(m, d)
        if STATE == "TROT":
            for L in LEGS:
                if legs[L].site is None:
                    continue
                ph = ((t - t_state)/period + 0.90 + (0.0 if args.no_trot else PHASE_OFFSET[L])) % 1.0
                pw = d.site_xpos[legs[L].site].copy()
                if ph < 0.6:
                    anchor = stats.setdefault("anchor_" + L, pw)
                    slip = np.linalg.norm(pw - anchor)
                    stats["slip_" + L] = max(stats.get("slip_" + L, 0.0), slip)
                else:
                    stats.pop("anchor_" + L, None)
        for L in LEGS:
            if legs[L].site is not None:
                zf = d.site_xpos[legs[L].site][2]
                if zf < stats["min_foot"]:
                    stats["min_foot"] = zf
        if d.qpos[2] < stats["min_base"]:
            stats["min_base"] = d.qpos[2]
            mujoco.mj_forward(m, d)
            out = {}
            for L in LEGS:
                leg = legs[L]
                if leg.site is None:
                    continue
                p = d.site_xpos[leg.site] - leg.hip
                out[L] = (p[1], p[2], np.linalg.norm(p[1:3] - tgt) * 1000)
            return out
        for name, qq_map, tgt in (("home", q_home, p_home), ("收腿", q_pre, p_pre)):
            print(f"  -- {name} 目标 ({tgt[0]:+.3f},{tgt[1]:+.3f}) --")
            for L, (y, z, e) in measure(qq_map, tgt).items():
                print(f"     {L}: 实际 ({y:+.3f},{z:+.3f})  误差 {e:5.2f} mm")
        return

    viewer = None
    renderer = None
    cam = None
    frames = []
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)
    if args.gif:
        renderer = mujoco.Renderer(m, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = 125.0
        cam.elevation = -18.0
        cam.distance = 1.5
        cam.lookat[:] = [0.0, 0.0, 0.42]

    import time as _time

    def smooth(k):
        k = min(max(k, 0.0), 1.0)
        return k * k * (3 - 2 * k)

    if args.free:
        p0 = d.qpos[0:3].copy()
    period = 1.0 / max(args.speed, 1e-6)

    # ---- 起步关键帧（Catmull-Rom，速度连续）----
    t0 = 0.0
    t1 = t0 + args.home_time
    t2 = t1 + args.pre_tuck_time
    t3 = t2 + args.forward_time
    NK = []
    for L in LEGS:
        setup_idx = int(((0.90 + (0.0 if args.no_trot else PHASE_OFFSET[L])) % 1.0) * len(rows)) % len(rows)
        q_setup = Q[L][setup_idx]
        if (not args.no_trot) and PHASE_OFFSET[L] == 0.0:
            q_mid = q_pre[L]      # 对角 A：先收腿
        else:
            q_mid = q_home[L]     # 对角 B：原地不动
        NK.append((L, [(t0, q_home[L]), (t1, q_home[L]), (t2, q_mid), (t3, q_setup)]))

    def cr(keys, t):
        """非均匀 Catmull-Rom（三次 Hermite，端点切线用差分）"""
        ts = [k[0] for k in keys]
        if t <= ts[0]:
            return keys[0][1]
        if t >= ts[-1]:
            return keys[-1][1]
        i = max(i for i in range(len(ts) - 1) if ts[i] <= t)
        p1, p2 = keys[i][1], keys[i + 1][1]
        dt = ts[i + 1] - ts[i]
        u = (t - ts[i]) / dt
        p0 = keys[max(i - 1, 0)][1]
        p3 = keys[min(i + 2, len(keys) - 1)][1]
        m1 = (p2 - p0) / (ts[i + 1] - ts[max(i - 1, 0)]) * dt
        m2 = (p3 - p1) / (ts[min(i + 2, len(keys) - 1)] - ts[i]) * dt
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        return h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2

    # 一开始就把腿摆到 home 姿态（否则前几帧腿是零位，看起来"悬空"）
    for L in LEGS:
        leg = legs[L]
        d.qpos[leg.adr[0]] = q_home[L][0]
        d.qpos[leg.adr[1]] = q_home[L][1]
        for cfg_side in ("calf_rear_joint", "calf_front_joint"):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{L}_{cfg_side}")
            if jid >= 0:
                d.qpos[m.jnt_qposadr[jid]] = 0.0
    mujoco.mj_forward(m, d)
    # 预热：让闭链约束收敛，避免开头几帧腿是"散"的
    for _ in range(400):
        mujoco.mj_step(m, d)
    d.xfrc_applied[:] = 0.0
    stats = {"min_foot": 9.9, "min_base": 9.9}
    prev_z = d.qpos[2]
    print(f"起始足端高度: " + "  ".join(
        f"{L} {d.site_xpos[legs[L].site][2]:+.3f}" for L in LEGS if legs[L].site is not None))
    start_pos = d.qpos[0:3].copy()

    STATE = "START"
    t_state = 0.0
    tv = 0.0
    dt = float(m.opt.timestep)
    t_wall0 = _time.monotonic()
    k = 0
    print("起步：HOME -> (对角A收腿) -> 对角A前迈/对角B后撑 -> TROT（Catmull-Rom 连续）")
    print(f"  时间：home {args.home_time:.1f}s  收腿 {args.pre_tuck_time:.1f}s  入位 {args.forward_time:.1f}s")

    while True:
        if args.gif or args.duration > 0:
            t = tv
            tv += dt
        else:
            t = _time.monotonic() - t_wall0
        if args.duration > 0 and t > args.duration:
            break
        if args.distance > 0:
            walked = float(np.linalg.norm((d.qpos[0:2] - start_pos[0:2])))
            if walked >= args.distance and STATE == "TROT":
                print(f"[完成] 已走 {walked:.2f} m，用时 {t:.1f} s，停止")
                break

        if STATE == "START":
            if args.free:
                # 软支撑：用虚拟弹簧托住机身，避免起步时被硬拽/弹起
                m_tot = sum(m.body_mass)
                fz = m_tot * (200.0 * (args.target_z - d.qpos[2]) - 20.0 * d.qvel[2])
                d.xfrc_applied[:] = 0.0
                d.xfrc_applied[base_bid, 2] = fz
            if t <= t3:
                for L, keys in NK:
                    qq = cr(keys, t)
                    d.ctrl[act(L, "rear")] = qq[0]
                    d.ctrl[act(L, "front")] = qq[1]
            else:
                STATE = "TROT"
                t_state = t3
                print("[状态] TROT（开始对角步态）")
        else:
            el = t - t_state
            if args.free:
                m_tot = sum(m.body_mass)
                fz = m_tot * (200.0 * (args.target_z - d.qpos[2]) - 20.0 * d.qvel[2])
                d.xfrc_applied[:] = 0.0
                d.xfrc_applied[base_bid, 2] = fz
            if args.hold_body and args.free:
                # 机身按步态速度沿 +y 匀速前进：支撑脚相对地面静止
                d.qpos[0] = start_pos[0]
                d.qpos[1] = start_pos[1] + args.v_base * args.hold_body_factor * (t - t3)
                d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]     # 机身姿态锁定（不翻滚）
                d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)
            if args.kinematic_walk:
                # 机身按 S/T 匀速前进（沿 +y），支撑相脚相对地面不动
                v_body = args.v_base * args.speed   # 步长/支撑时间 == 支撑脚相对机身的速度
                d.qpos[1] = v_body * (t - t3)
                d.qvel[1] = v_body
            # 机身稳定外环：高度 + 姿态 -> 每条腿的足端竖直修正 -> 关节修正
            corr = {}
            if args.free:
                quat = d.qpos[3:7]
                w, xq, yq, zq = quat
                roll = np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq))
                pitch = np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1))
                wz = d.qvel[2]
                ez = args.target_z - d.qpos[2]
                dz_all = args.kz * ez - args.kdz * wz
                for L in LEGS:
                    hx, hy = LEGPOS[L]
                    dz = dz_all + args.katt * (roll * hy + pitch * hx) - args.krate * 0.0
                    corr[L] = JINV[L] @ np.array([0.0, -dz])
            for L in LEGS:
                off = 0.0 if args.no_trot else PHASE_OFFSET[L]
                ph = (0.90 + el / period + off) % 1.0
                dq = corr.get(L, np.zeros(2))
                leg = legs[L]
                idx = int(ph * len(rows)) % len(rows)
                d.ctrl[act(L, "rear")] = Q[L][idx, 0] + dq[0]
                d.ctrl[act(L, "front")] = Q[L][idx, 1] + dq[1]

        mujoco.mj_step(m, d)
        if STATE == "TROT":
            for L in LEGS:
                if legs[L].site is None:
                    continue
                ph = ((t - t_state)/period + 0.90 + (0.0 if args.no_trot else PHASE_OFFSET[L])) % 1.0
                pw = d.site_xpos[legs[L].site].copy()
                if ph < 0.6:
                    anchor = stats.setdefault("anchor_" + L, pw)
                    slip = np.linalg.norm(pw - anchor)
                    stats["slip_" + L] = max(stats.get("slip_" + L, 0.0), slip)
                else:
                    stats.pop("anchor_" + L, None)
        for L in LEGS:
            if legs[L].site is not None:
                zf = d.site_xpos[legs[L].site][2]
                if zf < stats["min_foot"]:
                    stats["min_foot"] = zf
        if d.qpos[2] < stats["min_base"]:
            stats["min_base"] = d.qpos[2]
        if renderer is not None and k % 20 == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
        if viewer is not None:
            _time.sleep(max(0.0, t_wall0 + tv - _time.monotonic()))
        if viewer is not None and k % 20 == 0:
            viewer.sync()
            if not viewer.is_running():
                break
        k += 1

    print(f"过程最低：足端 {stats['min_foot']:+.3f} m  机身 {stats['min_base']:.3f} m"
          f"  单步最大高度跳变 {stats.get('jump',0)*1000:.1f} mm")
    if any(k.startswith("slip_") for k in stats):
        sl = {L: stats.get("slip_" + L, 0.0) * 1000 for L in LEGS}
        print("支撑相足端最大滑移：" + "  ".join(f"{L} {sl[L]:.0f} mm" for L in LEGS))
    if args.free:
        p1 = d.qpos[0:3]
        w, xq, yq, zq = d.qpos[3:7]
        roll = np.degrees(np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq)))
        pitch = np.degrees(np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1)))
        print(f"机身位移：dx={p1[0]-p0[0]:+.3f} m  dy={p1[1]-p0[1]:+.3f} m  dz={p1[2]-p0[2]:+.3f} m")
        print(f"结束姿态：roll={roll:+.1f}°  pitch={pitch:+.1f}°  高度={p1[2]:.3f} m")

    if frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"GIF 已保存：{args.gif}（{len(imgs)} 帧）")


def act(leg, k):
    """actuator 编号：按 LEGS 顺序，每条腿两个（rear/front）"""
    return LEGS.index(leg) * 2 + (0 if k == "rear" else 1)


if __name__ == "__main__":
    main()
