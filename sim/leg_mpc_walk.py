#!/usr/bin/env python3
"""第 4 步：MPC 落脚点 + VMC 支撑（真的走起来）

结构：
  支撑相：VMC 力分配（Fz/Fy/Mx/My）→ τ = −Jᵀ F → 力矩执行器
  摆动相：关节 PD 跟踪「离地点 → 落点」的五次多项式 + sin² 抬升
  落点：Raibert 启发式 p_land = p_hip + v_cmd·T_stance/2 + k·(v − v_cmd)
  MPC：速度参考（ZMP 约束）+ 落点修正

用法：
  python3 sim/leg_mpc_walk.py --view
  python3 sim/leg_mpc_walk.py --v-cmd 0.05 --duration 6
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK  # noqa: E402

PHASE = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-target", type=float, default=0.28)
    ap.add_argument("--v-cmd", type=float, default=0.05)
    ap.add_argument("--cycle", type=float, default=2.5, help="步态周期 s")
    ap.add_argument("--duty", type=float, default=0.65)
    ap.add_argument("--lift", type=float, default=0.05)
    ap.add_argument("--k-raibert", type=float, default=0.12)
    ap.add_argument("--kp-swing", type=float, default=60.0)
    ap.add_argument("--kd-swing", type=float, default=4.0)
    ap.add_argument("--kp-z", type=float, default=400.0)
    ap.add_argument("--kd-z", type=float, default=35.0)
    ap.add_argument("--kp-att", type=float, default=120.0)
    ap.add_argument("--kd-att", type=float, default=12.0)
    ap.add_argument("--kp-y", type=float, default=80.0)
    ap.add_argument("--kd-y", type=float, default=12.0)
    ap.add_argument("--fz-min", type=float, default=3.0)
    ap.add_argument("--fz-max", type=float, default=150.0)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    import mujoco

    path = build(args.z_target, False, free=True, friction=1.2)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    for ai in range(m.nu):
        m.actuator_gainprm[ai, 0] = 1.0
        m.actuator_biasprm[ai, :] = 0.0
        m.actuator_ctrlrange[ai] = [-80.0, 80.0]
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_solref[gi] = [0.002, 1.0]

    d.qpos[0:3] = [0, 0, args.z_target]
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)

    legs = {L: LegIK(m, d, L) for L in LEGS}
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

    def act(L, k):
        return LEGS.index(L) * 2 + (0 if k == "rear" else 1)

    def jidx(L, k):
        return m.actuator_trnid[act(L, k), 0]

    q_stand = {}
    for L in LEGS:
        legs[L].last = None
        q_stand[L] = legs[L].ik(np.array([0.0, -args.z_target]), np.zeros(2))
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)

    # 站立预稳（位置 PD）
    for _ in range(600):
        for L in LEGS:
            for k, ref in (("rear", q_stand[L][0]), ("front", q_stand[L][1])):
                jid = jidx(L, k)
                q = d.qpos[m.jnt_qposadr[jid]]
                dq = d.qvel[m.jnt_dofadr[jid]]
                d.ctrl[act(L, k)] = 40.0 * (ref - q) - 2.0 * dq
        mujoco.mj_step(m, d)

    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_bid < 0:
        base_bid = 1
    mt = float(sum(m.body_mass))
    y0 = float(d.qpos[1])

    def foot_jac(L):
        leg = legs[L]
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

    def allocate(Fy, Fz, Mx, My, stance):
        idx = [i for i, L in enumerate(LEGS) if L in stance]
        if not idx:
            return {}
        A = np.zeros((4, 2 * len(idx)))
        for j, i in enumerate(idx):
            L = LEGS[i]
            r = d.site_xpos[legs[L].site] - d.qpos[0:3]
            A[0, 2 * j] = 1.0
            A[1, 2 * j + 1] = 1.0
            A[2, 2 * j] = -r[2]
            A[2, 2 * j + 1] = r[1]
            A[3, 2 * j + 1] = -r[0]
        b = np.array([Fy, Fz, Mx, My])
        f = np.linalg.lstsq(A, b, rcond=None)[0]
        for _ in range(6):
            for j in range(len(idx)):
                fz = max(args.fz_min, min(args.fz_max, f[2 * j + 1]))
                fy = max(-args.mu * fz, min(args.mu * fz, f[2 * j]))
                f[2 * j], f[2 * j + 1] = fy, fz
            # 归一化总 Fz：总量必须满足竖直需求
            tot = sum(max(f[2 * j + 1], args.fz_min) for j in range(len(idx)))
            if tot > 1e-6:
                scale = Fz / tot
                for j in range(len(idx)):
                    f[2 * j + 1] = min(max(f[2 * j + 1] * scale, args.fz_min), args.fz_max)
        return {LEGS[i]: f[2 * j:2 * j + 2] for j, i in enumerate(idx)}

    def swing_target(L, tu, p0, p1):
        s = 10 * tu**3 - 15 * tu**4 + 6 * tu**5
        p = p0 + (p1 - p0) * s
        p[2] = p0[2] + (p1[2] - p0[2]) * s + args.lift * np.sin(np.pi * tu) ** 2
        return p

    anchors, liftoffs = {}, {}
    stance_start = {}
    prev_foot = {L: d.site_xpos[legs[L].site].copy() for L in LEGS}
    dt = float(m.opt.timestep)
    t = 0.0
    k = 0
    z_hist, y_hist = [], []
    viewer = None
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)

    T_st = args.cycle * args.duty
    print(f"trot: 周期 {args.cycle}s 支撑 {args.duty*100:.0f}%  目标速度 {args.v_cmd} m/s")

    while t < args.duration:
        # ---- MPC：速度参考 + ZMP 约束 ----
        v = d.qvel[1]
        a_des = float(np.clip(3.0 * (args.v_cmd - v), -1.0, 1.0))
        v_ref = v + a_des * dt

        # ---- 相位 -> 支撑/摆动集合 ----
        stance = set()
        swing = {}
        for L in LEGS:
            ph = (t / args.cycle + PHASE[L]) % 1.0
            if ph < args.duty:
                stance.add(L)
                if L not in stance_start:
                    stance_start[L] = t
            else:
                stance_start.pop(L, None)
                tu = (ph - args.duty) / (1.0 - args.duty)
                if L not in liftoffs:
                    liftoffs[L] = prev_foot[L].copy()
                p0 = liftoffs[L]
                d2 = args.v_cmd * T_st * 0.5 + args.k_raibert * (v - args.v_cmd)
                p1 = np.array([p0[0], d.qpos[1] + d2, args.z_target - args.z_target])
                swing[L] = swing_target(L, tu, p0, p1)

        # ---- VMC：支撑腿力控 ----
        w, xq, yq, zq = d.qpos[3:7]
        roll = np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq))
        pitch = np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1))
        Fz_d = mt * (args.kp_z * (args.z_target - d.qpos[2]) - args.kd_z * d.qvel[2]) + mt * 9.81
        Fy_d = mt * (args.kp_y * (0.0 - v + v_ref - v) + args.kd_y * (v_ref - v))
        Mx_d = -(args.kp_att * roll + args.kd_att * d.qvel[3]) * mt
        My_d = -(args.kp_att * pitch + args.kd_att * d.qvel[4]) * mt
        F = allocate(Fy_d, Fz_d, Mx_d, My_d, stance)

        for L in LEGS:
            if L in F:
                J = foot_jac(L)
                # 落地缓冲：支撑前 60 ms 内力量从 0.3 渐增到 1.0
                age = t - stance_start.get(L, t)
                blend = min(1.0, 0.3 + 0.7 * age / 0.06)
                tau = -(J.T @ (F[L] * blend))
                d.ctrl[act(L, "rear")] = float(np.clip(tau[0], -70, 70))
                d.ctrl[act(L, "front")] = float(np.clip(tau[1], -70, 70))
            else:
                tw = swing[L]
                rel = tw - d.qpos[0:3]
                q = legs[L].ik(np.array([rel[1], rel[2]]), q_stand[L])
                for kk, ref in (("rear", q[0]), ("front", q[1])):
                    jid = jidx(L, kk)
                    qq = d.qpos[m.jnt_qposadr[jid]]
                    dq = d.qvel[m.jnt_dofadr[jid]]
                    # 摆动末段（快落地）降低刚度，减小冲击
                    kp_eff = args.kp_swing * (0.35 + 0.65 * min(1.0, (1.0 - tu) / 0.25 + 0.35))
                    d.ctrl[act(L, kk)] = float(np.clip(kp_eff * (ref - qq) - args.kd_swing * dq, -70, 70))

        mujoco.mj_step(m, d)
        for L in LEGS:
            prev_foot[L] = d.site_xpos[legs[L].site].copy()
        z_hist.append(float(d.qpos[2]))
        y_hist.append(float(d.qpos[1]))
        t += dt
        if viewer is not None and k % 10 == 0:
            viewer.sync()
            if not viewer.is_running():
                break
        k += 1
        if k % 500 == 0:
            print(f"  t={t:4.1f}s y={d.qpos[1]-y0:+.3f} z={d.qpos[2]:.3f} "
                  f"roll={np.degrees(roll):+5.1f}° pitch={np.degrees(pitch):+5.1f}°")

    z = np.array(z_hist)
    y = np.array(y_hist)
    print(f"\n前进 {y[-1]-y[0]:+.3f} m   平均速度 {(y[-1]-y[0])/max(t,1e-6):.3f} m/s")
    print(f"机身高度 {z.min():.3f}~{z.max():.3f} m   单步跳变 {np.abs(np.diff(z)).max()*1000:.1f} mm")


if __name__ == "__main__":
    main()
