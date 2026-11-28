#!/usr/bin/env python3
"""四足分层控制 —— 第 1 层：局部 VMC（力矩环）

按文档的调试顺序，先只做下层：
  1. 期望整机力 F_d / 力矩 M_d（高度 PD + 姿态 PD + 速度跟踪）
  2. QP 分配：把 (F_d, M_d) 分到各支撑足，带 Fz>=0 与摩擦锥约束
  3. 每腿 tau = J^T F，下发电机力矩（motor 执行器）

本模型每条腿只有 2 个自由度（y-z 平面），所以可控制量是
  [F_y, F_z, M_x(roll), M_y(pitch)]，横向 F_x 不可控。

用法：
  python3 sim/leg_vmc.py --view
  python3 sim/leg_vmc.py --duration 8
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK  # noqa: E402
from qp_alloc import solve as qp_alloc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-target", type=float, default=0.28)
    ap.add_argument("--kp-z", type=float, default=400.0)
    ap.add_argument("--kd-z", type=float, default=35.0)
    ap.add_argument("--kp-att", type=float, default=120.0)
    ap.add_argument("--kd-att", type=float, default=12.0)
    ap.add_argument("--kp-y", type=float, default=60.0)
    ap.add_argument("--kd-y", type=float, default=10.0)
    ap.add_argument("--fz-min", type=float, default=5.0)
    ap.add_argument("--fz-max", type=float, default=120.0)
    ap.add_argument("--mu", type=float, default=0.6)
    ap.add_argument("--alloc", default="prop", choices=["prop", "qp"], help="力分配方式")
    ap.add_argument("--tau-max", type=float, default=25.0, help="单腿力矩上限（用于可行性校验）")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--push-force", type=float, default=0.0, help="阶跃扰动力 N（沿 +y）")
    ap.add_argument("--push-torque", type=float, default=0.0, help="阶跃扰动力矩 N·m（绕 x，roll）")
    ap.add_argument("--push-start", type=float, default=3.0, help="扰动开始时刻 s")
    ap.add_argument("--push-time", type=float, default=0.2, help="扰动持续时间 s")
    ap.add_argument("--v-cmd", type=float, default=0.0, help="MPC 期望前进速度 m/s（0=不用 MPC）")
    ap.add_argument("--zmp-margin", type=float, default=0.06, help="支撑多边形半长 m")
    ap.add_argument("--a-max", type=float, default=0.8, help="加速度上限 m/s^2")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--gif", default="")
    args = ap.parse_args()

    import mujoco

    path = build(args.z_target, False, free=True, friction=1.2)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)

    # 把位置执行器换成力矩执行器（motor）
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

    # 站立姿态
    q_stand = {}
    for L in LEGS:
        legs[L].last = None
        q_stand[L] = legs[L].ik(np.array([0.0, -args.z_target]), np.zeros(2))
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)

    # 让闭链先收敛（这段时间用位置控制：临时给 PD 力矩）
    def joint_pd(q_ref):
        for L in LEGS:
            for k, ref in (("rear", q_ref[L][0]), ("front", q_ref[L][1])):
                ai = act(L, k)
                jid = m.actuator_trnid[ai, 0]
                q = d.qpos[m.jnt_qposadr[jid]]
                dq = d.qvel[m.jnt_dofadr[jid]]
                d.ctrl[ai] = 40.0 * (ref - q) - 2.0 * dq

    for _ in range(600):
        joint_pd(q_stand)
        mujoco.mj_step(m, d)
    print(f"站立稳定：z={d.qpos[2]:.3f} m  roll/pitch={np.degrees(d.qpos[4]):+.1f}/{np.degrees(d.qpos[5]):+.1f}°")

    # --- VMC：足端雅可比 + 力分配 ---
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_bid < 0:
        base_bid = 1
    mt = float(sum(m.body_mass))

    def foot_jac(L):
        """2x2 雅可比 d(foot_y,z)/d(q1,q2)"""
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

    def allocate(Fy, Fz, Mx, My):
        rel = np.array([d.site_xpos[legs[L].site] - d.qpos[0:3] for L in LEGS])
        if args.alloc == "qp":
            F = qp_alloc(rel, [Fy, Fz, Mx, My], mu=args.mu,
                         fz_min=args.fz_min, fz_max=args.fz_max,
                         fz_total_min=0.9 * mt * 9.81, iters=200)
            return F
        # 比例分配（默认，抗扰更好）
        A = np.zeros((4, 8))
        for i in range(4):
            rx, ry, rz = rel[i]
            A[0, 2 * i] = 1.0
            A[1, 2 * i + 1] = 1.0
            A[2, 2 * i] = -rz
            A[2, 2 * i + 1] = ry
            A[3, 2 * i + 1] = -rx
        b = np.array([Fy, Fz, Mx, My])
        f = np.linalg.lstsq(A, b, rcond=None)[0]
        for _ in range(3):
            for i in range(4):
                fz = max(args.fz_min, min(args.fz_max, f[2 * i + 1]))
                fy = max(-args.mu * fz, min(args.mu * fz, f[2 * i]))
                f[2 * i], f[2 * i + 1] = fy, fz
        return f.reshape(4, 2)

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
        cam.elevation = -14.0
        cam.distance = 1.4
        cam.lookat[:] = [0.0, 0.0, 0.25]

    dt = float(m.opt.timestep)
    t = 0.0
    k = 0
    z_hist, tau_hist, y_hist, rp_hist = [], [], [], []
    while t < args.duration:
        w, xq, yq, zq = d.qpos[3:7]
        roll = np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq))
        pitch = np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1))

        # ---- 阶跃扰动 ----
        pushing = args.push_start <= t < args.push_start + args.push_time
        d.xfrc_applied[:] = 0.0
        if pushing:
            if args.push_force:
                d.xfrc_applied[base_bid, 1] = args.push_force
            if args.push_torque:
                d.xfrc_applied[base_bid, 3] = args.push_torque

        # ---- 简化 MPC：速度参考 + ZMP 可行域 ----
        y_ref = 0.0
        v_ref = 0.0
        a_ref = 0.0
        if args.v_cmd > 0.0:
            h = args.z_target
            g = 9.81
            # 当前 ZMP 相对支撑中心的位置决定还能往前冲多少
            zmp = d.qpos[1] - h / g * 0.0
            a_des = 2.0 * (args.v_cmd - d.qvel[1])
            a_des = float(np.clip(a_des, -args.a_max, args.a_max))
            # 若加速度会让 ZMP 越界，则截断
            zmp_if = d.qpos[1] - h / g * a_des
            if zmp_if > args.zmp_margin:
                a_des = (d.qpos[1] - args.zmp_margin) * g / h
            if zmp_if < -args.zmp_margin:
                a_des = (d.qpos[1] + args.zmp_margin) * g / h
            v_ref = d.qvel[1] + a_des * 0.05
            y_ref = d.qpos[1] + v_ref * 0.05
            a_ref = a_des
            # 目标位置跟随（把 y 参考项交给 MPC）
            mpc_y = y_ref
            mpc_v = v_ref
            mpc_a = a_ref
        else:
            mpc_y = 0.0
            mpc_v = 0.0
            mpc_a = 0.0

        e_z = args.z_target - d.qpos[2]
        Fz_d = mt * (args.kp_z * e_z - args.kd_z * d.qvel[2]) + mt * 9.81
        if args.v_cmd > 0.0:
            Fy_d = mt * (args.kp_y * (mpc_y - d.qpos[1]) + args.kd_y * (mpc_v - d.qvel[1]) + mpc_a)
        else:
            Fy_d = mt * (args.kp_y * (0.0 - d.qpos[1]) - args.kd_y * d.qvel[1])
        Mx_d = -(args.kp_att * roll + args.kd_att * d.qvel[3]) * mt
        My_d = -(args.kp_att * pitch + args.kd_att * d.qvel[4]) * mt

        F = allocate(Fy_d, Fz_d, Mx_d, My_d)
        # 可行性校验：某腿力矩超限就按比例缩小该腿的力，把缺口补到其他腿
        taus = {}
        for i, L in enumerate(LEGS):
            J = foot_jac(L)
            taus[L] = J.T @ F[i]
        for L in LEGS:
            tmax = max(abs(taus[L][0]), abs(taus[L][1]))
            if tmax > args.tau_max:
                i = LEGS.index(L)
                F[i] *= args.tau_max / tmax
        # 补偿竖直力缺口
        deficit = Fz_d - F[:, 1].sum()
        if deficit > 0:
            for i in range(4):
                F[i, 1] += deficit / 4.0
        for i, L in enumerate(LEGS):
            J = foot_jac(L)
            tau = J.T @ F[i]
            d.ctrl[act(L, "rear")] = np.clip(-tau[0], -args.tau_max, args.tau_max)
            d.ctrl[act(L, "front")] = np.clip(-tau[1], -args.tau_max, args.tau_max)
        tau_hist.append([d.ctrl[i] for i in range(8)])

        mujoco.mj_step(m, d)
        z_hist.append(float(d.qpos[2]))
        y_hist.append(float(d.qpos[1]))
        rp_hist.append((float(roll), float(pitch)))
        t += dt
        if renderer is not None and k % 20 == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
        if viewer is not None and k % 10 == 0:
            viewer.sync()
            if not viewer.is_running():
                break
        k += 1
        if k % 500 == 0:
            print(f"  t={t:4.1f}s z={d.qpos[2]:.3f} roll={np.degrees(roll):+5.1f}° "
                  f"pitch={np.degrees(pitch):+5.1f}°")

    z = np.array(z_hist)
    T = np.array(tau_hist)
    print(f"\n机身高度 {z.min():.3f}~{z.max():.3f}（末段波动 {z[-500:].std()*1000:.1f} mm）")
    print(f"力矩峰值 {np.abs(T).max():.1f} N·m   平均 {np.abs(T).mean():.1f} N·m")
    y_arr = np.array(y_hist) if y_hist else np.array([0.0])
    print(f"前进 {y_arr[-1]-y_arr[0]:+.3f} m   末速 {d.qvel[1]:+.3f} m/s   最大侧移 {np.abs(y_arr-y_arr[0]).max()*1000:.1f} mm")
    if args.push_force or args.push_torque:
        y = np.array(y_hist)
        rp = np.array(rp_hist)
        i0 = int(args.push_start / dt)
        i1 = int((args.push_start + args.push_time) / dt)
        y_max = np.abs(y - y[0]).max()
        ang_max = np.degrees(np.abs(rp[:, 0] - rp[0, 0]).max())
        # 恢复时间：回到扰动前 5% 范围内
        y_pre = y[max(i0 - 200, 0):i0].mean()
        band = max(0.005, 0.05 * y_max)
        idx = np.where(np.abs(y[i1:] - y_pre) > band)[0]
        settle = (idx[-1] * dt) if len(idx) else 0.0
        print(f"扰动：{args.push_force:+g} N / {args.push_torque:+g} N·m，持续 {args.push_time}s")
        print(f"  最大侧移 {y_max*1000:.1f} mm   最大 roll {ang_max:.1f}°   恢复时间 {settle:.2f} s")
    if frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"GIF: {args.gif}")


if __name__ == "__main__":
    main()
