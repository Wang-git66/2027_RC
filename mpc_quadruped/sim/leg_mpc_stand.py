#!/usr/bin/env python3
"""MPC 站立测试（第 1 轮）—— 只验证「接触力 QP」本身对不对

链路：
    SRB 模型 A/B（srb_mpc.py） -> N 步 QP（摩擦锥 + 力限） -> 四足接触力
    -> tau = -J^T f -> 8 个关节力矩 -> MuJoCo

这一轮刻意不做接触时序/摆动腿：四脚全程着地，只测
    给定高度/姿态目标时，MPC 能不能把机身稳住、不发散。

用法：
  python3 sim/leg_mpc_stand.py --duration 10
  python3 sim/leg_mpc_stand.py --check-model --duration 3     # 先验证 A/B 和 MuJoCo 一致
  python3 sim/leg_mpc_stand.py --view --duration 20
  python3 sim/leg_mpc_stand.py --push-force 60 --push-time 0.2 --duration 8

判定标准（--duration 内）：
  高度误差 |z−z_ref| < 5 mm、|roll|,|pitch| < 3°、水平漂移 < 5 cm、无翻倒
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK            # noqa: E402
from qp_solve import QP                            # noqa: E402
from srb_mpc import SRB, SRBMPC, G, composite_inertia  # noqa: E402


def setup(mujoco, z_target, friction=1.2):
    path = build(z_target, False, free=True, friction=friction)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    for ai in range(m.nu):
        m.actuator_gainprm[ai, 0] = 1.0
        m.actuator_biasprm[ai, :] = 0.0
        m.actuator_ctrlrange[ai] = [-80.0, 80.0]
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_solref[gi] = [0.002, 1.0]
    d.qpos[0:3] = [0, 0, z_target]
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    return m, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-target", type=float, default=None,
                    help="机身高度目标（默认=预稳后的实际高度）")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--mpc-hz", type=float, default=50.0, help="MPC 求解频率")
    ap.add_argument("--horizon", type=int, default=15, help="MPC 步数 N")
    ap.add_argument("--mu", type=float, default=0.6, help="摩擦系数")
    ap.add_argument("--fz-min", type=float, default=1.0)
    ap.add_argument("--fz-max", type=float, default=120.0)
    ap.add_argument("--tau-max", type=float, default=60.0)
    ap.add_argument("--force-gain", type=float, default=0.92,
                    help="tau 增益标定：实测地面反力/指令力 = 1.085，取倒数 0.92 补偿；"
                         "1.0 表示不补偿（会留下 ~5mm 高度偏差）")
    ap.add_argument("--w-pos", type=float, nargs=2, default=[60.0, 800.0],
                    help="y/z 位置权重")
    ap.add_argument("--w-att", type=float, nargs=2, default=[600.0, 600.0],
                    help="roll/pitch 权重")
    ap.add_argument("--w-vel", type=float, nargs=2, default=[10.0, 40.0],
                    help="vy/vz 权重")
    ap.add_argument("--w-rate", type=float, nargs=2, default=[5.0, 5.0],
                    help="wx/wy 权重")
    ap.add_argument("--w-force", type=float, default=1e-3, help="接触力偏差权重 R")
    ap.add_argument("--settle-steps", type=int, default=600, help="切换 MPC 前的关节 PD 预稳步数")
    ap.add_argument("--push-force", type=float, default=0.0, help="阶跃扰动力 N（+y）")
    ap.add_argument("--push-torque", type=float, default=0.0, help="阶跃扰动力矩 N·m（绕 x）")
    ap.add_argument("--push-start", type=float, default=3.0)
    ap.add_argument("--push-time", type=float, default=0.2)
    ap.add_argument("--check-model", action="store_true", help="先对比 SRB 预测加速度与 MuJoCo")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--gif", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    import mujoco

    z0 = 0.28 if args.z_target is None else args.z_target
    m, d = setup(mujoco, z0)
    dt = float(m.opt.timestep)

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

    def jdof(L, k):
        return m.jnt_dofadr[jidx(L, k)]

    # ---- 站立位形 + 关节 PD 预稳（闭链收敛，脚落到地面）----
    q_stand = {}
    for L in LEGS:
        legs[L].last = None
        q_stand[L] = legs[L].ik(np.array([0.0, -z0]), np.zeros(2))
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)

    for _ in range(args.settle_steps):
        for L in LEGS:
            for k, ref in (("rear", q_stand[L][0]), ("front", q_stand[L][1])):
                ai, jid = act(L, k), jidx(L, k)
                q = d.qpos[m.jnt_qposadr[jid]]
                dq = d.qvel[m.jnt_dofadr[jid]]
                d.ctrl[ai] = 40.0 * (ref - q) - 2.0 * dq
        mujoco.mj_step(m, d)

    # ---- 足端雅可比（闭链机构：足端相对两个大腿角，几何 FK 差分）----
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

    # ---- 足端 FK 与 site 是否一致（闭链是否真的闭合）----
    # 注意：LegIK.foot() 返回的是「相对髋部」的坐标，不是世界系
    fk_err = {}
    for L in LEGS:
        f = legs[L].foot(d.qpos[legs[L].adr[0]], d.qpos[legs[L].adr[1]])
        s = d.site_xpos[legs[L].site]
        fk_err[L] = float(np.linalg.norm(f + legs[L].hip - s)) if f is not None else float("nan")

    mass, com, I = composite_inertia(m, d)
    feet = np.array([d.site_xpos[legs[L].site] for L in LEGS])
    srb = SRB(mass, com, I, feet, g=G)
    z_ref = args.z_target if args.z_target is not None else float(d.qpos[2])
    args.z_target = z_ref
    x_ref = np.array([0.0, z_ref, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], float)

    print(f"模型：m={mass:.3f} kg  Ixx={I[0,0]:.4f} Iyy={I[1,1]:.4f} kg·m²")
    print(f"质心 {np.round(com,4)}   足端相对质心:\n{np.round(srb.r,4)}")
    print(f"预稳后 z={d.qpos[2]:.4f} m  FK-site 误差 {max(fk_err.values())*1000:.2f} mm")
    print(f"MPC: N={args.horizon} dt={1/args.mpc_hz*1000:.0f} ms "
          f"({1/args.mpc_hz*args.horizon:.2f} s 视野)  μ={args.mu}  "
          f"fz∈[{args.fz_min},{args.fz_max}] N")

    # ---- 可选：接触力传递标定（指令力 vs 地面反力）----
    def apply_forces(ff, gain):
        for i, L in enumerate(LEGS):
            J = foot_jac(L)
            tau = J.T @ ff[i]
            for j, k in enumerate(("rear", "front")):
                val = -tau[j] * gain
                if abs(val) > args.tau_max:
                    val = np.clip(val, -args.tau_max, args.tau_max)
                d.ctrl[act(L, k)] = val

    floor_ids = [gi for gi in range(m.ngeom)
                 if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE]

    def ground_fz0():
        tot, f6 = 0.0, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in floor_ids or c.geom2 in floor_ids:
                mujoco.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return tot

    if args.check_model:
        print("\n[力传递标定] 施加 ΣFz=mg 的力矩指令，用机身初始竖直加速度反推传函")
        print("  （稳态下地面反力恒等于 mg，无法反映传函，必须在力阶跃的瞬间读加速度）")
        qpos0, qvel0 = d.qpos.copy(), d.qvel.copy()
        ks = []
        for scale in (1.0, 1.15):
            d.qpos[:], d.qvel[:] = qpos0, qvel0
            mujoco.mj_forward(m, d)
            ff = np.tile([0.0, mass * G / 4 * scale], (len(LEGS), 1))
            apply_forces(ff, 1.0)
            mujoco.mj_forward(m, d)
            az = float(d.qacc[2])
            k = (az + G) / (ff[:, 1].sum() / mass)
            ks.append(k)
            print(f"  指令 ΣFz={ff[:, 1].sum():6.1f} N  理论 az=0  "
                  f"实测 az={az:+.3f} m/s²  ->  传函 k={k:.3f}")
        k = float(np.mean(ks))
        print(f"  传函 k={k:.3f} -> 建议 --force-gain {1.0/k:.3f}"
              f"（当前 {args.force_gain}）")
        d.qpos[:], d.qvel[:] = qpos0, qvel0
        d.qfrc_applied[:] = 0.0
        mujoco.mj_forward(m, d)
        print(f"  已恢复标定前状态 z={d.qpos[2]:.4f}\n")

    # ---- MPC ----
    mpc = SRBMPC(N=args.horizon, dt=1.0 / args.mpc_hz,
                 q_pos=tuple(args.w_pos), q_att=tuple(args.w_att),
                 q_vel=tuple(args.w_vel), q_rate=tuple(args.w_rate),
                 r_force=args.w_force, mu=args.mu,
                 fz_min=args.fz_min, fz_max=args.fz_max,
                 mass=mass, g=G, n_feet=len(LEGS))
    mpc.build(srb, x_ref)
    print(f"QP: 变量 {args.horizon*8}  约束 {args.horizon*16}  "
          f"u_nom 每脚 {mpc.fz_nom:.2f} N\n")

    floor_id = -1
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            floor_id = gi

    def ground_fz():
        """地面竖直反力（接触法向力之和），用于和 MPC 指令力对照"""
        tot = 0.0
        f6 = np.zeros(6, dtype=np.float64)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == floor_id or c.geom2 == floor_id:
                mujoco.mj_contactForce(m, d, i, f6)
                tot += f6[0]          # MuJoCo 接触系：0 号分量是法向
        return tot

    decim = max(1, int(round(1.0 / (args.mpc_hz * dt))))
    base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_bid < 0:
        base_bid = 1

    viewer = None
    renderer = cam = None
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

    n_steps = int(round(args.duration / dt))
    f = np.tile([0.0, mpc.fz_nom], len(LEGS))
    z_h, y_h, rp_h, tau_h, f_h = [], [], [], [], []
    solve_ms, iters, n_clip, n_bad = [], [], 0, 0
    gz_h, cmd_h = [], []
    t = 0.0
    t_wall0 = time.perf_counter()

    for step in range(n_steps):
        w, xq, yq, zq = d.qpos[3:7]
        roll = np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq))
        pitch = np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1))

        pushing = args.push_start <= t < args.push_start + args.push_time
        d.xfrc_applied[:] = 0.0
        if pushing:
            if args.push_force:
                d.xfrc_applied[base_bid, 1] = args.push_force
            if args.push_torque:
                d.xfrc_applied[base_bid, 3] = args.push_torque

        if step % decim == 0:
            x0 = np.array([d.qpos[1], d.qpos[2], roll, pitch,
                           d.qvel[1], d.qvel[2], d.qvel[3], d.qvel[4]])
            t0 = time.perf_counter()
            u, info = mpc.solve(x0)
            solve_ms.append((time.perf_counter() - t0) * 1e3)
            iters.append(info["iters"])
            if not info.get("converged", True):
                n_bad += 1
            f = u.reshape(len(LEGS), 2)
            # 用最新足端位置更新模型的力臂（站立时变化很小，但保持一致）
            srb.set_feet(np.array([d.site_xpos[legs[L].site] for L in LEGS]))

        # ---- 接触力 -> 关节力矩 ----
        for i, L in enumerate(LEGS):
            J = foot_jac(L)
            tau = J.T @ f[i]
            for j, k in enumerate(("rear", "front")):
                val = -tau[j] * args.force_gain
                if abs(val) > args.tau_max:
                    n_clip += 1
                    val = np.clip(val, -args.tau_max, args.tau_max)
                d.ctrl[act(L, k)] = val
        tau_h.append([d.ctrl[i] for i in range(m.nu)])

        cmd_h.append(float(f[:, 1].sum()))
        mujoco.mj_step(m, d)
        gz_h.append(ground_fz())
        z_h.append(float(d.qpos[2]))
        y_h.append(float(d.qpos[1]))
        rp_h.append((float(roll), float(pitch)))
        f_h.append(f.copy())
        t += dt

        if renderer is not None and step % 20 == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
        if viewer is not None and step % 10 == 0:
            viewer.sync()
            if not viewer.is_running():
                break
        if step % int(round(0.5 / dt)) == 0:
            print(f"  t={t:5.2f}s z={d.qpos[2]:.4f} y={d.qpos[1]*1000:+6.1f}mm "
                  f"roll={np.degrees(roll):+5.2f}° pitch={np.degrees(pitch):+5.2f}° "
                  f"ΣFz指令={f[:,1].sum():6.1f} 实测={gz_h[-1]:6.1f}N  QP {iters[-1] if iters else 0}次/"
                  f"{solve_ms[-1] if solve_ms else 0:.1f}ms")

    # ---- 汇总 ----
    z = np.array(z_h); y = np.array(y_h); rp = np.array(rp_h)
    T = np.array(tau_h); F = np.array(f_h); S = np.array(solve_ms)
    n_tail = min(len(z), int(2.0 / dt))
    z_err = z - args.z_target
    print("\n=== 站立测试结果 ===")
    print(f"高度：z 范围 {z.min():.4f}~{z.max():.4f} m，末段均值 {z[-n_tail:].mean():.4f} "
          f"（目标 {args.z_target:.4f}），RMS 误差 {np.sqrt((z_err**2).mean())*1000:.2f} mm，"
          f"末段抖动 {z[-n_tail:].std()*1000:.2f} mm")
    print(f"姿态：|roll|max {np.degrees(np.abs(rp[:,0]).max()):.2f}°  "
          f"|pitch|max {np.degrees(np.abs(rp[:,1]).max()):.2f}°")
    print(f"水平：y 漂移 {np.abs(y - y[0]).max()*1000:.1f} mm（末值 {(y[-1]-y[0])*1000:+.1f} mm）")
    print(f"力矩：峰值 {np.abs(T).max():.1f} N·m（限幅 {args.tau_max}，触发 {n_clip} 次）")
    print(f"接触力：ΣFz 均值 {F[:,:,1].sum(1).mean():.1f} N（mg={mass*G:.1f}），"
          f"Fz 范围 {F[:,:,1].min():.1f}~{F[:,:,1].max():.1f} N，"
          f"|Fy|max {np.abs(F[:,:,0]).max():.1f} N")
    cone_ok = np.all(F[:, :, 1] >= args.fz_min - 1e-9) and \
              np.all(np.abs(F[:, :, 0]) <= args.mu * F[:, :, 1] + 1e-6)
    print(f"约束：摩擦锥/力限 {'全部满足 ✅' if cone_ok else '有违反 ❌'}")
    gz = np.array(gz_h); cmd = np.array(cmd_h)
    # 用末段（稳态）比较指令力与地面反力
    ratio = gz[-n_tail:].mean() / max(cmd[-n_tail:].mean(), 1e-9)
    print(f"稳态力平衡：地面反力 {gz[-n_tail:].mean():.1f} N / MPC 指令 "
          f"{cmd[-n_tail:].mean():.1f} N = {ratio:.3f}"
          f"（偏离 1 说明存在静态高度偏差；--force-gain 1.0 时会看到 ~1.08）")
    print(f"QP：平均 {S.mean():.2f} ms（最大 {S.max():.2f} ms），平均 {np.mean(iters):.1f} 次迭代，"
          f"未收敛 {n_bad}/{len(iters)}")
    print(f"实时率：{(time.perf_counter()-t_wall0)/max(t,1e-6):.2f}× 实时")

    fell = (z.min() < 0.2) or (np.abs(rp[:, 0]).max() > np.radians(60))
    if args.push_force or args.push_torque:
        i1 = min(len(z), int((args.push_start + args.push_time) / dt))
        y0p = y[max(i1 - 200, 0):i1].mean()
        dev = np.abs(y - y0p)
        over = np.where(np.abs(z[i1:] - z_ref) > 0.002)[0]
        rec_z = (over[-1] + 1) * dt if len(over) else 0.0
        print(f"扰动：{args.push_force:+g} N / {args.push_torque:+g} N·m，持续 {args.push_time}s")
        print(f"  最大侧移 {dev.max()*1000:.1f} mm，残余 {(y[-1]-y0p)*1000:+.1f} mm，"
              f"最大 roll {np.degrees(np.abs(rp[:,0]-rp[0,0]).max()):.2f}°，"
              f"高度恢复 {rec_z:.2f} s，{'翻倒 ❌' if fell else '未翻倒 ✅'}")
        print("  （不迈步时位置无法拉回，能恢复高度/姿态即算通过）")

    pr = bool(args.push_force or args.push_torque)
    roll_lim = np.radians(6) if pr else np.radians(3)
    drift_ok = True if pr else (np.abs(y - y[0]).max() < 0.05)
    ok = (np.sqrt((z_err**2).mean()) < 0.005
          and np.abs(rp[:, 0]).max() < roll_lim
          and np.abs(rp[:, 1]).max() < roll_lim
          and drift_ok and not fell and cone_ok)
    print("判定：", "通过 ✅" if ok else "未通过 ❌")

    if frames:
        from PIL import Image
        imgs = [Image.fromarray(fr) for fr in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"GIF: {args.gif}")


if __name__ == "__main__":
    main()
