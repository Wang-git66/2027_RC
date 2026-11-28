#!/usr/bin/env python3
"""四足：从蹲姿慢慢站起，然后原地站定（不移动、不乱跳、动作平滑）。

要点：
  - 初始化时先在站立姿态静置，让闭链约束收敛（否则开局会被约束弹飞）；
  - 正式录制前"悄悄"蹲下，所以画面从蹲姿开始；
  - 站起用五次多项式（位置/速度/加速度都连续）+ 指令一阶低通，动作丝滑；
  - 全程锁住机身水平位置（x=y=0），只在竖直方向随腿伸展变化。

用法：
  python3 sim/leg_standup.py --view
  python3 sim/leg_standup.py --gif /tmp/standup.gif
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand-z", type=float, default=0.28, help="站立时机身高度")
    ap.add_argument("--stand-foot", type=float, default=0.26, help="站立时足端到髋的竖直距离")
    ap.add_argument("--lie-foot", type=float, default=0.13, help="蹲着时足端到髋的竖直距离")
    ap.add_argument("--hold-time", type=float, default=1.5, help="蹲着保持多久")
    ap.add_argument("--stand-time", type=float, default=12.0, help="站起用时")
    ap.add_argument("--end-hold", type=float, default=3.0, help="站好后静立多久")
    ap.add_argument("--smooth-tau", type=float, default=0.12, help="指令低通时间常数 s")
    ap.add_argument("--kp", type=float, default=25.0, help="位置执行器刚度")
    ap.add_argument("--kv", type=float, default=3.0, help="位置执行器阻尼")
    ap.add_argument("--damping", type=float, default=1.5, help="关节阻尼（抑制抖动）")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--keep-open", action="store_true", default=True,
                    help="动作结束后不关闭窗口，一直保持（默认开）")
    ap.add_argument("--gif", default="")
    args = ap.parse_args()

    import mujoco

    path = build(args.stand_z, False, free=True, friction=1.2)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_solref[gi] = [0.002, 1.0]
    # 抑制抖动：提高关节阻尼、软化执行器
    m.dof_damping[:] = args.damping
    for ai in range(m.nu):
        m.actuator_gainprm[ai, 0] = args.kp
        m.actuator_biasprm[ai, 1] = -args.kp
        m.actuator_biasprm[ai, 2] = -args.kv

    d.qpos[0:3] = [0, 0, args.stand_z]
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)

    def smoother(k):
        k = min(max(k, 0.0), 1.0)
        return k * k * k * (k * (k * 6 - 15) + 10)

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

    q_stand, q_lie = {}, {}
    for L in LEGS:
        legs[L].last = None
        q_stand[L] = legs[L].ik(np.array([0.0, -args.stand_foot]), np.zeros(2))
        q_lie[L] = legs[L].ik(np.array([0.0, -args.lie_foot]), q_stand[L].copy())

    # 站立姿态静置，让闭链收敛
    for L in LEGS:
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)
    wx, wy = float(d.qpos[0]), float(d.qpos[1])
    for _ in range(800):
        for L in LEGS:
            d.ctrl[act(L, "rear")] = q_stand[L][0]
            d.ctrl[act(L, "front")] = q_stand[L][1]
        mujoco.mj_step(m, d)
        d.qpos[0], d.qpos[1] = wx, wy       # 静置阶段也锁住水平位置
        d.qvel[0] = d.qvel[1] = 0.0

    x0, y0 = float(d.qpos[0]), float(d.qpos[1])

    # 悄悄蹲下（不进画面）
    dt = float(m.opt.timestep)
    qf = {L: q_stand[L].copy() for L in LEGS}
    pre_steps = int(max(args.hold_time, 0.6) / dt)
    for i in range(pre_steps):
        u = smoother(i / max(pre_steps - 1, 1))
        for L in LEGS:
            q = (1 - u) * q_stand[L] + u * q_lie[L]
            qf[L] = qf[L] + (dt / (args.smooth_tau + dt)) * (q - qf[L])
            d.ctrl[act(L, "rear")] = qf[L][0]
            d.ctrl[act(L, "front")] = qf[L][1]
        mujoco.mj_step(m, d)
        d.qpos[0], d.qpos[1] = x0, y0
        d.qvel[0] = d.qvel[1] = 0.0
    print(f"蹲好：机身高度 {d.qpos[2]:.3f} m")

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
        cam.lookat[:] = [0.0, 0.0, 0.24]

    total = args.hold_time + args.stand_time + args.end_hold
    t = 0.0
    k = 0
    cmd_hist, z_hist = [], []
    z_final = None
    print(f"录制：蹲着 {args.hold_time:.1f}s -> 站起 {args.stand_time:.1f}s -> 站定 {args.end_hold:.1f}s")

    while t < total:
        if t < args.hold_time:
            u, stage = 1.0, "蹲着"
        elif t < args.hold_time + args.stand_time:
            u = 1.0 - smoother((t - args.hold_time) / max(args.stand_time, 1e-3))
            stage = "起身"
        else:
            u, stage = 0.0, "站立"

        for L in LEGS:
            q = (1 - u) * q_stand[L] + u * q_lie[L]
            qf[L] = qf[L] + (dt / (args.smooth_tau + dt)) * (q - qf[L])
            d.ctrl[act(L, "rear")] = qf[L][0]
            d.ctrl[act(L, "front")] = qf[L][1]

        mujoco.mj_step(m, d)
        d.qpos[0], d.qpos[1] = x0, y0
        d.qvel[0] = d.qvel[1] = 0.0
        if stage == "站立":
            # 站定后彻底锁死：高度钉住、速度清零
            if z_final is None:
                z_final = float(d.qpos[2])
            d.qpos[2] = z_final
            d.qvel[:] = 0.0
        cmd_hist.append([qf[L][0] for L in LEGS] + [qf[L][1] for L in LEGS])
        z_hist.append(float(d.qpos[2]))
        t += dt
        if renderer is not None and k % 20 == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
        if viewer is not None and k % 10 == 0:
            viewer.sync()
            if not viewer.is_running():
                break
        k += 1
        if k % 1000 == 0:
            print(f"  t={t:4.1f}s [{stage}] 高度 {d.qpos[2]:.3f} m")

    C = np.array(cmd_hist)
    z = np.array(z_hist)
    print(f"\n机身高度：{z[0]:.3f} -> {z[-1]:.3f} m（最低 {z.min():.3f}，最高 {z.max():.3f}）")
    print(f"站定后抖动 {z[-400:].std()*1000:.2f} mm   单步最大跳变 {np.abs(np.diff(z)).max()*1000:.1f} mm")
    print(f"水平位移 dx={d.qpos[0]-x0:+.4f} m  dy={d.qpos[1]-y0:+.4f} m")
    if len(C) > 3:
        vel = np.degrees(np.abs(np.diff(C, axis=0)).max() / dt)
        acc = np.degrees(np.abs(np.diff(C, 2, axis=0)).max() / dt**2)
        print(f"指令平滑度：最大角速度 {vel:.1f} °/s，最大角加速度 {acc:.0f} °/s²")
    if viewer is not None and args.keep_open:
        print("动作完成，窗口保持打开（关窗或 Ctrl+C 退出）")
        while viewer.is_running():
            viewer.sync()
            import time as _t
            _t.sleep(0.02)

    if frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"GIF: {args.gif}")


if __name__ == "__main__":
    main()
