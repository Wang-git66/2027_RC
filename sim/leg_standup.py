#!/usr/bin/env python3
"""四足从趴卧站起。

流程：
  1. 机身放低（0.10 m），四条腿折叠，机身贴地；
  2. 稳定 1 秒（保持趴卧）；
  3. 四条腿同步缓慢伸展，把机身顶起来；
  4. 到站立高度（0.28 m）保持。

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
    ap.add_argument("--lie-z", type=float, default=0.10, help="趴卧时机身高度")
    ap.add_argument("--stand-z", type=float, default=0.28, help="站立时机身高度")
    ap.add_argument("--lie-foot", type=float, default=0.09, help="趴卧时足端到髋的竖直距离")
    ap.add_argument("--stand-foot", type=float, default=0.26, help="站立时足端到髋的竖直距离")
    ap.add_argument("--lie-time", type=float, default=1.0, help="趴卧保持时间")
    ap.add_argument("--stand-time", type=float, default=3.0, help="起身用时")
    ap.add_argument("--hold-time", type=float, default=1.5, help="站好后保持")
    ap.add_argument("--end-hold", type=float, default=3.0, help="站起来后静立多久")
    ap.add_argument("--no-drift", action="store_true", default=True,
                    help="站起时锁住水平位置（原定不动）")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--gif", default="")
    args = ap.parse_args()

    import mujoco

    path = build(args.stand_z, False, free=True, friction=1.2)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_solref[gi] = [0.002, 1.0]

    d.qpos[0:3] = [0, 0, args.stand_z]
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)

    def smooth(k):
        k = min(max(k, 0.0), 1.0)
        return k * k * (3 - 2 * k)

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

    q_lie, q_stand = {}, {}
    for L in LEGS:
        legs[L].last = None
        q_lie[L] = legs[L].ik(np.array([0.0, -args.lie_foot]), np.zeros(2))
        q_stand[L] = legs[L].ik(np.array([0.0, -args.stand_foot]), q_lie[L])
    for L in LEGS:
        d.qpos[legs[L].adr[0]] = q_lie[L][0]
        d.qpos[legs[L].adr[1]] = q_lie[L][1]
    mujoco.mj_forward(m, d)

    # 先在站立姿态稳定 800 步（闭链收敛、脚落地）
    for L in LEGS:
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)
    for _ in range(800):
        for L in LEGS:
            d.ctrl[act(L, "rear")] = q_stand[L][0]
            d.ctrl[act(L, "front")] = q_stand[L][1]
        mujoco.mj_step(m, d)
    print(f"站立稳定后机身高度 {d.qpos[2]:.3f} m")

    # ---- 录制前先蹲下（不进画面）----
    pre_steps = int(args.lie_time / float(m.opt.timestep))
    for i in range(pre_steps):
        uu = smooth(i / max(pre_steps - 1, 1))
        for L in LEGS:
            q = (1 - uu) * q_stand[L] + uu * q_lie[L]
            d.ctrl[act(L, "rear")] = q[0]
            d.ctrl[act(L, "front")] = q[1]
        mujoco.mj_step(m, d)
    print(f"蹲好后机身高度 {d.qpos[2]:.3f} m（开始录制：蹲着 -> 站起）")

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
        cam.elevation = -12.0
        cam.distance = 1.4
        cam.lookat[:] = [0.0, 0.0, 0.25]

    x0, y0 = float(d.qpos[0]), float(d.qpos[1])
    dt = float(m.opt.timestep)
    t = 0.0
    k = 0
    z_hist = []
    print(f"蹲下 {args.lie_time:.1f}s -> 趴卧 {args.hold_time:.1f}s -> 起身 {args.stand_time:.1f}s")
    total = args.hold_time + args.stand_time + args.end_hold

    while t < total:
        if t < args.hold_time:
            u = 0.0
            stage = "蹲着"
        else:
            u = smooth((t - args.hold_time) / max(args.stand_time, 1e-3))
            stage = "起身" if t < args.hold_time + args.stand_time else "站立"

        for L in LEGS:
            q = (1 - u) * q_lie[L] + u * q_stand[L]
            d.ctrl[act(L, "rear")] = q[0]
            d.ctrl[act(L, "front")] = q[1]

        mujoco.mj_step(m, d)
        if args.no_drift:
            # 站起过程不允许水平方向移动：x/y 钉死，只让 z 随腿伸展变化
            d.qpos[0] = x0
            d.qpos[1] = y0
            d.qvel[0] = 0.0
            d.qvel[1] = 0.0
        z_hist.append(d.qpos[2])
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
            print(f"  t={t:4.1f}s [{stage}] 机身高度 {d.qpos[2]:.3f} m")

    print(f"水平位移：dx={d.qpos[0]-x0:+.4f} m  dy={d.qpos[1]-y0:+.4f} m")
    z = np.array(z_hist)
    print(f"\n机身高度：起始 {z[0]:.3f} -> 结束 {z[-1]:.3f} m")
    print(f"  最低 {z.min():.3f}  最高 {z.max():.3f}  末段标准差 {z[-500:].std()*1000:.1f} mm")
    print(f"  单步最大跳变 {np.abs(np.diff(z)).max()*1000:.1f} mm")
    if frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print(f"GIF: {args.gif}")


if __name__ == "__main__":
    main()
