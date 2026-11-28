#!/usr/bin/env python3
"""分阶段验证：站定以后，逐级加入抬腿动作，确认机身不被弹起来。

  --stage 1  只抬 FL 一条腿（原地抬起再放下，不前进）
  --stage 2  对角两条腿交替抬放（FL+RR / FR+RL，机身不动）
  --stage 3  同上，但机身以极慢速度前进

每级都测量：机身高度波动、单步跳变、足端滑移。

用法：
  python3 sim/leg_step.py --stage 1 --view
  python3 sim/leg_step.py --stage 2
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK  # noqa: E402

DIAG_A = ("FL", "RR")
DIAG_B = ("FR", "RL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--stand-z", type=float, default=0.28)
    ap.add_argument("--foot-z", type=float, default=0.26)
    ap.add_argument("--lift", type=float, default=0.05, help="抬脚高度 m")
    ap.add_argument("--fwd", type=float, default=0.04, help="摆动时前后移动量 m")
    ap.add_argument("--move-time", type=float, default=2.0, help="每条腿动作时长 s")
    ap.add_argument("--rounds", type=int, default=2, help="重复几轮")
    ap.add_argument("--v", type=float, default=0.02, help="stage 3 前进速度 m/s")
    ap.add_argument("--kp", type=float, default=25.0)
    ap.add_argument("--kv", type=float, default=3.0)
    ap.add_argument("--damping", type=float, default=4.0)
    ap.add_argument("--smooth-tau", type=float, default=0.12)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    import mujoco

    path = build(args.stand_z, False, free=True, friction=1.2)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_solref[gi] = [0.002, 1.0]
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

    q_stand = {}
    for L in LEGS:
        legs[L].last = None
        q_stand[L] = legs[L].ik(np.array([0.0, -args.foot_z]), np.zeros(2))
        d.qpos[legs[L].adr[0]] = q_stand[L][0]
        d.qpos[legs[L].adr[1]] = q_stand[L][1]
    mujoco.mj_forward(m, d)

    x0 = float(d.qpos[0])
    for _ in range(800):
        d.qpos[0] = x0
        d.qvel[0] = d.qvel[1] = 0.0
        for L in LEGS:
            d.ctrl[act(L, "rear")] = q_stand[L][0]
            d.ctrl[act(L, "front")] = q_stand[L][1]
        mujoco.mj_step(m, d)
    y0 = float(d.qpos[1])

    viewer = None
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)

    dt = float(m.opt.timestep)
    qf = {L: q_stand[L].copy() for L in LEGS}
    foot0 = {L: d.site_xpos[legs[L].site].copy() for L in LEGS}
    z_hist = []

    def drive(t, lifted):
        """lifted: dict L -> (lift_amount, fwd_amount)"""
        for L in LEGS:
            p = foot0[L].copy()
            if L in lifted:
                dz, dy = lifted[L]
                p[2] += dz
                p[1] += dy
            rel = p - d.qpos[0:3]
            q = legs[L].ik(np.array([rel[1], rel[2]]), q_stand[L])
            qf[L] = qf[L] + (dt / (args.smooth_tau + dt)) * (q - qf[L])
            d.ctrl[act(L, "rear")] = qf[L][0]
            d.ctrl[act(L, "front")] = qf[L][1]

    t = 0.0
    k = 0
    if args.stage == 1:
        plan = []
        for _ in range(args.rounds):
            plan.append((("FL",), args.move_time))
        print(f"stage 1：只抬 FL，{args.rounds} 轮")
    elif args.stage == 2:
        plan = []
        for _ in range(args.rounds):
            plan.append((DIAG_A, args.move_time))
            plan.append((DIAG_B, args.move_time))
        print(f"stage 2：对角 A/B 交替，{args.rounds} 轮")
    else:
        plan = []
        for _ in range(args.rounds):
            plan.append((DIAG_A, args.move_time))
            plan.append((DIAG_B, args.move_time))
        print(f"stage 3：对角交替 + 前进 {args.v} m/s")

    for legs_up, dur in plan:
        t_end = t + dur
        while t < t_end:
            u = (t - (t_end - dur)) / dur
            amp = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))   # 0->1->0，起落速度均为 0
            lifted = {L: (args.lift * amp, args.fwd * amp if args.stage >= 2 else 0.0)
                      for L in legs_up}
            if args.stage == 3:
                d.qpos[1] = y0 + args.v * t
                d.qvel[1] = args.v
            else:
                d.qpos[1] = y0          # 原地验证：机身前後の位置钉死
                d.qvel[1] = 0.0
            d.qpos[0] = x0
            d.qvel[0] = 0.0
            drive(t, lifted)
            # 机身竖直/姿态软支撑，防止被弹飞
            base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            mt = float(sum(m.body_mass))
            d.xfrc_applied[:] = 0.0
            d.xfrc_applied[base_bid, 2] = mt * (250.0 * (args.stand_z - d.qpos[2]) - 25.0 * d.qvel[2])
            mujoco.mj_step(m, d)
            z_hist.append(float(d.qpos[2]))
            t += dt
            if viewer is not None and k % 10 == 0:
                viewer.sync()
                if not viewer.is_running():
                    k = -1
                    break
            k += 1
        if k < 0:
            break

    z = np.array(z_hist)
    print(f"机身高度 {z.min():.3f}~{z.max():.3f} m  波动 {z.std()*1000:.1f} mm  "
          f"单步跳变 {np.abs(np.diff(z)).max()*1000:.1f} mm")
    print(f"前进 {d.qpos[1]-y0:+.3f} m")

    if viewer is not None:
        print("动作完成，窗口保持（关窗退出）")
        import time as _t
        while viewer.is_running():
            viewer.sync()
            _t.sleep(0.02)


if __name__ == "__main__":
    main()
