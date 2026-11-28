#!/usr/bin/env python3
"""标定 `τ = -Jᵀf` 的力传递增益随腿位形的变化

背景（第 1 轮）：站立位形下，给 MPC 下 ΣFz=mg 的力矩指令，机身会多出
+0.86 m/s² 的竖直加速度 —— 说明实际足端力比指令大 8.9%。第 2 轮发现这个
增益在行走位形下会变，常数补偿不够。

测量方法：
    1. 把机器人摆到某个高度、关节 PD 预稳（四脚着地）；
    2. 施加 ΣFz = mg 的力矩指令，**在力阶跃的瞬间**读机身竖直加速度 az：
           k = (az + g) · m / ΣFz
       稳态下地面反力恒等于 mg，测不出传函，必须用加速度。
    3. 每个高度测两个力幅，确认线性。

输出 k 随腿长（髋到足端距离）的变化，并拟合 k(d) 供控制器逐腿补偿。

用法：
  python3 sim/calib_force.py
  python3 sim/calib_force.py --zs 0.24 0.26 0.28 0.30 0.32
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from leg_trot import LEGS, build, LegIK          # noqa: E402


def measure(z_target, scales=(1.0, 1.15), settle=700):
    import mujoco
    path = build(z_target, False, free=True, friction=1.2)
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

    legs = {L: LegIK(m, d, L) for L in LEGS}
    site_ids = [i for i in range(m.nsite)
                if "closure" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "")]
    for _ in LEGS:
        best = None
        for L in LEGS:
            if legs[L].site is not None:
                continue
            for si in site_ids:
                dd = np.linalg.norm(d.site_xpos[si] - legs[L].hip)
                if best is None or dd < best[0]:
                    best = (dd, L, si)
        _, L, si = best
        legs[L].site = si
        site_ids.remove(si)

    def act(L, k):
        return LEGS.index(L) * 2 + (0 if k == "rear" else 1)

    q0 = {}
    for L in LEGS:
        legs[L].last = None
        q0[L] = legs[L].ik(np.array([0.0, -z_target]), np.zeros(2))
        d.qpos[legs[L].adr[0]] = q0[L][0]
        d.qpos[legs[L].adr[1]] = q0[L][1]
    mujoco.mj_forward(m, d)

    for _ in range(settle):
        for L in LEGS:
            for k, ref in (("rear", q0[L][0]), ("front", q0[L][1])):
                ai = act(L, k)
                jid = m.actuator_trnid[ai, 0]
                d.ctrl[ai] = 40.0 * (ref - d.qpos[m.jnt_qposadr[jid]]) \
                             - 2.0 * d.qvel[m.jnt_dofadr[jid]]
        mujoco.mj_step(m, d)

    mass = float(m.body_mass.sum())

    def foot_jac(L):
        leg = legs[L]
        q1, q2 = d.qpos[leg.adr[0]], d.qpos[leg.adr[1]]
        f0 = leg.foot(q1, q2)
        J = np.zeros((2, 2))
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = 1e-4
            f1 = leg.foot(q1 + dq[0], q2 + dq[1])
            J[:, i] = (f1[1:3] - f0[1:3]) / 1e-4
        return J

    def apply(ff):
        for i, L in enumerate(LEGS):
            tau = foot_jac(L).T @ ff[i]
            d.ctrl[act(L, "rear")] = -tau[0]
            d.ctrl[act(L, "front")] = -tau[1]

    qpos0, qvel0 = d.qpos.copy(), d.qvel.copy()
    ks = []
    for scale in scales:
        d.qpos[:], d.qvel[:] = qpos0, qvel0
        mujoco.mj_forward(m, d)
        ff = np.tile([0.0, mass * 9.81 / 4 * scale], (len(LEGS), 1))
        apply(ff)
        mujoco.mj_forward(m, d)
        az = float(d.qacc[2])
        ks.append((az + 9.81) * mass / ff[:, 1].sum())

    # 腿长：机身到足端的竖直距离（脚几乎在髋正下方）
    dz = float(np.mean([d.qpos[2] - d.site_xpos[legs[L].site][2] for L in LEGS]))
    return float(np.mean(ks)), dz, float(d.qpos[2]), ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zs", type=float, nargs="+",
                    default=[0.24, 0.26, 0.28, 0.30, 0.32])
    args = ap.parse_args()
    print("  z_cmd   z实际   髋-足距离   传函 k    建议补偿")
    ds, ks = [], []
    for z in args.zs:
        k, dz, z_real, all_k = measure(z)
        ds.append(dz)
        ks.append(k)
        print(f"  {z:.3f}  {z_real:.4f}  {dz:.4f}     {k:.4f}    {1.0/k:.4f}"
              f"   (两个力幅: {np.round(all_k,4)})")
    ds, ks = np.array(ds), np.array(ks)
    A = np.vstack([ds, np.ones_like(ds)]).T
    coef, *_ = np.linalg.lstsq(A, ks, rcond=None)
    pred = A @ coef
    print(f"\n线性拟合 k(d) = {coef[0]:+.4f}·d {coef[1]:+.4f}   "
          f"最大残差 {np.abs(pred-ks).max():.4f}")
    print(f"补偿 gain(d) = 1/k(d)，站立位形 d≈0.273 时 gain={1/np.interp(0.273, ds, ks):.3f}")
    print("\n用反例验证：k 波动 %.1f%%（常数补偿 0.92 只在站立位形成立）"
          % ((ks.max() - ks.min()) / ks.mean() * 100))


if __name__ == "__main__":
    main()
