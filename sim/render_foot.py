"""Close-up render of the closed-chain foot; print closure-site gaps."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image
from leg_trot import build, LegIK, LEGS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
Z0 = 0.30
path = build(Z0, False, free=True, friction=1.2)
src = open(path, encoding="utf-8").read()
lights = (
    '<light name="dsh_key" pos="1.1 -1.2 1.9" dir="-0.55 0.6 -1" diffuse="0.95 0.95 0.95" specular="0.35 0.35 0.35" castshadow="true"/>\n'
    '<light name="dsh_fill" pos="-1.3 0.9 1.3" dir="0.65 -0.45 -1" diffuse="0.45 0.45 0.5"/>\n'
    '<light name="dsh_rim" pos="0.2 1.6 0.9" dir="0 -0.75 -0.75" diffuse="0.35 0.35 0.35"/>\n'
)
src = src.replace("<worldbody>", "<worldbody>\n" + lights, 1)
rpath = path.replace("_leg_trot.xml", "_render.xml")
open(rpath, "w", encoding="utf-8").write(src)

m = mujoco.MjModel.from_xml_path(rpath)
d = mujoco.MjData(m)
for ai in range(m.nu):
    m.actuator_gainprm[ai, 0] = 1.0
    m.actuator_biasprm[ai, :] = 0.0
legs = {L: LegIK(m, d, L) for L in LEGS}
for L in LEGS:
    legs[L].last = None
d.qpos[0:3] = [0, 0, Z0]
d.qpos[3:7] = [1, 0, 0, 0]
q_stand = {}
for L in LEGS:
    q_stand[L] = legs[L].ik(np.array([0.0, -Z0]), np.zeros(2))
    d.qpos[legs[L].adr[0]], d.qpos[legs[L].adr[1]] = q_stand[L]
mujoco.mj_forward(m, d)
site_ids = list(range(m.nsite))
for L in LEGS:
    best = min(site_ids, key=lambda si: np.linalg.norm(d.site_xpos[si] - legs[L].hip))
    legs[L].site = best
    site_ids.remove(best)
for _ in range(500):
    d.qpos[0:3] = [0, 0, Z0]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qvel[0:6] = 0
    for L in LEGS:
        for k, ref in (("rear", q_stand[L][0]), ("front", q_stand[L][1])):
            ai = LEGS.index(L) * 2 + (0 if k == "rear" else 1)
            jid = m.actuator_trnid[ai, 0]
            q = d.qpos[m.jnt_qposadr[jid]]
            dq = d.qvel[m.jnt_dofadr[jid]]
            d.ctrl[ai] = 40.0 * (ref - q) - 2.0 * dq
    mujoco.mj_step(m, d)
d.qpos[0:3] = [0, 0, Z0]
d.qvel[:] = 0
mujoco.mj_forward(m, d)

pairs = [("closure_002_a_site", "closure_002_b_site"),
         ("closure_003_a_site", "closure_003_b_site"),
         ("closure_003_003_a_site", "closure_003_003_b_site"),
         ("closure_004_a_site", "closure_004_b_site")]
for a, b in pairs:
    ia = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, a)
    ib = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, b)
    p1, p2 = d.site_xpos[ia], d.site_xpos[ib]
    print(a, b, "gap", float(np.linalg.norm(p1 - p2)), "p1", np.round(p1, 4), "p2", np.round(p2, 4))

r = mujoco.Renderer(m, height=800, width=1000)
for name, L, az, el, dist in (("FL_side", "FL", 165, -12, 0.18),
                              ("FL_front", "FL", 250, -18, 0.20),
                              ("FR_side", "FR", 195, -12, 0.18)):
    look = d.site_xpos[legs[L].site].copy()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    cam.lookat[:] = look
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(os.path.join(OUT, f"foot_{name}.png"))
    print("saved", name, "look", np.round(look, 4))
