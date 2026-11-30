"""Render the MuJoCo simulation model from four views (for inspection)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
from leg_trot import build, LegIK, LEGS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
os.makedirs(OUT, exist_ok=True)

Z0 = 0.30
path = build(Z0, False, free=True, friction=1.2)
src = open(path, encoding="utf-8").read()
lights = (
    '<light name="dsh_key"  pos="1.1 -1.2 1.9" dir="-0.55 0.6 -1" '
    'diffuse="0.95 0.95 0.95" specular="0.35 0.35 0.35" castshadow="true"/>\n'
    '<light name="dsh_fill" pos="-1.3 0.9 1.3" dir="0.65 -0.45 -1" '
    'diffuse="0.45 0.45 0.5" specular="0.1 0.1 0.1"/>\n'
    '<light name="dsh_rim"  pos="0.2 1.6 0.9" dir="0 -0.75 -0.75" '
    'diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>\n'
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

# assign closure site to each leg (nearest to hip), same as the stand script
site_ids = list(range(m.nsite))
for L in LEGS:
    best = min(site_ids, key=lambda si: np.linalg.norm(d.site_xpos[si] - legs[L].hip))
    legs[L].site = best
    site_ids.remove(best)

# settle passive joints with joint PD, base pinned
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
print("stand z", float(d.qpos[2]))
for L in LEGS:
    print(L, "foot", np.round(d.site_xpos[legs[L].site], 4))

renderer = mujoco.Renderer(m, height=700, width=900)

def shoot(az, el, dist, name):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    cam.lookat[:] = [0, 0, 0.17]
    renderer.update_scene(d, camera=cam)
    img = Image.fromarray(renderer.render())
    img.save(os.path.join(OUT, f"model_{name}.png"))
    return img

views = [
    ("persp", 135, -18, 1.05, "透视"),
    ("front", 270, -2, 1.02, "前视（车头 −y）"),
    ("side", 0, -2, 1.02, "侧视"),
    ("top", 180, -89, 1.0, "俯视"),
]
imgs = []
for key, az, el, dist, label in views:
    imgs.append((shoot(az, el, dist, key), label))

W, H = 900, 700
pad, header, footer = 16, 86, 60
sheet = Image.new("RGB", (W * 2 + pad * 3, H * 2 + pad * 3 + header + footer), (245, 247, 250))
draw = ImageDraw.Draw(sheet)
font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
f_title = ImageFont.truetype(font_path, 34, index=2)
f_lab = ImageFont.truetype(font_path, 22, index=2)
draw.text((pad, 22), "2027_ROBOCON_DOG / quad：MuJoCo 仿真模型（四视图）",
          font=f_title, fill=(30, 38, 46))
for i, (img, label) in enumerate(imgs):
    x = pad + (i % 2) * (W + pad)
    y = header + pad + (i // 2) * (H + pad)
    sheet.paste(img, (x, y))
    draw.text((x + 10, y + H - 34), label, font=f_lab, fill=(30, 38, 46))
f_small = ImageFont.truetype(font_path, 20, index=2)
mass = float(np.sum(m.body_mass))
draw.text((pad, sheet.height - footer + 16),
          f"模型：{m.nbody} 刚体 · {m.njnt} 铰链 · {m.nu} 个主动髋 · {m.neq} 个闭链约束 · "
          f"{mass:.3f} kg · dt={m.opt.timestep*1000:.0f} ms · CAD 网格 {m.ngeom} 个",
          font=f_small, fill=(70, 82, 94))
sheet.save(os.path.join(OUT, "model_views.png"))
print("saved", os.path.join(OUT, "model_views.png"))

# turntable
frames = []
for az in range(0, 360, 6):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = az, -16, 1.05
    cam.lookat[:] = [0, 0, 0.17]
    renderer.update_scene(d, camera=cam)
    frames.append(Image.fromarray(renderer.render()).resize((640, 480), Image.LANCZOS))
frames[0].save(os.path.join(OUT, "model_orbit.gif"), save_all=True,
               append_images=frames[1:], duration=60, loop=0, optimize=True)
print("saved", os.path.join(OUT, "model_orbit.gif"), len(frames), "frames")
