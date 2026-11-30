"""Clean single-leg planned foot trajectory (body frame, one cycle)."""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))

S = 0.0864         # one-cycle foot stroke in body frame (= v_cmd * T_stance)
H = 0.274          # stand height (foot z)
LIFT = 0.040
T, DUTY = 0.8, 0.9

# planned loop: support then swing (bezier + smootherstep, same as the controller)
u = np.linspace(0.0, 1.0, 240)
s5 = 10 * u**3 - 15 * u**4 + 6 * u**5
sup_y = S / 2 - S * u
sup_z = np.full_like(u, -H)
# swing: p0=(-S/2,-H) -> p1=(+S/2,-H), control z = -H + 4/3 lift
hc = LIFT * 4.0 / 3.0
P0 = np.array([-S / 2, -H])
P3 = np.array([S / 2, -H])
P1 = np.array([-S / 2 + S / 3, -H + hc])
P2 = np.array([S / 2 - S / 3, -H + hc])
t1 = 1.0 - s5
sw = ((t1**3)[:, None] * P0 + 3 * (t1**2 * s5)[:, None] * P1
      + 3 * (t1 * s5**2)[:, None] * P2 + (s5**3)[:, None] * P3)

# canvas
SS = 2
W, Hc = 1400, 900
img = Image.new("RGB", (W * SS, Hc * SS), "#FFFFFF")
d = ImageDraw.Draw(img)
TEXT, MUTED, GRID = "#1F2A33", "#5B6B7A", "#E5EBF1"
BLUE, ORANGE, GREY = "#3B6EA5", "#DE7A37", "#AEBDCB"
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def F(sz, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, int(sz * SS), index=2)
f_title, f_sub, f_lab, f_tick, f_note = F(30, True), F(16), F(16), F(13), F(15)

def line(pts, col, w, joint="curve"):
    d.line([(x * SS, y * SS) for x, y in pts], fill=col, width=int(w * SS), joint=joint)

def text(xy, s, f, col=TEXT, anchor="la"):
    d.text((xy[0] * SS, xy[1] * SS), s, font=f, fill=col, anchor=anchor)

def arrow(tip, prev, col, size=11):
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    for a in (ang + 2.55, ang - 2.55):
        line([tip, (tip[0] + size * math.cos(a), tip[1] + size * math.sin(a))], col, 1.8)

# plot box
px0, py0, px1, py1 = 170, 150, 1230, 730
ymn, ymx = -S / 2 - 0.012, S / 2 + 0.012
zmn, zmx = -H - 0.025, -H + LIFT + 0.020
sc = min((px1 - px0) / (ymx - ymn), (py1 - py0) / (zmx - zmn))
cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
midy, midz = 0.0, (-H + LIFT / 2)
def X(v): return cx + (v - midy) * sc
def Z(v): return cy - (v - midz) * sc

for gy in np.arange(-0.06, 0.061, 0.02):
    line([(X(gy), py0), (X(gy), py1)], GRID, 0.8)
for gz in np.arange(-0.28, -0.219, 0.02):
    line([(px0, Z(gz)), (px1, Z(gz))], GRID, 0.8)
line([(px0, py1), (px1, py1)], GREY, 1.2)
line([(px0, py0), (px0, py1)], GREY, 1.2)

# trajectories
line([(X(v), Z(-H)) for v in sup_y], BLUE, 5)
line([(X(a), Z(b)) for a, b in sw], ORANGE, 5)

# support arrows (backward) and swing arrows
arrow((X(sup_y[120]), Z(-H)), (X(sup_y[100]), Z(-H)), BLUE, 10)
for i in (60, 140, 200):
    arrow((X(sw[i, 0]), Z(sw[i, 1])), (X(sw[i - 8, 0]), Z(sw[i - 8, 1])), ORANGE, 10)

# liftoff / touchdown
for (yy, col, lab, anch) in ((-S / 2, ORANGE, "离地", "rm"), (S / 2, BLUE, "触地", "lm")):
    d.ellipse([(X(yy) - 6) * SS, (Z(-H) - 6) * SS, (X(yy) + 6) * SS, (Z(-H) + 6) * SS],
              fill="#FFFFFF", outline=col, width=int(2 * SS))
    off = -12 if anch == "rm" else 12
    text((X(yy) + off, Z(-H) + 14), lab, f_note, col, anch)

# dimension: S
ydim = py1 + 26
line([(X(-S / 2), ydim), (X(S / 2), ydim)], MUTED, 1.2)
for xx in (-S / 2, S / 2):
    line([(X(xx), ydim - 5), (X(xx), ydim + 5)], MUTED, 1.2)
text(((X(-S / 2) + X(S / 2)) / 2, ydim + 10), f"S = {S*1000:.0f} mm", f_note, MUTED, "ma")

# dimension: lift
xd = px1 + 26
line([(xd, Z(-H)), (xd, Z(-H + LIFT))], MUTED, 1.2)
for zz in (-H, -H + LIFT):
    line([(xd - 5, Z(zz)), (xd + 5, Z(zz))], MUTED, 1.2)
text((xd + 10, Z(-H + LIFT / 2)), f"h = {LIFT*1000:.0f} mm", f_note, MUTED, "lm")

# axis labels
text((px0, 46), "单腿（FL）足端规划轨迹 · 机身系（相对髋）", f_title)
text((px0, 92), "一个完整周期：蓝=支撑（脚相对机身匀速后移），橙=摆动（抬脚 + 前摆，五次 smoothestep）",
     f_sub, MUTED)
text((px0 + 6, py0 - 12), "z（m）↑", f_lab, TEXT, "lb")
text(((px0 + px1) / 2, py1 + 58), "y（m）→ 前", f_lab, TEXT, "ma")

# ticks
for gy in np.arange(-0.06, 0.061, 0.02):
    text((X(gy), py1 + 8), f"{gy:+.3f}", f_tick, MUTED, "ma")
for gz in np.arange(-0.28, -0.219, 0.02):
    text((px0 - 10, Z(gz)), f"{gz:.3f}", f_tick, MUTED, "rm")

# footer
text((px0, 846), f"参数：T = {T:.1f} s，支撑占比 {DUTY*100:.0f}%，T_st = {T*DUTY:.2f} s，"
                 f"T_sw = {T*(1-DUTY)*1000:.0f} ms，站立高度 {H:.3f} m。", f_note, MUTED)

img.resize((W, Hc), Image.LANCZOS).save(os.path.join(OUT, "leg_FL_planned.png"))
print("saved", os.path.join(OUT, "leg_FL_planned.png"))
