"""Plot one leg's foot trajectory (body frame, one full cycle) from leg_trace.csv."""
import csv
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "leg_trace.csv")

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        rows.append({k: float(v) for k, v in r.items()})
A = {k: np.array([r[k] for r in rows]) for k in rows[0]}
t, phase, stance = A["t_gait"], A["phase"], A["stance"] > 0.5
by, bz = A["bfy"], A["bfz"]

# one full cycle: swing -> stance (real touchdown) to the next touchdown
trans = [i for i in range(1, len(stance)) if stance[i] and not stance[i - 1]]
if len(trans) >= 2:
    ia, ib = trans[-2], trans[-1]
elif len(trans) == 1:
    ia, ib = trans[0], len(t) - 1
else:
    ia, ib = 0, len(t) - 1
sl = slice(ia, ib + 1)
y, z, st = by[sl], bz[sl], stance[sl]
n = len(y)

# ---------- canvas
S = 2
W, H = 1400, 900
img = Image.new("RGB", (W * S, H * S), "#FFFFFF")
d = ImageDraw.Draw(img)
TEXT, MUTED, GRID = "#1F2A33", "#5B6B7A", "#E3E9EF"
BLUE, ORANGE, GREY = "#3B6EA5", "#DE7A37", "#AEBDCB"
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def F(sz, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, int(sz * S), index=2)
f_title, f_sub, f_lab, f_tick, f_note = F(30, True), F(16), F(16), F(13), F(15)


def line(pts, col, w, joint="curve"):
    d.line([(x * S, y * S) for x, y in pts], fill=col, width=int(w * S), joint=joint)


def text(xy, s, f, col=TEXT, anchor="la"):
    d.text((xy[0] * S, xy[1] * S), s, font=f, fill=col, anchor=anchor)


def arrow(tip, prev, col, size=11):
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    for a in (ang + 2.55, ang - 2.55):
        line([tip, (tip[0] + size * math.cos(a), tip[1] + size * math.sin(a))], col, 1.8)


def segments(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return
    start = prev = idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            yield start, prev
            start = i
        prev = i
    yield start, prev


# ---------- limits / mapping
px0, py0, px1, py1 = 120, 150, 1300, 760
ymn, ymx = y.min() - 0.008, y.max() + 0.008
zmn, zmx = z.min() - 0.004, z.max() + 0.006
sc = min((px1 - px0) / (ymx - ymn), (py1 - py0) / (zmx - zmn))
cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
midy, midz = (ymn + ymx) / 2, (zmn + zmx) / 2
def X(v): return cx + (v - midy) * sc
def Z(v): return cy - (v - midz) * sc

# grid + axes
for gy in np.linspace(math.ceil(ymn / 0.02) * 0.02, ymx, 8):
    line([(X(gy), py0), (X(gy), py1)], GRID, 0.8)
for gz in np.linspace(math.ceil(zmn / 0.02) * 0.02, zmx, 6):
    line([(px0, Z(gz)), (px1, Z(gz))], GRID, 0.8)
line([(px0, py1), (px1, py1)], GREY, 1.2)
line([(px0, py0), (px0, py1)], GREY, 1.2)

# previous cycle faint
if len(trans) >= 3:
    a, b = trans[-3], trans[-2]
    line([(X(by[i]), Z(bz[i])) for i in range(a, b + 1)], "#EDF1F5", 1.4)

# bold cycle
for mask, col in ((st, BLUE), (~st, ORANGE)):
    for a, b in segments(mask):
        if b - a >= 1:
            line([(X(y[i]), Z(z[i])) for i in range(a, b + 1)], col, 5)

# direction arrows
for frac in (0.12, 0.38, 0.62, 0.87):
    i = max(2, min(n - 1, int(frac * n)))
    arrow((X(y[i]), Z(z[i])), (X(y[i - 3]), Z(z[i - 3])), "#6B7C8C", 10)

# touchdown / liftoff markers
line([(X(y[0]), Z(z[0]))], BLUE, 1)
d.ellipse([(X(y[0]) - 7) * S, (Z(z[0]) - 7) * S, (X(y[0]) + 7) * S, (Z(z[0]) + 7) * S],
          fill="#FFFFFF", outline=BLUE, width=int(2 * S))
text((X(y[0]) + 10, Z(z[0]) + 6), "触地 / 周期起点", f_note, BLUE, "lm")
# liftoff = first swing index
sw = np.where(~st)[0]
if len(sw):
    i0 = sw[0]
    d.ellipse([(X(y[i0]) - 6) * S, (Z(z[i0]) - 6) * S, (X(y[i0]) + 6) * S, (Z(z[i0]) + 6) * S],
              fill="#FFFFFF", outline=ORANGE, width=int(2 * S))
    text((X(y[i0]) - 10, Z(z[i0]) + 6), "离地", f_note, ORANGE, "rm")

# annotations
lift = (z.max() - z.min()) * 1000
stroke = (y.max() - y.min()) * 1000
text((px0, 46), "单腿（FL）足端轨迹 · 机身系（相对髋）", f_title)
text((px0, 92), "一个完整周期：蓝=支撑（脚相对机身匀速后移），橙=摆动（抬脚 + 前摆）；箭头=时间方向",
     f_sub, MUTED)

# legend
lx, ly = px0, 122
line([(lx, ly), (lx + 26, ly)], BLUE, 5)
text((lx + 34, ly), "支撑相", f_note, TEXT, "lm")
line([(lx + 120, ly), (lx + 146, ly)], ORANGE, 5)
text((lx + 154, ly), "摆动相", f_note, TEXT, "lm")

# ticks
for gy in np.arange(math.ceil(ymn / 0.02) * 0.02, ymx + 1e-9, 0.02):
    text((X(gy), py1 + 10), f"{gy:+.3f}", f_tick, MUTED, "ma")
for gz in np.arange(math.ceil(zmn / 0.01) * 0.01, zmx + 1e-9, 0.01):
    text((px0 - 10, Z(gz)), f"{gz:.3f}", f_tick, MUTED, "rm")
text(((px0 + px1) / 2, py1 + 42), "足端前后位置 y（m）→ 前", f_lab, TEXT, "ma")
text((px0 + 8, py0 + 10), "z（m）↑", f_lab, TEXT, "la")

# stats
text((px0, 848), f"周期 {0.8:.1f} s   ·   抬脚 {lift:.1f} mm   ·   y 行程 {stroke:.1f} mm   ·   "
                 f"采样 {n} 点   ·   数据 {os.path.basename(CSV)}", f_note, MUTED)

img.resize((W, H), Image.LANCZOS).save(os.path.join(OUT, "leg_FL_trajectory.png"))
print("saved", os.path.join(OUT, "leg_FL_trajectory.png"))
