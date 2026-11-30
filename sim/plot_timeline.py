"""Timeline of one run: getup/stand/walk, 4-leg support/swing, body height/attitude, FL foot lift."""
import csv
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "timeline.csv")

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        rows.append({k: float(v) for k, v in r.items()})
A = {k: np.array([r[k] for r in rows]) for k in rows[0]}
t, tg = A["t"], A["t_gait"]
walk = t[tg > 1e-9]
t_walk = float(walk[0]) if len(walk) else float(t[-1])

S = 2
W, H = 1600, 1020
img = Image.new("RGB", (W * S, H * S), "#FFFFFF")
d = ImageDraw.Draw(img)
TEXT, MUTED, GRID = "#1F2A33", "#5B6B7A", "#E4EAF0"
BLUE, ORANGE, GREY = "#3B6EA5", "#DE7A37", "#C9D6E2"
DARK, RED, PITCH = "#2B3A46", "#C0392B", "#2E86C1"
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def F(sz, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, int(sz * S), index=2)
f_title, f_sub, f_lab, f_tick, f_note = F(30, True), F(16), F(16), F(13), F(14)


def line(pts, col, w, joint="curve"):
    d.line([(x * S, y * S) for x, y in pts], fill=col, width=int(w * S), joint=joint)


def text(xy, s, f, col=TEXT, anchor="la"):
    d.text((xy[0] * S, xy[1] * S), s, font=f, fill=col, anchor=anchor)


def rect(x0, y0, x1, y1, fill=None, outline=None, w=1):
    d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=fill, outline=outline, width=int(w * S))


def dashed(x0, y0, x1, y1, col, w=1, dash=5, gap=4):
    L = math.hypot(x1 - x0, y1 - y0)
    if L <= 0:
        return
    n = int(L / (dash + gap)) + 1
    for i in range(n):
        a = i * (dash + gap) / L
        b = min(1.0, a + dash / L)
        line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
              (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], col, w)


def runs(mask, t0):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return
    s = p = idx[0]
    for i in idx[1:]:
        if i != p + 1:
            yield t0 + t[s], t0 + t[p]
            s = i
        p = i
    yield t0 + t[s], t0 + t[p]


# common x mapping
x0, x1 = 170, 1540
tmax = float(t[-1])
def X(v): return x0 + (v / tmax) * (x1 - x0)

# ---------------- panel A: leg phases
ay0, ay1 = 130, 360
text((x0, 42), "这一版时间线：趴卧 → 起身 → 行走", f_title)
text((x0, 84), f"t_walk≈{t_walk:.2f} s；高抬脚参数（lift 0.08 / duty 0.85 / ref 15 ms）；"
               f"蓝=支撑，橙=摆动，灰=起身/站定", f_sub, MUTED)

# getup / walk background
rect(X(0), ay0, X(t_walk), ay1, fill="#F0F3F7")
rect(X(t_walk), ay0, X(tmax), ay1, fill="#FAFCFE")
for xx in (0, t_walk, tmax):
    line([(X(xx), ay0), (X(xx), ay1)], GREY, 1.0)
text(((X(0) + X(t_walk)) / 2, ay0 - 18), "趴卧 / 起身 / 站定", f_note, MUTED, "ma")
text(((X(t_walk) + X(tmax)) / 2, ay0 - 18), "行走", f_note, MUTED, "ma")
rowsy = {"FL": 175, "FR": 220, "RL": 265, "RR": 310}
BAR = 24
for L, yy in rowsy.items():
    st = A[f"st_{L}"] > 0.5
    m = t >= t_walk
    # support / swing runs within walk
    idx = np.where(m)[0]
    if len(idx):
        seg = st[idx]
        tt = t[idx]
        s = p = 0
        for i in range(1, len(seg) + 1):
            if i == len(seg) or seg[i] != seg[p]:
                col = BLUE if seg[p] else ORANGE
                rect(X(tt[s]), yy - BAR / 2, X(tt[p]), yy + BAR / 2, fill=col)
                s = p = i
            else:
                p = i
    text((x0 - 16, yy), L, f_lab, TEXT, "rm")
# legend
lx, ly = x0 + 10, ay1 + 18
rect(lx, ly - 7, lx + 18, ly + 7, fill=BLUE); text((lx + 26, ly), "支撑", f_note, MUTED, "lm")
rect(lx + 100, ly - 7, lx + 118, ly + 7, fill=ORANGE); text((lx + 126, ly), "摆动", f_note, MUTED, "lm")
rect(lx + 200, ly - 7, lx + 218, ly + 7, fill="#F0F3F7"); text((lx + 226, ly), "起身/站定", f_note, MUTED, "lm")
for xx in np.arange(0, tmax + 0.01, 1.0):
    text((X(xx), ay1 + 12), f"{xx:.0f}", f_tick, MUTED, "ma")
text(((x0 + x1) / 2, ay1 + 38), "时间 t（s）", f_lab, TEXT, "ma")

# ---------------- panel B: body height + roll/pitch
by0, by1 = 450, 670
rect(X(0), by0, X(tmax), by1, fill="#FCFDFE", outline=GRID, w=1)
# z axis 0.15..0.32
zmin, zmax = 0.15, 0.32
def ZB(v): return by1 - (v - zmin) / (zmax - zmin) * (by1 - by0)
z = A["body_z"]
line([(X(a), ZB(b)) for a, b in zip(t, z)], DARK, 4)
# roll/pitch deg axis -5..5
amin, amax = -5.0, 5.0
def AB(v): return by1 - (v - amin) / (amax - amin) * (by1 - by0)
roll = np.degrees(A["roll"]); pitch = np.degrees(A["pitch"])
line([(X(a), AB(b)) for a, b in zip(t, roll)], RED, 2)
line([(X(a), AB(b)) for a, b in zip(t, pitch)], PITCH, 2)
dashed(X(t_walk), by0, X(t_walk), by1, GREY, 1.2)
text((x0 + 6, by0 + 8), "z（m）/ 姿态（°）", f_lab, TEXT, "la")
for gz in np.linspace(0.16, 0.32, 5):
    text((x0 - 10, ZB(gz)), f"{gz:.2f}", f_tick, MUTED, "rm")
for ga in (-4, -2, 0, 2, 4):
    text((x1 + 10, AB(ga)), f"{ga:+d}", f_tick, MUTED, "lm")
text((x0 + 10, by1 + 10), "机身高度 z（左轴）", f_note, DARK, "la")
text((x1 - 10, by1 + 10), "roll 红 / pitch 蓝（右轴 °）", f_note, MUTED, "ra")

# ---------------- panel C: FL foot lift
cy0, cy1 = 730, 930
rect(X(0), cy0, X(tmax), cy1, fill="#FCFDFE", outline=GRID, w=1)
fz = A["foot_z"]
zmin2, zmax2 = 0.0, max(0.08, float(fz.max()) + 0.01)
def ZC(v): return cy1 - (v - zmin2) / (zmax2 - zmin2) * (cy1 - cy0)
# shade swing
stFL = A["st_FL"] > 0.5
for a, b in runs(~stFL & (t >= t_walk), 0.0):
    rect(X(a), cy0, X(b), cy1, fill="#FBE7D9")
line([(X(a), ZC(b)) for a, b in zip(t, fz)], DARK, 3)
# ground level
ground = float(np.median(fz[stFL & (t >= t_walk)])) if np.any(stFL & (t >= t_walk)) else 0.0
dashed(X(0), ZC(ground), X(tmax), ZC(ground), BLUE, 1.0)
lift = (float(fz[~stFL & (t >= t_walk)].max()) - ground) * 1000 if np.any((~stFL) & (t >= t_walk)) else 0.0
text((x0 + 8, ZC(ground) - 6), f"支撑面 z≈{ground*1000:.0f} mm", f_note, BLUE, "lb")
text((x0 + 8, cy0 + 8), f"FL 足端高度（实际抬脚约 {lift:.0f} mm）", f_lab, TEXT, "la")
for gz in np.linspace(0.0, zmax2, 5):
    text((x0 - 10, ZC(gz)), f"{gz*1000:.0f}", f_tick, MUTED, "rm")
text((x0 - 46, (cy0 + cy1) / 2), "mm", f_lab, TEXT, "mm")
dashed(X(t_walk), cy0, X(t_walk), cy1, GREY, 1.2)
text((X(t_walk) + 6, cy0 + 8), "开始行走", f_note, MUTED, "la")
for xx in np.arange(0, tmax + 0.01, 1.0):
    text((X(xx), cy1 + 12), f"{xx:.0f}", f_tick, MUTED, "ma")
text(((x0 + x1) / 2, cy1 + 38), "时间 t（s）", f_lab, TEXT, "ma")

# footer
text((x0, 985), f"数据：{os.path.basename(CSV)}（{len(t)} 点，125 Hz，每 4 个物理步）；"
                f"行走段 {t_walk:.2f}–{tmax:.2f} s；duty 0.85 / 摆动 120 ms。", f_note, MUTED)

img.resize((W, H), Image.LANCZOS).save(os.path.join(OUT, "timeline.png"))
print("saved", os.path.join(OUT, "timeline.png"))
