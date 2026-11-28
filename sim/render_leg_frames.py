#!/usr/bin/env python3
"""把 leg_one 导出的 CSV 画成一条腿的步态动画（GIF）和 4 个关键姿态（PNG）。

用法：
    ./leg_one --csv leg_one.csv --hz 50 --cycles 1
    python3 render_leg_frames.py leg_one.csv leg_one.gif leg_one_poses.png

坐标：CSV 里 y 向前、z 向上；屏幕向下为正，所以 screen_y = hip_y - z*scale。
"""
import csv
import math
import sys

from PIL import Image, ImageDraw, ImageFont

W, H = 600, 660
SCALE = 1200.0            # 像素 / 米
HIP_PX = (300.0, 110.0)   # 髋关节在屏幕上的位置
GROUND_Z = -0.278

L1 = 0.135
L2 = 0.260

C_BG = (250, 250, 250)
C_GROUND = (120, 120, 120)
C_PATH = (205, 205, 205)
C_JOINT = (96, 125, 139)
C_SUPPORT = (46, 125, 50)
C_SWING = (239, 108, 0)
C_TEXT = (33, 33, 33)


def px(y, z):
    return (HIP_PX[0] + y * SCALE, HIP_PX[1] - z * SCALE)


def load(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_ground(d):
    y = px(0, GROUND_Z)[1]
    d.line([(20, y), (W - 20, y)], fill=C_GROUND, width=3)


def draw_path(d, rows):
    for r in rows:
        x, y = px(r["y"], r["z"])
        d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=C_PATH)


def draw_leg(d, r, color):
    hip = px(0.0, 0.0)
    foot = px(r["y"], r["z"])
    e1 = px(L1 * math.cos(r["theta1"]), L1 * math.sin(r["theta1"]))
    e2 = px(L1 * math.cos(r["theta2"]), L1 * math.sin(r["theta2"]))

    d.line([hip, e2, foot], fill=color, width=6)
    d.line([hip, e1, foot], fill=color, width=6)
    for p in (e1, e2):
        d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=C_JOINT)
    d.ellipse([foot[0] - 9, foot[1] - 9, foot[0] + 9, foot[1] + 9], fill=color)
    d.ellipse([hip[0] - 11, hip[1] - 11, hip[0] + 11, hip[1] + 11], fill=(55, 71, 79))


def draw_hud(d, r):
    big, small = font(22), font(17)
    support = int(r["support"]) == 1
    color = C_SUPPORT if support else C_SWING
    label = "SUPPORT (foot on ground)" if support else "SWING (foot in the air)"

    d.text((26, 512), f"t = {r['t']:.2f} s    phase = {r['phase']:.2f}", fill=C_TEXT, font=big)
    d.text((26, 544), label, fill=color, font=small)
    d.text(
        (26, 568),
        f"theta1 = {math.degrees(r['theta1']):7.1f} deg    theta2 = {math.degrees(r['theta2']):7.1f} deg",
        fill=C_TEXT,
        font=small,
    )
    d.text(
        (26, 592),
        f"foot y = {r['y']:+.3f} m    foot z = {r['z']:+.3f} m",
        fill=C_TEXT,
        font=small,
    )

    # 相位条：绿色 = 支撑相(60%)，橙色 = 摆动相(40%)
    x0, x1, y0 = 26, W - 26, 626
    split = x0 + (x1 - x0) * 0.6
    d.rectangle([x0, y0, split, y0 + 10], fill=C_SUPPORT)
    d.rectangle([split, y0, x1, y0 + 10], fill=C_SWING)
    mx = x0 + (x1 - x0) * r["phase"]
    d.rectangle([mx - 2, y0 - 4, mx + 2, y0 + 14], fill=(0, 0, 0))


def render_gif(rows, out):
    frames = []
    for r in rows:
        img = Image.new("RGB", (W, H), C_BG)
        d = ImageDraw.Draw(img)
        draw_ground(d)
        draw_path(d, rows)
        draw_leg(d, r, C_SUPPORT if int(r["support"]) else C_SWING)
        draw_hud(d, r)
        frames.append(img)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=True)
    print(f"已写出 {out}（{len(frames)} 帧）")


def render_poses(rows, out):
    """4 个关键姿态拼成 2x2 一张图：支撑中点 / 支撑末 / 摆动中 / 摆动末。"""
    picks = [min(rows, key=lambda r: abs(r["phase"] - p)) for p in (0.30, 0.58, 0.80, 0.98)]
    cw, ch = W // 2, H // 2
    img = Image.new("RGB", (cw * 2, ch * 2), C_BG)
    big = font(26)
    for i, r in enumerate(picks):
        cell = Image.new("RGB", (W, H), C_BG)
        d = ImageDraw.Draw(cell)
        draw_ground(d)
        draw_path(d, rows)
        support = int(r["support"]) == 1
        draw_leg(d, r, C_SUPPORT if support else C_SWING)
        d.text((26, 24), f"phase {r['phase']:.2f}   {'SUPPORT' if support else 'SWING'}",
               fill=C_SUPPORT if support else C_SWING, font=big)
        d.text((26, 62), f"t = {r['t']:.2f} s", fill=C_TEXT, font=font(20))
        img.paste(cell.resize((cw, ch)), ((i % 2) * cw, (i // 2) * ch))
    img.save(out)
    print(f"已写出 {out}")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "leg_one.csv"
    gif_path = sys.argv[2] if len(sys.argv) > 2 else "leg_one.gif"
    png_path = sys.argv[3] if len(sys.argv) > 3 else "leg_one_poses.png"
    data = load(csv_path)
    if not data:
        sys.exit(f"{csv_path} 是空的")
    render_gif(data, gif_path)
    render_poses(data, png_path)
