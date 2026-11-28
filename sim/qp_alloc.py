#!/usr/bin/env python3
"""小型 QP：四足支撑力分配（8 变量，纯 numpy 投影梯度）

问题：
    min_f  0.5·|A f − b|² + 0.5·w·|f|²
    s.t.    fz_i ≥ f_min
            |fy_i| ≤ μ·fz_i          （线性化摩擦锥）
            Σ fz_i = Fz_sum           （竖直支撑总量）

A 的构造（每个支撑腿贡献 2 个变量 fy, fz）：
    Σ fy  = Fy
    Σ fz  = Fz
    Σ (r_y fz − r_z fy) = Mx
    Σ (−r_x fz)         = My
"""
import numpy as np


def project_cone(f, mu, fz_min):
    """把每个腿的 (fy, fz) 投影到 {fz ≥ fz_min, |fy| ≤ μ fz}"""
    g = f.reshape(-1, 2).copy()
    g[:, 1] = np.maximum(g[:, 1], fz_min)
    lim = mu * g[:, 1]
    over = np.abs(g[:, 0]) > lim
    if np.any(over):
        g[over, 1] = np.maximum(g[over, 1], np.abs(g[over, 0]) / mu)
        lim = mu * g[:, 1]
        g[:, 0] = np.clip(g[:, 0], -lim, lim)
    return g.reshape(-1)


def project_sum_fz(f, fz_sum, fz_min, fz_max):
    """在保持摩擦锥的前提下，把 Σfz 调整到 fz_sum（简单按比例 + 再投影）"""
    if fz_sum <= 0:
        return f
    f = f.copy().reshape(-1, 2)
    for _ in range(6):
        tot = f[:, 1].sum()
        if abs(tot - fz_sum) < 1e-6:
            break
        f[:, 1] = np.clip(f[:, 1] + (fz_sum - tot) / len(f), fz_min, fz_max)
        lim = 0.5 * f[:, 1]
        f[:, 0] = np.clip(f[:, 0], -lim * 2, lim * 2)
    return f.reshape(-1)


def build_A(rel, mu):
    """rel: 每个支撑足相对质心的位置 (n,3) -> A (4, 2n)"""
    n = len(rel)
    A = np.zeros((4, 2 * n))
    for i in range(n):
        rx, ry, rz = rel[i]
        A[0, 2 * i] = 1.0            # Σ fy
        A[1, 2 * i + 1] = 1.0        # Σ fz
        A[2, 2 * i] = -rz            # Mx = ry*fz - rz*fy
        A[2, 2 * i + 1] = ry
        A[3, 2 * i + 1] = -rx        # My = -rx*fz
    return A


def solve(rel, b, mu=0.5, fz_min=3.0, fz_max=150.0,
          fz_sum=None, w_reg=1e-3, iters=400, lr=None):
    """返回每腿力 (n,2) 即 [fy, fz]"""
    n = len(rel)
    A = build_A(rel, mu)
    H = A.T @ A + w_reg * np.eye(2 * n)
    g = -A.T @ np.asarray(b, float)

    # 步长：1/L，L 取 H 的最大特征值上界
    L = float(np.linalg.norm(H, 2)) + 1e-9
    step = lr if lr is not None else 1.0 / L

    f = np.zeros(2 * n)
    f[1::2] = max(fz_min, (fz_sum if fz_sum else b[1]) / max(n, 1))
    for _ in range(iters):
        f = f - step * (H @ f + g)
        f = project_cone(f, mu, fz_min)
        if fz_sum is not None:
            f = project_sum_fz(f, fz_sum, fz_min, fz_max)
        f = project_cone(f, mu, fz_min)
        f[1::2] = np.clip(f[1::2], fz_min, fz_max)
    return f.reshape(-1, 2)


if __name__ == "__main__":
    # 自测：四个对称支撑点
    rel = np.array([[0.15, 0.10, -0.28],
                    [-0.15, 0.10, -0.28],
                    [0.15, -0.10, -0.28],
                    [-0.15, -0.10, -0.28]])
    Fz = 40.0
    tests = [
        ("纯竖直", [0.0, Fz, 0.0, 0.0]),
        ("前后", [10.0, Fz, 0.0, 0.0]),
        ("roll 力矩", [0.0, Fz, 5.0, 0.0]),
        ("pitch 力矩", [0.0, Fz, 0.0, 5.0]),
    ]
    for name, b in tests:
        F = solve(rel, b, fz_sum=Fz)
        A = build_A(rel, 0.5)
        got = A @ F.reshape(-1)
        err = np.linalg.norm(got - np.array(b))
        ok_fz = np.all(F[:, 1] >= 3.0 - 1e-6)
        ok_mu = np.all(np.abs(F[:, 0]) <= 0.5 * F[:, 1] + 1e-6)
        print(f"{name:8s} 目标 {np.round(b,2)}  实际 {np.round(got,2)}  残差 {err:.3f}  "
              f"Fz>=min {ok_fz}  摩擦锥 {ok_mu}")
