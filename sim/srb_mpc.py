#!/usr/bin/env python3
"""单刚体（SRB）动力学 + 凸 MPC —— 四足控制器的上层

和 MIT Cheetah 的 Convex MPC 结构一致，只是状态按本机器人的实际可控性缩减：

    状态 x (8):  [y, z, roll, pitch, vy, vz, wx, wy]
    输入 u (8):  四只脚的接触力 [fy_i, fz_i]（世界系，i = FL/FR/RL/RR）

为什么是 8 维而不是 13 维：
    本模型每条腿只有 2 个自由度，足端只能在 y-z 平面里动，所以
    - 横向（x）平动不可控，只受接触约束；
    - yaw 只由左右脚 fy 差产生，杠杆很短，站立阶段不用。
    真正能控的是 y（前后）、z（高度）、roll、pitch —— 刚好是站立/行走要用的四个量。

动力学（base 坐标系，小角度线性化，r_i = 足端相对质心）：
    ẏ = vy,          ż = vz,          θ̇x = wx,   θ̇y = wy
    m·v̇y = Σ fy
    m·v̇z = Σ fz − m g
    Ixx·ẇx = Σ (ry_i·fz_i − rz_i·fy_i)
    Iyy·ẇy = Σ (−rx_i·fz_i)                 (fx = 0)

    A/B 由上式直接写；离散化用增广矩阵 expm（ZOH），终端代价用 DARE 解 P。

MPC（condensed QP，决策变量 = N 步接触力）：
    min  Σ‖x_k − x_ref‖²_Q + ‖u_k − u_nom‖²_R + ‖x_N − x_ref‖²_P
    s.t. |fy_i| ≤ μ fz_i,  fz_min ≤ fz_i ≤ fz_max      （每脚每步）

自测：
    python3 sim/srb_mpc.py --selftest
"""
import argparse

import numpy as np

from qp_solve import QP

G = 9.81
STATE_NAMES = ["y", "z", "roll", "pitch", "vy", "vz", "wx", "wy"]


# ---------------------------------------------------------------- 数值工具
def expm(M):
    """矩阵指数：缩放-平方 + Taylor"""
    M = np.asarray(M, float)
    n = M.shape[0]
    norm = np.abs(M).sum(axis=1).max()
    s = 0 if norm <= 0.5 else int(np.ceil(np.log2(norm))) + 1
    A = M / (2.0 ** s)
    E = np.eye(n)
    term = np.eye(n)
    for k in range(1, 22):
        term = term @ A / k
        E = E + term
        if np.abs(term).max() < 1e-18:
            break
    for _ in range(s):
        E = E @ E
    return E


def discretize(A, B, c, dt):
    """ZOH 离散化：x_{k+1} = Ad x_k + Bd u_k + cd"""
    n, m = B.shape
    M = np.zeros((n + 1 + m, n + 1 + m))
    M[:n, :n] = A
    M[:n, n] = c
    M[:n, n + 1:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n + 1:], E[:n, n]


def dare(Ad, Bd, Q, R, iters=1000, tol=1e-12):
    """离散 Riccati 迭代：P = Q + AᵀPA − AᵀPB(R+BᵀPB)⁻¹BᵀPA"""
    P = np.array(Q, float)
    for _ in range(iters):
        S = R + Bd.T @ P @ Bd
        K = np.linalg.solve(S, Bd.T @ P @ Ad)
        Pn = Q + Ad.T @ P @ Ad - Ad.T @ P @ Bd @ K
        Pn = 0.5 * (Pn + Pn.T)
        d = np.abs(Pn - P).max()
        P = Pn
        if d < tol * max(1.0, np.abs(P).max()):
            break
    return P


def composite_inertia(m, d):
    """整机质量、质心、绕质心惯量（当前位形，世界系）"""
    mass = float(m.body_mass.sum())
    com = np.zeros(3)
    ipos, xpos, xmat = [], [], []
    for i in range(1, m.nbody):
        R = d.xmat[i].reshape(3, 3)
        p = d.xpos[i] + R @ m.body_ipos[i]
        ipos.append(p)
        xpos.append(R)
        com += m.body_mass[i] * p
    com /= mass
    I = np.zeros((3, 3))
    for i in range(1, m.nbody):
        R = xpos[i - 1]
        dd = ipos[i - 1] - com
        I += R @ np.diag(m.body_inertia[i]) @ R.T
        I += m.body_mass[i] * (dd @ dd * np.eye(3) - np.outer(dd, dd))
    return mass, com, I


# ---------------------------------------------------------------- SRB 模型
class SRB:
    """单刚体：质量、绕质心惯量、四足位置（世界系）"""

    def __init__(self, mass, com, I, feet, g=G):
        self.mass = float(mass)
        self.com = np.asarray(com, float)
        self.I = np.asarray(I, float)
        self.g = g
        self.set_feet(feet)

    def set_feet(self, feet):
        self.feet = np.asarray(feet, float)
        self.r = self.feet - self.com          # (4,3) 足端相对质心

    def AB(self):
        """连续时间 A (8x8), B (8x8), c (8,)；输入顺序 [fy_i, fz_i]"""
        n_f = len(self.r)
        A = np.zeros((8, 8))
        A[0, 4] = A[1, 5] = A[2, 6] = A[3, 7] = 1.0
        B = np.zeros((8, 2 * n_f))
        c = np.zeros(8)
        c[5] = -self.g
        m = self.mass
        Ixx, Iyy = self.I[0, 0], self.I[1, 1]
        for i, (rx, ry, rz) in enumerate(self.r):
            fy, fz = 2 * i, 2 * i + 1
            B[4, fy] = 1.0 / m
            B[5, fz] = 1.0 / m
            B[6, fy] = -rz / Ixx          # Mx = ry·fz − rz·fy
            B[6, fz] = ry / Ixx
            B[7, fz] = -rx / Iyy          # My = −rx·fz
        return A, B, c

    def accel(self, f):
        """给定接触力，返回 [ay, az, wẋ, wẏ]（用于和 MuJoCo 对照）"""
        f = np.asarray(f, float).reshape(-1, 2)
        fy, fz = f[:, 0], f[:, 1]
        rx, ry, rz = self.r.T
        return np.array([
            fy.sum() / self.mass,
            fz.sum() / self.mass - self.g,
            (ry * fz - rz * fy).sum() / self.I[0, 0],
            (-rx * fz).sum() / self.I[1, 1],
        ])


# ---------------------------------------------------------------- MPC
class SRBMPC:
    """单刚体凸 MPC，支持接触时序（每个时刻哪些脚在支撑）

    决策变量按「时刻 × 支撑脚」展开：摆动脚不出现在 QP 里（等价于强制力为 0），
    这样既没有 0<=fz<=0 这种退化等式约束，变量数也少一半。
    """

    def __init__(self, N=15, dt=0.02,
                 q_pos=(60.0, 800.0),
                 q_att=(600.0, 600.0),
                 q_vel=(10.0, 40.0),
                 q_rate=(5.0, 5.0),
                 r_force=1e-3,
                 mu=0.6, fz_min=1.0, fz_max=120.0,
                 mass=None, g=G, n_feet=4):
        self.N = int(N)
        self.dt = float(dt)
        self.mu = float(mu)
        self.fz_min = float(fz_min)
        self.fz_max = float(fz_max)
        self.q_diag = np.array([q_pos[0], q_pos[1], q_att[0], q_att[1],
                                q_vel[0], q_vel[1], q_rate[0], q_rate[1]])
        self.r_force = float(r_force)
        self.n_feet = int(n_feet)
        self.mass = mass
        self.g = g
        self.fz_nom = mass * g / self.n_feet
        self.nu = 2 * self.n_feet
        self._built = None
        self._cache = {}
        self.r = None          # (n_feet,3) 足端相对质心，用于算"力平衡标称力"

    # -------------------------------------------------- 建模
    def build(self, srb, x_ref):
        A, B, c = srb.AB()
        Ad, Bd, cd = discretize(A, B, c, self.dt)
        N, n, nu = self.N, 8, self.nu
        Apow = [np.eye(n)]
        for k in range(1, N + 1):
            Apow.append(Apow[-1] @ Ad)
        Sx = np.vstack([Apow[k] for k in range(N + 1)])
        Sc = np.zeros((N + 1) * n)
        acc = np.zeros(n)
        for k in range(N + 1):
            Sc[k * n:(k + 1) * n] = acc
            acc = Ad @ acc + cd
        Su = np.zeros(((N + 1) * n, N * nu))
        for k in range(1, N + 1):
            for j in range(k):
                Su[k * n:(k + 1) * n, j * nu:(j + 1) * nu] = Apow[k - 1 - j] @ Bd
        Q = np.diag(self.q_diag)
        R = np.eye(nu) * self.r_force
        P = dare(Ad, Bd, Q, R)
        Qbar = np.zeros(((N + 1) * n, (N + 1) * n))
        for k in range(N + 1):
            Qbar[k * n:(k + 1) * n, k * n:(k + 1) * n] = Q
        Qbar[-n:, -n:] = P
        H = Su.T @ Qbar @ Su + np.kron(np.eye(N), R)
        H = 0.5 * (H + H.T)
        Xref = np.tile(np.asarray(x_ref, float), N + 1)
        self.r = np.array(srb.r, float)
        self._built = dict(Ad=Ad, Bd=Bd, cd=cd, Sx=Sx, Su=Su, Sc=Sc, H=H,
                           Qbar=Qbar, Xref=Xref, N=N, nu=nu, P=P)
        self._cache.clear()
        return self._built

    def ready(self):
        return self._built is not None

    def set_feet(self, r):
        """更新足端相对位置（机身/腿一动，力臂就变）"""
        self.r = np.array(r, float)

    def _nominal(self, stance):
        """力平衡的标称支撑力：Σfy=0, Σfz=mg, ΣM=0 的最小范数解

        均分力在 3 足支撑时是"不平衡"的（左右/前后会差出一对力矩），
        用均分当作 R 的中心会把 QP 往错误的方向拉，也会让迭代次数暴涨。"""
        ns = len(stance)
        if ns == 0:
            return np.zeros(0)
        mg = self.mass * self.g
        A = np.zeros((4, 2 * ns))
        for j, i in enumerate(stance):
            rx, ry, rz = self.r[i]
            A[0, 2 * j] = 1.0
            A[1, 2 * j + 1] = 1.0
            A[2, 2 * j] = -rz
            A[2, 2 * j + 1] = ry
            A[3, 2 * j + 1] = -rx
        b = np.array([0.0, mg, 0.0, 0.0])
        try:
            f = A.T @ np.linalg.solve(A @ A.T + 1e-9 * np.eye(4), b)
        except np.linalg.LinAlgError:
            f = np.tile([0.0, mg / ns], ns)
        # 夹到可行域（三足支撑时"弱侧脚"的最小范数解可能 < fz_min 甚至为负）
        fz = np.clip(f[1::2], self.fz_min, self.fz_max)
        fy = np.clip(f[0::2], -self.mu * fz, self.mu * fz)
        f = np.empty_like(f)
        f[0::2], f[1::2] = fy, fz
        return f

    # -------------------------------------------------- 接触时序 -> 变量索引
    def _index(self, sched):
        N, nu, nf = self.N, self.nu, self.n_feet
        cols, loc, nom = [], {}, np.zeros(0)
        per_step = []
        for k in range(N):
            stance = [i for i in range(nf) if sched[k, i]]
            per_step.append(stance)
            ns = max(len(stance), 1)
            for i in stance:
                cols.extend([k * nu + 2 * i, k * nu + 2 * i + 1])
        cols = np.asarray(cols, int)
        nom = np.concatenate([self._nominal(st) if st else np.zeros(0)
                              for st in per_step]) if per_step else np.zeros(0)
        # 严格可行的起点：均分（三足时 26.5 N，远离上下界），只用来启动 QP
        feas = np.zeros(len(cols))
        k = 0
        for st in per_step:
            if st:
                ns = len(st)
                for _ in st:
                    feas[k + 1] = self.mass * self.g / ns
                    k += 2
        feas = np.clip(feas, self.fz_min + 1e-3, self.fz_max - 1e-3)
        return cols, nom, feas, per_step

    def _constraints(self, per_step):
        nvar = sum(2 * len(s) for s in per_step)
        m = 4 * sum(len(s) for s in per_step)
        A = np.zeros((m, nvar))
        b = np.zeros(m)
        row, base = 0, 0
        for stance in per_step:
            ns = len(stance)
            for j in range(ns):
                fy, fz = base + 2 * j, base + 2 * j + 1
                A[row, fz] = -1.0; b[row] = -self.fz_min; row += 1
                A[row, fz] = 1.0;  b[row] = self.fz_max;  row += 1
                A[row, fy] = 1.0;  A[row, fz] = -self.mu; row += 1
                A[row, fy] = -1.0; A[row, fz] = -self.mu; row += 1
            base += 2 * ns
        return A, b

    # -------------------------------------------------- 求解
    def solve(self, x0, x_ref=None, sched=None):
        """返回 (u0 (2*n_feet,), info)；u0 是第一步每只脚的 [fy, fz]（摆动脚为 0）"""
        b = self._built
        if b is None:
            raise RuntimeError("先调用 build()")
        N, nu, nf = self.N, self.nu, self.n_feet
        if sched is None:
            sched = np.ones((N, nf), bool)
        sched = np.asarray(sched, bool).reshape(N, nf)
        key = sched.tobytes()
        cols, nom, feas, per_step = self._index(sched)

        # 参考轨迹
        if x_ref is None:
            Xref = b["Xref"]
        else:
            xr = np.asarray(x_ref, float)
            Xref = np.tile(xr, (N + 1, 1)) if xr.ndim == 1 else xr.reshape(N + 1, 8)
        Xerr = b["Sx"] @ np.asarray(x0, float) + b["Sc"] - Xref.reshape(-1)
        g_all = b["Su"].T @ (b["Qbar"] @ Xerr)
        gv = g_all[cols] - self.r_force * nom

        if key in self._cache:
            qp, Av, bv = self._cache[key]
        else:
            if len(self._cache) > 256:
                self._cache.clear()
            Av, bv = self._constraints(per_step)
            qp = QP(b["H"][np.ix_(cols, cols)], Av, bv, feas, tol=1e-9, max_iter=40)
            self._cache[key] = (qp, Av, bv)
        uv, info = qp.solve(gv)

        u_full = np.zeros(N * nu)
        u_full[cols] = uv
        du = uv - nom
        Xc = Xerr + b["Su"][:, cols] @ uv
        info["cost"] = float(Xc @ b["Qbar"] @ Xc + du @ du * self.r_force)
        info["X"] = Xc.reshape(N + 1, 8)
        info["n_var"] = len(cols)
        return u_full[:nu], info


# ---------------------------------------------------------------- 自测
def _selftest():
    ok = True

    # 1) 离散化 vs RK4 数值积分
    A = np.zeros((8, 8))
    A[0, 4] = A[1, 5] = A[2, 6] = A[3, 7] = 1.0
    rng = np.random.default_rng(0)
    m, Ixx, Iyy = 8.108, 0.346, 0.207
    feet = np.array([[0.16, -0.34, -0.17], [-0.16, -0.34, -0.17],
                     [0.16, 0.34, -0.17], [-0.16, 0.34, -0.17]])
    srb = SRB(m, np.zeros(3), np.diag([Ixx, Iyy, 0.5]), feet)
    Ac, Bc, cc = srb.AB()
    dt = 0.02
    Ad, Bd, cd = discretize(Ac, Bc, cc, dt)
    x = rng.normal(size=8) * np.array([.01, .01, .01, .01, .05, .05, .1, .1])
    u = np.tile([2.0, 20.0], 4)
    # RK4
    def f(x):
        return Ac @ x + Bc @ u + cc
    h = dt / 200.0
    xr = x.copy()
    for _ in range(200):
        k1 = f(xr); k2 = f(xr + .5*h*k1); k3 = f(xr + .5*h*k2); k4 = f(xr + h*k3)
        xr = xr + h / 6 * (k1 + 2*k2 + 2*k3 + k4)
    err = np.abs(xr - (Ad @ x + Bd @ u + cd)).max()
    print(f"离散化 vs RK4：max 误差 {err:.2e}")
    ok &= err < 1e-12

    # 2) DARE：闭环特征值必须在单位圆内
    Q = np.diag([60, 800, 600, 600, 10, 40, 5, 5])
    R = np.eye(8) * 1e-3
    P = dare(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    rho = np.abs(np.linalg.eigvals(Ad - Bd @ K)).max()
    print(f"DARE 闭环谱半径 {rho:.6f}（<1 即稳定）")
    ok &= rho < 1.0

    # 3) MPC 在平衡点应给出 u_nom，且代价≈0
    mpc = SRBMPC(N=10, dt=0.02, mass=m, n_feet=4)
    x_ref = np.array([0.0, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mpc.build(srb, x_ref)
    u, info = mpc.solve(x_ref)
    u_nom = np.tile([0.0, mpc.fz_nom], mpc.n_feet)
    err_u = np.abs(u - u_nom).max()
    print(f"平衡点：|u − u_nom| = {err_u:.2e} N，代价 {info['cost']:.2e}")
    ok &= err_u < 1e-6

    # 4) 高度偏低 -> 竖直力应增大
    x_low = x_ref.copy(); x_low[1] -= 0.01
    u2, info2 = mpc.solve(x_low)
    dfz = u2[1::2].sum() - m * 9.81
    print(f"z 低 1 cm：ΣFz − mg = {dfz:+.2f} N（应为正）")
    ok &= dfz > 0.5

    # 5) 接触时序：trot 对角支撑，摆动脚必须出零力
    N2 = 12
    sched = np.zeros((N2, 4), bool)
    for k in range(N2):
        sched[k, [0, 3] if (k // 6) % 2 == 0 else [1, 2]] = True
    mpc2 = SRBMPC(N=N2, dt=0.02, mass=m, n_feet=4)
    mpc2.build(srb, x_ref)
    u3, info3 = mpc2.solve(x_ref, sched=sched)
    swing = ~sched[0]
    zero_ok = np.abs(u3.reshape(4, 2)[swing]).max() < 1e-12
    tot = u3[1::2].sum()
    print(f"接触时序：摆动脚力 {np.abs(u3.reshape(4,2)[swing]).max():.1e} N，"
          f"支撑 ΣFz={tot:.1f} N（mg={m*9.81:.1f}），变量 {info3['n_var']}")
    ok &= zero_ok and abs(tot - m * 9.81) < 1.0

    # 6) 约束检查
    ok &= bool(np.all(u2[1::2] >= mpc.fz_min - 1e-9))
    ok &= bool(np.all(np.abs(u2[0::2]) <= mpc.mu * u2[1::2] + 1e-6))
    print("MPC 自测", "通过 ✅" if ok else "失败 ❌")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if _selftest() else 1)
    ap.print_help()
