#!/usr/bin/env python3
"""稠密小规模 QP —— MPC 的求解器（可行点主动集法）

问题：
    min_u  0.5·uᵀ H u + gᵀ u
    s.t.   A u ≤ b

为什么不用投影梯度：
    MPC 的 H = Sᵀ Q S + R，n≈120、m≈240，尺度差 1e3~1e4；
    投影梯度要几千次迭代，主动集只要 3~8 次，单次 ~1 ms，能上 50 Hz。

算法（Nocedal & Wright, Algorithm 16.3，可行点版本）：
    从一个严格可行点 u 出发（MPC 里就是四足均分重力的支撑力）
    1. 在"当前积极集 = 等式约束"的子空间里求最优解 u*；
    2. 方向 d = u* − u，沿 d 走，遇到第一个被挡住的约束就停（ratio test）；
    3. 若一步走到底（d 已最优）且乘子全非负 -> 完成；
    4. 若乘子为负 -> 从积极集里移掉最负的那个，重来。

    可行点版本的好处：迭代中每个点都严格可行，不会出现无可行解的中途状态；
    真的无解时也能返回"最后的可行点"而不是 NaN。

自测（对照穷举积极集的精确解）：
    python3 sim/qp_solve.py --selftest
"""
import argparse

import numpy as np


class QP:
    """ 0.5 uᵀHu + gᵀu, s.t. Au ≤ b（H 对称正定）"""

    def __init__(self, H, A, b, u_feas, tol=1e-9, max_iter=60):
        self.H = np.asarray(H, float)
        self.A = np.asarray(A, float)
        self.b = np.asarray(b, float)
        self.u_feas = np.asarray(u_feas, float)
        self.n = self.H.shape[0]
        self.m = self.A.shape[0]
        self.tol = tol
        self.max_iter = max_iter
        H = 0.5 * (self.H + self.H.T)
        self._L = np.linalg.cholesky(H)          # 同时校验正定性
        self._Hinv = np.linalg.inv(H)
        # 严格可行点：允许 1e-12 的数值噪声
        viol = float(np.max(self.A @ self.u_feas - self.b)) if self.m else -np.inf
        if viol > 1e-9:
            raise ValueError(f"u_feas 不可行，最大违反 {viol:.3e}")
        # 起点正好压在约束上时（例如 fz 被夹到 fz_min），必须把这些约束放进
        # 初始工作集，否则 ratio test 每步 alpha=0，迭代空转不前进。
        self._active0 = (np.flatnonzero(self.A @ self.u_feas - self.b > -1e-10).tolist()
                         if self.m else [])

    def _kkt(self, W, g):
        """积极集 W 上的等式约束子问题：min 0.5uᵀHu+gᵀu  s.t. A_W u = b_W"""
        A, b, Hinv = self.A, self.b, self._Hinv
        u_free = -Hinv @ g
        if not W:
            return u_free, np.zeros(0)
        AW = A[W]
        S = AW @ Hinv @ AW.T
        S = 0.5 * (S + S.T)
        rhs = AW @ u_free - b[W]
        try:
            lam = np.linalg.solve(S, rhs)
        except np.linalg.LinAlgError:
            lam = np.linalg.lstsq(S, rhs, rcond=None)[0]
        u = u_free - Hinv @ (AW.T @ lam)
        return u, lam

    def solve(self, g):
        g = np.asarray(g, float)
        A, b = self.A, self.b
        x = self.u_feas.copy()
        W = list(self._active0)
        if self.m == 0:
            return -self._Hinv @ g, {"iters": 0, "active": 0, "viol": 0.0}

        converged = False
        it = 0
        for it in range(1, self.max_iter + 1):
            u_eq, lam = self._kkt(W, g)
            d = u_eq - x
            if np.linalg.norm(d) <= 1e-12 * (1.0 + np.linalg.norm(x)):
                # 子空间内已最优：看乘子
                if lam.size == 0 or lam.min() >= -10.0 * self.tol:
                    x = u_eq
                    converged = True
                    break
                W.pop(int(np.argmin(lam)))
                continue

            # --- 沿 d 走到第一个被挡住的约束（ratio test）---
            alpha, blocking = 1.0, None
            Ax = A @ x
            Ad = A @ d
            for i in range(self.m):
                if i in W:
                    continue
                if Ad[i] > 1e-12:
                    t = (b[i] - Ax[i]) / Ad[i]
                    if t < alpha:
                        alpha = max(t, 0.0)
                        blocking = i
            x = x + alpha * d
            if blocking is not None:
                W.append(blocking)

        viol = float(np.max(A @ x - b))
        info = {"iters": it, "active": len(W), "viol": viol,
                "converged": converged}
        return x, info


def _bruteforce(H, g, A, b):
    """穷举所有积极集，返回精确最优（只用于 n,m 很小的自测）"""
    from itertools import combinations
    n, m = len(g), A.shape[0]
    Hinv = np.linalg.inv(H)
    u0 = -Hinv @ g
    best_obj, best_u = np.inf, None
    for r in range(0, min(n, m) + 1):
        for S in combinations(range(m), r):
            S = list(S)
            if r:
                AW = A[S]
                S_mat = AW @ Hinv @ AW.T
                rhs = AW @ u0 - b[S]
                try:
                    lam = np.linalg.solve(S_mat, rhs)
                except np.linalg.LinAlgError:
                    continue
                if lam.min() < -1e-7:
                    continue
                u = u0 - Hinv @ (AW.T @ lam)
            else:
                u = u0
            if np.max(A @ u - b) > 1e-7:
                continue
            obj = 0.5 * u @ H @ u + g @ u
            if obj < best_obj:
                best_obj, best_u = obj, u
    return best_obj, best_u


def _selftest(n_cases=300, seed=0):
    rng = np.random.default_rng(seed)
    worst_obj, worst_viol, worst_ref = 0.0, 0.0, 0
    for _ in range(n_cases):
        n = int(rng.integers(2, 5))
        m = int(rng.integers(3, 8))
        M = rng.normal(size=(n, n))
        H = M @ M.T + n * np.eye(n) * 0.1
        g = rng.normal(size=n)
        A = rng.normal(size=(m, n))
        u_feas = rng.normal(size=n) * 0.5
        b = A @ u_feas + rng.uniform(0.05, 1.0, size=m)
        u, info = QP(H, A, b, u_feas).solve(g)
        obj = 0.5 * u @ H @ u + g @ u
        ref_obj, _ = _bruteforce(H, g, A, b)
        if ref_obj is None:
            worst_ref += 1
            continue
        worst_obj = max(worst_obj, abs(obj - ref_obj) / max(1.0, abs(ref_obj)))
        worst_viol = max(worst_viol, float(np.max(A @ u - b)))
        if not info["converged"]:
            worst_viol = max(worst_viol, 1e-3)
    print(f"随机 QP {n_cases} 例：目标函数最大相对误差 {worst_obj:.2e}，"
          f"最大约束违反 {max(worst_viol, 0.0):.2e}，穷举无解 {worst_ref} 例")
    ok = worst_obj < 1e-6 and worst_viol < 1e-7 and worst_ref == 0

    # 约束全不生效 -> 就等于无约束解
    n = 6
    H = np.diag(np.linspace(1.0, 3.0, n))
    g = rng.normal(size=n)
    u, _ = QP(H, np.eye(n), np.full(n, 10.0), np.zeros(n)).solve(g)
    err = np.abs(u + np.linalg.solve(H, g)).max()
    print(f"约束不生效：与无约束解偏差 {err:.2e}")
    ok = ok and err < 1e-9

    # 0 <= u <= 1，无约束解 < 0 -> 应全落在上界 1
    A = np.vstack([-np.eye(n), np.eye(n)])
    b = np.concatenate([np.zeros(n), np.ones(n)])
    u, _ = QP(np.eye(n), A, b, np.full(n, 0.5)).solve(-np.ones(n))
    err = np.abs(u - 1.0).max()
    print(f"全上界激活：应为全 1，偏差 {err:.2e}")
    ok = ok and err < 1e-8

    print("QP 自测", "通过 ✅" if ok else "失败 ❌")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cases", type=int, default=300)
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if _selftest(args.cases) else 1)
    ap.print_help()
