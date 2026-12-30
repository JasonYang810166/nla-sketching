# -*- coding: utf-8 -*-
"""
experiments.py  產生報告裡所有數字，結果存成 results/*.json
需要 numpy、scipy、scikit-learn（畫圖另外要 matplotlib）

    python experiments.py unbiased          圖二
    python experiments.py table flat        表二（flat）
    python experiments.py table heavy       表二（heavy-tailed）
    python experiments.py sweep flat        圖三 (a)
    python experiments.py sweep heavy       圖三 (b)
    python experiments.py sweep cancer      圖三 (c)
    python experiments.py tail              表三、圖四
    python experiments.py time              表四（需要約 4 GB 記憶體）
    python make_figures.py                  畫出所有的圖
"""
import json
import os
import sys
import time

if len(sys.argv) > 1 and sys.argv[1] != "time":      # 計時以外的實驗固定單執行緒
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import scipy.fft
import scipy.sparse as sp
from sklearn.datasets import load_breast_cancer

import sketching as sk

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f)


# ---------------------------------------------------------------- 資料
def synthetic(kind, n=2048, m=60, l=40, k=10, p=1.5, seed=1):
    """A、B 共用 k 個潛在因子再加雜訊。heavy：第 i 重的座標乘上 i^(-p/2)"""
    g = np.random.default_rng(seed)
    Z = g.standard_normal((n, k))
    A = g.standard_normal((m, k)) @ Z.T + g.standard_normal((m, n))
    B = Z @ g.standard_normal((k, l)) + g.standard_normal((n, l))
    if kind == "heavy":
        d = g.permutation(np.arange(1, n + 1) ** (-p / 2))
        A, B = A * d, B * d[:, None]
    return A, B


def cancer():
    """威斯康辛乳癌資料，569 位病人 x 30 個特徵，標準化後 X^T X = n * 相關係數矩陣"""
    X = load_breast_cancer().data
    X = (X - X.mean(0)) / X.std(0)
    return X.T, X


def dataset(name):
    return cancer() if name == "cancer" else synthetic(name)


# ---------------------------------------------------------------- 方法與理論 MSE
def make_methods(A, B, c, rng, r=8):
    n = A.shape[1]
    w = sk.norm_weight(A, B)
    p = w / w.sum()
    h = sk.lb_buckets(sk.lb_weight(A, B), c)
    return {
        "uniform":    lambda: sk.sampling(n, c, rng),
        "norm":       lambda: sk.sampling(n, c, rng, p),
        "gaussian":   lambda: sk.gaussian(n, c, rng),
        "rademacher": lambda: sk.rademacher(n, c, rng),
        "sparsesign": lambda: sk.sparse_sign(n, c, rng),
        "haar":       lambda: sk.haar(n, c, rng),
        "srht":       lambda: sk.srht(n, c, rng),
        "cs":         lambda: sk.countsketch(n, c, rng),
        "osnap":      lambda: sk.osnap(n, c, rng, r),
        "balanced":   lambda: sk.balanced_countsketch(n, c, rng),
        "ortho":      lambda: sk.orthostack(n, c, rng, r),
        "lbsign":     lambda: sk.lb_sign(n, c, rng, h),
        "lbsamp":     lambda: sk.lb_samp(n, c, rng, h, w),
    }, h


DENSE = {"gaussian", "rademacher", "sparsesign", "haar", "srht"}


def theory(A, B, c, h):
    """報告第四節的 MSE 公式"""
    n = A.shape[1]
    a2, b2 = np.sum(A**2, axis=0), np.sum(B**2, axis=1)
    w = np.sqrt(a2 * b2)
    F, P, D = a2.sum() * b2.sum(), np.sum((A @ B) ** 2), np.sum(a2 * b2)
    C = F + P - 2 * D
    fpc = lambda N: (N - c) / (c * (N - 1))
    N2 = 1 << int(np.ceil(np.log2(n)))
    lbsign = lbsamp = 0.0
    for b in range(c):
        I = np.flatnonzero(h == b)
        if len(I) > 1:
            Pb = np.sum((A[:, I] @ B[I]) ** 2)
            lbsign += a2[I].sum() * b2[I].sum() + Pb - 2 * np.sum(a2[I] * b2[I])
            lbsamp += w[I].sum() ** 2 - Pb
    return {
        "uniform": (n * D - P) / c, "norm": (w.sum() ** 2 - P) / c,
        "gaussian": (F + P) / c, "sparsesign": (F + P) / c, "rademacher": C / c,
        "haar": (n - c) / (c * (n - 1) * (n + 2)) * (n * F + (n - 2) * P),
        "srht": fpc(N2) * C, "cs": C / c, "osnap": C / c,
        "balanced": fpc(c * -(-n // c)) * C, "ortho": fpc(c * -(-n // c)) * C,
        "lbsign": lbsign, "lbsamp": lbsamp,
    }, F, P


def lb_bound(A, B, c):
    """定理 4 的上界 min_k 8 F Gamma_k Gamma_c / (c-k)"""
    g = np.sort(sk.lb_weight(A, B))[::-1]
    tail = np.concatenate([[1.0], 1.0 - np.cumsum(g)])       # tail[k] = Gamma_k
    k = np.arange(c)
    F = np.sum(A**2) * np.sum(B**2)
    return 8 * F * tail[c] * np.min(tail[k] / (c - k))


def simulate(make_S, A, B, AB, T):
    e = np.empty(T)
    for t in range(T):
        S = make_S()
        e[t] = np.sum(((A @ S) @ (S.T @ B) - AB) ** 2)
    return e


# ---------------------------------------------------------------- 實驗一：不偏
def exp_unbiased(n=64, c=16, T=10000):
    A, B = synthetic("heavy", n=n, m=20, l=20, k=5, p=1.0)
    rng = np.random.default_rng(10)
    methods, _ = make_methods(A, B, c, rng, r=4)

    def no_rescale():                          # 對照組：忘記乘 1/sqrt(c p_k)
        return sk.sampling(n, c, rng) * np.sqrt(c / n)

    def no_sign():                             # 對照組：分桶但沒有隨機正負號
        return sk.from_buckets(rng.integers(c, size=n), np.ones(n), c)

    methods["no_rescale"], methods["no_sign"] = no_rescale, no_sign
    marks = [10, 30, 100, 300, 1000, 3000, 10000]
    res = {"marks": marks, "n": n, "c": c}
    for name, f in methods.items():
        acc, out = np.zeros((n, n)), []
        for t in range(1, T + 1):
            S = f()
            X = S @ S.T
            acc += X.toarray() if sp.issparse(X) else X
            if t in marks:
                out.append(float(np.linalg.norm(acc / t - np.eye(n)) / np.sqrt(n)))
        res[name] = out
        print(name, [round(v, 4) for v in out], flush=True)
    save("unbiased", res)


# ---------------------------------------------------------------- 實驗二：誤差 vs c
def exp_sweep(kind):
    A, B = dataset(kind)
    AB = A @ B
    cs = [16, 32, 64, 128, 256] if kind == "cancer" else [16, 32, 64, 128, 256, 512, 1024]
    show = ["uniform", "norm", "gaussian", "cs", "srht", "ortho", "lbsign", "lbsamp"]
    res = {"c": cs, "n": A.shape[1], "sim": {k: [] for k in show}, "th": {k: [] for k in show},
           "bound": []}
    for c in cs:
        rng = np.random.default_rng(100 + c)
        methods, h = make_methods(A, B, c, rng)
        th, F, P = theory(A, B, c, h)
        for k in show:
            T = 300 if k in DENSE else 3000
            res["sim"][k].append(float(np.sqrt(simulate(methods[k], A, B, AB, T).mean() / F)))
            res["th"][k].append(float(np.sqrt(th[k] / F)))
        res["bound"].append(float(np.sqrt(lb_bound(A, B, c) / F)))
        res["P_over_F"] = float(P / F)
        print(kind, c, {k: round(res["sim"][k][-1], 5) for k in show},
              "bound", round(res["bound"][-1], 5), flush=True)
    save("sweep_" + kind, res)


# ---------------------------------------------------------------- 實驗三：公式 vs 模擬
def exp_table(kind, c=256):
    A, B = dataset(kind)
    AB = A @ B
    rng = np.random.default_rng(20)
    methods, h = make_methods(A, B, c, rng)
    th, F, P = theory(A, B, c, h)
    res = {}
    for k, f in methods.items():
        T = 1000 if k in DENSE else 5000
        e = simulate(f, A, B, AB, T)
        res[k] = dict(sim=float(np.sqrt(e.mean() / F)), th=float(np.sqrt(th[k] / F)),
                      ratio=float(e.mean() / th[k]), se=float(e.std(ddof=1) / np.sqrt(T) / th[k]), T=T)
        print(kind, k, {a: round(b, 5) for a, b in res[k].items()}, flush=True)
    save("table_" + kind, res)


# ---------------------------------------------------------------- 實驗四：最壞方向的誤差
def rare_variant_design(n=2048, rare=12, seed=3):
    """n 個人；截距 + 3 個連續共變數 + 12 個罕見變異（每個只有一個人帶有）"""
    g = np.random.default_rng(seed)
    X = np.zeros((n, 4 + rare))
    X[:, 0] = 1
    X[:, 1:4] = g.standard_normal((n, 3))
    X[g.choice(n, rare, replace=False), 4 + np.arange(rare)] = 1
    return X


def exp_tail(c=256, T=5000):
    X = rare_variant_design()
    U, _ = np.linalg.qr(X)
    d = U.shape[1]
    lev = np.sort(np.sum(U**2, axis=1))[::-1]
    print("leverage of carriers", lev[:13])
    rng = np.random.default_rng(30)
    methods, _ = make_methods(U.T, U, c, rng)
    res = {"d": d, "c": c, "T": T, "collision": float(1 - np.prod(1 - np.arange(12) / c))}
    for k in ["uniform", "norm", "gaussian", "rademacher", "cs", "osnap", "srht", "ortho",
              "lbsign", "lbsamp"]:
        eta, fro, bad = np.empty(T), np.empty(T), 0
        for t in range(T):
            Y = methods[k]().T @ U
            G = Y.T @ Y
            ev = np.linalg.eigvalsh(G)
            eta[t] = max(ev[-1] - 1, 1 - ev[0])
            fro[t] = np.sum((G - np.eye(d)) ** 2)
            bad += ev[0] < 1e-10
        res[k] = dict(rms=float(np.sqrt(fro.mean())), med=float(np.median(eta)),
                      q99=float(np.quantile(eta, 0.99)), sing=bad / T,
                      eta=[round(float(v), 4) for v in np.sort(eta)])
        print(k, {a: b for a, b in res[k].items() if a != "eta"}, flush=True)
    save("tail", res)


# ---------------------------------------------------------------- 實驗五：時間
def exp_time(n=2**15, m=2000, c=1024, reps=5):
    A, B = synthetic("flat", n=n, m=m, l=m)
    At = np.ascontiguousarray(A.T)                 # A 以轉置存放，讓記憶體連續
    del A
    nA, nB = np.linalg.norm(At), np.linalg.norm(B)
    rng = np.random.default_rng(40)

    def norms():
        a2, b2 = np.einsum("ij,ij->i", At, At), np.einsum("ij,ij->i", B, B)
        return a2, b2

    def norm_S():
        a2, b2 = norms()
        w = np.sqrt(a2 * b2)
        return sk.sampling(n, c, rng, w / w.sum())

    def lb_S(kind):
        a2, b2 = norms()
        h = sk.lb_buckets(0.5 * (a2 / a2.sum() + b2 / b2.sum()), c)
        return sk.lb_sign(n, c, rng, h) if kind == "sign" else \
            sk.lb_samp(n, c, rng, h, np.sqrt(a2 * b2))

    def with_S(make):
        def run():
            t0 = time.perf_counter()
            S = make()
            t1 = time.perf_counter()
            C, R = S.T @ At, S.T @ B
            t2 = time.perf_counter()
            M = C.T @ R
            return M, (t1 - t0, t2 - t1, time.perf_counter() - t2)
        return run

    def srdct():                                   # SRHT 的實用版：Hadamard 換成 DCT
        t0 = time.perf_counter()
        s, K = sk.signs(n, rng)[:, None], rng.choice(n, c, replace=False)
        t1 = time.perf_counter()
        f = lambda Y: np.sqrt(n / c) * scipy.fft.dct(s * Y, axis=0, norm="ortho", workers=2,
                                                     overwrite_x=True)[K]
        C, R = f(At), f(B)
        t2 = time.perf_counter()
        M = C.T @ R
        return M, (t1 - t0, t2 - t1, time.perf_counter() - t2)

    def exact():
        t0 = time.perf_counter()
        M = At.T @ B
        return M, (0.0, 0.0, time.perf_counter() - t0)

    AB, _ = exact()
    runs = {
        "exact": exact,
        "uniform": with_S(lambda: sk.sampling(n, c, rng)), "norm": with_S(norm_S),
        "gaussian": with_S(lambda: sk.gaussian(n, c, rng)), "srht": srdct,
        "cs": with_S(lambda: sk.countsketch(n, c, rng)),
        "osnap": with_S(lambda: sk.osnap(n, c, rng, 8)),
        "ortho": with_S(lambda: sk.orthostack(n, c, rng, 8)),
        "lbsign": with_S(lambda: lb_S("sign")), "lbsamp": with_S(lambda: lb_S("samp")),
    }
    res = {"n": n, "m": m, "c": c, "reps": reps, "AB_rel": float(np.linalg.norm(AB) / (nA * nB))}
    for k, f in runs.items():
        ts, errs = [], []
        for _ in range(reps):
            M, t = f()
            ts.append(t)
            errs.append(np.linalg.norm(M - AB) / (nA * nB))
        ts = np.array(ts)
        i = int(np.argsort(ts.sum(1))[reps // 2])    # 總時間的中位數那一次
        res[k] = dict(gen=ts[i, 0], apply=ts[i, 1], mult=ts[i, 2], total=ts[i].sum(),
                      err=float(np.sqrt(np.mean(np.square(errs)))))
        print(k, {a: round(float(b), 4) for a, b in res[k].items()}, flush=True)
    save("time", res)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "unbiased":
        exp_unbiased()
    elif what == "sweep":
        exp_sweep(sys.argv[2])
    elif what == "table":
        exp_table(sys.argv[2])
    elif what == "tail":
        exp_tail()
    elif what == "time":
        exp_time()
