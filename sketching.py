# -*- coding: utf-8 -*-
"""
sketching.py  各種 sketching matrix S (n x c)，都滿足 E[S S^T] = I_n
每個函式回傳 S（ndarray 或 scipy 稀疏矩陣），(A @ S) @ (S.T @ B) 就是 AB 的不偏估計
"""
import heapq
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
from scipy.linalg import hadamard, solve_triangular


def signs(size, rng):
    """獨立的隨機正負號 +-1"""
    return 2.0 * rng.integers(0, 2, size=size) - 1.0


# ================= 1. 抽樣型 =================
def sampling(n, c, rng, p=None):
    """放回抽樣 c 次；第 t 次抽到 k 就令 S[k,t] = 1/sqrt(c p_k)。p=None 是均勻抽樣"""
    if p is None:
        p = np.full(n, 1.0 / n)
    k = rng.choice(n, size=c, p=p)
    return sp.csr_matrix((1 / np.sqrt(c * p[k]), (k, np.arange(c))), shape=(n, c))


def norm_weight(A, B):
    """w_k = ||A[:,k]|| ||B[k,:]||；抽樣機率取 w/sum(w) 時期望誤差最小"""
    return np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=1)


# ================= 2. 稠密投影型 =================
def gaussian(n, c, rng):
    return rng.standard_normal((n, c)) / np.sqrt(c)


def rademacher(n, c, rng):
    return signs((n, c), rng) / np.sqrt(c)


def sparse_sign(n, c, rng, q=3):
    """Achlioptas：+sqrt(q/c)、-sqrt(q/c) 的機率各 1/(2q)，其餘為 0"""
    u = rng.random((n, c))
    return np.sqrt(q / c) * ((u < 0.5 / q) * 1.0 - (u > 1 - 0.5 / q) * 1.0)


def haar(n, c, rng):
    """隨機正交基底乘上 sqrt(n/c)。用 Cholesky QR：高斯矩陣條件數小，夠穩定"""
    G = rng.standard_normal((n, c))
    R = np.linalg.cholesky(G.T @ G).T
    return np.sqrt(n / c) * solve_triangular(R, G.T, trans="T").T


@lru_cache(maxsize=4)
def _hadamard(N):
    return hadamard(N, dtype=np.int8)


def srht(n, c, rng):
    """sqrt(n/c) D H P：隨機正負號 D、Hadamard H、不放回均勻抽 c 行 P。
    n 不是 2 的次方就補零到 N，等於只留 S 的前 n 列"""
    N = 1 << int(np.ceil(np.log2(n)))
    K = rng.choice(N, size=c, replace=False)
    return signs(n, rng)[:, None] * _hadamard(N)[:n][:, K] / np.sqrt(c)


# ================= 3. 分桶（hashing）型 =================
def from_buckets(h, sigma, c):
    """第 i 列只有一個非零元素 sigma[i]，位置在第 h[i] 行（第 h[i] 桶）"""
    n = len(h)
    return sp.csr_matrix((sigma, (np.arange(n), h)), shape=(n, c))


def countsketch(n, c, rng):
    return from_buckets(rng.integers(c, size=n), signs(n, rng), c)


def osnap(n, c, rng, r=8):
    """r 個獨立的 CountSketch（各 c/r 桶）併排，每列 r 個非零元素"""
    S = sp.hstack([countsketch(n, c // r, rng) for _ in range(r)])
    return (S / np.sqrt(r)).tocsr()


def balanced_countsketch(n, c, rng):
    """隨機排列後平均分桶，每桶 n/c 個（OPORP 的 fixed-length binning）"""
    return from_buckets(rng.permutation(n) % c, signs(n, rng), c)


# ================= 4. 自創一：OrthoStack =================
def orthostack(n, c, rng, r=8):
    """S = D Pi [Q_1; Q_2; ...; Q_{n/c}]，每個 Q_j = W P_j E_j 是 c x c 稀疏正交矩陣，
    W = diag(H_r, ..., H_r)，P_j 是隨機排列，E_j 是隨機正負號。
    每列 r 個非零元素 +-1/sqrt(r)，而且 S^T S = (n/c) I_c（c 整除 n 時）"""
    parts = -(-n // c)                                   # 不整除就補零
    pos = rng.permutation(parts * c)[:n]                 # Pi：座標 i 的新位置
    j, u = pos // c, pos % c                             # 落在第 j 份的第 u 列
    k = (u // r * r)[:, None] + np.arange(r)             # W 第 u 列的非零位置
    P = np.argsort(rng.random((parts, c)), axis=1)       # P_j
    E = signs((parts, c), rng)                           # E_j
    j = j[:, None]
    val = signs(n, rng)[:, None] * hadamard(r)[u % r] * E[j, k] / np.sqrt(r)
    row = np.repeat(np.arange(n), r)
    return sp.csr_matrix((val.ravel(), (row, P[j, k].ravel())), shape=(n, c))


# ================= 5. 自創二：Load-Balanced (LB) =================
def lb_weight(A, B):
    """分桶用的權重 gamma_i，總和為 1"""
    a2, b2 = np.sum(A**2, axis=0), np.sum(B**2, axis=1)
    return 0.5 * (a2 / a2.sum() + b2 / b2.sum())


def lb_buckets(gamma, c):
    """由重到輕，每次放進目前最輕的桶子（排程問題的 LPT 規則）"""
    h = np.empty(len(gamma), dtype=int)
    heap = [(0.0, b) for b in range(c)]
    for i in np.argsort(-gamma, kind="stable"):
        load, b = heapq.heappop(heap)
        h[i] = b
        heapq.heappush(heap, (load + gamma[i], b))
    return h


def lb_sign(n, c, rng, h):
    """LB-Sign：桶內全部乘隨機正負號後相加（只有正負號是隨機的）"""
    return from_buckets(h, signs(n, rng), c)


def lb_samp(n, c, rng, h, w):
    """LB-Samp：每桶只抽一個代表 k，機率 p_k = w_k / (該桶總重)，S[k,b] = 1/sqrt(p_k)"""
    order = np.argsort(h, kind="stable")                 # 同一桶的排在一起
    cum = np.cumsum(w[order])
    last = np.cumsum(np.bincount(h, minlength=c)) - 1    # 每桶最後一個的位置
    lo = np.concatenate([[0.0], cum[last[:-1]]])
    W = cum[last] - lo                                   # 每桶總重
    pick = np.searchsorted(cum, lo + rng.random(c) * W, side="right")
    k = order[np.minimum(pick, last)]
    return sp.csr_matrix((np.sqrt(W / w[k]), (k, np.arange(c))), shape=(n, c))
