# Sketching Transformations：整理、自創與數值比較

Numerical Linear Algebra 作業的程式碼。

給定 A (m×n) 和 B (n×l)，用隨機矩陣 S (n×c) 近似矩陣乘法：AB ≈ (AS)(SᵀB)。
這裡的每一種 S 都滿足 E(SSᵀ) = Iₙ，所以估計是不偏的。程式比較它們的平均誤差、最壞情況和時間。

## 檔案

| 檔案 | 內容 |
|---|---|
| `sketching.py` | 每一種 S 的產生方式，包含自創的 OrthoStack 和 Load-Balanced（LB-Sign、LB-Samp） |
| `experiments.py` | 跑出報告裡所有表格和圖的數字，存到 `results/` |
| `make_figures.py` | 讀 `results/`，把四張圖畫到 `figures/` |
| `results/`、`figures/` | 報告用的模擬結果和圖 |

## 執行

```bash
pip install -r requirements.txt
python make_figures.py              # 用現成的結果重畫圖
python experiments.py table flat    # 重跑其中一個實驗，其他選項寫在檔案開頭
```

測試環境：Python 3.13、NumPy 2.5、SciPy 1.18、scikit-learn 1.9、Matplotlib 3.11。

## 範例

```python
import numpy as np
import sketching as sk

rng = np.random.default_rng(0)
n, c = 2048, 256
A = rng.standard_normal((50, n))
B = rng.standard_normal((n, 40))

# 自創一：不用先看資料
S = sk.orthostack(n, c, rng)
approx1 = (A @ S) @ (S.T @ B)

# 自創二：先依資料的重量分桶，每桶再抽一個代表
h = sk.lb_buckets(sk.lb_weight(A, B), c)
S = sk.lb_samp(n, c, rng, h, sk.norm_weight(A, B))
approx2 = (A @ S) @ (S.T @ B)
```
