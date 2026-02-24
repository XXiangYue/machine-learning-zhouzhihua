"""第 2 章 2.2 节：数据划分与评估流程，全部手写。

书上讲了三种评估方法：留出法、交叉验证、自助法。库里有现成的一行 API，
但这一章我全部自己写，原因有两个：

1. 分层采样、重复划分、包外估计这些细节，不写一遍根本不知道它在做什么；
2. 后面几章要反复复用这里的 cross_validate，接口得自己定。

数据是现场合成的两个高斯团，不读文件、不联网、不需要固定路径。
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np

N_SAMPLES = 200
SEP = 1.0
SEED = 2024


def make_two_blobs(n: int = N_SAMPLES, sep: float = SEP, seed: int = SEED):
    """合成两类数据：两个等方差高斯团，sep 控制重叠程度。

    sep 越大越好分。sep=1.0 时两个中心相距 2*sqrt(2)≈2.83 个标准差，
    理论上界（贝叶斯错误率）大约 16%，1-NN 能到 0.85 左右，
    正好是「有区分度但不过分简单」的一组数据。
    """
    rng = np.random.default_rng(seed)
    n_pos = n // 2
    X0 = rng.normal(loc=-sep, scale=1.0, size=(n - n_pos, 2))
    X1 = rng.normal(loc=+sep, scale=1.0, size=(n_pos, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n - n_pos, dtype=int), np.ones(n_pos, dtype=int)])
    idx = rng.permutation(n)
    return X[idx], y[idx]


class KNN:
    """k 近邻，只用 numpy。没有训练过程，fit 只是把训练集记下来。"""

    def __init__(self, k: int = 1):
        self.k = k
        self.X: np.ndarray | None = None
        self.y: np.ndarray | None = None

    def fit(self, X, y) -> "KNN":
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=int)
        return self

    def _dist2(self, X: np.ndarray) -> np.ndarray:
        """(n_query, n_train) 的平方欧氏距离。

        用 ||a-b||^2 = ||a||^2 + ||b||^2 - 2a·b 展开，避免两重循环。
        样本量小的时候展开和循环差不多快，但写起来顺手，后面几章都用这套。
        """
        return (X ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :] - 2.0 * X @ self.X.T

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        idx = np.argsort(self._dist2(X), axis=1)[:, : self.k]
        return (self.y[idx].mean(axis=1) > 0.5).astype(int)

    def positive_rate(self, X, k: int = 25) -> np.ndarray:
        """k 个邻居里正类的比例，当作连续得分，供 P-R / ROC 使用。"""
        X = np.asarray(X, dtype=float)
        idx = np.argsort(self._dist2(X), axis=1)[:, :k]
        return self.y[idx].mean(axis=1)

    def score(self, X, y) -> float:
        return float((self.predict(X) == np.asarray(y)).mean())
