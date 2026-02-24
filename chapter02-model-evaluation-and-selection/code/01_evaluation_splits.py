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


def stratified_split(
    y: Sequence[int], test_size: float = 0.3, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """分层留出：每个类里各抽 test_size 比例做测试集。

    不分层的话，小样本时可能出现某一类在测试集里一个都没有，
    准确率的分母全是另一类，指标直接失去意义。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    test_idx: List[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        test_idx.extend(idx[:n_test].tolist())
    test_idx = np.array(sorted(test_idx))
    train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
    return train_idx, test_idx


def hold_out_eval(
    X, y, model_factory: Callable, test_size: float = 0.3, repeats: int = 10
) -> Tuple[float, float, List[float]]:
    """重复留出法：换 repeats 个随机种子各划分一次，返回 (均值, 标准差, 各次结果)。"""
    accs: List[float] = []
    for r in range(repeats):
        tr, te = stratified_split(y, test_size, seed=r)
        model = model_factory().fit(X[tr], y[tr])
        accs.append(model.score(X[te], y[te]))
    return float(np.mean(accs)), float(np.std(accs)), accs


def k_fold_indices(y, k: int = 5, seed: int = 0, stratify: bool = True) -> List[Tuple]:
    """生成 k 折的 (train_idx, test_idx) 列表。

    分层必须在每一折内部做：先按类别取索引、打乱、再轮转分配到各折。
    我第一版是先按类别排序再切块，比例虽然对，但同一折里的样本全来自同一段。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    folds: List[List[int]] = [[] for _ in range(k)]
    if stratify:
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            for j, i in enumerate(idx):
                folds[j % k].append(int(i))
    else:
        idx = rng.permutation(len(y))
        for j, i in enumerate(idx):
            folds[j % k].append(int(i))
    out: List[Tuple] = []
    for j in range(k):
        te = np.array(sorted(folds[j]))
        tr = np.setdiff1d(np.arange(len(y)), te)
        out.append((tr, te))
    return out


def cross_validate(
    X, y, model_factory: Callable, k: int = 5, seed: int = 0
) -> Tuple[float, float, List[float]]:
    """k 折交叉验证，返回 (均值, 标准差, 每一折的准确率)。"""
    accs: List[float] = []
    for tr, te in k_fold_indices(y, k, seed):
        model = model_factory().fit(X[tr], y[tr])
        accs.append(model.score(X[te], y[te]))
    return float(np.mean(accs)), float(np.std(accs)), accs


def leave_one_out(X, y, model_factory: Callable) -> float:
    """留一法：n 个样本训练 n 次。n=200 时还能忍，n=10000 就别这么干了。"""
    n = len(y)
    correct = 0
    for i in range(n):
        mask = np.arange(n) != i
        model = model_factory().fit(X[mask], y[mask])
        correct += int(model.predict(X[i : i + 1])[0] == np.asarray(y)[i])
    return correct / n


def bootstrap_eval(
    X, y, model_factory: Callable, B: int = 200, seed: int = 0
) -> Tuple[float, float, float, int]:
    """自助法：有放回抽 n 个样本训练，用没被抽到的（约 36.8%）当测试集。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    accs: List[float] = []
    oob_fracs: List[float] = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        oob = np.setdiff1d(np.arange(n), idx)
        if len(oob) == 0:
            continue
        model = model_factory().fit(X[idx], y[idx])
        accs.append(model.score(X[oob], y[oob]))
        oob_fracs.append(len(oob) / n)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(oob_fracs)), len(accs)
