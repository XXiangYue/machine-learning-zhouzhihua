"""第 1 章 1.5 节：用一个小实验验证 NFL（没有免费的午餐）。

实验设计：
- 实例空间 X = {0,1}^3，一共 8 个点；
- 目标函数 f 可以是 8 个点上的任意 0/1 标注，所以一共有 2^8 = 256 个 f；
- 拿 2 个点当训练集，剩下 6 个点当测试集；
- 两个算法：1-NN（偏好「离得近的样本标记相同」）和常数预测器（没有偏好）。

第二段把目标函数限制到「合取式」概念族（27 个），再做一次留一法，
看两种偏好的差距 —— 这一段才是 NFL 的实践含义。
"""

from __future__ import annotations

import itertools
from typing import List, Tuple

import numpy as np

# 实例空间 {0,1}^3
X = np.array(list(itertools.product([0, 1], repeat=3)), dtype=int)
N = len(X)

# 全部 2^8 = 256 个目标函数，每行是一个函数在 8 个点上的取值
TARGETS = np.array(list(itertools.product([0, 1], repeat=N)), dtype=int)

TRAIN = np.array([0, 1])
TEST = np.array([i for i in range(N) if i not in TRAIN])


def knn_predict(Xtr: np.ndarray, ytr: np.ndarray, q: np.ndarray, k: int = 1) -> int:
    """1-NN：Hamming 距离最近的 k 个训练样本投票。"""
    d = np.abs(Xtr - q).sum(axis=-1)
    order = np.argsort(d, kind="stable")
    return int(ytr[order[:k]].mean() > 0.5)


def err_knn(f: np.ndarray) -> float:
    """以 f 为目标函数时，1-NN 在测试集上的错误率。"""
    pred = np.array([knn_predict(X[TRAIN], f[TRAIN], X[t]) for t in TEST])
    return float((pred != f[TEST]).mean())


def err_const(f: np.ndarray) -> float:
    """无偏好算法：训练集里的多数类说了算，对所有测试点都给这个类。"""
    pred = int(f[TRAIN].mean() > 0.5)
    return float((pred != f[TEST]).mean())


def conj_family() -> np.ndarray:
    """3 个二值变量上的合取式：每个变量取「正文字 / 负文字 / 不出现」，共 27 个。"""
    rows: List[np.ndarray] = []
    for spec in itertools.product([0, 1, 2], repeat=3):
        f = np.ones(N, dtype=int)
        for i, s in enumerate(spec):
            if s == 1:
                f = f & (X[:, i] == 1)
            elif s == 2:
                f = f & (X[:, i] == 0)
        rows.append(f)
    return np.array(rows)


CONJ = conj_family()


def prior_predict(f: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    """带「合取式」偏好的算法：在所有与训练集一致的合取式上投票。"""
    ytr = f[train_idx]
    ok = [c for c in CONJ if all(c[i] == ytr[j] for j, i in enumerate(train_idx))]
    if not ok:
        return np.full(len(test_idx), int(ytr.mean() > 0.5))
    votes = np.array([c[test_idx] for c in ok]).mean(axis=0)
    return (votes > 0.5).astype(int)


def loo_compare() -> Tuple[float, float, int]:
    """对 27 个合取式各做一遍留一法，返回两个算法的平均错误率。"""
    e_prior: List[bool] = []
    e_knn: List[bool] = []
    for f in CONJ:
        for t in range(N):
            tr = np.array([i for i in range(N) if i != t])
            te = np.array([t])
            e_prior.append(bool(prior_predict(f, tr, te)[0] != f[t]))
            e_knn.append(bool(knn_predict(X[tr], f[tr], X[t]) != f[t]))
    return float(np.mean(e_prior)), float(np.mean(e_knn)), len(e_prior)
