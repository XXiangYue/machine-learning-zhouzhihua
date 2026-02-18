"""第 1 章 1.3 节：版本空间、S/G 边界与候选消除。

表 1.1 只有 4 个样例、3 个属性，假设空间一共 64 个，所以不剪枝、不搜索，
直接全枚举最不容易出错。我的原则是：能暴力验证的地方先写暴力版本，再谈优化。

顺手把「候选消除」也写了一遍：它只维护 S、G 两个边界集合，不枚举整个版本空间，
但结果必须和暴力版本对上 —— 这也是我第一次给自己写「交叉验证」式的自检。
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Sequence, Tuple

ATTRS: Tuple[str, ...] = ("色泽", "根蒂", "敲声")
ANY = "*"
EMPTY = "∅"

# 表 1.1 西瓜数据集：4 个样例
# (编号, 色泽, 根蒂, 敲声, 好瓜)
WATERMELON_1: List[Tuple] = [
    (1, "青绿", "蜷缩", "浊响", "是"),
    (2, "乌黑", "蜷缩", "浊响", "是"),
    (3, "青绿", "硬挺", "清脆", "否"),
    (4, "乌黑", "稍蜷", "沉闷", "否"),
]


def domain(data: Sequence[Tuple]) -> Dict[str, List[str]]:
    """从数据里收集每个属性的取值域。"""
    dom: Dict[str, List[str]] = {name: [] for name in ATTRS}
    for row in data:
        for j, name in enumerate(ATTRS):
            if row[j + 1] not in dom[name]:
                dom[name].append(row[j + 1])
    return dom


def covers(h: Tuple[str, ...], x: Tuple[str, ...]) -> bool:
    """假设 h 是否覆盖样本 x，也就是把 x 判成正例。

    ∅ 必须单独处理：它不覆盖任何样本，所以一出现就直接 False。
    如果偷懒写成 all(hv == "*" or hv == xv)，∅ 会被当成一个普通取值，
    逻辑上就成了「色泽必须等于字符串 ∅」，说不通。
    """
    if EMPTY in h:
        return False
    return all(hv == ANY or hv == xv for hv, xv in zip(h, x))


def consistent(h: Tuple[str, ...], data: Sequence[Tuple]) -> bool:
    """h 是否与整个训练集一致：正例全判对，负例全判错。"""
    for row in data:
        x = tuple(row[1:4])
        y = row[4]
        if covers(h, x) != (y == "是"):
            return False
    return True
