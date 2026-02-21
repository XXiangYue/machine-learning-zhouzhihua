"""第 1 章 1.1 节：把西瓜数据集 3.0 变成程序里的对象。

这个文件里一行「机器学习」都没有，但它决定了后面所有代码的样子：
数据集、样本、属性、属性空间、标记、假设空间这些术语，在这里必须能
一一对应到 Python 对象，否则写算法时会一直含糊。

数据是硬编码的，不读文件、不联网。内容来自书上表 4.1 的西瓜数据集 3.0。
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Sequence, Tuple

DISCRETE_ATTRS: Tuple[str, ...] = ("色泽", "根蒂", "敲声", "纹理", "脐部", "触感")
NUMERIC_ATTRS: Tuple[str, ...] = ("密度", "含糖率")
LABELS: Tuple[str, ...] = ("是", "否")

# 书上 1.2 节的例子只用了前三个属性，假设空间才有 65 这个能画成图的数字
HYP_ATTRS: Tuple[str, ...] = ("色泽", "根蒂", "敲声")

ANY = "*"    # 通配符：这个属性取什么值都行
EMPTY = "∅"  # 空假设：表示「没有好瓜」这个概念，它不覆盖任何样本

# 西瓜数据集 3.0：17 个样本，6 个离散属性 + 2 个连续属性 + 1 个标记
# 每行：(编号, 色泽, 根蒂, 敲声, 纹理, 脐部, 触感, 密度, 含糖率, 好瓜)
WATERMELON_3: List[Tuple] = [
    (1, "青绿", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.697, 0.460, "是"),
    (2, "乌黑", "蜷缩", "沉闷", "清晰", "凹陷", "硬滑", 0.774, 0.376, "是"),
    (3, "乌黑", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.634, 0.264, "是"),
    (4, "青绿", "蜷缩", "沉闷", "清晰", "凹陷", "硬滑", 0.608, 0.318, "是"),
    (5, "浅白", "蜷缩", "浊响", "清晰", "凹陷", "硬滑", 0.556, 0.215, "是"),
    (6, "青绿", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.403, 0.237, "是"),
    (7, "乌黑", "稍蜷", "浊响", "稍糊", "稍凹", "软粘", 0.481, 0.149, "是"),
    (8, "乌黑", "稍蜷", "浊响", "清晰", "稍凹", "硬滑", 0.437, 0.211, "是"),
    (9, "乌黑", "稍蜷", "沉闷", "稍糊", "稍凹", "硬滑", 0.666, 0.091, "否"),
    (10, "青绿", "硬挺", "清脆", "清晰", "平坦", "软粘", 0.243, 0.267, "否"),
    (11, "浅白", "硬挺", "清脆", "模糊", "平坦", "硬滑", 0.245, 0.057, "否"),
    (12, "浅白", "蜷缩", "浊响", "模糊", "平坦", "软粘", 0.343, 0.099, "否"),
    (13, "青绿", "稍蜷", "浊响", "稍糊", "凹陷", "硬滑", 0.639, 0.161, "否"),
    (14, "浅白", "稍蜷", "沉闷", "稍糊", "凹陷", "硬滑", 0.657, 0.198, "否"),
    (15, "乌黑", "稍蜷", "浊响", "清晰", "稍凹", "软粘", 0.360, 0.370, "否"),
    (16, "浅白", "蜷缩", "浊响", "模糊", "平坦", "硬滑", 0.593, 0.042, "否"),
    (17, "青绿", "蜷缩", "沉闷", "稍糊", "稍凹", "硬滑", 0.719, 0.103, "否"),
]


def load_watermelon_3() -> Tuple[List[Tuple[str, ...]], List[str]]:
    """把硬编码的表拆成 (X, y)。

    X[i] 是第 i 个样本的特征向量（前 6 个离散属性），y[i] 是它的标记。
    连续属性（密度、含糖率）先不取，等第 3 章的线性模型再处理。
    """
    X = [tuple(row[1:7]) for row in WATERMELON_3]
    y = [row[9] for row in WATERMELON_3]
    return X, y


def attribute_values(X: Sequence[Sequence[str]]) -> Dict[str, List[str]]:
    """扫描数据集，收集每个离散属性的取值集合。

    刻意用「扫描」而不是手写取值表：属性空间应该由数据决定，
    手写容易漏掉稀有取值（比如「浅白」只出现在 5 个样本里）。
    """
    values: Dict[str, List[str]] = {name: [] for name in DISCRETE_ATTRS}
    for row in X:
        for j, name in enumerate(DISCRETE_ATTRS):
            if row[j] not in values[name]:
                values[name].append(row[j])
    return values


def describe_terms() -> None:
    """按 1.1 节的术语表，逐条打印它在当前数据集里对应什么。"""
    X, y = load_watermelon_3()
    values = attribute_values(X)
    print("=" * 66)
    print("1.1 基本术语（以西瓜数据集 3.0 为例）")
    print("=" * 66)
    print("数据集 D        : 17 条记录（表 4.1），硬编码在 WATERMELON_3 里")
    print("样本 / 示例     : 一行，例如 %s" % (X[0],))
    print("属性 / 特征     : %s（离散） + %s（连续）" % (DISCRETE_ATTRS, NUMERIC_ATTRS))
    print("维数            : %d" % (len(DISCRETE_ATTRS) + len(NUMERIC_ATTRS)))
    print("属性空间        : 8 维空间，每个瓜是其中一个点")
    print("标记空间        : %s" % (LABELS,))
    print("样例            : (特征向量, 标记)，共 %d 个" % len(X))
    for name in HYP_ATTRS:
        print("  属性 %s 的取值域: %s" % (name, values[name]))
    print("正例数量        : %d（好瓜）" % y.count("是"))
    print("反例数量        : %d（坏瓜）" % y.count("否"))



def enumerate_hypotheses(
    values: Dict[str, List[str]],
    attrs: Sequence[str] = HYP_ATTRS,
    with_empty: bool = True,
) -> List[Tuple[str, ...]]:
    """枚举 attrs 上的全部假设：每个属性取「通配 *」或一个具体取值。

    书的例子用 色泽/根蒂/敲声 三个属性，每个 3 个取值，加通配符就是
    4*4*4 = 64 个假设；再把「好瓜根本不存在」的 ∅ 加进去，得到 65。
    """
    pools = [[ANY] + list(values[name]) for name in attrs]
    hyps = [tuple(combo) for combo in itertools.product(*pools)]
    if with_empty:
        hyps.append((EMPTY,))
    return hyps


def count_hypotheses(values: Dict[str, List[str]], attrs: Sequence[str] = HYP_ATTRS) -> int:
    """统计假设空间的大小（集合去重之后）。

    ∅ 假设也算一个。之前这里多了一句 len(h) == len(attrs) 的过滤，
    本意是「只保留格式正确的假设」，结果把长度 1 的 ∅ 当成坏数据丢掉了，
    于是统计值恒为 64。∅ 只有一个，去重只需要 len(set(hyps))。
    """
    hyps = enumerate_hypotheses(values, attrs)
    return len(set(hyps))



if __name__ == "__main__":
    describe_terms()

    X, _ = load_watermelon_3()
    values = attribute_values(X)

    print()
    print("=" * 66)
    print("1.2 假设空间：只用 色泽 / 根蒂 / 敲声 三个属性")
    print("=" * 66)
    prod = 1
    for name in HYP_ATTRS:
        m = len(values[name])
        prod *= m + 1
        print("  %s: %d 个取值 %s，再加通配 * → %d 种" % (name, m, values[name], m + 1))
    print("  连乘 = %d，再加 ∅ 假设 → %d（书上说的 65）" % (prod, prod + 1))

    n = count_hypotheses(values)
    print("  count_hypotheses 统计结果 = %d" % n)
    assert n == 65, "假设空间大小对不上：%d != 65" % n
    print("  与书上一致")

    print()
    print("=" * 66)
    print("如果把 6 个离散属性全用上，规模会涨到多少")
    print("=" * 66)
    prod6 = 1
    for name in DISCRETE_ATTRS:
        prod6 *= len(values[name]) + 1
    factors = " × ".join("%d" % (len(values[name]) + 1) for name in DISCRETE_ATTRS)
    print("  %s + 1 = %d" % (factors, prod6 + 1))
    print("  结论：假设空间随属性个数指数膨胀，全枚举只能用于教科书上的玩具问题")
