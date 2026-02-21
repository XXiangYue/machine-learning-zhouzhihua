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


def version_space(data: Sequence[Tuple]) -> List[Tuple[str, ...]]:
    """暴力枚举：把假设空间里与训练集一致的假设全挑出来。"""
    dom = domain(data)
    pools = [[ANY] + dom[name] for name in ATTRS]
    return [h for h in itertools.product(*pools) if consistent(h, data)]


def more_general(h1: Tuple[str, ...], h2: Tuple[str, ...]) -> bool:
    """h1 是否至少和 h2 一样一般，即 h1 覆盖的样本集合包含 h2 的。"""
    if EMPTY in h2:
        return True             # ∅ 什么都不覆盖，任何假设都比它一般
    if EMPTY in h1:
        return False
    for a, b in zip(h1, h2):
        if a == ANY:
            continue
        if a != b:
            return False        # h1 在某个属性上更紧，不可能更一般
    return True


def boundary(vs: Sequence[Tuple[str, ...]]) -> Tuple[List, List]:
    """从版本空间里挑出两个边界：S（极大特殊）和 G（极大一般）。"""
    S = [h for h in vs if not any(o != h and more_general(h, o) for o in vs)]
    G = [h for h in vs if not any(o != h and more_general(o, h) for o in vs)]
    return S, G


def minimal_generalizations(s: Tuple[str, ...], x: Tuple[str, ...]) -> List[Tuple[str, ...]]:
    """把 s 一般化到刚好覆盖 x：∅ 位置填上 x 的取值，冲突位置放宽成 *。"""
    h = list(s)
    for i, (sv, xv) in enumerate(zip(s, x)):
        if sv == EMPTY:
            h[i] = xv
        elif sv != ANY and sv != xv:
            h[i] = ANY
    return [tuple(h)]


def minimal_specializations(
    g: Tuple[str, ...], x: Tuple[str, ...], dom: Dict[str, List[str]]
) -> List[Tuple[str, ...]]:
    """把 g 特殊化到刚好不覆盖 x：把某个 * 换成不等于 x 取值的那个值。"""
    out = []
    for i, gv in enumerate(g):
        if gv != ANY:
            continue
        for v in dom[ATTRS[i]]:
            if v == x[i]:
                continue
            h = list(g)
            h[i] = v
            out.append(tuple(h))
    return out


def candidate_elimination(data: Sequence[Tuple]) -> Tuple[List, List]:
    """候选消除：逐个读样本，只维护 S、G 两个边界，不枚举假设空间。"""
    dom = domain(data)
    S: List[Tuple[str, ...]] = [tuple([EMPTY] * len(ATTRS))]
    G: List[Tuple[str, ...]] = [tuple([ANY] * len(ATTRS))]
    for row in data:
        x = tuple(row[1:4])
        if row[4] == "是":
            G = [g for g in G if covers(g, x)]
            fresh = []
            for s in S:
                if covers(s, x):
                    fresh.append(s)
                else:
                    fresh.extend(minimal_generalizations(s, x))
            S = [s for s in fresh if not any(o != s and more_general(s, o) for o in fresh)]
        else:
            S = [s for s in S if not covers(s, x)]
            fresh_g = []
            for g in G:
                if not covers(g, x):
                    fresh_g.append(g)
                else:
                    fresh_g.extend(minimal_specializations(g, x, dom))
            G = [g for g in fresh_g if not any(o != g and more_general(o, g) for o in fresh_g)]
        # 两个边界必须互相夹住：G 里不能有比所有 S 还特殊的，反之亦然
        G = [g for g in G if any(more_general(g, s) for s in S)]
        S = [s for s in S if any(more_general(g, s) for g in G)]
    return S, G


if __name__ == "__main__":
    vs = version_space(WATERMELON_1)
    S, G = boundary(vs)
    S_ce, G_ce = candidate_elimination(WATERMELON_1)

    print("=" * 66)
    print("表 1.1 的版本空间（暴力枚举全部 64 个假设）")
    print("=" * 66)
    for h in sorted(vs):
        print("   " + " ∧ ".join(f"{n}={v}" for n, v in zip(ATTRS, h)))
    print(f"  共 {len(vs)} 个假设")

    print()
    print(f"S（极大特殊边界）{len(S)} 个:")
    for h in S:
        print("   " + " ∧ ".join(f"{n}={v}" for n, v in zip(ATTRS, h)))
    print(f"G（极大一般边界）{len(G)} 个:")
    for h in G:
        print("   " + " ∧ ".join(f"{n}={v}" for n, v in zip(ATTRS, h)))
    print(f"  S ∪ G = {len(set(S) | set(G))} 个，本例恰好等于整个版本空间")

    print()
    print("候选消除（只维护 S/G，不枚举）:")
    print(f"  增量跑出来的 S ∪ G = {len(set(S_ce) | set(G_ce))} 个")
    assert set(S_ce) | set(G_ce) == set(vs), "候选消除与暴力枚举结果不一致"
    print("  与暴力枚举一致")

    print()
    print("为什么 (青绿, *, *) 不在版本空间里:")
    print(f"  它会把 3 号样例 {WATERMELON_1[2][1:4]} 判成好瓜，")
    print(f"  而 3 号的真实标记是「{WATERMELON_1[2][4]}」，于是与训练集不一致。")
    print("  判据是「对全部样本的预测」，不是「和某个正例长得像」。")
