"""增量目标计算引擎（L2 维护）。

所有求解器共享的目标函数与增量维护逻辑。

目标函数（与 eval.score.expected_damage 同口径）：
    F(a) = sum_j V[j] * (1 - q[j]),  q[j] = prod_{i: a[i]=j} (1 - P[i][j])

Tracker 维护每个目标的"未毁伤概率" q[j]，把一次 move/swap 的评估
从整表重算 O(n*m) 降到 O(1)。p==1 的"必中"武器用计数器单独处理，
避免除零，也保证把它移走后能正确恢复其余武器的连乘。
"""
from __future__ import annotations


def expected_value(P, V, a) -> float:
    """整表计算一份分配的目标值，用作各算法的适应度与最终校验。"""
    q = [1.0] * len(V)
    for i, j in enumerate(a):
        q[j] *= 1.0 - P[i][j]
    return sum(v * (1.0 - qj) for v, qj in zip(V, q))


class Tracker:
    """维护一份分配方案及其目标值，支持 O(1) 的 add/remove/move/swap。"""

    __slots__ = ("P", "V", "n", "m", "a", "prod", "sure", "val")

    def __init__(self, P, V, a=None):
        self.P = P
        self.V = V
        self.n = len(P)
        self.m = len(V)
        self.prod = [1.0] * self.m   # 非必中武器的 (1-p) 连乘
        self.sure = [0] * self.m     # 必中武器计数
        self.val = 0.0
        self.a = [-1] * self.n       # -1 表示尚未分配
        if a is not None:
            for i, j in enumerate(a):
                self.add(i, j)

    def q(self, j):
        return 0.0 if self.sure[j] else self.prod[j]

    def add(self, i, j):
        p = self.P[i][j]
        old = self.q(j)
        if p >= 1.0:
            self.sure[j] += 1
        else:
            self.prod[j] *= 1.0 - p
        self.a[i] = j
        self.val += self.V[j] * (old - self.q(j))

    def remove(self, i):
        j = self.a[i]
        if j < 0:
            return
        p = self.P[i][j]
        old = self.q(j)
        if p >= 1.0:
            self.sure[j] -= 1
        else:
            self.prod[j] /= 1.0 - p
        self.a[i] = -1
        self.val += self.V[j] * (old - self.q(j))

    def gain(self, i, j):
        """i 不在任何目标上时，把 i 分给 j 的边际收益。"""
        return self.V[j] * self.q(j) * self.P[i][j]

    def move(self, i, j):
        self.remove(i)
        self.add(i, j)

    def swap(self, i, k):
        ci, ck = self.a[i], self.a[k]
        if ci == ck or ci < 0 or ck < 0:
            return
        self.remove(i)
        self.remove(k)
        self.add(i, ck)
        self.add(k, ci)

    def rebuild(self):
        """从当前分配重建连乘，消除浮点累积误差。"""
        a = self.a
        self.prod = [1.0] * self.m
        self.sure = [0] * self.m
        self.val = 0.0
        self.a = [-1] * self.n
        for i, j in enumerate(a):
            if j >= 0:
                self.add(i, j)
