"""生成小规模样例场景（联调用），不属于提交物，也不是官方基线。

用法：python data/sample/make_sample.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def make(n: int, m: int, seed: int) -> dict:
    rng = random.Random(seed)
    return {
        "P": [[round(rng.uniform(0.05, 0.9), 4) for _ in range(m)] for _ in range(n)],
        "V": [round(rng.uniform(1, 10), 2) for _ in range(m)],
    }


if __name__ == "__main__":
    out = Path(__file__).parent
    for tag, n, m, seed in [("scene1_0_50_20", 50, 20, 1), ("scene2_0_500_200", 500, 200, 2)]:
        (out / f"{tag}.json").write_text(json.dumps(make(n, m, seed)), encoding="utf-8")
        print("wrote", tag)
