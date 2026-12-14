"""提交前自检（L1 维护）：格式校验 + 统计，退出码非 0 则禁止打包。

用法：
    python tools/check_submit.py --input <input目录> --output <output目录>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import load_assignment, load_scene


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    cases = sorted(args.input.glob("*.json"))
    if not cases:
        print(f"[错误] {args.input} 下没有输入", file=sys.stderr)
        return 2

    problems: list[str] = []
    for case in cases:
        try:
            P, V = load_scene(case)
        except ValueError as e:
            problems.append(str(e))
            continue
        for sub in ("norethink", "rethink"):
            path = args.output / sub / case.name
            if not path.exists():
                problems.append(f"缺失输出: {sub}/{case.name}")
                continue
            try:
                load_assignment(path, len(P), len(V))
            except ValueError as e:
                problems.append(str(e))

    if problems:
        print(f"[不通过] {len(problems)} 个问题：")
        for p in problems:
            print("  -", p)
        return 1
    print(f"[通过] {len(cases)} 个用例 × 2 份输出，格式全部合规。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
