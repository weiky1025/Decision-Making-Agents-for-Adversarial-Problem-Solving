import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import (  # noqa: E402
    case_score,
    expected_damage,
    load_assignment,
    penalty_lambda,
)
from solver.solver import solve  # noqa: E402


def test_expected_damage_hand_computed():
    # 2 武器 2 目标：W1→T2 (p=0.5)，W2→T1 (p=0.9)；目标编号 1-based
    P = [[0.8, 0.5], [0.9, 0.2]]
    V = [10.0, 10.0]
    assert expected_damage([2, 1], P, V) == 14.0


def test_expected_damage_stacks_on_same_target():
    # 两武器都打 T1：1-(1-0.8)(1-0.9)=0.98 → 9.8；T2 无人打 → 0
    P = [[0.8, 0.5], [0.9, 0.2]]
    V = [10.0, 10.0]
    assert abs(expected_damage([1, 1], P, V) - 9.8) < 1e-9


def test_lambda_penalty():
    assert penalty_lambda(13.0, 13.0) == 1.0
    assert penalty_lambda(14.0, 13.0) == 1.0
    assert abs(penalty_lambda(12.0, 13.0) - (1 - 0.3 * 1 / 13)) < 1e-12


def test_case_score_full():
    assert abs(case_score(14.0, 14.0, 20.0, 13.0) - 2.8) < 1e-12


def _load_assignment_from_json(payload: dict, n: int, m: int) -> list[int]:
    fd, name = tempfile.mkstemp(suffix=".json")
    path = Path(name)
    try:
        with open(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return load_assignment(path, n, m)
    finally:
        path.unlink(missing_ok=True)


def test_load_assignment_1_based():
    assert _load_assignment_from_json({"results": [1, 2]}, 2, 2) == [1, 2]
    for bad in ([0, 1], [1, 3]):
        try:
            _load_assignment_from_json({"results": bad}, 2, 2)
        except ValueError:
            pass
        else:
            raise AssertionError(f"应拒绝 1-based 越界编号: {bad}")


def test_solver_outputs_1_based():
    P = [[0.8, 0.5], [0.9, 0.2]]
    V = [10.0, 10.0]
    res = solve(P, V)
    assert len(res) == len(P)
    assert all(1 <= j <= len(V) for j in res)
