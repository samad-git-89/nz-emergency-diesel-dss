"""Regression test verifying baseline scenario KPI output against saved seed-1001 fixture."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from backend.engine.runner import load_scenario, run_simulation

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "baseline_kpis_seed1001.json"

# Explicit numeric regression tolerances (relative and absolute) for floating-point stability.
REL_TOL: float = 1e-6
ABS_TOL: float = 1e-6


def _assert_nested_close(
    actual,
    expected,
    path: str = "root",
    rel_tol: float = REL_TOL,
    abs_tol: float = ABS_TOL,
) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual)}"
        assert set(actual.keys()) == set(expected.keys()), (
            f"{path}: key mismatch: {set(actual.keys()) ^ set(expected.keys())}"
        )
        for key in expected:
            _assert_nested_close(actual[key], expected[key], f"{path}.{key}", rel_tol, abs_tol)
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual)}"
        assert len(actual) == len(expected), f"{path}: length mismatch {len(actual)} != {len(expected)}"
        for idx, (a_item, e_item) in enumerate(zip(actual, expected)):
            _assert_nested_close(a_item, e_item, f"{path}[{idx}]", rel_tol, abs_tol)
    elif isinstance(expected, bool):
        assert actual is expected, f"{path}: {actual!r} != {expected!r}"
    elif isinstance(expected, (int, float)):
        assert float(actual) == pytest.approx(float(expected), rel=rel_tol, abs=abs_tol), (
            f"{path}: {actual} != {expected} (rel={rel_tol}, abs={abs_tol})"
        )
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def test_baseline_kpis_match_regression_fixture() -> None:
    assert FIXTURE_PATH.exists(), f"Missing baseline regression fixture at {FIXTURE_PATH}"
    expected_kpis = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    cfg = load_scenario(DATA_DIR / "scenarios" / "baseline.yaml")
    res = run_simulation(cfg, data_dir=DATA_DIR)

    _assert_nested_close(res.kpis, expected_kpis, rel_tol=REL_TOL, abs_tol=ABS_TOL)
