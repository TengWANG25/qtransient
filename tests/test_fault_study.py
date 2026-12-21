"""Cross-check the off-grid shunt example and the published comparison."""
import csv
import runpy
from pathlib import Path

import numpy as np
import pytest

from qtransient.switching import simulate_switched


ROOT = Path(__file__).resolve().parents[1]
example = runpy.run_path(str(ROOT / "examples" / "fault_clearing.py"))


def test_off_grid_shunt_matches_continuous_feeder_with_step_refinement():
    c, events = example["feeder"]()
    on, clear, end = 8.01e-3, 12.01e-3, 20e-3
    errors = []
    for h in (20e-6, 10e-6):
        lu = simulate_switched(c, h, end, events, align_events=True)
        assert len(lu.t) == (1003 if h == 20e-6 else 2001)
        for t in (on, clear):
            assert np.min(np.abs(lu.t - t)) < 1e-15
        i, v = example["continuous"](lu.t)
        errors.append([np.max(np.abs(lu.i("L") - i)), np.max(np.abs(lu.v("out") - v))])
        assert np.argmax(lu.v("out")) > np.searchsorted(lu.t, clear)
        assert 77 < np.max(lu.v("out")) < np.max(v) < 80
        # A sample ends the preceding interval. The midpoint lies strictly
        # inside the active interval even when a boundary rounds by an ulp.
        mid = (lu.t[1:] + lu.t[:-1]) / 2
        active = (on < mid) & (mid < clear)
        np.testing.assert_allclose(lu.i("fault")[1:], np.where(active, lu.v("out")[1:] / .6, 0))
        np.testing.assert_allclose(lu.i("L"), lu.i("C") + lu.i("load") + lu.i("fault"), atol=1e-10)
    ratios = np.array(errors[1]) / errors[0]
    assert np.all((ratios > .45) & (ratios < .57))


def test_fault_table_reproduces_shipped_error_and_cost_comparisons():
    with (ROOT / "benchmarks" / "fault_clearing.csv").open(encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    rows, checks = example["study"]()
    assert checks == []
    assert len(rows) == len(saved) == 5
    assert rows[0]["solver"] == "lu"
    assert {(r["clock_qubits"], r["scaling"]) for r in rows[1:]} == {
        (m, scaling) for m in (5, 6) for scaling in ("none", "diagonal")
    }
    for row, expected in zip(rows, saved):
        assert row.keys() == expected.keys()
        for key, value in row.items():
            if value is None or isinstance(value, str):
                assert expected[key] == (value or "")
            else:
                assert value == pytest.approx(float(expected[key]), rel=1e-6, abs=1e-10), key
    for row in rows[1:]:
        assert row["vs_lu_v"] <= row["bound_v"] <= row["target_v"] == 1e-3
        assert row["logical_calls"] == row["steps"] + row["corrections"]
        assert row["expected_attempts"] >= row["logical_calls"]
