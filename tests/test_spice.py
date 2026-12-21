"""ngspice table safeguards and an optional end-to-end validation."""

import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def spice(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import validate_spice
    return validate_spice


def test_prepend_zero_state_only_if_omitted(spice, tmp_path):
    table = tmp_path / "trace.txt"
    table.write_text("1e-7 0.1 0.2\n2e-7 0.2 0.3\n", encoding="ascii")
    t, voltage, current = spice._read_trace(table, 2e-7)
    np.testing.assert_array_equal(t, [0, 1e-7, 2e-7])
    np.testing.assert_array_equal(voltage, [0, 0.1, 0.2])
    np.testing.assert_array_equal(current, [0, 0.2, 0.3])
    np.savetxt(table, np.column_stack([t, voltage, current]))
    np.testing.assert_array_equal(spice._read_trace(table, 2e-7)[0], t)


@pytest.mark.parametrize("body", [
    "0 0 0\n1e-7 0 0",               # stopped early
    "0 0 0\n2e-7 0 0\n2e-7 1 1",    # duplicate time
    "0 0 0\n2e-7 nan 0",             # nonfinite sample
    "0 0\n2e-7 1",                   # missing current
    "-1e-8 0 0\n2e-7 0 0",           # negative time
])
def test_reject_invalid_spice_output(spice, tmp_path, body):
    table = tmp_path / "trace.txt"
    table.write_text(body, encoding="ascii")
    with pytest.raises(ValueError):
        spice._read_trace(table, 2e-7)


def test_reject_gap_in_spice_samples(spice, tmp_path):
    table = tmp_path / "trace.txt"
    table.write_text("1e-7 0 0\n1e-6 1 1", encoding="ascii")
    with pytest.raises(ValueError, match="maximum time step"):
        spice._read_trace(table, 1e-6)


def _check_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    for case in ("line", "rlc", "fault"):
        runs = [r for r in rows if r["case"] == case]
        assert [float(r["dt_s"]) for r in runs] == [20e-6, 10e-6, 5e-6]
        if case == "fault":
            assert [int(r["steps"]) for r in runs] == [1002, 2000, 4000]
        ref_limit_v = 1e-3 if case == "fault" else 1e-6
        for row in runs:
            assert float(row["ngspice_vs_continuous_v"]) <= ref_limit_v
            assert float(row["ngspice_vs_continuous_a"]) <= ref_limit_v / 10
            assert float(row["hhl_vs_lu_v"]) <= float(row["hhl_solver_bound_v"]) + 1e-10
            assert float(row["hhl_solver_bound_v"]) <= 1e-3 + 1e-10
        # On these three cases the LU error approximately halves with each refinement.
        errors = np.array([float(r["lu_vs_ngspice_v"]) for r in runs])
        ratios = errors[1:] / errors[:-1]
        assert np.all((0.4 < ratios) & (ratios < 0.6))
    return rows


def test_recorded_spice_study():
    _check_rows(Path(__file__).resolve().parents[1] / "benchmarks" / "spice.csv")


def test_live_ngspice(spice, tmp_path):
    exe = shutil.which(spice.CONSOLE)
    if exe is None:
        pytest.skip("optional ngspice console executable unavailable")
    out = tmp_path / "study results"
    subprocess.run([sys.executable, spice.__file__, "--ngspice", exe, "--out", str(out)],
                   check=True, timeout=180)
    for case in ("line", "rlc", "fault"):
        assert (out / f"{case}.cir").is_file()
    rows = _check_rows(out / "spice.csv")
    recorded = _check_rows(Path(__file__).resolve().parents[1] / "benchmarks" / "spice.csv")
    for actual, expected in zip(rows, recorded):
        assert (actual["case"], actual["dt_s"]) == (expected["case"], expected["dt_s"])
        # Two ngspice builds can differ by the sum of their allowed reference errors.
        limit = 2e-3 if actual["case"] == "fault" else 2e-6
        for method in ("lu", "hhl"):
            for unit, tolerance in (("v", limit), ("a", limit / 10)):
                key = f"{method}_vs_ngspice_{unit}"
                assert abs(float(actual[key]) - float(expected[key])) <= tolerance
