"""Independent branch equations, PYPOWER cross-checks and failure detection."""

import csv
from pathlib import Path
import runpy

import numpy as np
from pypower import api as pp
from pypower.idx_brch import BR_X, PT, QT
import pytest

from qtransient import powerflow as pf

ROOT = Path(__file__).resolve().parents[1]
driver = runpy.run_path(str(ROOT / "examples" / "validate_mesh.py"))


def test_perturbations_preserve_power_factor_and_line_impedance_angle():
    name, trial, ppc = next(driver["networks"]())
    baseline = pf.grid_case(9, 12)
    assert (name, trial) == (baseline.name, 1)
    pq = baseline.bus[:, 1] == 1
    np.testing.assert_array_equal(ppc["bus"][~pq], baseline.bus[~pq])
    load = ppc["bus"][pq, 2:4] / baseline.bus[pq, 2:4]
    line = ppc["branch"][:, 2:4] / baseline.branch[:, 2:4]
    for factors, lo, hi in ((load, .90, 1.10), (line, .85, 1.15)):
        np.testing.assert_allclose(factors[:, 0], factors[:, 1], atol=1e-14, rtol=0)
        assert lo <= factors.min() < 1 < factors.max() <= hi
    again = next(driver["networks"](20261220))[2]
    for key in ("bus", "branch", "gen"):
        np.testing.assert_array_equal(again[key], ppc[key])


def test_line_side_power_with_phase_shifting_tap_and_shunt_charging():
    # Bus 21 is the reference. The second branch is disconnected.
    bus = np.zeros((2, 13))
    bus[:, :2] = [[4, 1], [21, 3]]
    branch = np.zeros((2, 13))
    branch[:, :2] = [21, 4]
    branch[0, 3:5] = [.1, .04]
    branch[0, 8:11] = [2., 90., 1.]
    ppc = dict(baseMVA=100., bus=bus, branch=branch, gen=[])
    # Line-side voltages are 1 and 0.95 with equal angles, so I_series = -0.5j.
    bus[0, 3] = 49.305
    power, residual = driver["direct_flows"](ppc, np.array([.95, 2.]), np.array([0., 90.]), True)
    np.testing.assert_allclose(power, [[48j, -49.305j], [0., 0.]], atol=1e-12, rtol=0)
    assert residual < 1e-14
    bus[0, 2] = 100 * np.deg2rad(3.) / .2
    power, residual = driver["direct_flows"](ppc, np.ones(2), np.array([0., 93.]), False)
    np.testing.assert_allclose(power, [[bus[0, 2], -bus[0, 2]], [0., 0.]], atol=1e-12, rtol=0)
    assert residual < 1e-14


@pytest.mark.parametrize("column, error", [
    (PT, "branch_p_error_mw"), (QT, "branch_q_error_mvar"), (BR_X, "order changed"),
    (None, "convergence failure"),
])
def test_reference_failures_are_visible(column, error, monkeypatch):
    ppc = pp.case14()
    ref, _ = pp.runpf(ppc, pp.ppoption(VERBOSE=0, OUT_ALL=0))
    if column is not None:
        ref["branch"][0, column] = np.nan if column == PT else 123.
    monkeypatch.setattr(pp, "runpf", lambda *args: (ref, column is not None))
    with pytest.raises(ArithmeticError, match=error):
        driver["compare"]("case14", ppc, True)


def test_all_archived_comparisons_pass_again():
    with (ROOT / "benchmarks" / "mesh_validation.csv").open(encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    fresh = list(driver["study"]())
    assert len(fresh) == len(saved) == 26
    for row, record in zip(fresh, saved):
        for key in ("case", "trial", "seed", "buses", "branches", "flow"):
            assert record[key] == ("" if row[key] is None else str(row[key]))
        for result in (row, record):
            assert int(result["retained_size"]) == 8
            assert int(result["clock_qubits"]) == 12
            assert int(result["quantum_calls"]) >= int(result["iterations"]) > 0
            for key, limit in driver["LIMITS"].items():
                if row["flow"] == "dc" and key in ("vm_error_pu", "branch_q_error_mvar"):
                    assert result[key] in (None, "")
                else:
                    assert 0 <= float(result[key]) < limit
