"""Analytic, circuit and optional live ngspice checks for the signed RC probe."""

import csv
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import expm

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qtransient.measurement import prepare_hhl_readout
from qtransient.probe import voltage_probe


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "validate_readout.py"
STORED = ROOT / "benchmarks" / "readout_spice.csv"
study = runpy.run_path(str(SCRIPT))


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("sign", (-1, 1))
def test_first_step_matrix_and_signed_readout(sign):
    circuit = study["ramp_circuit"](sign)
    probe = voltage_probe(circuit, 100e-6, 1, "b")
    assert probe.component == 1
    assert probe.unknown_nodes == ("a", "b")
    np.testing.assert_array_equal(probe.matrix.toarray(), [[2, -1], [-1, 2]])
    np.testing.assert_array_equal(probe.rhs, [0, sign])
    assert probe.reference_v == pytest.approx(sign * 2 / 3, abs=1e-15)
    plan = prepare_hhl_readout(probe.matrix, probe.rhs, probe.component, clock_qubits=2)
    assert plan.circuit.num_qubits == 5
    p0, signal = study["_statevector_signal"](plan)
    assert p0 == pytest.approx((3 + 2 * sign) / 6, abs=1e-12)
    assert signal == pytest.approx(sign * 2 / 3, abs=1e-12)


@pytest.mark.parametrize("sign", (0, 2, True))
def test_reject_wrong_polarity(sign):
    with pytest.raises(ValueError, match="polarity"):
        study["ramp_circuit"](sign)


@pytest.mark.parametrize("sign", (-1, 1))
def test_continuous_reference_against_augmented_ode(sign):
    # States [va, vb, current, 1], differentiation in units of ramp duration.
    generator = np.array([[-6, 4, 0, 0], [4, -6, 4, 0], [0, 0, 0, sign], [0, 0, 0, 0]])
    assert study["exact_endpoint"](sign) == pytest.approx(expm(generator)[1, 3], abs=1e-14)


@pytest.mark.parametrize("last", ["1e-8 0", "1e-4 0", "1e-4 nan", "0 0", "1e-4 0 0"])
def test_reject_incomplete_or_invalid_trace(tmp_path, last):
    path = tmp_path / "trace.txt"
    path.write_text("0 0\n" + last + "\n", encoding="ascii")
    with pytest.raises(ValueError):
        study["_read_endpoint"](path)


def test_reject_reversed_reference():
    with pytest.raises(ArithmeticError, match="ngspice endpoint"):
        list(study["compare"](1, study["exact_endpoint"](-1)))


def test_recorded_endpoints_without_ngspice():
    rows = _rows(STORED)
    assert len(rows) == 16
    for sign in (-1, 1):
        recorded = [r for r in rows if int(r["polarity"]) == sign]
        assert len(recorded) == 8
        spice = float(recorded[0]["ngspice_v"])
        actual = list(study["compare"](sign, spice))
        assert [(r["steps"], r["clock_qubits"]) for r in actual] == [
            (n, m) for n in (1, 2, 4, 8) for m in (2, 6)]
        for result, row in zip(actual, recorded):
            for key, value in result.items():
                assert float(row[key]) == pytest.approx(value, abs=1e-12), key
            assert float(row["ngspice_tmax_s"]) == study["TMAX"]
            assert result["end_s"] == pytest.approx(100e-6, abs=1e-15)
            assert result["ngspice_vs_exact_v"] < 1e-7
        assert actual[0]["lu_vs_exact_v"] > .08
        assert actual[-1]["lu_vs_exact_v"] < .001
        # Refinement moves the spectrum off the two-qubit phase grid.
        assert actual[-2]["circuit_vs_lu_v"] > .018
        assert .003 < actual[-1]["circuit_vs_lu_v"] < .004


def test_live_ngspice_readout(tmp_path):
    exe = shutil.which(study["CONSOLE"])
    if exe is None:
        pytest.skip("optional ngspice console executable unavailable")
    out = tmp_path / "signed readout"
    subprocess.run([sys.executable, str(SCRIPT), "--ngspice", exe, "--out", str(out)],
                   check=True, timeout=150)
    for label in ("positive", "negative"):
        assert (out / f"readout_{label}.cir").is_file()
    rows = _rows(out / "readout_spice.csv")
    assert len(rows) == 16
    for result, recorded in zip(rows, _rows(STORED)):
        for name in ("polarity", "steps", "clock_qubits"):
            assert result[name] == recorded[name]
        assert float(result["ngspice_vs_exact_v"]) <= 1e-7
        assert float(result["ngspice_v"]) == pytest.approx(float(recorded["ngspice_v"]), abs=2e-7)
