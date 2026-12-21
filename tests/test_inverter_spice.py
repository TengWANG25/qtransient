"""Cross-check the analytical delta solution, stored results and optional ngspice."""

import csv
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import numpy as np
import pytest

from qtransient.inverter import three_phase_inverter
from qtransient.switching import simulate_switched


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "validate_inverter.py"
RECORDED = ROOT / "benchmarks" / "inverter_spice.csv"
study = runpy.run_path(str(SCRIPT))
exact_delta = study["exact_delta"]


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_independent_gate_times_match_all_default_pulses():
    _, events = three_phase_inverter()
    for p, shift in zip("abc", study["PHASES"]):
        gate = [e for e in events if e.resistor == "H" + p and e.time_s > 0]
        edges = np.array(list(study["_pulses"](shift))).ravel()
        assert [e.closed for e in gate] == [True, False] * 40
        np.testing.assert_allclose([e.time_s for e in gate], edges, atol=2e-17, rtol=0)


def test_first_pulse_and_grid_independence():
    # At 0.1 ms, only the upper c switch is on, so ab is unforced.
    t = 1e-4
    closed_at = min(e.time_s for e in three_phase_inverter()[1]
                    if e.resistor == "Hc" and e.closed)
    peak = 48 / 6.3 * (1 - np.exp(-6.3 * (t - closed_at) / .0016))
    np.testing.assert_allclose(exact_delta(t), [[0., -peak, peak]], atol=1e-13, rtol=0)
    times = np.array([.0381, 0., t, .04, .0381, closed_at])
    currents = exact_delta(times)
    np.testing.assert_allclose(currents[[1, 5]], 0., atol=1e-13)
    np.testing.assert_allclose(currents.sum(axis=1), 0., atol=1e-13)
    np.testing.assert_allclose(currents, np.vstack([exact_delta(x) for x in times]),
                               atol=1e-13, rtol=0)


@pytest.mark.parametrize("t", [[], [np.nan], [-1e-6], [.0401], [[0.]], [1j]])
def test_reference_rejects_invalid_times(t):
    with pytest.raises(ValueError):
        exact_delta(t)


@pytest.mark.parametrize("row", [
    "1e-7 1 2 3",  # truncated analysis even if ngspice returned success
    "0.04 1 2 3",  # gap
    "0.04 1 nan 3",
    "0 1 2 3",
])
def test_reject_bad_inverter_trace(tmp_path, row):
    table = tmp_path / "currents.txt"
    table.write_text("0 0 0 0\n" + row + "\n", encoding="ascii")
    with pytest.raises(ValueError):
        study["_read_trace"](table)


def test_default_currents_match_recorded_convergence_without_ngspice():
    rows = _rows(RECORDED)
    assert [float(r["dt_s"]) for r in rows] == [20e-6, 10e-6, 5e-6]
    circuit, events = three_phase_inverter()
    previous = None
    for row in rows:
        dt = float(row["dt_s"])
        lu = simulate_switched(circuit, dt, .04, events, align_events=True)
        assert len(lu.t) - 1 == int(row["steps"]) == round(.04 / dt) + 240
        traces = np.column_stack([lu.i(name) for name in ("Lab", "Lbc", "Lca")])
        errors = np.max(np.abs(traces - exact_delta(lu.t)), axis=0)
        assert errors.max() == pytest.approx(float(row["lu_vs_exact_a"]), abs=1e-9)
        assert 0 < errors.max() < .12 * (dt / 20e-6)
        if previous is not None:
            assert np.all((.4 * previous < errors) & (errors < .6 * previous))
        previous = errors
        # Reverse triangle inequality bounds the difference of these maxima.
        delta = float(row["ngspice_vs_exact_a"])
        assert 0 <= delta < 1e-4
        spice = [float(row[f"{pair}_vs_ngspice_a"]) for pair in ("ab", "bc", "ca")]
        assert max(spice) == float(row["lu_vs_ngspice_a"])
        assert np.all(np.abs(errors - spice) <= delta + 1e-9)


def test_live_ngspice_inverter(tmp_path):
    exe = shutil.which(study["CONSOLE"])
    if exe is None:
        pytest.skip("optional ngspice console executable unavailable")
    out = tmp_path / "bridge study"
    subprocess.run([sys.executable, str(SCRIPT), "--ngspice", exe, "--out", str(out)],
                   check=True, timeout=120)
    assert (out / "inverter.cir").is_file()
    rows = _rows(out / "inverter_spice.csv")
    assert len(rows) == 3
    for actual, stored in zip(rows, _rows(RECORDED)):
        assert actual["dt_s"] == stored["dt_s"]
        for pair in ("ab", "bc", "ca"):
            key = f"{pair}_vs_ngspice_a"
            assert abs(float(actual[key]) - float(stored[key])) < 2e-4
