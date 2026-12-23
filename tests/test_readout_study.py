"""Validate the published readout rows without requiring optional Aer."""

import csv
from pathlib import Path
import runpy

import pytest

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qtransient.measurement import prepare_hhl_readout
from qtransient.probe import voltage_probe


ROOT = Path(__file__).resolve().parents[1]
study = runpy.run_path(str(ROOT / "examples" / "readout_study.py"))


def test_reference_and_all_recorded_counts():
    with (ROOT / "benchmarks" / "readout.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 36
    expected = {(step, m, channel, shots) for step in (1, 4) for m in (2, 3)
                for channel in ("ideal", "flips", "aer") for shots in (256, 4096, 65536)}
    for step in (1, 4):
        probe = voltage_probe(study["network"](), study["DT"], step, "b")
        assert probe.reference_v == pytest.approx({1: -2/3, 4: 100/81}[step])
        for m in (2, 3):
            plan = prepare_hhl_readout(probe.matrix, probe.rhs, probe.component, clock_qubits=m)
            for r in rows:
                if (int(r["step"]), int(r["clock_qubits"])) != (step, m):
                    continue
                channel, shots, zeros = r["channel"], int(r["shots"]), int(r["zeros"])
                expected.remove((step, m, channel, shots))
                got = plan.from_counts(zeros, shots - zeros)
                assert float(r["lu_v"]) == pytest.approx(probe.reference_v)
                assert float(r["scale_v"]) == pytest.approx(plan.scale)
                assert float(r["ideal_v"]) == pytest.approx(plan.ideal_value)
                assert float(r["estimate_v"]) == pytest.approx(got.value)
                assert (float(r["lo_v"]), float(r["hi_v"])) == pytest.approx(got.ci95)
                if channel != "aer":
                    factor = 1 if channel == "ideal" else 0.96
                    assert float(r["mean_v"]) == pytest.approx(factor * plan.ideal_value)
                else:
                    assert abs(float(r["mean_v"])) < abs(plan.ideal_value)
    assert not expected
