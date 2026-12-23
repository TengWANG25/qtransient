"""Check the public replication report, optional checks and failure paths."""

import importlib.util
import json
from pathlib import Path

import pytest

import qtransient as qt

pytest.importorskip("qiskit", reason="needs the quantum extra")

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "replicate.py"
spec = importlib.util.spec_from_file_location("replicate", SCRIPT)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


def test_report_recomputes_from_installed_package_without_ngspice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(protocol.shutil, "which", lambda name: None)
    assert protocol.main(["--out", "private-folder"]) == 0
    text = Path("private-folder/report.json").read_text(encoding="utf-8")
    assert "private-folder" not in text
    report = json.loads(text)
    assert report["schema_version"] == 1
    assert report["mode"] == "local_simulation"
    assert report["versions"]["qtransient"] == qt.__version__.split("+")[0]
    assert set(report["versions"]) == {"python", "numpy", "scipy", "qiskit", "qtransient", "pypower"}
    assert report["status"] == "pass_with_skips"
    rows = report["checks"]
    assert rows.pop("ngspice") == {"status": "skip", "reason": "missing_console"}
    assert len(rows) == 5
    for row in rows.values():
        assert row["status"] == "pass"
        assert row["failed"] == []
        assert row["errors"].keys() == row["limits"].keys()
        assert all(0 <= value < row["limits"][key] for key, value in row["errors"].items())
    history = rows["line_history"]["observations"]
    assert history["steps"] == 1000
    assert history["isolated_v"] < .001 < .1 < history["feedback_v"]
    for name, sign in [("positive", 1), ("negative", -1)]:
        data = rows["voltage_" + name]["observations"]
        assert data["shots"] == data["zeros"] + data["ones"] == 8192
        assert data["target_v"] == pytest.approx(sign * 2 / 3)
        assert data["ci95_v"][0] <= data["estimate_v"] <= data["ci95_v"][1]
    for method in ("dc", "ac"):
        data = rows["case118_" + method]["observations"]
        assert data["logical_calls"] > 0 and data["retained_size"] == 8


def test_failed_run_keeps_other_measurements_and_omits_local_details(tmp_path, monkeypatch):
    def fail():
        raise ArithmeticError("sample error with private-path")

    monkeypatch.setattr(protocol, "history", fail)
    monkeypatch.setattr(protocol, "voltage", lambda sign: dict(status="pass"))
    monkeypatch.setattr(protocol, "power_flow", lambda ac: dict(status="fail", value=float("nan")))
    monkeypatch.setattr(protocol.shutil, "which", lambda name: None)
    monkeypatch.setattr(protocol, "version", lambda _: "1.2.3+private-path")
    assert protocol.main(["--out", str(tmp_path), "--require-ngspice"]) == 1
    text = (tmp_path / "report.json").read_text(encoding="utf-8")
    assert "private-path" not in text and "NaN" not in text
    report = json.loads(text)
    assert report["status"] == "fail"
    assert report["versions"]["qiskit"] == "1.2.3"
    rows = report["checks"]
    assert rows["ngspice"] == {"status": "fail", "reason": "missing_console"}
    assert rows["case118_ac"]["reason"] == rows["line_history"]["reason"] == "calculation_failed"
    assert rows["voltage_negative"]["status"] == "pass"


def test_optional_driver_absence_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "__file__", str(tmp_path / "replicate.py"))
    monkeypatch.setattr(protocol.shutil, "which", lambda name: "found")
    assert protocol.spice(False) == {"status": "skip", "reason": "missing_driver"}
    assert protocol.spice(True) == {"status": "fail", "reason": "missing_driver"}


def test_threshold_is_strict_and_retains_the_offending_metric():
    result = protocol.checked({"error_v": .1}, {"error_v": .1})
    assert result["status"] == "fail" and result["failed"] == ["error_v"]
    assert result["errors"]["error_v"] == .1
    with pytest.raises(ValueError, match="missing result"):
        protocol.checked({}, {"error_v": .1})


def test_independent_lu_comparison_can_fail(monkeypatch):
    original = protocol.line_reference
    monkeypatch.setattr(protocol, "line_reference", lambda dt, n: original(dt, n) + .01)
    row = protocol.history()
    assert row["failed"] == ["lu_vs_state_v"]
    assert row["errors"]["lu_vs_state_v"] == pytest.approx(.01)
