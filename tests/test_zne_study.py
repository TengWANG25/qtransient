"""Primary endpoint, estimator behavior, circuit budgets and the archived timings."""

import csv
from pathlib import Path
import runpy
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"


def test_paired_comparison():
    audit = runpy.run_path(str(ROOT / "examples/audit_zne.py"))["audit"]
    result = audit(DATA / "zne.csv")
    assert result["shots"] == 3_440_640
    for label, counts, errors in [
        ("full", (223, 17, 0), (115.89, 80.72, 58.14, 35.92)),
        ("assignment", (62, 175, 3), (37.87, 15.46, 38.64, 27.53)),
    ]:
        group = result["by_noise"][label]
        assert group["rows"] == 240 and not group["unresolved"]
        assert tuple(group[k] for k in ("improved", "worse", "ties")) == counts
        assert [group["mae_mv"][m] for m in ("raw", "readout", "zne", "combined")] == pytest.approx(
            errors, abs=0.005)
        cost = group["cx_executions"]
        assert cost["readout"] == 7_208_960
        assert cost["combined"] == 1.5 * cost["readout"]


def test_timing_archive_is_balanced():
    with (DATA / "zne_timing.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 192
    assert all(int(r["pair_shots"]) == 8192 and int(r["elapsed_ns"]) > 0 for r in rows)
    for method, recorded in [("raw", 46.669), ("readout", 39.054), ("zne", 51.285), ("combined", 40.352)]:
        group = [r for r in rows if r["method"] == method]
        assert median(int(r["elapsed_ns"]) for r in group) / 1e6 == pytest.approx(recorded, abs=.00051)
        for backend in ("fake_manila", "fake_lima"):
            for seed in ("17", "42", "97"):
                pair = [r for r in group if r["backend"] == backend and r["compile_seed"] == seed]
                assert sorted(int(r["repeat"]) for r in pair) == list(range(1, 9))
                assert sorted(int(r["order"]) for r in pair) == [1, 1, 2, 2, 3, 3, 4, 4]


@pytest.fixture
def driver(monkeypatch):
    pytest.importorskip("qiskit")
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import zne_study
    return zne_study


def test_same_budget_and_cx_cost(driver):
    costs = [1] * 8 + [3] * 2 + [0] * 4
    for method, multiplier in zip(("raw", "readout", "zne", "combined"), (8, 4, 12, 6)):
        indices = driver.METHODS[method]
        assert len(set(indices)) == len(indices) == 4096 / driver.SHOTS
        assert sum(costs[n] for n in indices) == multiplier


def test_extrapolate_before_clipping(driver):
    # At 1x and 3x the functions of the scale are +0.5 and +0.25.
    row = driver.estimates([384]*8 + [320]*2 + [496]*2 + [16]*2)
    assert row["zne_v"] == .625
    assert row["combined_v"] == pytest.approx(2/3)
    extreme = driver.estimates([512]*8 + [0]*2 + [512]*2 + [0]*2)
    assert extreme["combined_v"] == extreme["zne_v"] == 2
    failed = driver.estimates([256]*14)
    assert not failed["resolved"]
    assert failed["readout_v"] is failed["combined_v"] is None
    assert failed["raw_v"] == failed["zne_v"] == 0


def test_block_validation(driver):
    for counts in ([0]*13, [0]*15, [1]*13+[513], [True]*14, [1.5]*14, [-1]*14):
        with pytest.raises(ValueError):
            driver.estimates(counts)
    for repeat in (True, 0, 21):
        with pytest.raises(ValueError):
            next(driver.study(repeat))


def test_sample_all_routes_offline(driver, monkeypatch):
    pytest.importorskip("qiskit_aer")
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.setattr(runtime, "QiskitRuntimeService", lambda *a, **k: pytest.fail("remote access"))
    rows = list(driver.study(1))
    assert len(rows) == 24
    assert len({r["sample_seed"] for r in rows}) == 12
    assert all(r["folded_cx"] == 3 * r["cx"] and r["mode"] == "local_aer" for r in rows)
