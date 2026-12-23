"""Reproduce the saved comparison and rehearse only with a simulated backend."""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qtransient.mitigation import mitigate_readout

ROOT = Path(__file__).resolve().parents[1]


def test_recompute_all_archived_intervals_and_points(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from audit_mitigation import audit

    path = ROOT / "benchmarks/mitigation.csv"
    report = audit(path)
    assert report["shots"] == 2_949_120
    for label, hits, improved in [("full", 98, 228), ("assignment", 240, 205)]:
        stats = report["by_noise"][label]
        assert stats["improved"] == improved
        assert stats["target_in_interval"] == hits
        assert stats["unresolved"] == stats["empty_intervals"] == 0
    with path.open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            estimate = mitigate_readout(int(r["shared_a"]) + int(r["shared_b"]), 2048,
                                         zero_given_zero=int(r["cal0"]),
                                         zero_given_one=int(r["cal1"]), calibration_shots=1024)
            assert estimate.resolved and estimate.value == pytest.approx(float(r["corrected_v"]))
            assert estimate.ci95 == pytest.approx((float(r["lo_v"]), float(r["hi_v"])), abs=1e-12)


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("qiskit")
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import mitigation_study
    return mitigation_study


def test_failed_calibration_or_malformed_block(study):
    counts = dict.fromkeys(study.BLOCKS, 512)
    row = study.estimates(counts, 1)
    assert row["raw_v"] == row["shared_v"] == 0
    assert not row["resolved"] and row["corrected_v"] is row["lo_v"] is row["hi_v"] is None
    for bad in (dict(counts, cal1=1025), dict(counts, raw_a=False), {}):
        with pytest.raises(ValueError):
            study.estimates(bad, 1)


def test_publications_cannot_change_order(study):
    markers = [dict(polarity=sign, block=block, run_tag="a", measured_qubit=3)
               for sign in study.POLARITIES for block in study.BLOCKS]
    bits = SimpleNamespace(num_bits=1, shape=(), num_shots=1024, get_int_counts=lambda: {0: 1024})
    pubs = [SimpleNamespace(metadata={"circuit_metadata": m}, data=SimpleNamespace(meas=bits))
            for m in markers]
    assert study.decode_comparison(markers, pubs)[-1]["cal1"] == 1024
    for wrong in (pubs[:-1], pubs[::-1], [pubs[1], pubs[0], *pubs[2:]]):
        with pytest.raises(ValueError):
            study.decode_comparison(markers, wrong)
    with pytest.raises(ValueError):
        study.decode_comparison(markers[::-1], pubs[::-1])


@pytest.fixture
def pilot(study, monkeypatch, tmp_path, capsys):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    import hardware_job
    import plan_mitigation

    def offline(*args, **kwargs):
        pytest.fail("no provider account or job for an offline plan")

    for module in (hardware_job, runtime):
        monkeypatch.setattr(module, "QiskitRuntimeService", offline)
        monkeypatch.setattr(module, "SamplerV2", offline)
    source = tmp_path / "pilot"
    hardware_job.prepare(source, FakeManilaV2(), 4096, local=True)
    capsys.readouterr()
    return plan_mitigation, source, tmp_path / "comparison"


def test_local_round_trip_and_unchanged_source(pilot):
    module, source, out = pilot
    original = {p: p.read_bytes() for p in source.iterdir()}
    review = module.expand(source, out, rehearse=True)
    assert original == {p: p.read_bytes() for p in source.iterdir()}
    assert review["source"] == "local_rehearsal" and not review["physical_execution_verified"]
    assert review["total_shots"] == 12_288 and review["shots_per_block"] == 1024
    assert len(review["blocks"]) == 12
    assert review["qpy_sha256"] == hashlib.sha256((out / "comparison.qpy").read_bytes()).hexdigest()
    sim = json.loads((out / "simulated.json").read_text())
    assert sim["qpu_jobs"] == 0
    assert [row["polarity"] for row in sim["results"]] == [1, -1]
    # A per-publication seed reset would duplicate all four noisily measured signals.
    assert any(len({row[k] for k in ("shared_a", "raw_a", "shared_b", "raw_b")}) > 1
               for row in sim["results"])
    with pytest.raises(FileExistsError):
        module.expand(source, out)


def test_route_and_target_must_match(pilot):
    module, source, out = pilot
    path = source / "plan.json"
    plan = json.loads(path.read_text())
    for key, value in [("measured_qubit", 999), ("ideal_v", float("nan")), ("depth", 0)]:
        corrupt = json.loads(json.dumps(plan))
        corrupt["circuits"][0][key] = value
        path.write_text(json.dumps(corrupt))
        with pytest.raises(ValueError):
            module.expand(source, out)
        assert not out.exists()


def test_provider_format_can_only_be_planned(pilot, tmp_path):
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    import hardware_job

    module, _, out = pilot
    private = tmp_path / "example"
    hardware_job.prepare(private, FakeManilaV2(), 4096)
    with pytest.raises(ValueError, match="local"):
        module.expand(private, out, rehearse=True)
    report = module.expand(private, out)
    assert report["source"] == "provider_plan_unverified"
    assert not (out / "simulated.json").exists()
    with pytest.raises(SystemExit):
        module.main([str(private), "--out", str(out), "--submit"])
