"""Offline pilot inspection, including incomplete runs and deliberately bad results."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    pytest.importorskip("qiskit_aer")
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import assess_hardware as check
    import hardware_job as job
    import rehearse_hardware as local

    def offline_only(*args, **kwargs):
        pytest.fail("unexpected Runtime service")

    monkeypatch.setattr(runtime, "QiskitRuntimeService", offline_only)
    monkeypatch.setattr(job, "QiskitRuntimeService", offline_only)
    return check, job, local


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_rehearsal_read_only_and_budget(modules, tmp_path, monkeypatch, capsys):
    check, job, local = modules
    path = tmp_path / "local"
    local.main(["--out", str(path), "--shots", "256"])
    capsys.readouterr()
    monkeypatch.setattr(local, "SamplerV2", lambda **kw: pytest.fail("resampling"))
    original = {f.name: f.read_bytes() for f in path.iterdir()}
    assert check.main([str(path), "--shot-limit", "511"]) == 1
    text = capsys.readouterr().out
    report = json.loads(text)
    saved = job.read(path / "results.json")
    assert saved["job_id"] not in text and saved["plan"]["run_tag"] not in text
    assert report["source"] == "local_rehearsal" and not report["physical_execution_verified"]
    assert "approved_time_and_cost" in report["unverified"]
    assert report["stage"] == "results_checked" and report["evidence"] == "raw_bits"
    assert report["total_shots_planned"] == 512 and report["within_shot_limit"] is False
    assert check.main([str(path), "--shot-limit", "512"]) == 0
    assert json.loads(capsys.readouterr().out)["within_shot_limit"] is True
    for row, observed in zip(report["circuits"], saved["results"], strict=True):
        assert row["estimate_v"] == observed["estimate_v"]
        assert row["zeros"] + row["ones"] == 256
        assert row["target_v"] == row["polarity"] * 2 / 3
        assert row["error_v"] == pytest.approx(row["estimate_v"] - row["target_v"])
        lo, hi = observed["ci95_v"]
        assert row["interval_contains_target"] == (lo <= row["target_v"] <= hi)
    assert {f.name: f.read_bytes() for f in path.iterdir()} == original
    (path / "results.json").unlink()
    assert check.assess(path)["stage"] == "samples_replayed"
    assert not (path / "results.json").exists()


def test_partial_records_and_modified_routes(modules, tmp_path):
    check, job, local = modules
    path = tmp_path / "partial"
    job.prepare(path, local.FakeManilaV2(), 16, local=True)
    plan = job.read(path / "plan.json")
    assert check.assess(path)["stage"] == "plan_only"
    job.write_new(path / "submission.lock", plan)
    assert check.assess(path)["stage"] == "lock_without_receipt"
    job.write_new(path / "receipt.json", dict(job_id="trial", plan=plan))
    assert check.assess(path)["stage"] == "receipt_without_results"
    plan["circuits"][0]["depth"] += 1
    write(path / "plan.json", plan)
    with pytest.raises(ValueError, match="route"):
        check.assess(path)


def test_local_artifact_cannot_be_relabelled(modules, tmp_path):
    check, job, local = modules
    path = tmp_path / "local"
    local.main(["--out", str(path), "--shots", "16"])
    saved = job.read(path / "results.json")
    saved["results"][0]["zeros"] += 1
    write(path / "results.json", saved)
    with pytest.raises(ValueError, match="replay"):
        check.assess(path)
    plan = saved["plan"]
    del plan["mode"]
    write(path / "plan.json", plan)
    with pytest.raises(ValueError, match="simulator"):
        check.assess(path)
    # The QPY circuit markers must also identify the same mode.
    del plan["aer"], plan["sample_seed"]
    plan["backend"] = "example"
    (path / "samples.json").unlink()
    write(path / "plan.json", plan)
    with pytest.raises(ValueError, match="archive"):
        check.assess(path)


@pytest.fixture
def example_files(modules, tmp_path):
    """Fabricate aggregate-count files with local QPY, no service or sampler."""
    check, job, local = modules
    path = tmp_path / "example"
    job.prepare(path, local.FakeManilaV2(), 16)
    plan = job.read(path / "plan.json")
    plan["backend"] = "example"
    write(path / "plan.json", plan)
    receipt = dict(job_id="test-only", plan=plan)
    job.write_new(path / "submission.lock", plan)
    job.write_new(path / "receipt.json", receipt)
    rows = []
    for readout, sign, zeros in zip(check.voltage_plans(), (1, -1), (0, 3), strict=True):
        e = readout.from_counts(zeros, 16 - zeros)
        rows.append(dict(polarity=sign, zeros=zeros, ones=16 - zeros,
                         estimate_v=e.value, ci95_v=list(e.ci95)))
    job.write_new(path / "results.json", dict(**receipt, results=rows))
    return path


def test_aggregate_counts_report_bad_sign_without_claiming_execution(modules, example_files):
    check, _, _ = modules
    report = check.assess(example_files)
    assert report["source"] == "provider_files_unverified"
    assert not report["physical_execution_verified"]
    assert report["within_shot_limit"] is None
    assert report["evidence"] == "aggregate_counts"
    bad, good = report["circuits"]
    assert not bad["correct_sign"] and not bad["interval_supports_sign"]
    assert not bad["interval_contains_target"]
    assert good["correct_sign"] and good["interval_contains_target"]


@pytest.mark.parametrize("damage", ["identity", "order", "count", "interval", "estimate", "missing"])
def test_malformed_aggregate_results(modules, example_files, damage):
    check, job, _ = modules
    path = example_files / "results.json"
    data = job.read(path)
    rows = data["results"]
    if damage == "identity":
        data["job_id"] = "other"
    elif damage == "order":
        rows.reverse()
    elif damage == "count":
        rows[0]["zeros"] += 1
    elif damage == "interval":
        rows[0]["ci95_v"][1] = 1
    elif damage == "estimate":
        rows[1]["estimate_v"] = 0
    elif damage == "missing":
        rows.pop()
    write(path, data)
    with pytest.raises(ValueError):
        check.assess(example_files)
