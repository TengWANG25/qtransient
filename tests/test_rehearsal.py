"""Exercise a typed, offline Runtime result and its persisted one-bit samples."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    pytest.importorskip("qiskit_aer")
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import hardware_job as live
    import rehearse_hardware as local

    def no_service(*args, **kwargs):
        pytest.fail("a rehearsal must never initialize a Runtime service")

    monkeypatch.setattr(runtime, "QiskitRuntimeService", no_service)
    monkeypatch.setattr(live, "QiskitRuntimeService", no_service)
    return local, live


@pytest.fixture
def run(modules, tmp_path):
    local, _ = modules
    path = tmp_path / "local"
    local.main(["--out", str(path), "--shots", "512"])
    return path


def test_default_rehearsal_and_restart(modules, tmp_path, monkeypatch):
    local, live = modules
    monkeypatch.chdir(tmp_path)
    local.main([])
    directory = Path("benchmark-run/rehearsal")
    plan, data = live.load_plan(directory, local=True)
    assert plan["backend"] == "fake_manila"
    assert plan["sample_seed"] == plan["compile_seed"] == 42
    assert plan["shots_per_circuit"] == 4096
    assert all(r["logical_qubits"] == 5 and r["depth"] > 0 for r in plan["circuits"])
    for sign, c in zip((1, -1), live.read_circuits(plan, data)):
        assert c.metadata == dict(run_tag=plan["run_tag"], polarity=sign, mode=live.LOCAL_MODE)
    report = live.read(directory / "results.json")
    assert report["mode"] == live.LOCAL_MODE and report["qpu_jobs"] == 0
    assert [r["polarity"] for r in report["results"]] == [1, -1]
    for r in report["results"]:
        assert r["zeros"] + r["ones"] == 4096
        assert r["ci95_v"][0] <= r["estimate_v"] <= r["ci95_v"][1]
        assert r["estimate_v"] * r["polarity"] > 0
    # Simulate interruption after the raw results were saved but before decoding.
    monkeypatch.setattr(local, "SamplerV2", lambda **kw: pytest.fail("unexpected rerun"))
    (directory / "results.json").unlink()
    local.main(["--replay"])
    assert live.read(directory / "results.json") == report
    local.main(["--replay"])
    with pytest.raises(FileExistsError):
        local.main([])


def test_separate_local_and_live_artifacts(run, modules, tmp_path):
    local, live = modules
    with pytest.raises(ValueError, match="cannot mix"):
        live.submit(run, None, "fake_manila", 1024)
    with pytest.raises(ValueError, match="cannot mix"):
        live.fetch(run, None)
    # A plan generated in the original format must stay in the original workflow.
    old = tmp_path / "legacy"
    live.prepare(old, local.FakeManilaV2(), 128)
    with pytest.raises(ValueError, match="cannot mix"):
        local.replay(old)


@pytest.mark.parametrize("damage", ["job_id", "backend", "swap", "marker", "bits", "count"])
def test_replay_refuses_mismatched_records(modules, run, damage):
    local, live = modules
    path = run / "samples.json"
    record = live.read(path)
    samples = record["samples"]
    if damage in ("job_id", "backend"):
        record[damage] = "other"
    elif damage == "swap":
        samples.reverse()
    elif damage == "marker":
        samples[0]["marker"]["run_tag"] = "other"
    elif damage == "bits":
        samples[0]["bits"] = "2" * 512
    elif damage == "count":
        samples[0]["bits"] = samples[0]["bits"][:-1]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        local.replay(run)


def test_replay_refuses_changed_estimate(modules, run):
    local, live = modules
    path = run / "results.json"
    report = live.read(path)
    report["results"][0]["estimate_v"] += 0.1
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        local.main(["--out", str(run), "--replay"])


def test_rehearsal_has_no_remote_target(modules, tmp_path):
    local, _ = modules
    with pytest.raises(SystemExit):
        local.main(["--out", str(tmp_path / "local"), "--backend", "other"])
