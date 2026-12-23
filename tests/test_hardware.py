"""Validate routing, raw counts, the archived experiments and local job recovery."""

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit.primitives import StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector

from qtransient.hardware import compile_batch, decode_batch
from qtransient.measurement import prepare_hhl_readout

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import hardware_study
    return hardware_study


@pytest.fixture
def runtime(study):
    pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    import hardware_job
    return hardware_job, FakeManilaV2()


def test_routed_measurements_reproduce_both_signs(study):
    plans = study.voltage_plans()
    batch = compile_batch(plans, GenericBackendV2(num_qubits=6, seed=3))
    assert len(batch) == 2
    for plan, r in zip(plans, batch):
        c = r.plan.circuit
        assert c.num_qubits == 6 and plan.circuit.num_qubits == r.logical_qubits == 5
        assert r.depth == c.depth() and r.two_qubit_gates > 0
        state = Statevector.from_instruction(c.remove_final_measurements(inplace=False))
        p0, p1 = state.probabilities([r.measured_qubit])
        assert (p0 - p1) * plan.scale == pytest.approx(plan.ideal_value)
    result = StatevectorSampler(seed=42).run([r.plan.circuit for r in batch], shots=2048).result()
    pos, neg = decode_batch(plans, result, shots=2048)
    assert pos.value == pytest.approx(2 / 3, abs=.10)
    assert neg.value == pytest.approx(-2 / 3, abs=.10)


def test_invalid_batch(study):
    b = GenericBackendV2(num_qubits=4, seed=9)
    with pytest.raises(ValueError, match="at least one"):
        compile_batch([], b)
    with pytest.raises(ValueError, match="too few"):
        compile_batch(study.voltage_plans(), b)
    with pytest.raises(ValueError, match="one sampler result"):
        decode_batch(study.voltage_plans(), [], shots=16)


def pub(counts, width=1, shape=(), shots=16):
    bits = SimpleNamespace(num_bits=width, num_shots=shots, shape=shape,
                           get_int_counts=lambda: counts)
    return SimpleNamespace(data=SimpleNamespace(meas=bits))


def test_preserve_scale_and_publication_order():
    plans = [prepare_hhl_readout([[2, -1], [-1, 2]], [0, s], 1, clock_qubits=2)
             for s in (1, 3)]
    a, b = decode_batch(plans, [pub({0: 16}), pub({1: 16})], shots=16)
    assert a.value == pytest.approx(1)
    assert b.value == pytest.approx(-3)


@pytest.mark.parametrize("bad", [
    pub({0: 10, 1: 5}), pub({0: 8, 2: 8}), pub({0: 17, 1: -1}), pub({1: 16.0}),
    pub({0: 16}, width=2), pub({1: 16}, shape=(1,)), pub({0: 16}, shots=10),
    SimpleNamespace(data=SimpleNamespace()),
])
def test_invalid_sampler_result(study, bad):
    with pytest.raises(ValueError):
        decode_batch(study.voltage_plans(), [bad, pub({1: 16})], shots=16)


def test_archive_decodes_and_matches_reference(study):
    plans = dict(zip(study.POLARITIES, study.voltage_plans()))
    keys = {(name, seed, sign) for name in ("fake_lima", "fake_manila")
            for seed in study.SEEDS for sign in plans}
    with (ROOT / "benchmarks/hardware.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sign = int(row["polarity"])
            keys.remove((row["backend"], int(row["compile_seed"]), sign))
            assert row["mode"] == "local_aer" and int(row["logical_qubits"]) == 5
            estimate = plans[sign].from_counts(int(row["zeros"]), int(row["ones"]))
            assert estimate.shots == int(row["shots"]) == study.SHOTS
            assert float(row["scale_v"]) == estimate.scale
            assert float(row["ideal_v"]) == pytest.approx(estimate.ideal_value)
            assert float(row["estimate_v"]) == pytest.approx(estimate.value)
            assert (float(row["lo_v"]), float(row["hi_v"])) == pytest.approx(estimate.ci95)
            assert 0 < sign * float(row["mean_v"]) < 2 / 3
    assert not keys


def test_simulation_no_account(study, runtime, monkeypatch):
    h, _ = runtime
    monkeypatch.setattr(h, "QiskitRuntimeService", lambda: pytest.fail("network path"))
    rows = list(study.study())
    assert len(rows) == 12
    assert all(row["mode"] == "local_aer" and row["snapshot"] for row in rows)
    assert all(0 < row["estimate_v"] * row["polarity"] < 1 for row in rows)


def test_no_implicit_submission(runtime, monkeypatch):
    h, b = runtime
    monkeypatch.setattr(h, "QiskitRuntimeService", lambda: pytest.fail("service initialized"))
    with pytest.raises(SystemExit):
        h.main([])
    with pytest.raises(SystemExit):
        h.main(["submit", "folder", "--backend", b.name])
    for count in (0, -1, True, 8193):
        with pytest.raises(ValueError):
            h.check_shots(count)
    with pytest.raises(ValueError, match="physical"):
        h.live_backend(SimpleNamespace(backend=lambda name: b), b.name)
    mock = h.IBMBackend(configuration=b.configuration(), service=None, api_client=None,
                        is_mock=True)
    with pytest.raises(ValueError, match="physical"):
        h.physical(mock, mock.name)


def test_mismatched_confirmation_and_modified_archive(runtime, tmp_path):
    h, b = runtime
    path = tmp_path / "run"
    h.prepare(path, b, 128)
    for name, total in ((b.name, 128), ("other", 256)):
        with pytest.raises(ValueError, match="differs"):
            h.submit(path, None, name, total)
    with (path / "circuits.qpy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        h.submit(path, None, b.name, 256)
    assert not (path / "submission.lock").exists()


def test_local_runtime_job_recovery(runtime, monkeypatch, tmp_path):
    """Exercise real Runtime V2 locally with a fake target and an in-memory service."""
    h, b = runtime
    jobs = {}
    sampler = h.SamplerV2

    def offline(**kwargs):
        assert kwargs["mode"] is b
        local = sampler(**kwargs)

        def run(*args, **kw):
            job = local.run(*args, **kw)
            jobs[job.job_id()] = job
            return job

        return SimpleNamespace(run=run)

    service = SimpleNamespace(job=jobs.__getitem__)
    monkeypatch.setattr(h, "physical", lambda backend, name: b)
    service.backend = lambda name: b
    monkeypatch.setattr(h, "SamplerV2", offline)
    path = tmp_path / "private"
    h.prepare(path, b, 256)
    assert not jobs
    h.submit(path, service, b.name, 512)
    assert h.read(path / "receipt.json")["job_id"] in jobs
    with pytest.raises(FileExistsError):
        h.submit(path, service, b.name, 512)
    assert len(jobs) == 1
    job = next(iter(jobs.values()))
    swapped = list(reversed(list(job.result())))
    other = SimpleNamespace(job_id=job.job_id, backend=job.backend, result=lambda: swapped)
    with pytest.raises(ValueError, match="polarity order"):
        h.fetch(path, SimpleNamespace(job=lambda _: other))
    h.fetch(path, service)
    rows = h.read(path / "results.json")["results"]
    assert [r["polarity"] for r in rows] == [1, -1]
    assert all(r["zeros"] + r["ones"] == 256 for r in rows)
    assert len(jobs) == 1
    plan = h.read(path / "plan.json")
    plan["backend"] = "unrelated"
    (path / "plan.json").unlink()
    h.write_new(path / "plan.json", plan)
    with pytest.raises(ValueError, match="differ"):
        h.fetch(path, service)
