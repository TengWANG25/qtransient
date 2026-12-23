"""VQLS solver: ansatz, gradients, estimator path and accuracy."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import random_spd

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector

from qtransient import VQLSSolver


@pytest.mark.parametrize("n", [2, 4, 8])
def test_internal_state_matches_qiskit(n, rng):
    v = VQLSSolver(reps=3)
    v.prepare(random_spd(n))
    theta = rng.uniform(-np.pi, np.pi, v.num_params)
    qc = v.ansatz_circuit().assign_parameters(theta)
    np.testing.assert_allclose(v.state(theta), Statevector(qc).data.real, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_solves_spd_systems(n, rng):
    A = random_spd(n, seed=n)
    b = rng.normal(size=n)
    v = VQLSSolver(seed=0)
    v.prepare(A)
    x = v.solve(b)
    exact = np.linalg.solve(A, b)
    assert np.linalg.norm(x - exact) / np.linalg.norm(exact) < 1e-5
    assert v.info()["not_converged"] == 0


def test_gradient_matches_finite_differences(rng):
    v = VQLSSolver()
    v.prepare(random_spd(4, seed=9))
    bhat = rng.normal(size=4)
    bhat /= np.linalg.norm(bhat)
    theta = rng.uniform(-np.pi, np.pi, v.num_params)
    _, grad = v._cost_grad_statevector(theta, bhat)
    eps = 1e-6
    fd = [(v.cost(theta + eps * e, bhat) - v.cost(theta - eps * e, bhat)) / (2 * eps) for e in np.eye(theta.size)]
    np.testing.assert_allclose(grad, fd, atol=1e-8)


def test_estimator_path_matches_statevector_path(rng):
    A = random_spd(4, seed=4)
    sv = VQLSSolver()
    sv.prepare(A)
    est = VQLSSolver(estimator=StatevectorEstimator())
    est.prepare(A)
    bhat = rng.normal(size=4)
    bhat /= np.linalg.norm(bhat)
    theta = rng.uniform(-np.pi, np.pi, sv.num_params)
    ab = est._A @ bhat
    c1, g1 = sv._cost_grad_statevector(theta, bhat)
    c2, g2 = est._cost_grad_estimator(theta, SparsePauliOp.from_operator(np.outer(ab, ab)))
    assert abs(c1 - c2) < 1e-12
    np.testing.assert_allclose(g1, g2, atol=1e-12)


def test_solve_through_estimator(rng):
    A = random_spd(4, seed=6)
    b = rng.normal(size=4)
    v = VQLSSolver(estimator=StatevectorEstimator(), tol=1e-4, seed=1)
    v.prepare(A)
    exact = np.linalg.solve(A, b)
    assert np.linalg.norm(v.solve(b) - exact) / np.linalg.norm(exact) < 1e-3


def test_warm_start_cuts_optimizer_work(rng):
    A = random_spd(4, seed=8)
    b = rng.normal(size=4)
    v = VQLSSolver(seed=2)
    v.prepare(A)
    v.solve(b)
    v.solve(b * (1 + 1e-3) + 1e-3 * rng.normal(size=4))
    first, second = v._stats["evaluations"]
    assert second < first


class _FixedEstimator:
    """Return identical estimates at all shifts, giving a zero gradient."""

    def __init__(self, e1, e2):
        self.values = np.array([[e1], [e2]])

    def run(self, pubs):
        _, _, parameters = pubs[0]
        data = SimpleNamespace(evs=np.repeat(self.values, len(parameters), axis=1))
        return SimpleNamespace(result=lambda: [SimpleNamespace(data=data)])


@pytest.mark.parametrize("e2", [0.5, 0.51])
def test_estimator_cannot_certify_inaccurate_state(e2):
    v = VQLSSolver(estimator=_FixedEstimator(0.5, e2), seed=9, restarts=1)
    v.prepare(np.eye(2))
    b = np.array([1.0, 0.0])
    x = v.solve(b)
    info = v.info()
    assert info["estimated_cost_min"] == pytest.approx(1.0 - e2 / 0.5)
    assert info["cost_max"] == pytest.approx(np.linalg.norm(b - x) ** 2)
    assert info["cost_max"] > v.tol**2
    assert info["not_converged"] == 1
    assert info["evaluations_total"] >= 2  # a false signal must not cancel restarts


@pytest.mark.parametrize("e1", [0.0, -0.1, np.nan, np.inf])
def test_rejects_invalid_estimator_denominator(e1):
    v = VQLSSolver(estimator=_FixedEstimator(e1, 0.5), seed=9)
    v.prepare(np.eye(2))
    with pytest.raises(ValueError, match="estimator"):
        v.solve([1.0, 0.0])
