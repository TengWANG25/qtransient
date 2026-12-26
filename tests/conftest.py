import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import qtransient as qt

# Scripts in examples import each other, so they have to find their neighbors
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

# Qiskit is optional. Mark a test with this if it builds or runs a circuit.
needs_qiskit = pytest.mark.skipif(find_spec("qiskit") is None, reason="needs the quantum extra")

# Users may still pass sparse matrices. SciPy 2.0 deprecates them, and a later version will not have them
old_matrices = [getattr(sparse, name) for name in ("csr_matrix", "csc_matrix", "coo_matrix") if hasattr(sparse, name)]


def series_rlc(V=1.0, R=1.0, L=1e-3, C=100e-6):
    ckt = qt.Circuit("series RLC")
    ckt.add_voltage_source("Vs", "src", "0", qt.step(V))
    ckt.add_resistor("R1", "src", "n1", R)
    ckt.add_inductor("L1", "n1", "n2", L)
    ckt.add_capacitor("C1", "n2", "0", C)
    return ckt


def line_ladder():
    """Two-section lumped line with a resistive load: four unknown nodes."""
    ckt = qt.Circuit("ladder")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=90.0))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


def sparse_eye(n, dtype=float):
    """Identity. SciPy 1.11 does not have eye_array yet."""
    return sparse.dia_array((np.ones(n, dtype), 0), shape=(n, n)).tocsr()


def random_spd(n, kappa=8.0, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q @ np.diag(np.geomspace(1.0, kappa, n)) @ Q.T


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
