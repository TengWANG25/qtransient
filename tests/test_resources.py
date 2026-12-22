"""Resource estimate for a reversible EMT oracle."""

import numpy as np
import pytest

import qtransient as qt
from qtransient.resources import csd_digits, fixed_point_peaks, oracle_cost, run_state_space, state_space

DT, T = 20e-6, 400


def line(angle_deg, norton=False):
    ckt = qt.Circuit("line")
    src = qt.sine(1.0, 60.0, phase_deg=angle_deg)
    if norton:
        ckt.add_voltage_source("Vs", "n1", "0", src, r_series=1.0)
    else:
        ckt.add_voltage_source("Vs", "src", "0", src)
        ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


@pytest.mark.parametrize("norton", [False, True])
def test_state_space_reproduces_simulate(norton):
    A, B, C, D, names = state_space(line(0.0, norton), DT, ["n2", "n4"])
    assert names == ["L1", "C1", "L2", "C2"]
    t = DT * np.arange(T + 1)
    for angle in (0.0, 63.0, 290.0):
        y = run_state_space(A, B, C, D, np.sin(2 * np.pi * 60 * t + np.radians(angle)))[0]
        res = qt.simulate(line(angle, norton), DT, T * DT)
        assert np.max(np.abs(y[:, 0] - res.v("n2"))) < 1e-12
        assert np.max(np.abs(y[:, 1] - res.v("n4"))) < 1e-12


def test_state_space_needs_one_source():
    ckt = line(0.0)
    ckt.add_current_source("I2", "0", "n3", 0.1)
    with pytest.raises(ValueError, match="one independent source"):
        state_space(ckt, DT, ["n4"])


def test_csd_digits():
    assert csd_digits(0.0, 10) == 0
    assert csd_digits(1.0, 10) == 1
    assert csd_digits(0.75, 8) == 2  # 1 - 1/4
    assert csd_digits(-0.75, 8) == 2
    assert csd_digits(0.3, 8) == 4  # 77 = 64 + 16 - 4 + 1
    assert csd_digits(7 / 256, 8) == 2  # 8 - 1
    rng = np.random.default_rng(0)
    for x in rng.integers(1, 2**20, 200):  # never more digits than plain binary
        assert csd_digits(float(x), 0) <= bin(int(x)).count("1")


def test_fixed_point_converges_to_double_precision():
    A, B, C, D, _ = state_space(line(0.0), DT, ["n4"])
    t = DT * np.arange(T + 1)
    s, c = np.sin(2 * np.pi * 60 * t), np.cos(2 * np.pi * 60 * t)
    angles = np.array([0.0, 45.0, 77.0, 150.0])
    exact = np.abs(run_state_space(A, B, C, D, np.cos(np.radians(angles))[:, None] * s
                                   + np.sin(np.radians(angles))[:, None] * c)).max(axis=(1, 2))
    coarse = np.max(np.abs(fixed_point_peaks(A, B, C, D, s, c, angles, 10) - exact))
    fine = np.max(np.abs(fixed_point_peaks(A, B, C, D, s, c, angles, 40) - exact))
    assert fine < 1e-9 < coarse


def test_oracle_cost_checkpointing_trades_qubits_for_gates():
    A, B, C, D, _ = state_space(line(0.0), DT, ["n4"])
    t = DT * np.arange(T + 1)
    s, c = np.sin(2 * np.pi * 60 * t), np.cos(2 * np.pi * 60 * t)
    full = oracle_cost(A, B, C, D, s, c, frac_bits=16, int_bits=2, index_qubits=8)
    chk = oracle_cost(A, B, C, D, s, c, frac_bits=16, int_bits=2, index_qubits=8, checkpoint=20)
    assert full["word_bits"] == 19 and full["steps"] == T and full["state_size"] == 4
    assert chk["toffolis_oracle"] == 2 * full["toffolis_oracle"]
    assert chk["logical_qubits"] < full["logical_qubits"]
    assert full["toffolis_oracle"] > T * full["adds_per_step"] * (full["word_bits"] - 1)
