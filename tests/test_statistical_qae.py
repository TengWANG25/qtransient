"""Statistical switching helpers and canonical quantum amplitude estimation."""

import numpy as np
import pytest

import qtransient as qt


def line(angle_deg):
    ckt = qt.Circuit("line")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=angle_deg))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


@pytest.mark.parametrize("start", ["rest", "pscad"])
def test_superposition_matches_one_run_per_angle(start):
    angles = [0.0, 17.0, 90.0, 133.3, 250.0, 359.0]
    a = qt.closing_angle_peaks(line, angles, 20e-6, 5e-3, nodes=["n4"], method="superposition", start=start)
    b = qt.closing_angle_peaks(line, angles, 20e-6, 5e-3, nodes=["n4"], method="simulate", start=start)
    assert np.max(np.abs(a - b)) < 1e-12


def test_peak_voltage_and_two_percent_value():
    res = qt.simulate(line(90.0), 20e-6, 5e-3)
    assert qt.peak_voltage(res, ["n4"]) == pytest.approx(np.max(np.abs(res.v("n4"))))
    peaks = np.arange(1, 101, dtype=float)  # 1..100
    assert qt.two_percent_value(peaks) == pytest.approx(np.quantile(peaks, 0.98))
    assert qt.exceedance_probability(peaks, 98.0) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        qt.two_percent_value(peaks, probability=1.5)
    with pytest.raises(ValueError):
        qt.closing_angle_peaks(line, [0.0], 20e-6, 1e-3, method="fast")


@pytest.mark.parametrize("m", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_qae_statevector_matches_analytic(m, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(16) < 0.3
    p_sv = qt.qae_probabilities(m, mask=mask, mode="statevector")
    p_an = qt.qae_probabilities(m, mask=mask, mode="analytic")
    assert p_sv.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(p_sv - p_an)) < 1e-12


def test_qae_is_exact_when_a_sits_on_its_grid():
    m, y0 = 5, 3
    a = np.sin(np.pi * y0 / 2**m) ** 2
    p = qt.qae_probabilities(m, a)
    assert p[y0] + p[2**m - y0] == pytest.approx(1.0, abs=1e-12)
    assert np.all(qt.qae_run(m, a, runs=50, rng=0) == pytest.approx(a))


@pytest.mark.parametrize("a", [0.0, 1.0])
def test_qae_edge_probabilities(a):
    assert np.all(qt.qae_run(4, a, runs=20, rng=1) == pytest.approx(a, abs=1e-12))


@pytest.mark.parametrize("a", [0.02, 0.1, 0.37, 0.8])
@pytest.mark.parametrize("m", [3, 6, 9])
def test_qae_meets_the_brassard_bound(a, m):
    p = qt.qae_probabilities(m, a)
    hit = np.abs(qt.qae_estimates(m) - a) <= qt.qae_error_bound(a, m) + 1e-15
    assert p[hit].sum() >= qt.qae.BOUND_SUCCESS_PROBABILITY - 1e-12


def test_qae_cost_and_mode_checks():
    assert qt.qae_cost(4) == {"grover": 15, "state_prep": 31}
    with pytest.raises(ValueError):
        qt.qae_probabilities(3, mask=[True, False, False], mode="statevector")
    with pytest.raises(ValueError):
        qt.qae_probabilities(3, 0.2, mode="statevector")
    with pytest.raises(ValueError):
        qt.qae_probabilities(3)
