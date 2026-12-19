"""EMT core against closed-form circuit solutions (sparse LU solver)."""

import numpy as np
import pytest
from conftest import series_rlc

import qtransient as qt


def rc_exact(t, V, tau):
    return V * (1.0 - np.exp(-t / tau))


def rlc_vc_exact(t, V, R, L, C):
    a = R / (2 * L)
    w0 = 1 / np.sqrt(L * C)
    wd = np.sqrt(w0**2 - a**2)
    return V * (1 - np.exp(-a * t) * (np.cos(wd * t) + a / wd * np.sin(wd * t)))


def rc_circuit(V=10.0, R=100.0, C=10e-6):
    ckt = qt.Circuit("RC")
    ckt.add_voltage_source("Vs", "src", "0", qt.step(V))
    ckt.add_resistor("R1", "src", "n1", R)
    ckt.add_capacitor("C1", "n1", "0", C)
    return ckt


def test_rc_charging():
    V, R, C, dt = 10.0, 100.0, 10e-6, 1e-6
    res = qt.simulate(rc_circuit(V, R, C), dt, 5e-3)
    t = res.t[1:]
    # Starting from rest, the step reaches the trapezoidal rule as a ramp over the
    # first step, i.e. a half-step delay. Shifted, the agreement is second order.
    assert np.max(np.abs(res.v("n1")[1:] - rc_exact(t - dt / 2, V, R * C))) < 1e-5 * V
    assert np.max(np.abs(res.v("n1") - rc_exact(res.t, V, R * C))) < 1e-3 * V


def test_rl_current():
    V, R, L, dt = 5.0, 2.0, 10e-3, 1e-5
    ckt = qt.Circuit("RL")
    ckt.add_voltage_source("Vs", "src", "0", qt.step(V))
    ckt.add_resistor("R1", "src", "n1", R)
    ckt.add_inductor("L1", "n1", "0", L)
    res = qt.simulate(ckt, dt, 30e-3)
    tau = L / R
    exact = V / R * (1 - np.exp(-(res.t[1:] - dt / 2) / tau))
    assert np.max(np.abs(res.i("L1")[1:] - exact)) < 1e-5 * V / R


def test_series_rlc_underdamped():
    V, R, L, C, dt = 1.0, 1.0, 1e-3, 100e-6, 1e-6
    res = qt.simulate(series_rlc(V, R, L, C), dt, 5e-3)
    exact = rlc_vc_exact(res.t[1:] - dt / 2, V, R, L, C)
    assert np.max(np.abs(res.v("n2")[1:] - exact)) < 1e-5


def test_trapezoidal_error_is_second_order():
    V, R, L, C = 1.0, 1.0, 1e-3, 100e-6
    errs = []
    for dt in (8e-6, 4e-6):
        res = qt.simulate(series_rlc(V, R, L, C), dt, 4e-3)
        exact = rlc_vc_exact(res.t[1:] - dt / 2, V, R, L, C)
        errs.append(np.max(np.abs(res.v("n2")[1:] - exact)))
    assert errs[0] / errs[1] > 3.0  # about 4 for a second-order method


def test_series_currents_satisfy_kcl():
    res = qt.simulate(series_rlc(), 1e-5, 2e-3)
    for name in ("R1", "L1", "C1"):
        np.testing.assert_allclose(res.i("Vs"), res.i(name), atol=1e-12)


def test_sine_steady_state_matches_phasor():
    Vm, f, R, L = 100.0, 60.0, 10.0, 50e-3
    ckt = qt.Circuit("RL sine")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(Vm, f))
    ckt.add_resistor("R1", "src", "n1", R)
    ckt.add_inductor("L1", "n1", "0", L)
    dt = 1e-5
    res = qt.simulate(ckt, dt, 0.2)  # 40 time constants
    w = 2 * np.pi * f
    Z = R + 1j * w * L
    last = res.t > 0.2 - 1 / f
    # the sine starts at zero, so there is no start-up jump and no half-step shift here
    steady = Vm / abs(Z) * np.sin(w * res.t[last] - np.angle(Z))
    assert np.max(np.abs(res.i("L1")[last] - steady)) < 1e-4 * Vm / abs(Z)


def test_current_source_into_resistor():
    ckt = qt.Circuit("Norton")
    ckt.add_current_source("I1", "0", "n1", 2.0)  # 2 A injected into n1
    ckt.add_resistor("R1", "n1", "0", 5.0)
    res = qt.simulate(ckt, 1e-4, 1e-3)
    np.testing.assert_allclose(res.v("n1")[1:], 10.0)
    np.testing.assert_allclose(res.i("R1")[1:], 2.0)


def test_norton_source_equals_ideal_source_plus_resistor():
    a = qt.Circuit("ideal + R")
    a.add_voltage_source("Vs", "s", "0", qt.sine(1.0, 50.0))
    a.add_resistor("Rs", "s", "n1", 3.0)
    a.add_inductor("L1", "n1", "n2", 2e-3)
    a.add_capacitor("C1", "n2", "0", 50e-6)
    b = qt.Circuit("Norton")
    b.add_voltage_source("Vs", "n1", "0", qt.sine(1.0, 50.0), r_series=3.0)
    b.add_inductor("L1", "n1", "n2", 2e-3)
    b.add_capacitor("C1", "n2", "0", 50e-6)
    ra = qt.simulate(a, 1e-5, 10e-3)
    rb = qt.simulate(b, 1e-5, 10e-3)
    np.testing.assert_allclose(ra.v("n2"), rb.v("n2"), atol=1e-12)
    np.testing.assert_allclose(ra.i("Vs"), rb.i("Vs"), atol=1e-12)


def test_passive_name_with_norton_suffix():
    ckt = qt.Circuit()
    ckt.add_voltage_source("Vs", "n", "0", 10, r_series=1)
    ckt.add_resistor("load:r_series", "n", "0", 4)
    res = qt.simulate(ckt, 1e-3, 1e-3)
    assert res.i("load:r_series")[-1] == pytest.approx(2)


def test_floating_node_is_rejected():
    ckt = qt.Circuit("floating")
    ckt.add_voltage_source("Vs", "src", "0", 1.0)
    ckt.add_resistor("R1", "src", "0", 1.0)
    ckt.add_current_source("I1", "src", "x", 1.0)
    ckt.add_capacitor("Cx", "x", "y", 1e-6)
    with pytest.raises(ValueError, match="no conductive path"):
        qt.simulate(ckt, 1e-5, 1e-4)


def test_input_validation():
    ckt = qt.Circuit()
    with pytest.raises(ValueError):
        ckt.add_resistor("R1", "a", "b", -1.0)
    ckt.add_resistor("R1", "a", "0", 1.0)
    with pytest.raises(ValueError, match="duplicate"):
        ckt.add_resistor("R1", "a", "0", 1.0)
    with pytest.raises(ValueError, match="ideal voltage source"):
        ckt.add_voltage_source("V1", "a", "b", 1.0)
    with pytest.raises(ValueError, match="same node"):
        ckt.add_capacitor("C1", "a", "a", 1e-6)
    with pytest.raises(ValueError, match="unknown solver"):
        qt.simulate(series_rlc(), 1e-5, 1e-4, solver="gauss")


def test_result_accessors():
    res = qt.simulate(series_rlc(), 1e-5, 1e-3)
    assert np.all(res.v("0") == 0.0)
    np.testing.assert_allclose(res.vdiff("n1", "n2"), res.v("n1") - res.v("n2"))
    with pytest.raises(KeyError):
        res.v("nope")
    with pytest.raises(KeyError):
        res.i("nope")
    assert res.max_error(res) == 0.0
    assert res.residual.max() < 1e-12
