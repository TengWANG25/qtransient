"""Analytic and discrete checks for the experimental switched integrator."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

import qtransient as qt
from qtransient.switching import ResistanceEvent, simulate_switched, synchronous_buck


def shunt_fault():
    c = qt.Circuit("capacitor and shunt")
    c.add_voltage_source("Vs", "src", "0", 12)
    c.add_resistor("R", "src", "out", 2)
    c.add_capacitor("C", "out", "0", 1e-3)
    c.add_resistor("fault", "out", "0", 1e4)
    return c


def test_fault_timing_continuity_and_convergence():
    circuit = shunt_fault()
    # Deliberately supply out of order. Simultaneous updates share a solve.
    events = [ResistanceEvent(2e-3, "fault", 1e4), ResistanceEvent(1e-3, "fault", 1)]
    errors = []
    for dt in [40e-6, 20e-6, 10e-6]:
        n = round(1e-3 / dt)
        result = simulate_switched(circuit, dt, 3e-3, events)
        assert result.accuracy is None
        assert result.solver["solves"] == 3 * n
        assert result.solver["method"] == "backward_euler"
        assert len(result.solver["segments"]) == 3
        # Solve C dv/dt = 6 - (0.5 + 1/Rfault) v exactly on each interval.
        exact = [0.]
        for r in [1e4, 1., 1e4]:
            g = 0.5 + 1/r
            v_inf = 6/g
            values = v_inf + (exact[-1] - v_inf) * np.exp(-g * dt * np.arange(1, n+1) / 1e-3)
            exact.extend(values)
        v = result.v("out")
        errors.append(np.max(np.abs(v - exact)))
        r = np.repeat([1e4, 1., 1e4], n)
        np.testing.assert_allclose(result.i("fault")[1:], v[1:] / r)
        np.testing.assert_allclose(result.i("C")[1:], 1e-3 * np.diff(v) / dt, atol=1e-11)
        np.testing.assert_allclose(result.i("Vs"), result.i("C") + result.i("fault"), atol=1e-11)
        assert result.residual_inf_a.max() < 1e-10
    assert errors[2] < 0.53 * errors[1] < 0.53**2 * errors[0]
    assert circuit.element("fault").value == 1e4


def test_inductor_current_carried_across_both_changes():
    c = qt.Circuit()
    c.add_voltage_source("Vs", "src", "0", 10)
    c.add_resistor("R", "src", "out", 9)
    c.add_inductor("L", "out", "0", 1e-2)
    events = [ResistanceEvent(0, "R", 2), ResistanceEvent(.01, "R", 5)]
    dt = 1e-4
    run = simulate_switched(c, dt, .02, events)
    current = run.i("L")
    i_edge = 5 * (1 - np.exp(-2))
    expected = np.where(run.t <= .01, 5 * (1 - np.exp(-200 * run.t)),
                        2 + (i_edge - 2) * np.exp(-500 * (run.t - .01)))
    np.testing.assert_allclose(current, expected, atol=.035)
    np.testing.assert_allclose(run.v("out")[1:], 1e-2 * np.diff(current) / dt, atol=1e-11)
    np.testing.assert_allclose(run.i("Vs"), current, atol=1e-11)
    assert c.element("R").value == 9


def test_three_phase_fault_only_affects_the_grounded_faulted_branch():
    example = Path(__file__).resolve().parents[1] / "examples" / "switched_circuits.py"
    c, events = runpy.run_path(str(example))["three_phase_fault"]()
    reference = simulate_switched(c, 100e-6, .060, [])
    faulted = simulate_switched(c, 100e-6, .060, events)
    np.testing.assert_allclose(reference.v("a") + reference.v("b") + reference.v("c"),
                               0., atol=1e-10)
    np.testing.assert_allclose(faulted.v("a")[:201], reference.v("a")[:201])
    assert np.max(np.abs(faulted.v("a")[201:401])) < 70
    assert np.max(np.abs(reference.v("a")[201:401])) > 300
    for phase in ("b", "c"):
        np.testing.assert_allclose(faulted.v(phase), reference.v(phase), atol=1e-10)
    np.testing.assert_allclose(faulted.v("a")[-10:], reference.v("a")[-10:], atol=1e-8)


def test_norton_and_current_sources_and_simultaneous_events():
    c = qt.Circuit()
    c.add_voltage_source("E", "a", "0", 2, r_series=2)
    c.add_current_source("j", "0", "a", .25)
    c.add_resistor("E:r_series", "a", "0", 2)
    c.add_resistor("S", "a", "0", 1)
    run = simulate_switched(c, .1, .3, [ResistanceEvent(.1, "S", 2),
                                      ResistanceEvent(.1, "E:r_series", 4)])
    np.testing.assert_allclose(run.v("a"), [0, .625, 1, 1])
    np.testing.assert_allclose(run.i("E:r_series"), [0, .3125, .25, .25])
    np.testing.assert_allclose(run.i("E") + run.i("j"), run.i("E:r_series") + run.i("S"))
    assert len(run.solver["segments"]) == 2


def test_hhl_reprepares_and_preserves_per_segment_counts():
    c = qt.Circuit()
    c.add_voltage_source("V", "in", "0", 12)
    c.add_resistor("R1", "in", "a", 1)
    c.add_resistor("R2", "a", "b", 3)
    c.add_resistor("R3", "b", "0", 1)
    c.add_capacitor("C", "b", "0", .001)
    events = [ResistanceEvent(.003, "R3", .4)]
    ref = simulate_switched(c, .001, .006, events)
    solver = qt.HHLSolver(clock_qubits=6, refine_iters=2)
    run = simulate_switched(c, .001, .006, events, solver)
    assert run.max_error(ref) < 1e-6
    assert run.residual_inf_a.max() < 1e-6
    stats = [s["solver"] for s in run.solver["segments"]]
    assert len(stats) == 2 and stats[0]["kappa"] != stats[1]["kappa"]
    assert run.solver["quantum_calls"] == sum(s["quantum_calls"] for s in stats) >= 6
    key = "expected_postselection_attempts"
    assert run.solver[key] == pytest.approx(sum(s[key] for s in stats))


def test_buck_against_independent_state_space_propagation():
    # The switch pair is a Thevenin source with the same series R in both modes.
    c, events = synchronous_buck(cycles=10)
    g = 1/.04 + 1/1e6
    # Augmented state [i_L, v_out, 1]. Compute exact segment propagators
    # without using the nodal matrix or sampling the simulated state.
    def flow(upper_resistance, duration):
        e = 24 / (g * upper_resistance)
        return expm(duration * np.array([
            [-1/(g*.5e-3), -1/.5e-3, e/.5e-3],
            [1/50e-6, -1/(6*50e-6), 0],
            [0, 0, 0],
        ]))
    cycle = flow(1e6, 60e-6) @ flow(.04, 40e-6)
    reference = np.array([np.linalg.matrix_power(cycle, k) @ [0, 0, 1] for k in range(11)])
    errors = []
    for steps in (50, 100):
        run = simulate_switched(c, 100e-6 / steps, 1e-3, events)
        assert len(run.solver["segments"]) == 20
        np.testing.assert_allclose(run.i("high") - run.i("low"), run.i("L"), atol=1e-10)
        np.testing.assert_allclose(run.i("L"), run.i("load") + run.i("C"), atol=1e-10)
        sampled = np.column_stack((run.i("L"), run.v("out")))[::steps]
        errors.append(np.abs(sampled - reference[:, :2]).max(axis=0))
    assert np.all(errors[1] < .55 * errors[0])
    assert errors[1][0] < .05 and errors[1][1] < .15


@pytest.mark.parametrize("time,r", [(np.nan, 2), (-1, 2), (0, np.inf), (0, 0), (0, -5)])
def test_invalid_event_values(time, r):
    with pytest.raises(ValueError):
        ResistanceEvent(time, "R", r)


@pytest.mark.parametrize("events, msg", [
    ([ResistanceEvent(.0015, "R", 2)], "grid"),
    ([ResistanceEvent(.003, "R", 2)], "before"),
    ([ResistanceEvent(.001, "C", 2)], "existing resistor"),
    ([ResistanceEvent(.001, "unknown", 2)], "existing resistor"),
    ([ResistanceEvent(.001, "R", 2)] * 2, "duplicate"),
])
def test_invalid_schedule(events, msg):
    with pytest.raises(ValueError, match=msg):
        simulate_switched(shunt_fault(), .001, .003, events)


def test_invalid_horizon_and_no_fixed_gain():
    with pytest.raises(ValueError, match="grid"):
        simulate_switched(shunt_fault(), .001, .0031, [])
    with pytest.raises(TypeError, match="accuracy"):
        simulate_switched(shunt_fault(), .001, .003, [], accuracy=qt.VoltageTolerance("out", .1))


@pytest.mark.parametrize("options", [
    {"cycles": 0}, {"duty": 1}, {"duty": -.1}, {"period_s": 0}, {"on_ohm": 5, "off_ohm": 1}
])
def test_invalid_pwm(options):
    with pytest.raises(ValueError):
        synchronous_buck(**options)
