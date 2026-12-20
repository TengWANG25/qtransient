"""Checks independent of ngspice for the bridge and the three-phase load."""
from collections import defaultdict

import numpy as np
import pytest

import qtransient as qt
from qtransient.inverter import cycle_metrics, pwm_events, sinusoidal_duties, three_phase_inverter
from qtransient.switching import simulate_switched


def test_midpoint_samples_phase_order_and_centered_width():
    duties = sinusoidal_duties()
    assert duties.shape == (40, 3)
    np.testing.assert_allclose(duties.sum(axis=1), 1.5)
    np.testing.assert_allclose(duties[0], .5 + .4 * np.sin(np.deg2rad([9, -111, 129])))
    np.testing.assert_allclose(duties[:20], duties[20:])
    _, gates = three_phase_inverter()
    assert len(gates) == 6 + 40 * 3 * 4
    for j, phase in enumerate("abc"):
        up = [e for e in gates if e.resistor == "H" + phase]
        down = [e for e in gates if e.resistor == "L" + phase + "_sw"]
        assert up[0].time_s == 0 and not up[0].closed
        assert len(up) == len(down) == 81
        for a, b in zip(up, down):
            assert a.time_s == b.time_s and a.closed != b.closed
        pairs = np.array([e.time_s for e in up[1:]]).reshape(-1, 2)
        np.testing.assert_allclose(pairs.mean(axis=1), (np.arange(40) + .5) / 1000)
        np.testing.assert_allclose(pairs[:, 1] - pairs[:, 0], duties[:, j] / 1000)


def test_custom_pulses_with_saturation_and_repeated_states():
    table = [[0, 1, .5], [1, 1, 0], [1, 0, 1], [.25, 0, 1]]
    gates = pwm_events(table)
    changes = defaultdict(dict)
    for e in gates:
        assert e.resistor not in changes[e.time_s]
        changes[e.time_s][e.resistor] = e.closed
    assert len(changes[0]) == 6
    high = {}
    for t, group in changes.items():
        high.update(group)
        for phase in "abc":
            assert high["H" + phase] != high["L" + phase + "_sw"]
    c, _ = three_phase_inverter()
    r = simulate_switched(c, 1e-4, .004, gates, align_events=True)
    for j, phase in enumerate("abc"):
        mid = (r.t[1:] + r.t[:-1]) * 500
        k = np.floor(mid).astype(int)
        on = abs(mid - k - .5) < np.asarray(table)[k, j] / 2
        np.testing.assert_array_equal(r.i("H" + phase)[1:][~on], 0)
        np.testing.assert_array_equal(r.i("L" + phase + "_sw")[1:][on], 0)


@pytest.mark.parametrize("kind", ["delta", "wye"])
def test_kirchhoff_and_discrete_energy_balance_under_unbalance(kind):
    c, events = three_phase_inverter(connection=kind, resistance_ohm=(3, 5, 7),
                                     mutual_h=-.0004, cycles=1)
    r = simulate_switched(c, 40e-6, .02, events, align_events=True)
    wires = ["ab", "bc", "ca"] if kind == "delta" else list("abc")
    coils = np.column_stack([r.i("L" + p) for p in wires])
    line = np.column_stack([r.i("H" + p) - r.i("L" + p + "_sw") for p in "abc"])
    expected = coils - np.roll(coils, 1, axis=1) if kind == "delta" else coils
    np.testing.assert_allclose(line, expected, atol=5e-11)
    np.testing.assert_allclose(line.sum(axis=1), 0., atol=5e-11)
    np.testing.assert_allclose(r.i("Vdc"), sum(r.i("H" + p) for p in "abc"), atol=5e-11)
    matrix = np.full((3, 3), -.0004)
    np.fill_diagonal(matrix, .002)
    # Dot the winding voltage law with end-of-step current. This includes
    # the energy dissipated numerically by the backward difference.
    def energy(current):
        return .5 * np.sum((current @ matrix) * current, axis=1)
    dissipation = (coils**2) @ [3, 5, 7] + .1 * np.sum(line**2, axis=1)
    net_input = (48 * r.i("Vdc") - dissipation)[1:] * np.diff(r.t)
    change = np.diff(energy(coils)) + energy(np.diff(coils, axis=0))
    np.testing.assert_allclose(net_input, change, atol=2e-12)


def test_zero_modulation_has_no_differential_drive():
    c, events = three_phase_inverter(modulation=0, cycles=1)
    result = simulate_switched(c, 50e-6, .02, events, align_events=True)
    for name in ("Lab", "Lbc", "Lca"):
        np.testing.assert_allclose(result.i(name), 0., atol=2e-12)
    np.testing.assert_allclose(result.vdiff("a", "b"), 0., atol=2e-12)


def test_magnetically_coupled_balanced_delta_has_expected_differential_mode():
    c, events = three_phase_inverter(cycles=1)
    equiv, _ = three_phase_inverter(cycles=1, inductance_h=.0016, mutual_h=0)
    def run(circuit):
        return simulate_switched(circuit, 40e-6, .02, events, align_events=True)
    result, ref = run(c), run(equiv)
    for branch in ("Lab", "Lbc", "Lca"):
        np.testing.assert_allclose(result.i(branch), ref.i(branch), atol=1e-12)
    np.testing.assert_allclose(result.i("Lab") + result.i("Lbc") + result.i("Lca"),
                               0., atol=1e-12)


def test_weighting_and_integrated_fundamental_with_partial_intervals():
    # The final period starts inside the first interval. The last 1 s
    # contains a unit square wave, independent of the sample density.
    t = [0., .6, .73, 1., 1.48, 1.5]
    m = cycle_metrics(t, [99., 1., 1., 1., -1., -1.], 1.)
    assert m.mean == pytest.approx(0., abs=1e-14)
    assert m.rms == pytest.approx(1.)
    assert m.fundamental_rms == pytest.approx(2*np.sqrt(2)/np.pi)
    dc = cycle_metrics([0, .15, .63, 1.], [0, -3, -3, -3], 1.)
    assert dc.mean == pytest.approx(-3.)
    assert dc.fundamental_rms < 1e-14


@pytest.mark.parametrize("args", [
    {"connection": "star"}, {"on_ohm": 0}, {"inductance_h": 0}, {"mutual_h": -.001},
    {"mutual_h": .002}, {"modulation": np.nan}, {"modulation": 1.1}, {"cycles": 0},
    {"carrier_hz": 100}, {"carrier_hz": 1001}, {"fundamental_hz": 0}, {"dc_v": -1},
    {"resistance_ohm": [1, 2]}, {"resistance_ohm": [1, 2, -3]}, {"phase_deg": np.inf},
])
def test_invalid_inverter(args):
    with pytest.raises(ValueError):
        three_phase_inverter(**args)


@pytest.mark.parametrize("data", [[], [[]], [1, 0, 1], [[1, 0, -1]], [[1, 2, 0]],
                                  [[1, .5, np.nan]], [[1, 1j, 0]]])
def test_invalid_duties(data):
    with pytest.raises(ValueError):
        pwm_events(data)


@pytest.mark.parametrize("t,v", [([0., .5], [1., 1.]), ([0., 1., 1.], [0., 1., 1.]),
                                 ([0., 1.], [1.]), ([0., 1.], [1., np.nan])])
def test_invalid_metric_inputs(t, v):
    with pytest.raises(ValueError):
        cycle_metrics(t, v, 1.)


def test_scaled_quantum_switching_agrees_with_lu_for_first_carrier():
    c, events = three_phase_inverter()
    gates = [e for e in events if e.time_s < .001]
    kw = dict(dt=20e-6, t_end=.001, events=gates, align_events=True)
    ref = simulate_switched(c, **kw)
    target = qt.VoltageTolerance("a", .001, max_refinements=8, on_failure="raise")
    r = simulate_switched(c, **kw, solver=qt.DiagonalScaling(qt.HHLSolver(5)), accuracy=target)
    assert r.accuracy.met and len(r.t) == 57
    assert r.max_error(ref, "a") <= r.accuracy.error_bound_v <= .001
    assert np.abs(r.i("Lab") - ref.i("Lab")).max() < .001
    assert r.solver["quantum_calls"] <= len(r.t) - 1 + r.accuracy.refinements.sum()
