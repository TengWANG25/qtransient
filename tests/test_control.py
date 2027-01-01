"""Events, controls and diodes in qtransient.simulate.

The reference solutions are in examples/validate_control.py. They use closed
forms and matrix exponentials, not the nodal equations of the package.
"""

import csv
import itertools
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

import qtransient as qt
from conftest import line_ladder, series_rlc
from qtransient import _events
from qtransient._events import Stepper
from qtransient.control import PI, every
from qtransient.switching import simulate_switched, switched_voltage_gain

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import closed_loop_converter as converter  # noqa: E402
import validate_control as study  # noqa: E402


def nothing(now):
    pass


def mixed_circuit():
    """Every kind of source, coupled coils, and an ideal source next to a current source."""
    net = qt.Circuit("mixed")
    net.add_voltage_source("V1", "a", "0", qt.sine(10, 60, 40))
    net.add_voltage_source("V2", "b", "c", qt.step(3, 1e-3), r_series=0.5)
    net.add_voltage_source("V3", "e", "0", qt.constant(5))
    net.add_current_source("I1", "0", "b", qt.sine(2, 50))
    net.add_current_source("I2", "a", "d", qt.constant(0.7))
    net.add_current_source("I3", "e", "a", qt.constant(0.2))
    net.add_inductor("L1", "a", "b", 1e-3)
    net.add_inductor("L2", "c", "d", 2e-3)
    net.add_inductor("L3", "d", "0", 1.5e-3)
    net.add_mutual_inductance("L1", "L2", 6e-4)
    net.add_mutual_inductance("L2", "L3", -5e-4)
    net.add_resistor("R1", "b", "0", 5)
    net.add_resistor("R2", "d", "0", 7)
    net.add_resistor("R3", "e", "d", 3)
    net.add_capacitor("C1", "c", "0", 5e-5)
    net.add_capacitor("C2", "b", "d", 2e-5)
    net.add_switch("open", "a", "d", closed=False)
    return net


def long_line(sections=45):
    """More than 100 unknown nodes, so the loop uses sparse matrices."""
    net = qt.Circuit("line")
    for phase, angle in zip("abc", (90, -30, 210)):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(1e5, 60, angle))
        net.add_switch(f"B{phase}", f"s{phase}", f"{phase}0", on_ohm=1.0)
        for k in range(sections):
            net.add_inductor(f"L{phase}{k}", f"{phase}{k}", f"{phase}{k + 1}", 1e-3)
            net.add_resistor(f"R{phase}{k}", f"{phase}{k + 1}", "0", 1e5)
            net.add_capacitor(f"C{phase}{k}", f"{phase}{k + 1}", "0", 1e-8)
    return net


# ------------------------------------------------------- agreement with the fixed loop
@pytest.mark.parametrize("start", ["rest", "pscad"])
@pytest.mark.parametrize("build", [series_rlc, line_ladder, mixed_circuit, long_line])
def test_a_control_that_does_nothing_changes_nothing(build, start):
    net = build()
    fixed = qt.simulate(net, 1e-5, 2e-3, start=start)
    run = qt.simulate(net, 1e-5, 2e-3, start=start, control=nothing)
    assert (Stepper(net, 1e-5, ()).dense) == (build is not long_line)
    np.testing.assert_array_equal(run.t, fixed.t)
    assert run.nodes == fixed.nodes and list(run.currents) == list(fixed.currents)
    np.testing.assert_allclose(run.voltages, fixed.voltages, atol=1e-12 * np.abs(fixed.voltages).max())
    largest = max(np.abs(i).max() for i in fixed.currents.values())
    for name in fixed.currents:
        np.testing.assert_allclose(run.i(name), fixed.i(name), atol=1e-10 * largest, err_msg=name)
    assert run.residual.max() < 1e-9 and run.residual_inf_a.shape == run.t.shape
    assert run.events == [] and run.signals == {} and run.accuracy is None


def test_events_do_not_modify_the_circuit():
    net, events = study.breaker_circuit(), [qt.SwitchEvent(1e-3, "fault", True),
                                            qt.ResistanceEvent(2e-3, "load", 5.0)]
    before = net.summary()
    first = qt.simulate(net, 2e-5, 5e-3, events=iter(events))
    second = qt.simulate(net, 2e-5, 5e-3, events=reversed(events))
    np.testing.assert_array_equal(first.voltages, second.voltages)
    assert net.summary() == before and first.events == events


# ------------------------------------------------------------------- exact solutions
@pytest.mark.parametrize("case, limit", [
    (study.fault_case, 0.04), (study.inverter_case, 1.6e-3), (study.half_wave_case, 4e-5),
    (study.breaker_case, 0.03),
])
def test_second_order_against_exact_solutions(case, limit):
    rows = [r for dt in (20e-6, 10e-6, 5e-6) for r in case(dt)]
    study.check(rows)
    assert rows[0]["max_error"] < limit
    if "backward_euler" in rows[0]:
        assert rows[0]["max_error"] < rows[0]["backward_euler"] / 40


def test_breaker_waits_for_the_current_zero():
    run = qt.simulate(study.breaker_circuit(), 2e-5, 0.12, control=study.overcurrent_relay(),
                      events=[qt.SwitchEvent(study.FAULT_AT, "fault", True)])
    fault, opening = run.events
    assert (fault.resistor, opening.resistor, opening.closed) == ("fault", "breaker", False)
    amps = run.i("breaker")
    trip = run.t[np.abs(amps) > study.PICKUP][0] + study.BREAKER_TIME
    exact, opens = study.breaker_current(run.t, trip)
    assert trip < opens < trip + 1 / 120
    assert opening.time_s == pytest.approx(opens, abs=1e-8)
    assert not amps[run.t > opens].any() and np.abs(amps).max() > 6000


@pytest.mark.parametrize("command", [80e-3, 80.0071e-3, 86.1e-3])  # at a sample, between two, and right after a zero
def test_a_planned_opening_waits_for_the_current_zero(command):
    run = qt.simulate(study.breaker_circuit(), 2e-5, 0.12, events=[
        qt.SwitchEvent(study.FAULT_AT, "fault", True), qt.SwitchEvent(command, "breaker", False, at_current_zero=True)])
    exact, opens = study.breaker_current(run.t, command)
    assert command < opens < command + 1 / 110
    assert [(e.resistor, e.closed) for e in run.events] == [("fault", True), ("breaker", False)]
    assert run.events[1].time_s == pytest.approx(opens, abs=1e-8)
    np.testing.assert_allclose(run.i("breaker"), exact, atol=0.031)
    assert not run.i("breaker")[run.t > opens].any()


def test_recovery_voltage_after_a_planned_opening():
    study.check([r for dt in (4e-6, 2e-6) for r in study.recovery_case(dt)])
    for zero, highest in ((True, 20.34e3), (False, 365.9e3)):  # without the option the current is cut off at once
        run = qt.simulate(study.bus_circuit(), 2e-6, 75e-3, start="steady", events=study.bus_events(zero))
        exact, opens = study.bus_voltage(run.t, zero)
        assert run.events[1].time_s == pytest.approx(opens, abs=1e-10)
        assert np.abs(run.v("bus")).max() == pytest.approx(np.abs(exact).max(), rel=1e-3)
        assert np.abs(exact).max() == pytest.approx(highest, rel=1e-3)


@pytest.mark.parametrize("neighbour", ["motor", "rectifier"])
def test_a_planned_opening_is_the_same_as_a_trip(neighbour):
    """Each of the three poles of a fault opens at its own current zero."""
    net, abc = qt.Circuit("fault beside a " + neighbour), ("a", "b", "c")
    for k, x in enumerate(abc):
        net.add_voltage_source(f"V{x}", f"grid {x}", "0", qt.sine(390, 60, -120 * k), r_series=5e-3)
        net.add_inductor(f"L{x}", f"grid {x}", x, 50e-6)
        net.add_switch(f"F{x}", x, "0", on_ohm=5e-3, closed=False)
    if neighbour == "motor":
        net.add_induction_motor("M", abc, rated_va=50 * 746, rated_v=460, frequency_hz=60, poles=4, stator_r_pu=0.01,
                                stator_x_pu=0.1, magnetizing_x_pu=3, rotor_r_pu=0.01, rotor_x_pu=0.1, inertia_s=1,
                                running=True)
    else:
        net.add_rectifier("D", abc, "plus", "minus")
        net.add_capacitor("C", "plus", "minus", 2e-3).add_resistor("load", "plus", "minus", 5)
        net.add_resistor("ground", "minus", "0", 1e6)
    begin, dt, command = [qt.SwitchEvent(20.01e-3, f"F{x}", True) for x in abc], 5e-5, 600 * 5e-5

    def clear(now):
        if now.step == 600:
            for x in abc:
                now.trip(f"F{x}")

    trip = qt.simulate(net, dt, 0.05, control=clear, events=begin)
    plan = qt.simulate(net, dt, 0.05, events=begin + [qt.SwitchEvent(command, f"F{x}", False, at_current_zero=True)
                                                      for x in abc])
    opened = [e.time_s for e in plan.events if e.resistor in ("Fa", "Fb", "Fc") and not e.closed]
    assert len(set(opened)) == 3 and min(opened) > command and plan.events == trip.events
    np.testing.assert_array_equal(plan.voltages, trip.voltages)
    for ours, theirs in ((plan.currents, trip.currents), (plan.signals, trip.signals)):
        assert ours.keys() == theirs.keys()
        for name in ours:
            np.testing.assert_array_equal(ours[name], theirs[name])


def test_what_ends_the_wait_for_a_current_zero():
    net = qt.Circuit("DC")
    net.add_voltage_source("V", "a", "0", 10)
    net.add_switch("S", "a", "b")
    net.add_resistor("R", "b", "0", 1)
    planned = qt.SwitchEvent(2e-3, "S", False, at_current_zero=True)
    with pytest.warns(RuntimeWarning, match=r"did not cross zero: 'S' \(event at 0.002 s\)"):
        assert qt.simulate(net, 1e-3, 8e-3, events=[planned]).events == []
    at_once = qt.SwitchEvent(4.5e-3, "S", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert qt.simulate(net, 1e-3, 8e-3, events=[planned, at_once]).events == [at_once]
        assert qt.simulate(net, 1e-3, 8e-3, events=[planned, qt.SwitchEvent(4e-3, "S", True)]).events == []
        for act in (lambda now: now.cancel("S"), lambda now: now.switch("S", True)):
            control = lambda now, act=act: act(now) if now.step == 3 else None
            assert qt.simulate(net, 1e-3, 8e-3, control=control, events=[planned]).events == []
        # Without a current there is nothing to wait for.
        start = qt.simulate(net, 1e-3, 8e-3, events=[qt.SwitchEvent(0, "S", False, at_current_zero=True)])
        assert start.events == [qt.SwitchEvent(0.0, "S", False)] and not start.i("R").any()


@pytest.mark.parametrize("load", [converter.LOAD, 24.0])
def test_closed_loop_converter_against_exact_segments(load):
    rows = study.converter_cases(load, "converter, light load", end=0.8e-3, step=0.7e-3 + 0.37e-6)
    study.check(rows)
    worst = {r["quantity"]: r["max_error"] / r["peak"] for r in rows if r["dt_s"] == pytest.approx(0.5e-6)}
    assert worst["inductor current"] < 1e-4 and worst["output voltage"] < 1e-4


def test_a_change_at_zero_is_as_accurate_as_a_later_one():
    """The switch closes on a DC source at t = 0 or later. The exact current is that of an R-L circuit."""
    errors = []
    for at in (0.0, 1e-3, 1.0034e-3):
        net = qt.Circuit("R-L")
        net.add_voltage_source("V", "s", "0", 10)
        net.add_switch("S", "s", "a", on_ohm=1.0, closed=False)
        net.add_inductor("L", "a", "0", 1e-3)
        run = qt.simulate(net, 1e-5, 8e-3, events=[qt.SwitchEvent(at, "S", True)])
        exact = np.where(run.t > at, -10 * np.expm1(-np.maximum(run.t - at, 0) * 1e3), 0)
        errors.append(np.abs(run.i("L") - exact).max())
    assert max(errors) < 5e-5


def test_no_oscillation_after_an_inductor_is_switched_off():
    """The trapezoidal rule alone would let the voltage alternate in sign from step to step."""
    net = qt.Circuit("current chopping")
    net.add_voltage_source("V", "s", "0", 10)
    net.add_switch("S", "s", "a", on_ohm=1.0)
    net.add_inductor("L", "a", "0", 1e-3)
    net.add_resistor("R", "a", "0", 1e6)
    run = qt.simulate(net, 1e-5, 4e-3, events=[qt.SwitchEvent(2e-3, "S", False)])
    after = run.t > 2.005e-3
    assert np.abs(run.i("L")[after]).max() < 1e-8 and np.abs(run.v("a")[after]).max() < 1e-2
    assert run.i("S")[after].max() == 0


@pytest.mark.parametrize("share", [0.02, 0.5, 0.69, 0.71, 0.9, 0.99, 0.9999])
def test_no_oscillation_after_a_switch_that_closes_late_in_a_step(share):
    """A coil with a time constant of 1 ns has no voltage two steps after the change."""
    net = qt.Circuit().add_voltage_source("V", "s", "0", 100, r_series=10).add_resistor("R0", "s", "0", 1000)
    net.add_switch("S", "s", "x", closed=False).add_inductor("L", "x", "y", 1e-6).add_resistor("R", "y", "0", 1000)
    run = qt.simulate(net, 2e-5, 8e-4, events=[qt.SwitchEvent((10 + share) * 2e-5, "S", True)])
    assert np.abs(run.vdiff("x", "y")[13:]).max() < 1e-4


def test_no_oscillation_after_a_diode_that_turns_off_late_in_a_step():
    """The angle of the source moves the end of the current through the time step."""
    places = []
    for degree in np.linspace(0, -360 * 60 * 2e-5, 21):
        net = qt.Circuit().add_voltage_source("V", "s", "0", qt.sine(100, 60, degree), r_series=0.1)
        net.add_inductor("L", "s", "x", 10e-3).add_diode("D", "x", "y").add_resistor("R", "y", "0", 10)
        run = qt.simulate(net, 2e-5, 16e-3)
        off, = (event.time_s for event in run.events if not event.closed)
        places.append(off / 2e-5 % 1)
        assert np.abs(run.vdiff("s", "x")[run.t > off + 4e-5]).max() < 1e-3
    assert max(places) > 0.99


@pytest.mark.parametrize("diodes", [1, 5])
def test_diodes_elsewhere_do_not_damp_an_oscillation(diodes):
    """Each change of a diode cuts a step. That must not take anything of a wave in another part of the network."""
    net = qt.Circuit("L-C circuit that rings with an amplitude of 1 A").add_voltage_source("V", "s", "0", 1.0)
    net.add_inductor("L", "s", "a", 1e-3).add_capacitor("C", "a", "0", 1e-3)
    for k in range(diodes):
        net.add_voltage_source(f"V{k}", f"s{k}", "0", qt.sine(10, 190 + 17 * k), r_series=0.1)
        net.add_diode(f"D{k}", f"s{k}", f"b{k}").add_resistor(f"R{k}", f"b{k}", "0", 10)
    run = qt.simulate(net, 1e-4, 0.5)
    assert len(run.events) >= 190 * diodes
    assert np.abs(run.i("L")[run.t > 0.48]).max() == pytest.approx(1, abs=2e-3)


# ---------------------------------------------------------------------------- diodes
def test_diode_states_match_every_combination():
    """Solve random networks with all 2^n diode states and keep the one that fits."""
    rng = np.random.default_rng(7)
    for _ in range(60):
        count, size = int(rng.integers(1, 6)), int(rng.integers(3, 6))
        nodes = [f"n{i}" for i in range(size)] + ["0"]
        net = qt.Circuit("random")
        for i in range(size):
            net.add_resistor(f"g{i}", nodes[i], "0", 10 ** rng.uniform(0, 5))
            a, b = rng.choice(size + 1, 2, replace=False)
            net.add_resistor(f"r{i}", nodes[a], nodes[b], 10 ** rng.uniform(-1, 3))
            net.add_current_source(f"i{i}", nodes[i], "0", 10 * rng.normal())
        for i in range(count):
            a, b = rng.choice(size + 1, 2, replace=False)
            net.add_diode(f"d{i}", nodes[a], nodes[b], on_ohm=10 ** rng.uniform(-4, -1),
                          off_ohm=10 ** rng.uniform(5, 8), forward_v=float(rng.choice([0, 0.7])))
        run = qt.simulate(net, 1e-5, 1e-5)
        fits = []
        for states in itertools.product([False, True], repeat=count):
            m = Stepper(net, 1e-5, ())
            m.on[:] = states
            m._apply_diodes()
            p = m.euler(m.matrix(1e-5), m.zero(), 0.0)
            slack = p.vb[m.diodes] - m.forward_v
            fits.append((np.where(m.on, -slack, slack).max(), states, p.vu))
        fits.sort(key=lambda item: item[0])
        assert fits[0][0] <= 0 and (len(fits) == 1 or fits[1][0] > 0)  # exactly one fits
        np.testing.assert_allclose(run.voltages[1], fits[0][2], atol=1e-9 * np.abs(fits[0][2]).max())
        assert {e.resistor for e in run.events} == {f"d{i}" for i in np.flatnonzero(fits[0][1])}


def test_diode_curve_is_continuous_and_has_the_given_values():
    net = qt.Circuit("curve")
    net.add_voltage_source("V", "a", "0", lambda t: 1000 * t - 1, r_series=0.2)
    net.add_diode("D", "a", "0", on_ohm=0.1, off_ohm=100.0, forward_v=0.5)
    run = qt.simulate(net, 1e-4, 3e-3)
    v = run.v("a")[1:]
    np.testing.assert_allclose(run.i("D")[1:], v / 100 + np.maximum(v - 0.5, 0) / 0.1, atol=1e-12)
    assert [(e.resistor, e.closed) for e in run.events] == [("D", True)]
    assert run.events[0].time_s == pytest.approx((0.5 * 1.002 + 1) * 1e-3, abs=1e-12)


def test_full_bridge_takes_the_absolute_value_and_keeps_the_power_balance():
    net = qt.Circuit("full bridge")
    net.add_voltage_source("V", "x", "0", qt.sine(100, 50))
    for name, anode, cathode in (("D1", "x", "p"), ("D2", "0", "p"), ("D3", "n", "x"), ("D4", "n", "0")):
        net.add_diode(name, anode, cathode, on_ohm=1e-3, off_ohm=1e9)
    net.add_resistor("load", "p", "n", 10.0)
    run = qt.simulate(net, 5e-5, 0.04)
    np.testing.assert_allclose(run.vdiff("p", "n"), np.abs(run.v("x")) / (1 + 2e-4), atol=1e-4)
    losses = sum(run.vdiff(a, b) * run.i(name) for name, a, b in
                 (("D1", "x", "p"), ("D2", "0", "p"), ("D3", "n", "x"), ("D4", "n", "0"), ("load", "p", "n")))
    np.testing.assert_allclose(run.v("x") * run.i("V"), losses, atol=1e-9)
    assert all(e.closed in (True, False) for e in run.events) and len(run.events) >= 14


# -------------------------------------------------------------------- what a control can do
def test_readings_equal_the_stored_results():
    net, seen = mixed_circuit(), []

    def look(now):
        seen.append([now.t, now.step, now.dt, now.v("0"), now.vdiff("b", "d"),
                     *(now.v(node) for node in net.nodes), *(now.i(el.name) for el in net.elements)])

    run = qt.simulate(net, 1e-5, 1e-3, start="pscad", control=look)
    seen = np.array(seen)
    np.testing.assert_allclose(seen[:, 0], run.t)
    np.testing.assert_array_equal(seen[:, 1], np.arange(101))
    assert (seen[:, 2] == 1e-5).all() and not seen[:, 3].any()
    np.testing.assert_allclose(seen[:, 4], run.vdiff("b", "d"), atol=1e-14)
    np.testing.assert_allclose(seen[:, 5:5 + len(net.nodes)], run.voltages, atol=1e-14)
    for column, element in zip(seen[:, 5 + len(net.nodes):].T, net.elements):
        np.testing.assert_allclose(column, run.i(element.name), atol=1e-12, err_msg=element.name)


@pytest.mark.parametrize("name, build", [("V1", mixed_circuit), ("V2", mixed_circuit), ("I1", mixed_circuit)])
def test_a_source_set_by_a_control_equals_the_same_waveform(name, build):
    """The control gives the value of the next sample, so the run must be the one with that waveform."""
    wave = qt.sine(4, 250, 70)
    driven = qt.simulate(build(), 1e-5, 2e-3, control=lambda now: now.source(name, wave(now.t + now.dt)))
    net = build()
    net.elements = [qt.Element(el.name, el.kind, el.n1, el.n2, waveform=wave, r_series=el.r_series)
                    if el.name == name else el for el in net.elements]
    direct = qt.simulate(net, 1e-5, 2e-3)
    np.testing.assert_allclose(driven.voltages, direct.voltages, atol=1e-11)
    np.testing.assert_allclose(driven.i(name), direct.i(name), atol=1e-11)


def test_a_source_keeps_its_value_and_moves_in_a_line_between_samples():
    net = qt.Circuit("held")
    net.add_voltage_source("V", "a", "0", 1.0)
    net.add_switch("S", "a", "b", closed=False)
    net.add_resistor("R", "b", "0", 1.0)
    net.add_capacitor("C", "a", "0", 1e-6)

    def control(now):
        if now.step in (2, 5):
            now.source("V", 3.0 if now.step == 2 else 2.0)

    run = qt.simulate(net, 1e-3, 8e-3, control=control)
    np.testing.assert_allclose(run.v("a"), [0, 1, 1, 3, 3, 3, 2, 2, 2])
    # The capacitor sees the slope of a straight line, also with a change inside the step.
    cut = qt.simulate(net, 1e-3, 8e-3, control=control, events=[qt.SwitchEvent(2.3e-3, "S", True)])
    assert cut.i("C")[3] == pytest.approx(1e-6 * 2 / 1e-3, rel=1e-9)


def test_order_of_changes_at_one_sample():
    net = qt.Circuit("order")
    net.add_voltage_source("V", "a", "0", 10)
    net.add_switch("S", "a", "b", on_ohm=1.0, closed=False)
    net.add_resistor("R", "b", "0", 1.0)
    states = []

    def control(now):
        states.append((now.closed("S"), now.v("b")))
        if now.step == 2:
            now.switch("S", False)  # the event closes it at the same time, the control has the last word
        if now.step == 4:
            now.switch("S", np.True_)
            now.switch("S", False, at=now.t + 0.5 * now.dt)

    run = qt.simulate(net, 1e-3, 6e-3, control=control, events=[qt.SwitchEvent(2e-3, "S", True)])
    assert states[2] == (True, 0.0)  # after the event, with the voltage from just before it
    assert [e.closed for e in run.events] == [True, False]
    np.testing.assert_allclose([e.time_s for e in run.events], [4e-3, 4.5e-3])
    assert not run.v("b").any()  # the pulse lies between two samples


def test_resistance_cancel_and_recorded_signals():
    net = qt.Circuit("signals")
    net.add_voltage_source("V", "a", "0", 10)
    net.add_switch("S", "a", "b", on_ohm=1.0)
    net.add_resistor("R", "b", "0", 1.0)

    @every(2e-3)
    def slow(now):
        now.record("sample", now.step)

    def fast(now):
        if now.step == 1:
            now.resistance("R", 4.0)
            now.resistance("R", 9.0, at=4e-3)
            now.trip("S")  # DC, so no current zero comes
        if now.step == 3:
            now.record("once", 5)
        if now.step == 5:
            now.cancel("S")
            now.switch("S", False, at=6.5e-3)
            now.cancel("S")

    run = qt.simulate(net, 1e-3, 8e-3, control=[slow, fast])
    np.testing.assert_allclose(run.v("b"), [0, 5, 8, 8, 8, 9, 9, 9, 9])
    np.testing.assert_array_equal(run.signals["sample"], [0, 0, 2, 2, 4, 4, 6, 6, 8])
    np.testing.assert_array_equal(run.signals["once"], [np.nan] * 3 + [5] * 6)
    assert run.events == [qt.ResistanceEvent(1e-3, "R", 4.0), qt.ResistanceEvent(4e-3, "R", 9.0)]


def test_a_new_resistance_waits_for_the_switch():
    net = qt.Circuit("wait")
    net.add_voltage_source("V", "a", "0", 10, r_series=1.0)
    net.add_switch("S", "a", "0", on_ohm=1.0, closed=False)
    events = [qt.ResistanceEvent(1e-3, "S", 4.0), qt.SwitchEvent(3e-3, "S", True)]
    run = qt.simulate(net, 1e-3, 5e-3, events=events)
    np.testing.assert_allclose(run.v("a"), [0, 10, 10, 10, 8, 8])
    assert run.events == [qt.SwitchEvent(3e-3, "S", True)]


def test_open_switch_at_the_start_in_every_simulator():
    net = converter.build_circuit()
    assert "open at the start" in net.summary() and "off 1e+06 ohm" in net.summary()
    plain = qt.Circuit("start")
    plain.add_voltage_source("V", "a", "0", 10, r_series=1.0)
    plain.add_switch("S", "a", "0", on_ohm=1.0, closed=False)
    plain.add_capacitor("C", "a", "0", 1e-3)
    fixed = qt.simulate(plain, 1e-4, 2e-3)
    assert not fixed.i("S").any() and fixed.v("a")[-1] > 8
    late = [qt.SwitchEvent(1e-3, "S", True)]
    assert simulate_switched(plain, 1e-4, 2e-3, late).v("a")[-1] < fixed.v("a")[-1]
    first = simulate_switched(plain, 1e-4, 2e-3, late).voltages
    again = simulate_switched(plain, 1e-4, 2e-3, [qt.SwitchEvent(0, "S", False), *late]).voltages
    np.testing.assert_allclose(first, again, atol=1e-13)


# ------------------------------------------------------------------------ controllers
def test_pi_controller_adds_up_and_stops_at_its_limits():
    pi = PI(kp=2, ki=10, low=-1, high=3)
    assert pi(0.5, 0.1) == pytest.approx(2 * 0.5 + 10 * 0.5 * 0.1)
    assert pi(0.5, 0.1) == pytest.approx(2.0)
    for _ in range(20):  # a long time at the upper limit does not wind it up
        assert pi(1.0, 0.1) == 3
    assert pi.integral <= 1.0 + 1e-12
    assert pi(-0.5, 0.1) < 1
    for _ in range(20):
        assert pi(-4.0, 0.1) == -1
    assert pi(0.5, 0.1) > -1
    free = PI(1, 1, start=2)
    assert free(0, 1) == 2 and free(1, 1) == 4


def test_pi_at_the_limit_keeps_what_brings_it_back():
    pi = PI(kp=0, ki=1, high=1, start=5)
    assert pi(-1, 1) == 1 and pi.integral == 4  # the integral may fall
    assert pi(1, 1) == 1 and pi.integral == 4  # but not grow
    for bad in (dict(kp=np.nan, ki=1), dict(kp=1, ki=1, low=1, high=1), dict(kp=1, ki=1, start=np.inf)):
        with pytest.raises(ValueError):
            PI(**bad)


def test_every_needs_a_multiple_of_the_step():
    calls = []

    @every(3e-5)
    def slow(now):
        """Say when."""
        calls.append(now.step)

    qt.simulate(series_rlc(), 1e-5, 1e-4, control=slow)
    assert calls == [0, 3, 6, 9] and slow.__name__ == "slow" and slow.__doc__ == "Say when."
    with pytest.raises(ValueError, match="multiple of the time step"):
        qt.simulate(series_rlc(), 2e-5, 1e-4, control=slow)
    for period in (0, -1, np.nan):
        with pytest.raises(ValueError, match="positive"):
            every(period)


def test_the_example_in_the_module():
    import doctest

    import qtransient.control

    result = doctest.testmod(qtransient.control)
    assert result.failed == 0 and result.attempted > 8


# ---------------------------------------------------------------------------- mistakes
@pytest.mark.parametrize("act, error", [
    (lambda now: now.v("nowhere"), KeyError),
    (lambda now: now.i("nothing"), KeyError),
    (lambda now: now.closed("R1"), None),
    (lambda now: now.closed("L1"), KeyError),
    (lambda now: now.switch("L1", False), ValueError),
    (lambda now: now.switch("R1", 1), TypeError),
    (lambda now: now.switch("R1", False, at=now.t - 1e-6), ValueError),
    (lambda now: now.resistance("R1", 0), ValueError),
    (lambda now: now.trip("C1"), ValueError),
    (lambda now: now.cancel("C1"), ValueError),
    (lambda now: now.source("R1", 1), ValueError),
    (lambda now: now.source("Vs", np.nan), ValueError),
])
def test_mistakes_in_a_control(act, error):
    if error is None:
        qt.simulate(series_rlc(), 1e-5, 5e-5, control=act)
        return
    with pytest.raises(error):
        qt.simulate(series_rlc(), 1e-5, 5e-5, control=lambda now: act(now) if now.step == 2 else None)


def test_mistakes_in_a_call():
    net = series_rlc()
    assert qt.simulate(net, 1e-5, 1e-4, events=None).events == []
    for bad in (5, [nothing, 5]):
        with pytest.raises(TypeError):
            qt.simulate(net, 1e-5, 1e-4, control=bad)
    with pytest.raises(TypeError):
        qt.simulate(net, 1e-5, 1e-4, events=["R1"])
    with pytest.raises(ValueError, match="must name"):
        qt.simulate(net, 1e-5, 1e-4, events=[qt.SwitchEvent(0, "L1", False)])
    for late in (1e-4, 1):
        with pytest.raises(ValueError, match="before t_end"):
            qt.simulate(net, 1e-5, 1e-4, events=[qt.SwitchEvent(late, "R1", False)])
    with pytest.raises(ValueError, match="default solver"):
        qt.simulate(net, 1e-5, 1e-4, qt.HHLSolver(4), events=[qt.SwitchEvent(5e-5, "R1", False)])
    with pytest.raises(ValueError, match="accuracy needs the fixed linear network"):
        qt.simulate(net, 1e-5, 1e-4, control=nothing, accuracy=qt.VoltageTolerance("n2", 1e-3))


def test_a_floating_node_is_named_with_its_time():
    net = qt.Circuit("floating")
    net.add_voltage_source("V", "a", "0", 10)
    net.add_switch("S", "a", "b")
    net.add_resistor("R", "b", "c", 1.0)
    net.add_capacitor("C", "c", "b", 1e-6)
    with pytest.raises(ValueError, match=r"at t = 0\.0015 s node\(s\) \['b', 'c'\]"):
        qt.simulate(net, 1e-3, 5e-3, events=[qt.SwitchEvent(1.5e-3, "S", False)])


def test_a_diode_needs_the_event_loop():
    net = study.half_wave_circuit()
    with pytest.raises(ValueError, match="default solver"):
        qt.simulate(net, 1e-5, 1e-3, qt.HHLSolver(4))
    with pytest.raises(ValueError, match="pscad"):
        qt.simulate(net, 1e-5, 1e-3, start="pscad")
    for call in (lambda: simulate_switched(net, 1e-5, 1e-3, []),
                 lambda: switched_voltage_gain(net, 1e-5, 1e-3, [], "a"),
                 lambda: qt.voltage_gain(net, 1e-5, 1e-3, "a")):
        with pytest.raises(ValueError, match="diodes"):
            call()
    with pytest.raises(ValueError, match="linear"):
        qt.closing_angle_peaks(lambda angle: net, 1e-5, 1e-3, [0.0, 90.0])


@pytest.mark.parametrize("values, error", [
    (dict(on_ohm=0), ValueError), (dict(on_ohm=2, off_ohm=1), ValueError),
    (dict(forward_v=-1), ValueError), (dict(forward_v=np.inf), ValueError),
])
def test_diode_values(values, error):
    with pytest.raises(error):
        qt.Circuit().add_diode("D", "a", "0", **values)


def test_switch_values():
    with pytest.raises(TypeError):
        qt.Circuit().add_switch("S", "a", "0", closed=0)
    with pytest.raises(ValueError):
        qt.Circuit().add_switch("S", "a", "0", on_ohm=0)
    net = qt.Circuit()
    net.add_switch("S", "a", "0")
    with pytest.raises(ValueError):
        net.add_switch("S", "a", "0", closed=False)
    assert "open" not in net.summary()


# ------------------------------------------------------------------------------- method
def decay(z):
    """Share of a capacitor voltage that is left after a step of z time constants with a change."""
    net = qt.Circuit("decay")
    net.add_voltage_source("V", "s", "0", 0.0)
    net.add_resistor("R", "s", "c", 1.0)
    net.add_capacitor("C", "c", "0", 1.0)
    m = Stepper(net, z, ())
    p = m.zero()
    p.vb[m.branch["C"]] = 1.0
    q, turned = m.advance(p, True, 0.0, z)
    assert not turned
    return q.vb[m.branch["C"]]


def test_the_step_after_a_change_is_accurate_and_strongly_damped():
    for z in (0.3, 40.0):  # the formula in docs/control.md
        assert decay(z) == pytest.approx((1 - 3 * z / 8 + z ** 2 / 32) / (1 + z / 8) ** 5, rel=1e-12)
    for z in (0.02, 0.05, 0.3):  # a trapezoidal step leaves z^3 / 12, and two half steps of backward Euler 0.25 z^2
        assert abs(decay(z) - np.exp(-z)) < 0.0092 * z ** 3
    assert abs(decay(100.0)) < 1e-3 and abs(decay(1e6)) < 1e-12


def test_matrices_are_reused():
    net, gates = study.three_phase_inverter()
    gates = [e for e in gates if e.time_s < 2e-3]
    on_grid = [qt.SwitchEvent(round(e.time_s, 6), e.resistor, e.closed) for e in gates]
    run = qt.simulate(net, 1e-6, 2e-3, events=on_grid)
    # Eight switch states with two matrices each: for a full step, and for one that begins with a change.
    assert run.solver["factorizations"] <= 16
    assert run.solver["solves"] < 1.1 * len(run.t)
    between = qt.simulate(net, 1e-6, 2e-3, events=gates)
    assert between.solver["factorizations"] <= 16 + 2 * len({e.time_s for e in gates})


@pytest.mark.parametrize("name, value", [("DENSE_LIMIT", 0), ("CACHE_SIZE", 3), ("CACHE_ENTRIES", 10)])
def test_storage_of_the_matrices_does_not_change_the_run(monkeypatch, name, value):
    """Sparse instead of dense factors, or room for only a few of them."""
    def runs():
        yield converter.simulate(1e-6, end=0.5e-3, step=0.3e-3)
        yield qt.simulate(study.bridge_circuit(), 5e-5, 0.03)
        yield qt.simulate(mixed_circuit(), 1e-5, 2e-3, events=[qt.SwitchEvent(1.0037e-3, "open", True)],
                          control=lambda now: now.source("I2", now.v("b")))

    before = list(runs())
    monkeypatch.setattr(_events, name, value)
    for a, b in zip(before, runs()):
        largest = max(np.abs(i).max() for i in a.currents.values())
        np.testing.assert_allclose(a.voltages, b.voltages, atol=1e-8 * np.abs(a.voltages).max())
        for element in a.currents:
            np.testing.assert_allclose(a.i(element), b.i(element), atol=1e-7 * largest, err_msg=element)
        assert [(e.resistor, e.closed) for e in a.events] == [(e.resistor, e.closed) for e in b.events]


def test_exact_matrix_of_a_switched_circuit():
    """Two capacitors joined by a switch between samples, against the matrix exponential."""
    net = qt.Circuit("charge")
    net.add_voltage_source("V", "s", "0", 1.0, r_series=2.0)
    net.add_capacitor("C1", "s", "0", 1e-3)
    net.add_switch("S", "s", "b", on_ohm=1.0, closed=False)
    net.add_capacitor("C2", "b", "0", 2e-3)
    net.add_resistor("R", "b", "0", 50.0)
    at, dt = 1.23456e-3, 1e-5
    run = qt.simulate(net, dt, 5e-3, start="pscad", events=[qt.SwitchEvent(at, "S", True)])
    a = np.array([[-(0.5 + 1.0) / 1e-3, 1.0 / 1e-3, 0.5 / 1e-3], [1.0 / 2e-3, -(1.0 + 0.02) / 2e-3, 0], [0, 0, 0]])
    k = int(np.flatnonzero(run.t < at)[-1])
    x = np.array([1 + (run.v("s")[k] - 1) * np.exp(-(at - run.t[k]) / 2e-3), 0.0, 1.0])
    later = run.t > at
    exact = expm((run.t[later] - at)[:, None, None] * a) @ x
    np.testing.assert_allclose(run.v("s")[later], exact[:, 0], atol=2e-6)
    np.testing.assert_allclose(run.v("b")[later], exact[:, 1], atol=2e-6)


# ------------------------------------------------------------------- archived results
def test_recorded_results_match_the_script():
    with (ROOT / "benchmarks/control.csv").open(encoding="utf-8") as stream:
        recorded = list(csv.DictReader(stream))
    assert len(recorded) == 4 * 5 + 3 + 3 * 4 + 4 * 2
    chosen = {"fault": (study.fault_case, 10e-6), "half wave": (study.half_wave_case, 10e-6),
              "breaker": (study.breaker_case, 10e-6), "planned opening": (study.recovery_case, 4e-6)}
    for name, (case, dt) in chosen.items():
        ours = case(dt)
        theirs = [r for r in recorded if r["case"] == name and float(r["dt_s"]) == pytest.approx(dt)]
        assert len(ours) == len(theirs)
        for a, b in zip(ours, theirs):
            assert a["quantity"] == b["quantity"] and a["changes"] == int(b["changes"])
            assert a["max_error"] == pytest.approx(float(b["max_error"]), rel=0.02, abs=1e-10)


def test_live_ngspice_rectifier(tmp_path):
    exe = shutil.which(study.CONSOLE)
    if exe is None:
        pytest.skip("optional ngspice console executable unavailable")
    subprocess.run([sys.executable, str(ROOT / "examples/validate_control.py"), "--ngspice", exe,
                    "--out", str(tmp_path)], check=True, timeout=300)
    assert (tmp_path / "rectifier.cir").is_file()
    with (tmp_path / "control.csv").open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["case"] == "rectifier"]
    assert len(rows) == 8 and all(float(r["max_error"]) < 1e-4 * float(r["peak"]) for r in rows[2:])
