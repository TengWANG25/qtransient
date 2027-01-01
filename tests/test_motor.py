"""Induction motors against their windings, their equivalent circuit, closed forms and PSCAD."""

import csv
import importlib
from math import pi, sqrt, tan
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W = 2 * pi * 60
ABC = ("a", "b", "c")
TURN = np.exp(2j * pi / 3 * np.arange(3))


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations for the windings."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("validate_motor")


def arguments(data, **options):
    """What Circuit.add_induction_motor needs, from the data of the script."""
    return {**dict(rated_va=data["va"], rated_v=data["volts"], frequency_hz=60, poles=data["poles"],
                   stator_r_pu=data["stator"][0], stator_x_pu=data["stator"][1], magnetizing_x_pu=data["core"],
                   rotor_r_pu=data["rotor"][0], rotor_x_pu=data["rotor"][1], second_cage_pu=data["second"],
                   inertia_s=data["h"]), **options}


def grid(data, pu=1.0, nodes=ABC, order=(0, -120, 120), ohm=0.01, reactance=0.05):
    """Three sources behind resistance and inductance. Their voltage rises within 20 ms."""
    net, base = qt.Circuit("motor"), data["volts"] ** 2 / data["va"]
    for node, angle in zip(nodes, order):
        wave = qt.sine(pu * data["volts"] * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{node}", f"s{node}", "0", lambda t, wave=wave: min(t / 20e-3, 1) * wave(t),
                               r_series=ohm * base)
        net.add_inductor(f"L{node}", f"s{node}", node, reactance * base / W)
    return net


def phasor(run, waves, cycle):
    """Peak value and angle at 60 Hz of the positive sequence over the last cycle."""
    t = run.t[-cycle:]
    return 2 / 3 * np.mean((TURN @ np.array([wave[-cycle:] for wave in waves])) * np.exp(-1j * W * t))


# ------------------------------------------------------------------- against exact solutions
@pytest.mark.parametrize("motor, speed", [("SMALL", 0.95), ("SMALL", 0.4), ("SMALL", -0.5), ("MEDIUM", 0.98),
                                          ("MEDIUM", 1.02), ("LARGE", 0.99), ("LARGE", 0.6)])
def test_steady_state_is_that_of_the_equivalent_circuit(study, motor, speed):
    """Current, torque and power at a constant speed, as a motor, a generator and a brake."""
    data = getattr(study, motor)
    plant = study.Plant(**data, end=1, size=(study.ON,) * 3, load=[(0.0, 0.0)], grid_va=1e9, x_over_r=5)
    dt, cycle = 1 / 60 / 100, 100
    net = grid(data, ohm=0.05).add_induction_motor("M", ABC, **arguments(data, running=speed, hold_s=9.0))
    run = qt.simulate(net, dt, 1.4 if motor == "LARGE" else 0.6)
    np.testing.assert_allclose(run.signals["M.rpm"], speed * 1800)
    volts = phasor(run, [run.v(x) for x in ABC], cycle) / plant.volts
    amps = phasor(run, [run.i(f"M.{x}") for x in ABC], cycle) / plant.amps
    seen = tan(W * dt / 2) / (W * dt / 2)  # share of 60 Hz that the trapezoidal rule sees. It matters at a small slip
    exact, share = plant.phasors(speed / seen, abs(volts)), 6e-4
    assert amps * abs(volts) / volts == pytest.approx(exact["amps"], abs=share * abs(exact["amps"]))
    nm = data["va"] * data["poles"] / 2 / W
    assert run.signals["M.torque"][-cycle:].mean() == pytest.approx(exact["torque"] * nm, rel=2 * share)
    power = run.signals["M.p"][-cycle:].mean() + 1j * run.signals["M.q"][-cycle:].mean()
    assert power == pytest.approx(exact["power"] * data["va"], abs=2 * share * abs(exact["power"]) * data["va"])


def test_second_order_against_the_windings(study):
    """Start, sag of two phases and a falling load with one and two cages, held and free."""
    on = study.straight((0, 0), (10e-3, 1))
    sag = study.straight((0, 0), (10e-3, 1), (50e-3, 1), (52e-3, 0.3), (70e-3, 0.3), (72e-3, 1))
    pump = [(0.0, lambda speed: 0.8 * speed ** 2)]
    plants = [
        study.Plant(**study.SMALL, end=0.1, size=(on, sag, sag), load=pump, grid_va=1e6, x_over_r=5),
        study.Plant(**study.MEDIUM, end=0.1, size=(on, sag, on), load=pump, grid_va=10e6, x_over_r=10, speed=True,
                    until=30e-3),
        study.Plant(**study.LARGE, end=0.1, size=(on, on, sag), load=[(0.0, -0.8), (60e-3, 0.5)], grid_va=15e6,
                    x_over_r=10, speed=True, until=20e-3),
    ]
    times = 100e-6 * np.arange(1, 1001)
    for plant in plants:
        exact, errors = plant.solve(times), []
        for dt in (100e-6, 50e-6):
            ours = study.found(plant.run(dt), times)
            errors.append({key: np.abs(ours[key] - exact[key]).max() / np.abs(exact[key]).max() for key in exact})
        for key, coarse in errors[0].items():
            assert coarse < 6e-3 and errors[1][key] < coarse / 3.7, key


def test_recorded_results(study):
    """The table holds every case, step and quantity, and the errors shrink with the square of the step."""
    with (EXAMPLES.parent / "benchmarks" / "motor.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (len(study.CASES) * len(study.QUANTITIES) + len(study.BRIDGES)) * len(study.STEPS)
    for case in study.BRIDGES:
        errors = [float(r["max_error"]) / float(r["peak"]) for r in rows if r["case"] == case]
        assert errors == sorted(errors, reverse=True) and errors[0] < 2e-3 and errors[-1] < errors[0] / 90
    for k in range(len(study.QUANTITIES)):
        for case in study.CASES:
            table = [r for r in rows if r["case"] == case][k::len(study.QUANTITIES)]
            steps, errors = (np.array([float(r[key]) for r in table]) for key in ("dt_s", "max_error"))
            assert tuple(steps) == study.STEPS and errors[0] < 1e-3 * float(table[0]["peak"])
            np.testing.assert_allclose(errors / errors[0], (steps / steps[0]) ** 2, rtol=0.15)


@pytest.mark.parametrize("bridges, share", [(1, 2e-4), (5, 2e-3)])
def test_diode_bridges_do_not_change_a_motor_at_ideal_sources(study, bridges, share):
    """Every change of a diode cuts a step. That must not take anything of the flux of the motor."""
    run, power, exact = study.beside_bridges(bridges, 50e-6)
    assert len(run.events) > 280 * bridges
    assert power == pytest.approx(exact, rel=share)


def test_the_same_motor_as_a_model_of_a_user():
    """The class of examples/validate_models.py has other states and units. A fault begins and ends between samples."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        models = importlib.import_module("validate_models")
        example = importlib.import_module("motor_start")
    runs = []
    for own in (True, False):
        net = qt.Circuit("motor")
        for phase, angle in zip(ABC, (0, -120, 120)):
            net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(460 * sqrt(2 / 3), 60, angle), r_series=0.02)
            net.add_inductor(f"L{phase}", f"s{phase}", phase, 0.1 / W).add_resistor(f"R{phase}", phase, "0", 5.0)
        net.add_switch("fault", "a", "0", on_ohm=0.05, closed=False)
        if own:
            net.add_model("M", ABC, models.InductionMotor(**models.MOTOR, load=models.pump))
        else:
            net.add_induction_motor("M", ABC, **example.MOTOR, load_pu=example.pump)
        events = [qt.SwitchEvent(20.0456e-3, "fault", True), qt.SwitchEvent(42.5321e-3, "fault", False)]
        runs.append(qt.simulate(net, 50e-6, 60e-3, events=events))
    theirs, ours = runs
    for phase in ABC:  # the small rest comes from the resistors to ground inside of the element
        np.testing.assert_allclose(ours.i(f"M.{phase}"), theirs.i(f"M.{phase}"), rtol=1e-5, atol=2e-5)
        np.testing.assert_allclose(ours.v(phase), theirs.v(phase), rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(ours.signals["M.torque"], theirs.signals["M.torque"], atol=5e-5)
    np.testing.assert_allclose(ours.signals["M.rpm"], theirs.signals["M.rpm"], atol=2e-5)
    assert {"M.stator_alpha", "M.speed"} < set(theirs.signals)
    assert set(ours.signals) == {f"M.{x}" for x in ("rpm", "load", "torque", "p", "q")}


@pytest.mark.parametrize("motor", ["SMALL", "LARGE"])
def test_voltage_of_a_motor_that_is_cut_off(study, motor):
    """The breaker opens at current zeros. Then the flux of the rotor decays and turns with the shaft."""
    data, speed, dt = getattr(study, motor), 0.97, 50e-6
    net = grid(data, nodes=[f"grid {x}" for x in ABC])
    for x in ABC:
        net.add_switch(f"breaker {x}", f"grid {x}", x)
    net.add_induction_motor("M", ABC, **arguments(data, running=speed, hold_s=1.0))

    def control(now):
        if now.step == round(0.1 / dt):
            for x in ABC:
                now.trip(f"breaker {x}")

    run = qt.simulate(net, dt, 0.4, control=control)
    assert len(run.events) == 3 and max(event.time_s for event in run.events) < 0.112
    # Rotor alone: d(flux)/dt = -w0 r x^-1 flux. After a while only its slowest part is left
    core, (r, x), second = data["core"], data["rotor"], data["second"]
    ohms, reactances = np.array([[r]]), np.array([[core + x]])
    if second:
        ohms, reactances = np.diag([r, second[0]]), core + x + np.diag([0, second[1]])
    rate = min(np.linalg.eigvals(W * ohms @ np.linalg.inv(reactances)).real)
    late = run.t > 0.2
    volts = np.log(2 / 3 * (TURN @ np.array([run.v(x)[late] for x in ABC])))
    volts = volts.real + 1j * np.unwrap(volts.imag)
    slope = (volts[-1] - volts[0]) / (run.t[late][-1] - run.t[late][0])
    assert slope.real == pytest.approx(-rate, rel=2e-3) and slope.imag == pytest.approx(speed * W, rel=1e-4)
    # The voltage stays a smooth sine, so nothing alternates from sample to sample
    assert np.abs(np.diff(run.v("a")[late], 2)).max() < 1.1 * (speed * W * dt) ** 2 * np.abs(run.v("a")[late]).max()


@pytest.mark.parametrize("motor", ["SMALL", "MEDIUM"])
def test_leakage_can_move_to_the_stator(study, motor):
    """With other turns of the rotor the same motor has no leakage there. Nothing changes at its terminals."""
    data = getattr(study, motor)
    core, (r, x), second = data["core"], data["rotor"], data["second"]
    turns = core / (core + x)
    moved = {**data, "core": turns * core, "rotor": (turns ** 2 * r, 0.0),
             "stator": (data["stator"][0], data["stator"][1] + core - turns * core),
             "second": second and tuple(turns ** 2 * value for value in second)}
    one, two = (qt.simulate(grid(data).add_induction_motor("M", ABC, **arguments(each, load_pu=0.5)), 50e-6, 50e-3)
                for each in (data, moved))
    np.testing.assert_allclose(two.i("M.a"), one.i("M.a"), atol=1e-7)
    for name in ("M.torque", "M.rpm"):
        np.testing.assert_allclose(two.signals[name], one.signals[name], atol=1e-7 * one.signals[name].max())


def test_a_second_cage_without_current_changes_nothing(study):
    one, two = (qt.simulate(grid(study.SMALL).add_induction_motor(
        "M", ABC, **arguments(study.SMALL, second_cage_pu=second)), 50e-6, 50e-3) for second in (None, (1e7, 0.1)))
    np.testing.assert_allclose(two.i("M.a"), one.i("M.a"), atol=1e-4)
    np.testing.assert_allclose(two.signals["M.torque"], one.signals["M.torque"], atol=1e-3)


# ------------------------------------------------------------------------------- the load
def test_without_voltage_a_load_stops_the_motor_but_does_not_turn_it(study):
    data = study.SMALL
    net = grid(data, pu=0).add_induction_motor("M", ABC, **arguments(data, load_pu=0.7))
    assert not qt.simulate(net, 1e-4, 50e-3).signals["M.rpm"].any()

    net = grid(data, pu=0).add_induction_motor("M", ABC, **arguments(data, load_pu=0.7, inertia_s=0.1, running=0.5,
                                                                     hold_s=20e-3))
    run = qt.simulate(net, 1e-4, 0.3)
    speed, stop = run.signals["M.rpm"] / 1800, 20e-3 + 0.5 * 0.2 / 0.7
    turning = run.t < stop - 5e-3
    np.testing.assert_allclose(speed[turning], 0.5 - np.maximum(run.t[turning] - 20e-3, 0) * 0.7 / 0.2, atol=1e-9)
    assert (speed >= 0).all() and speed[run.t > stop + 5e-3].max() < 1e-6


def test_a_load_above_the_starting_torque_stalls_the_motor(study):
    data, nm = study.SMALL, study.SMALL["va"] / (W / 2)
    net = grid(data).add_induction_motor("M", ABC, **arguments(data, load_pu=2.5))
    run = qt.simulate(net, 1e-4, 0.5)
    assert -1e-12 <= run.signals["M.rpm"].min() and run.signals["M.rpm"][-1] < 0.002 * 1800
    plant = study.Plant(**data, end=1, size=(study.ON,) * 3, load=[(0.0, 0.0)], grid_va=1e9, x_over_r=5)
    volts = abs(phasor(run, [run.v(x) for x in ABC], 500)) / plant.volts
    assert run.signals["M.torque"][-500:].mean() == pytest.approx(plant.phasors(0.0, volts)["torque"] * nm, rel=2e-3)


def test_the_load_sees_time_and_speed(study):
    seen = []

    def load(t, speed):
        seen.append((t, speed))
        return 0.3 if t > 30.05e-3 else 0.0

    net = grid(study.SMALL).add_induction_motor("M", ABC, **arguments(study.SMALL, load_pu=load))
    run = qt.simulate(net, 1e-4, 50e-3)
    times, speeds = np.array(seen).T
    assert 0 <= times.min() and times.max() == pytest.approx(50e-3)
    assert -0.02 < speeds.min() and speeds.max() < 1.02 * run.signals["M.rpm"].max() / 1800
    nm = study.SMALL["va"] / (W / 2)
    np.testing.assert_allclose(run.signals["M.load"], np.where(run.t > 30.05e-3, 0.3 * nm, 0.0), atol=1e-9)


def test_a_control_changes_the_load_and_trips_the_motor(study):
    """The load doubles at 100 ms. A relay sees the higher power and opens the breaker, and the shaft slows down."""
    data = study.SMALL
    net = grid(data, nodes=[f"grid {x}" for x in ABC])
    for x in ABC:
        net.add_switch(f"breaker {x}", f"grid {x}", x)
    net.add_induction_motor("M", ABC, **arguments(data, load_pu=0.8, running=True, hold_s=50e-3))

    def control(now):
        if now.step == 2000:
            now.set("M.load_pu", 1.6)
        if now.t > 0.1 and now.signal("M.p") > 1.2 * data["va"]:
            for x in ABC:
                now.trip(f"breaker {x}")

    for run in (qt.simulate(net, 50e-6, 0.3, control=control) for _ in range(2)):  # the second run starts alike
        load, speed = run.signals["M.load"] / data["va"] * W / 2, run.signals["M.rpm"] / 1800
        np.testing.assert_allclose(load, np.where(run.t > 0.1 + 1e-9, 1.6, 0.8))
        assert speed[0] == speed[999] != speed[1005]
        assert len(run.events) == 3 and 0.11 < min(event.time_s for event in run.events) < 0.2
        off = run.t > max(event.time_s for event in run.events) + 1e-3
        np.testing.assert_allclose(np.diff(speed[off]) / 50e-6, -1.6 / 2 / data["h"], rtol=1e-6)
        assert abs(run.i("M.a")[off]).max() < 1e-3


def test_phases_in_the_other_order_turn_it_backwards(study):
    data = study.SMALL
    there, back = (qt.simulate(grid(data, order=order).add_induction_motor(
        "M", ABC, **arguments(data, inertia_s=0.05)), 1e-4, 0.3) for order in ((0, -120, 120), (0, 120, -120)))
    np.testing.assert_allclose(back.signals["M.rpm"], -there.signals["M.rpm"], atol=1e-5)
    np.testing.assert_allclose(back.signals["M.p"], there.signals["M.p"], atol=1e-2)
    assert there.signals["M.rpm"][-1] == pytest.approx(1800, abs=2)


@pytest.mark.parametrize("motor", ["SMALL", "MEDIUM", "LARGE"])
@pytest.mark.parametrize("load", [0.0, 0.8, -0.6, lambda t, speed: 0.7 * speed ** 2])
def test_a_running_motor_starts_close_to_its_steady_state(study, motor, load):
    """It has the speed that its equivalent circuit gives at rated voltage. Free after 100 ms, it hardly changes it."""
    data = getattr(study, motor)
    plant = study.Plant(**data, end=1, size=(study.ON,) * 3, grid_va=1e9, x_over_r=5, speed=True,
                        load=[(0.0, (lambda speed: load(0, speed)) if callable(load) else load)])
    net = grid(data, ohm=1e-4, reactance=1e-3).add_induction_motor(
        "M", ABC, **arguments(data, load_pu=load, running=True))
    run = qt.simulate(net, 1e-4, 0.3)
    speed, torque = run.signals["M.rpm"] / 1800, run.signals["M.torque"] / data["va"] * W / 2
    np.testing.assert_allclose(speed[:1000], plant.speed, rtol=1e-9)
    assert (speed[1005:] != speed[0]).all()
    np.testing.assert_allclose(speed, plant.speed, atol=2e-3)
    assert torque[-500:].mean() == pytest.approx(load(0, plant.speed) if callable(load) else load, abs=0.03)


def test_a_given_speed_keeps_the_real_equations(study):
    """Only running=True lets the flux settle faster while the speed is held."""
    fast, real = (qt.simulate(grid(study.LARGE).add_induction_motor(
        "M", ABC, **arguments(study.LARGE, load_pu=0.8, running=running)), 1e-4, 0.1)
        for running in (True, study.Plant(**study.LARGE, end=1, size=(study.ON,) * 3, load=[(0.0, 0.8)], grid_va=1e9,
                                          x_over_r=5, speed=True).speed))
    np.testing.assert_allclose(real.signals["M.rpm"], fast.signals["M.rpm"], rtol=1e-9)
    nm = study.LARGE["va"] / (W / 2)
    assert fast.signals["M.torque"][-167:].mean() == pytest.approx(0.8 * nm, rel=0.1)
    assert real.signals["M.torque"][-167:].mean() < 0.55 * nm


# ------------------------------------------------------------------------------ what users see
def test_results_and_summary(study):
    net = grid(study.MEDIUM).add_induction_motor("M", ABC, **arguments(study.MEDIUM, load_pu=0.5))
    run = qt.simulate(net, 50e-6, 20e-3)
    assert {"M.a", "M.b", "M.c", "La"} <= set(run.currents) and not [name for name in run.currents if ":" in name]
    np.testing.assert_allclose(run.i("M.a") + run.i("M.b") + run.i("M.c"), 0, atol=1e-9)
    np.testing.assert_allclose(run.signals["M.p"], sum(run.v(x) * run.i(f"M.{x}") for x in ABC), atol=1e-3)
    assert "induction motor, 450000 VA, 4160 V, 4 poles" in net.summary() and "7 elements" in net.summary()
    with pytest.raises(ValueError, match="'M.rpm' is a signal of 'M' already"):
        qt.simulate(net, 50e-6, 1e-3, control=lambda now: now.record("M.rpm", 1.0))
    with pytest.raises(KeyError, match="Set-points of this circuit: M.load_pu"):
        qt.simulate(net, 50e-6, 1e-3, control=lambda now: now.set("M.rpm", 1.0))
    with pytest.raises(ValueError, match="a generator or a user-defined model needs qtransient.simulate"):
        qt.voltage_gain(net, 50e-6, 1e-3, "a")


def test_a_quantum_solver_solves_one_system_per_step(study):
    """The motor stays out of the nodal matrix, so its speed does not change it."""
    net = grid(study.SMALL).add_induction_motor("M", ABC, **arguments(study.SMALL, load_pu=0.5))
    exact = qt.simulate(net, 50e-6, 20e-3)
    for count, error in ((0, 5e-3), (2, 1e-7)):
        solver = qt.DiagonalScaling(qt.HHLSolver(clock_qubits=8, refine_iters=count))
        run = qt.simulate(net, 50e-6, 20e-3, solver=solver)
        assert run.solver["quantum_calls"] == (400 + 3) * (count + 1)
        assert abs(run.i("M.a") - exact.i("M.a")).max() < error * abs(exact.i("M.a")).max()
        assert abs(run.signals["M.rpm"] - exact.signals["M.rpm"]).max() < error * exact.signals["M.rpm"].max()


def test_a_grounded_phase_changes_nothing_for_the_motor(study):
    """The star point is free, so only the voltages between the phases count."""
    data, runs = study.SMALL, []
    peak = data["volts"] * sqrt(2)
    for grounded in (False, True):
        net = qt.Circuit("motor")
        if grounded:  # two sources between the phases, and phase b is grounded
            for node, angle in (("a", 30), ("c", 90)):
                net.add_voltage_source(f"V{node}", f"s{node}", "0", qt.sine(peak, 60, angle), r_series=1e-3)
                net.add_resistor(f"R{node}", f"s{node}", node, 1e-3)
        else:
            for node, angle in zip(ABC, (0, -120, 120)):
                net.add_voltage_source(f"V{node}", f"s{node}", "0", qt.sine(peak / sqrt(3), 60, angle), r_series=1e-9)
                net.add_resistor(f"R{node}", f"s{node}", node, 1e-9)
        net.add_induction_motor("M", ["a", "0" if grounded else "b", "c"], **arguments(data, load_pu=0.5))
        runs.append(qt.simulate(net, 50e-6, 40e-3))
    free, tied = runs
    size = abs(free.i("M.a")).max()
    for x in ABC:
        np.testing.assert_allclose(tied.i(f"M.{x}"), free.i(f"M.{x}"), atol=5e-3 * size)
    np.testing.assert_allclose(tied.i("M.a") + tied.i("M.b") + tied.i("M.c"), 0, atol=1e-9 * size)


def test_a_motor_on_ideal_sources():
    net = qt.Circuit("motor")
    for x, angle in zip(ABC, (0, -120, 120)):
        net.add_voltage_source(f"V{x}", x, "0", qt.sine(375, 60, angle))
    net.add_induction_motor("M", ABC, rated_va=37.3e3, rated_v=460, frequency_hz=60, poles=4, stator_r_pu=0.015,
                            stator_x_pu=0.05, magnetizing_x_pu=2.3, rotor_r_pu=0.04, rotor_x_pu=0.05, inertia_s=0.8)
    with pytest.raises(ValueError, match="Give the sources a series resistance r_series"):
        qt.simulate(net, 50e-6, 1e-3)


@pytest.mark.parametrize("change, message", [
    (dict(rated_va=0), "rated_va must be finite and positive"),
    (dict(rated_v=float("nan")), "rated_v must be finite and positive"),
    (dict(frequency_hz=-60), "frequency_hz must be finite and positive"),
    (dict(poles=3), "poles must be an even number"),
    (dict(poles=0), "poles must be an even number"),
    (dict(poles=True), "poles must be an even number"),
    (dict(stator_r_pu=-0.1), "stator_r_pu must be finite and not negative"),
    (dict(stator_x_pu=0, rotor_x_pu=0), "stator_x_pu and rotor_x_pu must not both be zero"),
    (dict(magnetizing_x_pu=0), "magnetizing_x_pu must be finite and positive"),
    (dict(rotor_r_pu=0), "rotor_r_pu must be finite and positive"),
    (dict(rotor_x_pu=-0.1), "rotor_x_pu must be finite and not negative"),
    (dict(second_cage_pu=0.1), "second_cage_pu needs a resistance and a reactance"),
    (dict(second_cage_pu=(0.0, 0.1)), "the resistance of the second cage must be finite and positive"),
    (dict(second_cage_pu=(0.1, 0.0)), "the reactance of the second cage must be finite and positive"),
    (dict(inertia_s=0), "inertia_s must be finite and positive"),
    (dict(load_pu=float("inf")), "load_pu must be a finite number or a function"),
    (dict(hold_s=-1), "hold_s must be finite and not negative"),
    (dict(running=float("nan")), "running must be True, False or a finite speed"),
    (dict(running=True, load_pu=6.0), "cannot carry this load. Its largest torque is 3.95 per unit"),
    (dict(nodes=("a", "b")), "three different nodes"),
    (dict(nodes=("a", "b", "b")), "three different nodes"),
    (dict(nodes=("a", "0", "gnd")), "three different nodes"),
    (dict(nodes=("a", "b", 3)), "three different nodes"),
    (dict(name=""), "non-empty string"),
    (dict(name="R"), "duplicate element name 'R'"),
])
def test_wrong_motors(study, change, message):
    net = qt.Circuit("x").add_resistor("R", "a", "0", 1.0)
    with pytest.raises(ValueError, match=message):
        net.add_induction_motor(**{**dict(name="M", nodes=ABC), **arguments(study.SMALL), **change})
    assert net.nodes == ["a"] and len(net.elements) == 1


# ------------------------------------------------------------------------------ against PSCAD
@pytest.fixture(scope="module")
def against_pscad(study):
    """The script that compares the package and the archived PSCAD output with the exact solution."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        patch.syspath_prepend(str(EXAMPLES / "pscad"))
        script = importlib.import_module("compare_motor_with_pscad")
        patch.setattr(script, "STEPS_US", (50.0,))  # the script itself runs all four
        yield script


@pytest.mark.parametrize("case", ["start", "sag"])
def test_pscad_approaches_the_same_solution(against_pscad, case):
    """PSCAD's machines see the voltage of the step before, so the error is proportional to the step."""
    with (EXAMPLES / "pscad" / "pscad_motor_summary.csv").open(encoding="utf-8", newline="") as stream:
        recorded = [r for r in csv.DictReader(stream) if r["case"] == case]
    assert len(recorded) == 16
    now = against_pscad.compare(case, dict(against_pscad.CASES)[case])
    assert len(now) == 4
    for (_, step, quantity, unit, pscad, ours, peak), first in zip(now, recorded):
        assert (step, quantity, unit) == (first["step_us"], first["quantity"], first["unit"])
        assert pscad == pytest.approx(float(first["pscad_error"]), rel=1e-3)
        assert ours == pytest.approx(float(first["qtransient_error"]), rel=1e-2)
        assert pscad < 0.015 * peak and ours < 1e-3 * peak
        errors = {float(r["step_us"]): float(r["pscad_error"]) for r in recorded if r["quantity"] == quantity}
        for finer in (20.0, 10.0, 5.0):
            assert errors[finer] == pytest.approx(errors[50.0] * finer / 50, rel=0.1)
