"""Single-phase motors against their windings, revolving fields, closed forms and published behavior."""

import csv
import importlib
import inspect
from math import pi, sqrt, tan
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W = 2 * pi * 60


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations for the windings."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("validate_single_phase_motor")


@pytest.fixture(scope="module")
def neighborhood():
    """The example with 1,260 air conditioners."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("delayed_voltage_recovery")


def arguments(data, **options):
    """What Circuit.add_single_phase_motor needs, from the data of the script."""
    return {**dict(rated_va=data["va"], rated_v=data["volts"], frequency_hz=60, main_r_pu=data["main"][0],
                   main_x_pu=data["main"][1], auxiliary_r_pu=data["auxiliary"][0], auxiliary_x_pu=data["auxiliary"][1],
                   turns=data["turns"], magnetizing_x_pu=data["core"], rotor_r_pu=data["rotor"][0],
                   rotor_x_pu=data["rotor"][1], capacitor_x_pu=data["capacitor"], inertia_s=data["h"]), **options}


def grid(data, node="a", pu=1.0, ohm=1e-3, reactance=2e-3):
    """Source behind resistance and inductance, in per unit of one motor. Its voltage rises within 20 ms."""
    base, wave = data["volts"] ** 2 / data["va"], qt.sine(pu * data["volts"] * sqrt(2), 60)
    net = qt.Circuit("single-phase motor")
    net.add_voltage_source("V", "s", "0", lambda t: min(t / 20e-3, 1) * wave(t), r_series=ohm * base)
    return net.add_inductor("L", "s", node, reactance * base / W)


def phasor(run, wave, cycle):
    """RMS value and angle at 60 Hz over the last cycle."""
    return sqrt(2) * np.mean(wave[-cycle:] * np.exp(-1j * W * run.t[-cycle:]))


# ------------------------------------------------------------------- against exact solutions
@pytest.mark.parametrize("motor, speed", [("TYPICAL", 0.0), ("TYPICAL", 0.5), ("TYPICAL", 0.97), ("TYPICAL", 1.03),
                                          ("TYPICAL", -0.4), ("COMPRESSOR", 0.0), ("COMPRESSOR", 0.98)])
def test_steady_state_is_that_of_two_revolving_fields(study, motor, speed):
    """Currents, voltage, torque and power at a constant speed, as a motor, a generator and a brake."""
    data, cycle = getattr(study, motor), 200
    plant = study.Plant(**data, end=1, size=study.straight((0, 1)), grid_va=1e6, x_over_r=1)
    turning = dict(running=speed, hold_s=9.0) if speed else dict(inertia_s=1e9)
    net = grid(data, ohm=0.01, reactance=0.01).add_single_phase_motor("M", ["a", "0"], **arguments(data, **turning))
    run = qt.simulate(net, 1 / 60 / cycle, 0.5)
    np.testing.assert_allclose(run.signals["M.rpm"], speed * 3600, atol=1e-3)
    seen = tan(W * run.t[1] / 2) / (W * run.t[1] / 2)  # share of 60 Hz that the trapezoidal rule sees
    volts = phasor(run, run.v("a"), cycle) / data["volts"]
    exact, amps, share = plant.phasors(speed / seen, volts), data["va"] / data["volts"], 5e-4
    for name in ("main", "auxiliary"):
        assert phasor(run, run.signals[f"M.{name}"], cycle) == pytest.approx(
            exact[name] * amps, abs=share * abs(exact[name]) * amps)
    assert run.signals["M.v"][-1] == pytest.approx(abs(volts) * data["volts"], rel=1e-5)
    power = (volts * (exact["main"] + exact["auxiliary"]).conjugate()) * data["va"]
    assert complex(run.signals["M.p"][-1], run.signals["M.q"][-1]) == pytest.approx(power, abs=2 * share * abs(power))
    torque = run.signals["M.torque"][-cycle:].mean() * W / data["va"]
    assert torque == pytest.approx(abs(volts) ** 2 * plant.phasors(speed / seen)["torque"],
                                   abs=2 * share * abs(exact["main"]) ** 2 * data["main"][0] + 2e-4)


def test_second_order_against_the_windings(study):
    """A start, and a sag with a pulsating load while motors are disconnected, both held and free."""
    on = study.straight((0, 0), (10e-3, 1))
    plants = [
        study.Plant(**study.TYPICAL, end=0.12, size=on, steady=0.4, grid_va=50e3, x_over_r=0.5),
        study.Plant(**study.COMPRESSOR, **study.LOAD, end=0.12, size=study.sag(50e-3, 90e-3, 0.5), grid_va=200e3,
                    x_over_r=1.0, speed=True, until=30e-3, units=study.straight((0, 5), (60e-3, 5), (80e-3, 1.5))),
    ]
    times = 100e-6 * np.arange(1, 1201)
    for plant in plants:
        exact, errors = plant.solve(times), []
        for dt in (100e-6, 50e-6):
            ours = study.found(plant.run(dt), times)
            errors.append({key: np.abs(ours[key] - exact[key]).max() / np.abs(exact[key]).max() for key in exact})
        for key, coarse in errors[0].items():  # the load has kinks at some angles, so the ratio is not exactly 4
            assert coarse < 1e-2 and errors[1][key] < coarse / 3, key


def test_recorded_results(study):
    """The table holds every case, step and quantity, and the errors shrink with the square of the step."""
    with (EXAMPLES.parent / "benchmarks" / "single_phase_motor.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(study.CASES) * len(study.STEPS) * len(study.QUANTITIES)
    for k in range(len(study.QUANTITIES)):
        for case in study.CASES:
            table = [r for r in rows if r["case"] == case][k::len(study.QUANTITIES)]
            steps, errors = (np.array([float(r[key]) for r in table]) for key in ("dt_s", "max_error"))
            assert tuple(steps) == study.STEPS and errors[0] < 5e-3 * float(table[0]["peak"])
            np.testing.assert_allclose(errors / errors[0], (steps / steps[0]) ** 2, rtol=0.25)


def test_the_instant_of_a_sag_decides(study):
    """As published for this motor, the same sag stalls it or not. Here it does from a zero but not from a peak."""
    for case, stalls in (("sag at a zero of the voltage", True), ("sag at a peak of the voltage", False)):
        speed = study.CASES[case].run(100e-6).signals["M.rpm"]
        assert abs(speed[-1]) < 30 if stalls else speed[-1] > 3400


def test_the_default_motor_stalls_like_real_ones(study):
    """Without data it is the typical motor. It carries its load above 60 % of the voltage, as in laboratory tests."""
    given = inspect.signature(qt.Circuit.add_single_phase_motor).parameters
    for name, value in arguments(study.TYPICAL).items():
        if name not in ("rated_va", "rated_v", "frequency_hz"):
            assert given[name].default == value, name
    plant = study.Plant(**study.TYPICAL, end=1, size=study.straight((0, 1)), grid_va=1e6, x_over_r=1)
    most = max(plant.phasors(speed)["torque"] for speed in np.linspace(0, 1, 500))
    assert sqrt(1.0448 / most) == pytest.approx(0.60, abs=5e-3)
    # At standstill it is close to motor D of the composite load model, with 0.1 + j0.1 per unit
    still = plant.phasors(0.0)
    assert 1 / (still["main"] + still["auxiliary"]) == pytest.approx(0.0900 + 0.1053j, abs=1e-4)


# ------------------------------------------------------------------------------- the load
def test_compressor_load():
    load = qt.compressor_load(1.2, pulsating=0.5, pulses=2)
    angles = np.linspace(-pi, 3 * pi, 1001)
    torque = np.array([load(0.0, 1.0, angle) for angle in angles])
    assert torque.min() == pytest.approx(0.6) and torque.max() == pytest.approx(1.8)
    assert torque[:-1].mean() == pytest.approx(1.2)
    np.testing.assert_allclose(torque[250:], torque[:-250], atol=1e-12)  # two peaks per turn
    assert load(0.0, 0.5, pi / 4) == pytest.approx(0.6 * 0.25 + 0.6)  # one part grows with the square of the speed
    assert load(0.0, 0.0, 1.0) == 0.0 and load(0.0, -0.5, 1.0) == -load(0.0, 0.5, 1.0)
    assert qt.compressor_load(0.8, pulsating=0)(3.0, 1.0, 1.0) == pytest.approx(0.8)
    assert qt.compressor_load(0.8, pulsating=1, pulses=1)(3.0, 1.0, pi) == pytest.approx(1.6)


@pytest.mark.parametrize("change, message", [
    (dict(average_pu=-1), "average_pu must be finite and not negative"),
    (dict(average_pu=float("nan")), "average_pu must be finite and not negative"),
    (dict(pulsating=1.1), "pulsating must lie between 0 and 1"),
    (dict(pulses=0), "pulses must be a whole number"),
    (dict(pulses=1.5), "pulses must be a whole number"),
])
def test_wrong_compressors(change, message):
    with pytest.raises(ValueError, match=message):
        qt.compressor_load(**{**dict(average_pu=1.0), **change})


@pytest.mark.parametrize("load", [0.0, 1.0448, 0.6, qt.compressor_load(1.0, 0.57), lambda t, speed, angle: speed ** 2])
def test_a_running_motor_starts_close_to_its_steady_state(study, load):
    """It has the speed at which it carries the mean load at rated voltage. Free after 100 ms, it hardly changes it."""
    data = study.TYPICAL
    net = grid(data, ohm=1e-4, reactance=1e-3).add_single_phase_motor("M", ["a", "0"], **arguments(
        data, load_pu=load, running=True))
    run = qt.simulate(net, 1e-4, 0.4)
    speed = run.signals["M.rpm"] / 3600
    np.testing.assert_allclose(speed[:1000], speed[0], rtol=1e-12)
    plant = study.Plant(**data, end=1, size=study.straight((0, 1)), grid_va=1e6, x_over_r=1)
    angles = 2 * pi * np.arange(360) / 360
    needed = np.mean([load(0.0, speed[0], angle) for angle in angles]) if callable(load) else load
    assert plant.phasors(speed[0])["torque"] == pytest.approx(needed, abs=1e-4)
    # Later the torque at twice the frequency and the pulsating load move the speed, but its mean stays
    assert speed[-500:].mean() == pytest.approx(speed[0], abs=1.5e-3) and np.ptp(speed[-500:]) < 0.05


def test_without_voltage_a_load_stops_the_motor_but_does_not_turn_it(study):
    data = study.TYPICAL
    net = grid(data, pu=0).add_single_phase_motor("M", ["a", "0"], **arguments(data, load_pu=0.7))
    assert not qt.simulate(net, 1e-4, 50e-3).signals["M.rpm"].any()

    net = grid(data, pu=0).add_single_phase_motor("M", ["a", "0"], **arguments(data, load_pu=0.7, inertia_s=0.1,
                                                                             running=0.5, hold_s=20e-3))
    run = qt.simulate(net, 1e-4, 0.3)
    speed, stop = run.signals["M.rpm"] / 3600, 20e-3 + 0.5 * 0.2 / 0.7
    turning = run.t < stop - 5e-3
    np.testing.assert_allclose(speed[turning], 0.5 - np.maximum(run.t[turning] - 20e-3, 0) * 0.7 / 0.2, atol=1e-9)
    assert (speed >= 0).all() and speed[run.t > stop + 5e-3].max() < 1e-6


def test_the_load_sees_time_speed_and_angle(study):
    seen = []

    def load(t, speed, angle):
        seen.append((t, speed, angle))
        return 0.0

    data = study.TYPICAL
    net = grid(data).add_single_phase_motor("M", ["a", "0"], **arguments(
        data, load_pu=load, running=0.95, poles=4, hold_s=1.0))
    seen.clear()
    qt.simulate(net, 1e-4, 50e-3)
    times, speeds, angles = np.array(seen).T
    assert 0 <= times.min() and times.max() == pytest.approx(50e-3)
    late = times == times.max()
    assert speeds[late] == pytest.approx(0.95, abs=1e-6)
    assert angles[late] == pytest.approx(0.95 * W / 2 * 50e-3, abs=1e-4)  # the shaft of a motor with four poles


# ------------------------------------------------------------------ many motors, controls and breakers
def test_units_are_motors_in_parallel(study):
    data = study.COMPRESSOR
    options = arguments(data, load_pu=qt.compressor_load(1.0), running=True, hold_s=30e-3)
    single, group = grid(data, ohm=0.02, reactance=0.02), grid(data, ohm=0.02, reactance=0.02)
    for k in range(3):
        single.add_single_phase_motor(f"M{k}", ["a", "0"], **options)
    group.add_single_phase_motor("M", ["a", "0"], **options, units=3)
    one, three = (qt.simulate(net, 1e-4, 80e-3) for net in (single, group))
    total = sum(one.i(f"M{k}") for k in range(3))
    np.testing.assert_allclose(three.i("M"), total, atol=1e-7 * abs(total).max())
    np.testing.assert_allclose(three.signals["M.p"], 3 * one.signals["M1.p"], atol=1e-7 * three.signals["M.p"].max())
    for name in ("rpm", "torque", "main", "auxiliary", "capacitor", "v", "load"):
        wave = one.signals[f"M2.{name}"]
        np.testing.assert_allclose(three.signals[f"M.{name}"], wave, atol=1e-7 * abs(wave).max())


def test_units_change_during_the_run(study):
    """A control and a function of time do the same, and the motors that remain hardly notice it on a strong grid."""
    data = study.TYPICAL
    options, runs = arguments(data, load_pu=0.8, running=True, hold_s=30e-3), []

    def control(now):
        if now.step == 1000:
            now.set("M.units", 1)

    for units, controls in ((4, control), (lambda t: 4 if t < 0.1 + 1e-9 else 1, None)):
        net = grid(data, ohm=1e-4, reactance=1e-4).add_single_phase_motor("M", ["a", "0"], **options, units=units)
        runs += [qt.simulate(net, 1e-4, 0.2, control=controls) for _ in range(2)]  # the second run starts alike
    for run in runs[1:]:
        np.testing.assert_allclose(run.i("M"), runs[0].i("M"), atol=2e-3 * abs(runs[0].i("M")).max())
    first = runs[0]
    np.testing.assert_array_equal(first.i("M"), runs[1].i("M"))
    each = first.signals["M.main"] + first.signals["M.auxiliary"]
    np.testing.assert_allclose(first.i("M")[:1000], 4 * each[:1000], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(first.i("M")[1250:], each[1250:], atol=1e-3)
    fading = first.i("M")[1010] / each[1010]  # the number follows with a time constant of 2 ms
    assert fading == pytest.approx(1 + 3 * np.exp(-0.5), rel=2e-2)


def test_a_control_changes_the_load(study):
    data = study.TYPICAL
    net = grid(data).add_single_phase_motor("M", ["a", "0"], **arguments(data, load_pu=0.4, running=True))

    def control(now):
        if now.step == 1500:
            now.set("M.load_pu", 1.2)

    run = qt.simulate(net, 1e-4, 0.4, control=control)
    load = run.signals["M.load"] * W / data["va"]
    np.testing.assert_allclose(load, np.where(run.t > 0.15 + 1e-9, 1.2, 0.4))
    assert run.signals["M.p"][1500] < 0.55 * data["va"] and run.signals["M.p"][-1] > 1.2 * data["va"]


def test_a_motor_that_is_cut_off_stops(study):
    """The breaker opens at a current zero. The voltage of the capacitor brakes the shaft, and the load holds it."""
    data = study.TYPICAL
    net = grid(data, node="house").add_switch("breaker", "house", "a")
    net.add_single_phase_motor("M", ["a", "0"], **arguments(data, load_pu=1.0, running=True, hold_s=50e-3))

    def control(now):
        if now.step == 1000:
            now.trip("breaker")

    run = qt.simulate(net, 1e-4, 0.5, control=control)
    assert len(run.events) == 1 and 0.1 < run.events[0].time_s < 0.11
    off, speed = run.t > run.events[0].time_s + 1e-4, run.signals["M.rpm"]
    assert abs(run.i("M")[off]).max() < 1e-3
    np.testing.assert_allclose(run.signals["M.main"][off], -run.signals["M.auxiliary"][off], atol=1e-3)
    assert speed[run.t > 0.3].max() < 1e-3 * 3600 and abs(run.signals["M.torque"][-1]) < 1e-6 * data["va"] / W


def test_a_neighborhood_recovers_or_stalls(neighborhood):
    """The same fault stalls no motor at 70 % of the voltage and all of them at 60 %."""
    for depth, volts, speed in ((0.7, 98, 3500), (0.6, 72, 0)):
        run = neighborhood.simulate(depth, end=1.0)
        assert neighborhood.voltage(run)[2400] == pytest.approx(98, abs=0.5)
        assert neighborhood.voltage(run)[-1] == pytest.approx(volts, abs=0.5)
        assert neighborhood.total(run, "rpm")[-1] / 3 == pytest.approx(speed, abs=15)
        assert neighborhood.total(run, "left")[-1] == 3


def test_thermal_protection_brings_the_voltage_back(neighborhood):
    """With a time constant of 0.3 s instead of 15 s all stalled motors are disconnected soon."""
    run = neighborhood.simulate(0.6, end=1.3, lag_s=0.3)
    left, volts = neighborhood.total(run, "left") / 3, neighborhood.voltage(run)
    assert (np.diff(left) <= 0).all() and left[run.t < neighborhood.CLEAR_AT].min() == 1 and left[-1] == 0
    assert volts[-1] == pytest.approx(101, abs=0.5) and abs(neighborhood.total(run, "q")[-1]) < 1e3
    assert 1.9 < neighborhood.total(run, "temperature")[-1] / 3 < 2.2


# ------------------------------------------------------------------------------ what users see
def test_a_motor_between_two_phases(study):
    """Only the voltage between its terminals counts. Seen from there the grid has the impedance of both phases."""
    data = study.TYPICAL
    ohm, options = data["volts"] ** 2 / data["va"], arguments(data, load_pu=0.6)
    line = qt.Circuit("two phases")
    for node, angle in (("a", 30), ("b", 150)):
        line.add_voltage_source(f"V{node}", f"s{node}", "0", qt.sine(240 * sqrt(2 / 3), 60, angle), r_series=0.01 * ohm)
        line.add_inductor(f"L{node}", f"s{node}", node, 0.01 * ohm / W)
    line.add_single_phase_motor("M", ["a", "b"], **options)
    single = qt.Circuit("one phase")
    single.add_voltage_source("V", "s", "0", qt.sine(240 * sqrt(2), 60), r_series=0.02 * ohm)
    single.add_inductor("L", "s", "a", 0.02 * ohm / W).add_single_phase_motor("M", ["a", "0"], **options)
    two, one = (qt.simulate(net, 1e-4, 0.1) for net in (line, single))
    np.testing.assert_allclose(two.i("M"), one.i("M"), atol=1e-3)
    np.testing.assert_allclose(two.vdiff("a", "b"), one.v("a"), atol=1e-3)
    np.testing.assert_allclose(two.signals["M.rpm"], one.signals["M.rpm"], atol=1e-2)


def test_results_and_summary(study):
    net = grid(study.TYPICAL).add_single_phase_motor("AC", ["a", "0"], rated_va=3500, rated_v=240, frequency_hz=60,
                                                     load_pu=0.5, units=20)
    run = qt.simulate(net, 1e-4, 20e-3)
    assert set(run.currents) == {"V", "L", "AC"}
    assert set(run.signals) == {f"AC.{x}" for x in ("v", "p", "q", "rpm", "torque", "load", "main", "auxiliary",
                                                    "capacitor")}
    assert not np.isnan([wave for wave in run.signals.values()]).any()
    assert "single-phase motor, 3500 VA, 240 V, 2 poles, 20 units" in net.summary() and "3 elements" in net.summary()
    with pytest.raises(KeyError, match="Set-points of this circuit: AC.load_pu, AC.units"):
        qt.simulate(net, 1e-4, 1e-3, control=lambda now: now.set("AC.rpm", 1.0))
    with pytest.raises(ValueError, match="AC.units must not be negative"):
        qt.simulate(net, 1e-4, 1e-3, control=lambda now: now.set("AC.units", -1))
    with pytest.raises(ValueError, match="needs qtransient.simulate"):
        qt.voltage_gain(net, 1e-4, 1e-3, "a")


def test_a_quantum_solver_solves_one_system_per_step(study):
    """The motor stays out of the nodal matrix, so its speed does not change it."""
    net = grid(study.TYPICAL).add_resistor("R", "a", "0", 50.0).add_single_phase_motor(
        "M", ["a", "0"], **arguments(study.TYPICAL, load_pu=0.5))
    exact = qt.simulate(net, 1e-4, 20e-3)
    for count, error in ((0, 2e-2), (2, 1e-6)):
        run = qt.simulate(net, 1e-4, 20e-3, solver=qt.DiagonalScaling(qt.HHLSolver(clock_qubits=8, refine_iters=count)))
        assert run.solver["quantum_calls"] == (200 + 1) * (count + 1)
        assert abs(run.i("M") - exact.i("M")).max() < error * abs(exact.i("M")).max()


@pytest.mark.parametrize("change, message", [
    (dict(rated_va=0), "rated_va must be finite and positive"),
    (dict(rated_v=float("nan")), "rated_v must be finite and positive"),
    (dict(frequency_hz=-60), "frequency_hz must be finite and positive"),
    (dict(poles=3), "poles must be an even number"),
    (dict(poles=True), "poles must be an even number"),
    (dict(main_r_pu=-0.1), "main_r_pu must be finite and not negative"),
    (dict(auxiliary_r_pu=-0.1), "auxiliary_r_pu must be finite and not negative"),
    (dict(rotor_r_pu=0), "rotor_r_pu must be finite and positive"),
    (dict(main_x_pu=0, rotor_x_pu=0), "leakage reactance of each stator winding must be positive"),
    (dict(magnetizing_x_pu=0), "magnetizing_x_pu must be finite and positive"),
    (dict(turns=0), "turns must be finite and positive"),
    (dict(capacitor_x_pu=0), "capacitor_x_pu must be finite and positive"),
    (dict(inertia_s=0), "inertia_s must be finite and positive"),
    (dict(load_pu=float("inf")), "load_pu must be a finite number or a function"),
    (dict(load_pu=lambda t, speed: 1.0), r"load_pu must be a number or a function f\(t, speed, angle\)"),
    (dict(units=-1), "units must be finite and not negative"),
    (dict(units=lambda t: float("nan")), "units must be finite and not negative"),
    (dict(hold_s=-1), "hold_s must be finite and not negative"),
    (dict(running=float("nan")), "running must be True, False or a finite speed"),
    (dict(running=True, load_pu=3.0), "cannot carry this load. Its largest torque is 2.9 per unit"),
    (dict(running=True, load_pu=qt.compressor_load(3.0, pulsating=1)), "cannot carry this load"),
    (dict(nodes=("a",)), "two different nodes"),
    (dict(nodes="ab"), "two different nodes"),
    (dict(nodes=("0", "gnd")), "two different nodes"),
    (dict(nodes=("a", 3)), "two different nodes"),
    (dict(name=""), "non-empty string"),
    (dict(name="R"), "duplicate element name 'R'"),
])
def test_wrong_motors(study, change, message):
    net = qt.Circuit("x").add_resistor("R", "a", "0", 1.0)
    with pytest.raises(ValueError, match=message):
        net.add_single_phase_motor(**{**dict(name="M", nodes=("a", "0")), **arguments(study.TYPICAL), **change})
    assert net.nodes == ["a"] and len(net.elements) == 1
