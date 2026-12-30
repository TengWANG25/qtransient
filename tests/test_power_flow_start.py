"""Runs in which generators, motors and inverters begin at their operating point."""

import importlib
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
ABC, CYCLE = list("abc"), 400  # steps per cycle
DT = 1 / 60 / CYCLE
UNIT = dict(rated_va=1e6, rated_v=480, frequency_hz=60)
MACHINE = dict(poles=4, xd_pu=2.8, xq_pu=1.3, xd1_pu=0.18, xd2_pu=0.12, xq2_pu=0.12, xl_pu=0.07, ra_pu=0.0075,
               td10_s=5.4, td20_s=0.008, tq20_s=0.067, inertia_s=1.0)
GENSET = {**UNIT, **MACHINE, "exciter": qt.SEXS(), "governor": qt.TGOV1(vmax_pu=1.1)}
MOTOR = dict(rated_va=2e5, rated_v=480, frequency_hz=60, poles=4, stator_r_pu=0.015, stator_x_pu=0.05,
             magnetizing_x_pu=2.3, rotor_r_pu=0.04, rotor_x_pu=0.05, inertia_s=0.8)
AIR = dict(rated_va=3.5e3, rated_v=277, frequency_hz=60, units=20, load_pu=0.8)


def island(watts=0.0, nodes=ABC):
    """A resistor for each phase, which takes this power at rated voltage."""
    net = qt.Circuit("island")
    for node in nodes if watts else ():
        net.add_resistor(f"R{node}", node, "0", 480 ** 2 / watts)
    return net


def grid(ohm=2e-3, henry=60e-6, watts=2e5):
    net = island(watts)
    for phase, angle in zip("abc", (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(480 * sqrt(2 / 3), 60, angle), r_series=ohm)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, henry)
    return net


def battery(net, **changes):
    data = dict(open_circuit_v=[(0, 700), (1, 900)], capacity_ah=500, soc=0.6, r_ohm=0.02, rc=[(0.03, 5.0)])
    net.add_battery("B", "plus", "0", **{**data, **changes})
    return net.add_capacitor("C", "plus", "0", 5e-3)


def begin(net, end=0.05, **options):
    return qt.simulate(net, DT, end, start="steady", **options)


# ------------------------------------------------------------------------------ nothing moves
STILL = {
    "generator": (lambda net: net.add_synchronous_generator("D", ABC, p_w=7e5, **GENSET), 7e5, "p q v rpm efd ifd pm"),
    "motor": (lambda net: net.add_induction_motor("D", ABC, **MOTOR, load_pu=lambda t, speed: 0.9 * speed ** 2,
                                                  running=True), None, "p q rpm torque"),
    "motor with two cages": (lambda net: net.add_induction_motor(
        "D", ABC, **MOTOR, second_cage_pu=(0.02, 0.1), load_pu=-0.7, running=True), None, "p q rpm torque"),
    "grid-following": (lambda net: net.add_grid_following_inverter("D", ABC, p_w=7e5, q_var=-2e5, **UNIT), 7e5,
                       "p q v hz id iq e"),
    "grid-following, battery": (lambda net: battery(net).add_grid_following_inverter(
        "D", ABC, p_w=-7e5, q_var=2e5, dc=("plus", "0"), **UNIT), -7e5, "p q v hz id iq e"),
    "grid-forming": (lambda net: net.add_grid_forming_inverter("D", ABC, p_w=7e5, **UNIT), 7e5, "p q v hz delta e"),
    "grid-forming, battery": (lambda net: battery(net).add_grid_forming_inverter(
        "D", ABC, p_w=7e5, dc=("plus", "0"), **UNIT), 7e5, "p q v hz delta e"),
}


@pytest.mark.parametrize("name", STILL)
def test_nothing_moves(name):
    """On a balanced grid all signals keep their first value and all currents repeat themselves."""
    join, power, signals = STILL[name]
    run = begin(join(grid()), 0.1)
    for signal in signals.split():
        values = run.signals[f"D.{signal}"]
        np.testing.assert_allclose(values, values[0], rtol=1e-6, atol=1e-6 * (1e6 if signal in "pq" else 1))
    if power:
        assert run.signals["D.p"][0] == pytest.approx(power, rel=1e-5)
    cycles = run.i("D.a")[:-1].reshape(-1, CYCLE)
    np.testing.assert_allclose(cycles, cycles[[0]].repeat(len(cycles), axis=0), atol=1e-6 * np.abs(cycles).max())


@pytest.mark.parametrize("name, seconds", [("grid-following", 0.3), ("motor", 1.0), ("generator", 1.2)])
def test_a_run_from_rest_arrives_there(name, seconds):
    net = STILL[name][0](grid())
    rest, steady = qt.simulate(net, DT, seconds), begin(net, 0.02)
    last, first = rest.i("D.a")[-CYCLE - 1:], steady.i("D.a")[:CYCLE + 1]
    np.testing.assert_allclose(last, first, atol=2e-3 * np.abs(first).max())


def test_set_points_hold_at_the_first_sample():
    net = grid().add_synchronous_generator("G", ABC, p_w=6e5, v_pu=1.02, **GENSET)
    net.add_grid_following_inverter("PV", ABC, p_w=3e5, q_var=1e5, **UNIT)
    run = begin(net, 5 * DT)
    first = {name: values[0] for name, values in run.signals.items()}
    assert first["G.p"] == pytest.approx(6e5, rel=1e-9) and first["G.v"] == pytest.approx(1.02 * 480, rel=1e-6)
    assert first["G.rpm"] == pytest.approx(1800, rel=1e-9) and first["PV.hz"] == pytest.approx(60, rel=1e-9)
    assert [first["PV.p"], first["PV.q"]] == pytest.approx([3e5, 1e5], rel=1e-4)
    assert first["PV.v"] == pytest.approx(first["G.v"], rel=1e-9)


# ---------------------------------------------------------------- islands find their frequency
def test_droops_share_the_load_of_an_island():
    """Each inverter gives its set-point and more by the droop, and the frequency is the same everywhere."""
    net = island(9e5)
    for name, va, p_w, droop in (("F1", 1e6, 2e5, 0.01), ("F2", 5e5, 1e5, 0.02)):
        for phase in "abc":
            net.add_resistor(f"r{name}{phase}", f"{name}{phase}", f"m{name}{phase}", 1e-3)
            net.add_inductor(f"l{name}{phase}", f"m{name}{phase}", phase, 30e-6)
        net.add_grid_forming_inverter(name, [f"{name}{phase}" for phase in "abc"], p_w=p_w, p_droop_pu=droop,
                                      **{**UNIT, "rated_va": va})
    run = begin(net, 0.1)
    p1, p2, hz = (run.signals[name] for name in ("F1.p", "F2.p", "F1.hz"))
    np.testing.assert_allclose(run.signals["F2.hz"], hz[0], rtol=1e-9)
    np.testing.assert_allclose(hz, hz[0], rtol=1e-9)
    # The measured power also has the losses of the resistors in the filters
    assert hz[0] == pytest.approx(60 * (1 - 0.01 * (p1[0] - 2e5) / 1e6), rel=1e-6)
    assert hz[0] == pytest.approx(60 * (1 - 0.02 * (p2[0] - 1e5) / 5e5), rel=1e-6)
    load = sum(run.v(phase) ** 2 for phase in "abc") / (480 ** 2 / 9e5)
    assert p1[0] + p2[0] == pytest.approx(load[0], rel=0.01)


def test_a_governor_decides_on_the_frequency():
    run = begin(island(5e5).add_synchronous_generator("G", ABC, p_w=8e5, **GENSET), 0.1)
    p, hz = run.signals["G.p"], run.signals["G.rpm"] / 30
    assert p[0] == pytest.approx(5e5, rel=1e-4) and hz[0] == pytest.approx(60 * (1 + 0.05 * (0.8 - p[0] / 1e6)))
    np.testing.assert_allclose(hz, hz[0], rtol=1e-8)


def test_a_generator_without_a_power_gives_what_the_others_leave():
    net = island(1.5e6).add_synchronous_generator("G1", ABC, **{**GENSET, "rated_va": 2e6})
    net.add_synchronous_generator("G2", ABC, p_w=4e5, **GENSET)
    net.add_grid_following_inverter("PV", ABC, p_w=3e5, **UNIT)
    run = begin(net, 0.1)
    p, hz = (np.array([run.signals[f"G{k}.{name}"] for k in (1, 2)]) for name in ("p", "rpm"))
    np.testing.assert_allclose(p[:, 0], (8e5, 4e5), rtol=1e-4)
    np.testing.assert_allclose(p, p[:, [0]].repeat(p.shape[1], axis=1), rtol=1e-6)
    np.testing.assert_allclose(hz, 1800, rtol=1e-9)
    assert run.signals["G1.pm"][-1] == pytest.approx(run.signals["G1.pm"][0], rel=1e-6)  # its governor keeps this


def test_equal_generators_at_one_node_share_both_powers():
    net = island(1.5e6)
    for phase in "abc":
        net.add_inductor(f"X{phase}", phase, "0", 480 ** 2 / 4e5 / (2 * pi * 60))
    for name, va in (("G1", 2e6), ("G2", 1e6)):
        net.add_synchronous_generator(name, ABC, **{**GENSET, "rated_va": va})
    run = begin(net, 5 * DT)
    for name in "pq":
        assert run.signals[f"G1.{name}"][0] == pytest.approx(2 * run.signals[f"G2.{name}"][0], rel=1e-3)
    assert run.signals["G1.q"][0] + run.signals["G2.q"][0] == pytest.approx(4e5, rel=1e-3)


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("ohm", [1e2, 1e3, 1e4, 1e5, 1e6])
def test_generators_without_a_load(count, ohm):
    """Some of their states and the powers of their turbines are zero then, except for rounding errors.

    Every generator has a large resistor to ground, which takes 0.1 W.
    """
    net = island(480 ** 2 / ohm)
    for k in range(count):
        net.add_synchronous_generator(f"G{k}", ABC, p_w=0 if k else None, neutral="0", **GENSET)
    run = begin(net)
    for k in range(count):
        watts = 0 if k else 480 ** 2 / ohm
        for signal, wanted, within in (("v", 480, 1e-3), ("rpm", 1800, 1e-3), ("p", watts, 0.15 * count),
                                       ("pm", watts, 0.15 * count)):
            np.testing.assert_allclose(run.signals[f"G{k}.{signal}"], wanted, atol=within)


def test_an_inverter_without_a_droop_keeps_the_frequency():
    net = island(6e5).add_grid_forming_inverter("F", ABC, p_w=1e5, p_droop_pu=0, **UNIT)
    run = begin(net, 0.05)
    np.testing.assert_allclose(run.signals["F.hz"], 60, rtol=1e-12)
    np.testing.assert_allclose(run.signals["F.p"], 6e5, rtol=1e-3)


def test_beside_a_source_a_generator_without_a_power_gives_nothing():
    run = begin(grid().add_synchronous_generator("G", ABC, **GENSET), 5 * DT)
    assert abs(run.signals["G.p"][0]) < 1e-3 and run.signals["G.rpm"][0] == pytest.approx(1800)


def test_islands_with_different_frequencies():
    """A 50 Hz island takes its power from a battery, which a 60 Hz grid feeds."""
    net = battery(grid(), open_circuit_v=800.0, rc=[])
    net.add_grid_following_inverter("AC", ABC, p_w=-3e5, dc=("plus", "0"), **UNIT)
    for node in ("x", "y", "z"):
        net.add_resistor(f"R{node}", node, "0", 480 ** 2 / 4e5)
    net.add_grid_forming_inverter("F", ["x", "y", "z"], dc=("plus", "0"), **{**UNIT, "frequency_hz": 50})
    run = begin(net, 0.1)
    assert run.signals["F.hz"][0] == pytest.approx(50 * (1 - 0.01 * run.signals["F.p"][0] / 1e6), rel=1e-6)
    volts = run.v("plus")
    np.testing.assert_allclose(volts, volts[0], rtol=1e-6)
    bridges = volts[0] * (run.i("F.dc")[0] + run.i("AC.dc")[0])
    assert bridges == pytest.approx(run.i("B")[0] * volts[0], rel=1e-9)
    assert run.i("AC.dc")[0] < 0 < run.i("F.dc")[0] and volts[0] == pytest.approx(800 - 0.02 * run.i("B")[0])


# -------------------------------------------------------------------------- motors and what waits
def test_a_motor_runs_at_the_speed_that_belongs_to_its_voltage():
    """Behind a weak feeder it turns slower than at rated voltage. A given speed stays until the motor is free."""
    speeds = {}
    for henry in (1e-6, 3e-4):
        run = begin(grid(henry=henry).add_induction_motor("M", ABC, **MOTOR, load_pu=0.9, running=True))
        assert np.ptp(run.signals["M.rpm"]) < 1e-5
        speeds[henry] = run.signals["M.rpm"][0]
    assert speeds[3e-4] < speeds[1e-6] - 5
    run = begin(grid().add_induction_motor("M", ABC, **MOTOR, load_pu=0.9, running=0.9, hold_s=0.03), 0.1)
    held = run.t <= 0.03
    np.testing.assert_allclose(run.signals["M.rpm"][held], 1620, rtol=1e-12)
    np.testing.assert_allclose(run.signals["M.torque"][held], run.signals["M.torque"][0], rtol=1e-6)
    assert run.signals["M.rpm"][-1] > 1650


def test_a_motor_at_standstill_starts():
    run = begin(grid().add_induction_motor("M", ABC, **MOTOR), 0.1)
    assert run.i("M.a")[0] == 0 == run.signals["M.rpm"][0] < 100 < run.signals["M.rpm"][-1]


@pytest.mark.parametrize("load, limit", [(0.0, 0.02), (0.4, 0.006), (0.8, 0.003)])
def test_single_phase_motors_repeat_their_cycles(load, limit):
    """Their speed pulsates, and the start knows its effect on the currents. The peaks are per cycle."""
    net = grid()
    for phase in "abc":
        net.add_single_phase_motor(f"M{phase}", (phase, "0"), **{**AIR, "load_pu": load}, running=True)
    run = begin(net, 0.5)
    peaks = np.abs(run.i("Ma")[1:]).reshape(-1, CYCLE).max(axis=1)
    np.testing.assert_allclose(peaks, peaks[-1], rtol=limit)
    speed = run.signals["Ma.rpm"][1:].reshape(-1, CYCLE)
    np.testing.assert_allclose(speed[0], speed[-1], atol=3)
    assert np.ptp(speed[0]) > 20  # rpm
    assert run.signals["Ma.p"][0] == pytest.approx(run.signals["Ma.p"][-1], rel=0.01)


def test_unbalanced_networks_begin_close_to_their_steady_state():
    for name, (join, _, _) in STILL.items():
        if "battery" not in name:
            run = begin(join(grid()).add_resistor("uneven", "a", "b", 480 ** 2 / 2e5), 0.4)
            peaks = np.abs([run.i(f"D.{phase}")[1:] for phase in "abc"]).reshape(3, -1, CYCLE).max(axis=2)
            np.testing.assert_allclose(peaks, peaks[:, [-1]].repeat(peaks.shape[1], axis=1), rtol=6e-3, err_msg=name)


def test_inverters_wait_for_what_they_need():
    """Without a voltage, with too little of it on the DC side, or until ``start_s``."""
    dead = begin(island(1e5).add_grid_following_inverter("PV", ABC, p_w=5e5, **UNIT))
    low = grid().add_voltage_source("Vdc", "plus", "0", 600, r_series=0.01)
    low = begin(low.add_grid_following_inverter("PV", ABC, p_w=5e5, dc=("plus", "0"), **UNIT))
    empty = grid().add_capacitor("C", "plus", "0", 1e-3).add_resistor("R", "plus", "0", 1e4)
    empty.add_grid_following_inverter("PV", ABC, p_w=5e5, dc=("plus", "0"), **UNIT)
    empty = begin(empty.add_grid_following_inverter("other", ABC, p_w=3e5, **UNIT))
    for run in (dead, low, empty):
        assert np.abs(run.signals["PV.p"]).max() < 5e3
    np.testing.assert_allclose(empty.signals["other.p"], 3e5, rtol=1e-4)  # which does not wait
    late = begin(island(4e5).add_grid_forming_inverter("F", ABC, start_s=0.03, rise_s=0, **UNIT))
    before = late.t < 0.03
    assert np.abs(late.v("a")[before]).max() < 1e-6 and np.abs(late.v("a")[~before]).max() > 300


# --------------------------------------------------------------------------- no operating point
@pytest.mark.parametrize("net, message", [
    (lambda: grid().add_synchronous_generator("G", ABC, p_w=1.3e6, **GENSET), "G: .*turbine power of 1.31.*0 to 1.1"),
    (lambda: grid().add_synchronous_generator("G", ABC, p_w=1e5, v_pu=1.9, **GENSET), "G: .*field voltage"),
    (lambda: grid().add_grid_forming_inverter("F", ABC, p_w=1.5e6, **UNIT), "'F' would need 1.5.* give 1.2 times"),
    (lambda: grid(henry=1e-3).add_grid_following_inverter("PV", ABC, p_w=1e6, **UNIT), "'PV' works.*cannot carry"),
    (lambda: grid(ohm=0.3).add_induction_motor("M", ABC, **MOTOR, load_pu=2.2, running=True),
     "motor 'M' cannot carry its load|'M' works"),
    (lambda: grid().add_capacitor("C", "plus", "0", 1e-3).add_grid_forming_inverter("F", ABC, dc=("plus", "0"), **UNIT),
     "nothing feeds the DC side of 'F'"),
    (lambda: grid().add_voltage_source("Vdc", "plus", "0", 500, r_series=0.01).add_grid_forming_inverter(
        "F", ABC, dc=("plus", "0"), **UNIT), "'F' needs a DC voltage of 67.*has 500 V"),
    (lambda: grid().add_grid_forming_inverter("F", ABC, p_droop_pu=0, **{**UNIT, "frequency_hz": 50}),
     "without a droop 'F' keeps 50 Hz.*has 60 Hz"),
    (lambda: island(5e5).add_synchronous_generator("G1", ABC, **GENSET).add_synchronous_generator(
        "G2", ABC, v_pu=1.05, **GENSET), "two devices hold different voltages at one node"),
])
def test_no_operating_point(net, message):
    with pytest.raises(ValueError, match=message):
        begin(net(), 5 * DT)


# ------------------------------------------------------------------------------- how runs go on
def test_runs_do_not_change_the_circuit():
    net = STILL["generator"][0](grid()).add_induction_motor("M", ABC, **MOTOR, load_pu=0.5, running=True)
    first = begin(net)
    rest = qt.simulate(net, DT, 0.05)
    np.testing.assert_array_equal(begin(net).v("a"), first.v("a"))
    np.testing.assert_array_equal(rest.v("a"), qt.simulate(net, DT, 0.05).v("a"))
    assert rest.i("D.a")[0] == 0 and rest.v("a")[0] == 0


def test_controls_and_events_go_on_from_there():
    """A step of the power 10 ms after the start, and a fault that a switch clears."""
    net = island(4e5).add_synchronous_generator("G", ABC, p_w=4e5, **GENSET)
    net.add_switch("load", "a", "0", on_ohm=2.0, closed=False)
    run = begin(net, 0.1, control=lambda now: now.t > 0.05 and now.set("G.p_w", 9e5),
                events=[qt.SwitchEvent(0.02, "load", True), qt.SwitchEvent(0.04, "load", False)])
    speed, early = run.signals["G.rpm"], run.t < 0.02
    np.testing.assert_allclose(speed[early], speed[0], rtol=1e-9)
    assert speed[run.t < 0.05].min() < speed[0] - 0.1 and speed[-1] > speed[round(0.05 / DT)]


def test_a_quantum_solver_goes_on_from_there():
    pytest.importorskip("qiskit")
    net = island(5e5).add_grid_forming_inverter("F", ABC, **UNIT)
    hhl = qt.DiagonalScaling(qt.HHLSolver(8, refine_iters=4))
    run, exact = qt.simulate(net, 1e-4, 5e-3, hhl, start="steady"), qt.simulate(net, 1e-4, 5e-3, start="steady")
    np.testing.assert_allclose(run.v("a"), exact.v("a"), atol=1e-2)
    np.testing.assert_allclose(run.signals["F.p"], run.signals["F.p"][0], rtol=1e-4)


# ----------------------------------------------------------------------- power flows and references
@pytest.fixture(scope="module")
def examples():
    """Imports a module from the examples."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module


#: Voltages in per unit and angles in degrees from the report of the IEEE PES Task Force, buses 1 to 11.
REPORT = [(1.0300, 20.07), (1.0100, 10.31), (1.0300, -7.00), (1.0100, -17.19), (1.0065, 13.61), (0.9781, 3.52),
          (0.9610, -4.89), (0.9486, -18.76), (0.9714, -32.35), (0.9835, -23.94), (1.0083, -13.63)]


def test_two_areas_begin_at_the_published_power_flow(examples):
    two, study = examples("two_area_system"), examples("validate_power_flow_start")
    run = two.simulate(end=0.03, control=None)
    volts = np.array([study.turned(run, bus, 20e3 if bus < 5 else 230e3) for bus in range(1, 12)])
    volts[:4] *= np.exp(1j * pi / 6)  # the transformers let the low voltage lag by 30 degrees
    size, angle = np.array(REPORT).T
    np.testing.assert_allclose(np.abs(volts), size, atol=5e-4)
    np.testing.assert_allclose(np.degrees(np.angle(volts / volts[2])), angle - angle[2], atol=0.2)
    np.testing.assert_allclose([run.signals[f"G{unit}.p"][0] / 1e6 for unit in two.UNITS], (700, 700, 719, 700), atol=1)
    assert all(np.ptp(run.signals[f"G{unit}.p"]) < 20 for unit in two.UNITS)
    np.testing.assert_allclose(two.tie_power(run) / 1e6, 400, atol=0.5)


def test_two_areas_swing_like_in_andes(examples):
    """The first 0.3 s after the trip against the points from ANDES."""
    two = examples("two_area_system")
    run, other = two.simulate(end=0.5), np.genfromtxt(two.ANDES, delimiter=",", names=True)
    assert len(run.events) == 6 and all(two.TRIP < event.time_s < two.TRIP + 9e-3 for event in run.events)
    shown = (other["t_s"] > 0.25) & (other["t_s"] < 0.49)
    at = np.rint(other["t_s"][shown] / two.DT).astype(int)
    cycle = round(1 / 60 / two.DT)
    tie = np.convolve(two.tie_power(run), np.ones(cycle) / cycle, "same")[at] / 1e6
    np.testing.assert_allclose(tie, other["tie_mw"][shown], atol=0.5)
    for unit in two.UNITS:
        np.testing.assert_allclose(two.frequency(run, unit)[at], other[f"hz_{unit}"][shown], atol=2e-3)


def test_networks_begin_at_their_power_flow(examples):
    pytest.importorskip("pypower")
    study = examples("validate_power_flow_start")
    rows = list(study.flow_rows(steps=(50e-6,)))
    assert [row["case"] for row in rows[::2]] == ["two areas", "IEEE 14-bus", "IEEE 39-bus", "IEEE 118-bus"]
    for row in rows:
        assert row["max_error"] < {"voltage": 1e-5, "angle": 3e-3}[row["quantity"]]


def test_faults_against_differential_equations(examples, monkeypatch):
    study = examples("validate_power_flow_start")
    for case in study.CASES.values():
        monkeypatch.setattr(case, "end", 0.03)
    rows = list(study.fault_rows(steps=(50e-6, 25e-6)))
    fine = {(row["case"], row["quantity"]): row["max_error"] for row in rows if row["dt_s"] == 25e-6}
    assert len(fine) == len(rows) / 2 == 20
    for row in rows:
        if row["dt_s"] == 50e-6:
            ratio = row["max_error"] / fine[row["case"], row["quantity"]]
            assert row["max_error"] < 4e-3 * row["peak"] and 3 < ratio < 5, (row, ratio)
