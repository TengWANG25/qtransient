"""Travelling-wave lines against lattice diagrams, phasors, a solution without a time step and PSCAD."""

import importlib
from math import pi, sqrt, tan
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt
from qtransient.resources import state_space
from qtransient.switching import simulate_switched, switched_voltage_gain

ROOT = Path(__file__).resolve().parents[1]
#: The loop with a fixed step, and the one for controls, events and diodes.
LOOPS = [pytest.param({}, id="fixed"), pytest.param({"control": lambda now: None}, id="events")]
SENDING, RECEIVING = ("sa", "sb", "sc"), ("ra", "rb", "rc")


def values(travel_s, surge_ohm, ohm=0.0):
    """Arguments of add_line from the travel time, the surge impedance and the resistance of the whole line."""
    travel_s, surge_ohm = np.asarray(travel_s), np.asarray(surge_ohm)
    km = 2.9e5 * travel_s.min()
    return dict(length_km=km, l_h_per_km=surge_ohm * travel_s / km, c_f_per_km=travel_s / surge_ohm / km,
                r_ohm_per_km=np.asarray(ohm) / km)


THREE = values((0.3e-3, 0.4e-3), (380.0, 750.0), (5.0, 30.0))


@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("source, load", [(10, 1000), (50, 20), (400, 400), (1, 1e9)])
def test_lattice_diagram(source, load, loop):
    dt, zc, steps = 0.1e-3, 400.0, 7
    net = qt.Circuit().add_voltage_source("V", "s", "0", 1.0, r_series=source).add_resistor("R", "r", "0", load)
    net.add_line("L1", "s", "r", **values(steps * dt, zc))
    run = qt.simulate(net, dt, 20e-3, **loop)
    expected = np.zeros((2, len(run.t)))
    wave, end = zc / (zc + source), 0
    for at in range(1, len(run.t), steps):  # the source acts from the first step on
        expected[end, at:] += wave
        expected[1 - end, at + steps:] += wave
        end = 1 - end
        wave *= ((source, load)[end] - zc) / ((source, load)[end] + zc)  # reflected at the other end
    np.testing.assert_allclose([run.v("s"), run.v("r")], expected, atol=1e-12)
    np.testing.assert_allclose(run.i("L1.start"), np.where(run.t > 0, 1 - run.v("s"), 0) / source, atol=1e-12)
    np.testing.assert_allclose(run.i("L1.end"), -run.v("r") / load, atol=1e-12)


@pytest.mark.parametrize("loop", LOOPS)
def test_steady_state_follows_the_phasor_formulas(loop):
    """A lossy three-phase line between an inductive source and an unbalanced load with a capacitor.

    With travel times of whole steps only the inductors and the capacitor feel the
    time step. The trapezoidal rule gives them the reactance of another frequency.
    """
    w, dt = 2 * pi * 60, 1 / 60 / 250
    travel, surge, ohm = np.array([5, 7]) * dt, (380.0, 750.0), (20.0, 90.0)
    loads, farad, source_ohm, source_h = np.array([300.0, 500, 900]), 0.2e-6, 50.0, 20e-3
    net = qt.Circuit("steady state")
    for k, angle in enumerate((10, -120, 135)):
        net.add_voltage_source(f"V{k}", f"g{k}", "0", qt.sine(1e5, 60, angle), r_series=source_ohm)
        net.add_inductor(f"X{k}", f"g{k}", SENDING[k], source_h).add_resistor(f"R{k}", RECEIVING[k], "0", loads[k])
    net.add_capacitor("C", "ra", "0", farad)
    net.add_line("L1", SENDING, RECEIVING, **values(travel, surge, ohm))
    run = qt.simulate(net, dt, 0.4, **loop)
    turn = 2 / 250 * np.exp(-1j * w * run.t[-250:])
    found = np.array([run.v(node)[-250:] @ turn for node in SENDING + RECEIVING]
                     + [run.i(f"L1.{side}.{p}")[-250:] @ turn for side in ("start", "end") for p in "abc"])

    mean = np.full((3, 3), 1 / 3)
    line = np.zeros((6, 6), complex)
    for tau, zc, r, part in zip(travel, surge, ohm, (np.eye(3) - mean, mean)):
        half = np.array([[np.cos(w * tau / 2), 1j * zc * np.sin(w * tau / 2)],
                         [1j * np.sin(w * tau / 2) / zc, np.cos(w * tau / 2)]])
        end, middle = np.array([[1, r / 4], [0, 1]]), np.array([[1, r / 2], [0, 1]])
        (a, b), (c, d) = end @ half @ middle @ half @ end
        line += np.kron(np.array([[d / b, c - a * d / b], [-1 / b, a / b]]), part)
    warped = 2 / dt * tan(w * dt / 2)
    feed = 1 / (source_ohm + 1j * warped * source_h)
    outside = np.diag(np.r_[np.full(3, feed), 1 / loads + 1j * warped * farad * np.array([1, 0, 0])])
    drive = np.r_[feed * 1e5 * np.exp(1j * (np.radians([10, -120, 135]) - pi / 2)), np.zeros(3)]
    volts = np.linalg.solve(line + outside, drive)
    np.testing.assert_allclose(found, np.r_[volts, line @ volts], rtol=1e-9)


@pytest.mark.parametrize("volts, steps, zc", [((1, 1, 1), 9, 750.0), ((1, -1, 0), 6, 380.0), ((1, -0.5, -0.5), 6, 380.0)])
def test_both_sequences_travel_on_their_own(volts, steps, zc):
    dt = 50e-6
    net = qt.Circuit("one sequence")
    for node, volt in zip(SENDING, volts):
        net.add_voltage_source("V" + node, node, "0", volt, r_series=100)
    net.add_line("L1", SENDING, RECEIVING, **values((6 * dt, 9 * dt), (380.0, 750.0)))
    run = qt.simulate(net, dt, 2 * steps * dt)
    wave = np.where(np.arange(len(run.t)) > 0, zc / (zc + 100), 0)
    arrived = np.where(np.arange(len(run.t)) > steps, 2 * zc / (zc + 100), 0)  # doubled at the open end
    for near, far, volt in zip(SENDING, RECEIVING, volts):
        np.testing.assert_allclose(run.v(near), volt * wave, atol=1e-14)
        np.testing.assert_allclose(run.v(far), volt * arrived, atol=1e-14)


def test_two_halves_are_a_whole_line():
    source = dict(waveform=qt.sine(1e5, 60, 90), r_series=30)
    runs = []
    for parts in (1, 2):
        net = qt.Circuit().add_voltage_source("V", "s", "0", **source).add_inductor("L", "n1", "0", 0.3)
        for k in range(parts):
            net.add_line(f"L{k}", ("s", "m")[k], "n1" if k == parts - 1 else "m", **values(0.4e-3 / parts, 400.0))
        runs.append(qt.simulate(net, 50e-6, 0.05))
    np.testing.assert_allclose(runs[1].v("n1"), runs[0].v("n1"), atol=1e-6)


def test_pi_sections_approach_the_line(study):
    """The energization on the front page, with more and more sections."""
    first = importlib.import_module("first_simulation")
    net = qt.Circuit("line energization")
    near, far = ([f"{end}{phase}" for phase in "abc"] for end in "nf")
    for node, angle in zip(near, (90, -30, 210)):
        net.add_voltage_source("V" + node, "s" + node, "0", qt.sine(first.PEAK, 60, angle), r_series=first.SOURCE_OHM)
        net.add_inductor("L" + node, "s" + node, node, first.SOURCE_HENRY)
    net.add_line("line", near, far, length_km=first.LENGTH_KM, r_ohm_per_km=(first.OHM, 0.363),
                 l_h_per_km=(first.HENRY, 3.51e-3), c_f_per_km=(first.FARAD, 6.16e-9))
    line = np.abs(qt.simulate(net, 2.5e-6, first.END).v("fa")).max() / first.PEAK
    assert line == pytest.approx(2.2555, abs=1e-3)
    above = []
    for sections in (10, 40):
        chain = qt.simulate(first.build_circuit(sections), 100e-6 / sections, first.END)
        above.append(np.abs(chain.v(f"a{sections}")).max() / first.PEAK - line)
    assert above[0] > 4 * above[1] > 0


def plant(copies):
    """Lines on ideal sources, a transformer, coupled coils and a current source, in several copies."""
    net = qt.Circuit("plant")
    for c in range(copies):
        nodes = [[f"{name}{phase}{c}" for phase in "abc"] for name in ("grid", "far", "low")]
        for k, angle in enumerate((0, -120, 120)):
            net.add_voltage_source(f"V{k}.{c}", nodes[0][k], "0", qt.sine(1.8e5, 60, angle + 10 * c))
            net.add_resistor(f"R{k}.{c}", nodes[2][k], "0", (12, 15, 20)[k])
        net.add_line(f"line{c}", nodes[0], nodes[1], **THREE)
        net.add_transformer(f"T{c}", nodes[1], nodes[2], "YNd1", rated_va=100e6, hv_v=230e3, lv_v=33e3,
                            frequency_hz=60, reactance_pu=0.1, resistance_pu=0.005)
        net.add_line(f"wire{c}", nodes[1][1], f"x{c}", **values(123e-6, 300.0, 1.0))
        net.add_inductor(f"La{c}", f"x{c}", "0", 0.5).add_inductor(f"Lb{c}", f"y{c}", "0", 0.2)
        net.add_mutual_inductance(f"La{c}", f"Lb{c}", 0.1).add_resistor(f"Rb{c}", f"y{c}", "0", 50)
        net.add_current_source(f"I{c}", "0", f"y{c}", qt.sine(3, 180))
    return net


@pytest.mark.parametrize("start", ["rest", "pscad"])
@pytest.mark.parametrize("copies", [1, 12])  # dense and sparse matrices
def test_both_loops_agree(copies, start):
    net = plant(copies)
    fixed, events = (qt.simulate(net, 50e-6, 6e-3, start=start, **loop.values[0]) for loop in LOOPS)
    assert fixed.max_error(events) < 1e-8 * np.abs(fixed.voltages).max()
    assert fixed.currents.keys() == events.currents.keys()
    for name, current in fixed.currents.items():
        np.testing.assert_allclose(events.i(name), current, atol=1e-7, err_msg=name)
    for run in (fixed, events):
        assert run.residual.max() < 1e-9
        # An ideal source delivers just what flows into the line.
        np.testing.assert_allclose(run.i("V0.0"), run.i("line0.start.a"), atol=1e-7)


@pytest.mark.parametrize("share", [0.0, 0.3, 0.5, 0.8])
def test_a_front_keeps_its_middle(share):
    """A switch closes between two samples. The voltage at the matched far end has the exact time integral."""
    dt, zc, travel = 10e-6, 400.0, 33.7e-6
    at = (4 + share) * dt
    net = qt.Circuit().add_voltage_source("V", "a", "0", 2.0, r_series=zc - 1).add_resistor("R", "r", "0", zc)
    net.add_switch("S", "a", "s", on_ohm=1.0, closed=False).add_line("L1", "s", "r", **values(travel, zc))
    run = qt.simulate(net, dt, 40 * dt, events=[qt.SwitchEvent(at, "S", True)])
    v = run.v("r")
    assert v[-1] == pytest.approx(1)
    assert ((v[1:] + v[:-1]) / 2 * dt).sum() == pytest.approx(40 * dt - at - travel, abs=1e-15)
    assert np.count_nonzero((v > 1e-12) & (v < 1 - 1e-12)) <= 3


def test_an_isolated_line_keeps_its_charge():
    zc, travel = 400.0, 0.5e-3
    net = qt.Circuit().add_voltage_source("V", "a", "0", qt.sine(1e5, 60, 90), r_series=10)
    net.add_switch("S", "a", "s").add_line("L1", "s", "r", **values(travel, zc))
    seen = []

    def trip(now):
        if now.step == 1000:
            now.trip("S")
        seen.append(now.i("L1.start"))

    run = qt.simulate(net, 25e-6, 0.2, control=trip)
    np.testing.assert_array_equal(seen, run.i("L1.start"))
    opened, = (event.time_s for event in run.events)
    assert 0.025 < opened < 0.025 + 1 / 120
    period = 40  # samples of two travel times
    after = np.searchsorted(run.t, opened) + period
    first, last = (run.v("s")[k:k + period].mean() for k in (after, len(run.t) - period))
    assert last == pytest.approx(first, rel=1e-9)
    # The charge that went in through the switch fills the capacitance of the line.
    charge = (run.i("L1.start")[1:] + run.i("L1.start")[:-1]).sum() / 2 * 25e-6
    assert first == pytest.approx(charge / (travel / zc), rel=1e-3)
    assert abs(first) > 5e4


@pytest.fixture(scope="module")
def study():
    """The script that compares with a solution without a time step."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("validate_line")


def test_second_order_before_the_first_event(study):
    fine, end = 10e-6, 10e-3
    exact, *_ = study.exact(fine * np.arange(round(end / fine) + 1), end)
    errors = []
    for dt in (40e-6, 20e-6, 10e-6):
        net, _ = study.network()
        run = qt.simulate(net, dt, end, events=[qt.SwitchEvent(0.0, f"B{phase}", True) for phase in "abc"])
        ours = np.array([run.i(f"line.start.{phase}") for phase in "abc"]).T
        errors.append(np.abs(ours - exact["current"][::round(dt / fine)]).max())
    assert errors[2] < 1 < errors[0]
    assert errors[1] / errors[2] == pytest.approx(4, abs=0.5)  # both travel times are whole steps here


def test_fault_trip_and_reclosing(study):
    row, = study.validate(steps=[20e-6])
    assert row["current_error_a"] < 0.005 * row["current_a"]
    assert row["highest_voltage_v"] == pytest.approx(row["exact_highest_voltage_v"], rel=0.01)
    assert row["opening_error_s"] < 10e-6


@pytest.fixture(scope="module")
def against_pscad():
    """The script that compares the package with the archived PSCAD output."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples" / "pscad"))
        yield importlib.import_module("compare_line_with_pscad")


@pytest.mark.parametrize("case", ["single", "open", "loaded", "onto_fault", "short", "system"])
def test_same_samples_as_pscad(against_pscad, case):
    """A change of the resistance by a thousandth of itself would show up at a millionth of the peak."""
    settings = next(row[1:] for row in against_pscad.CASES if row[0] == case)
    for place, (worst, peak) in against_pscad.compare(case, *settings).items():
        assert worst < 1e-10 * peak, place


def test_simulated_quantum_solver_runs_a_line():
    net = qt.Circuit().add_voltage_source("V", "g", "0", qt.sine(1e5, 60, 90), r_series=10)
    net.add_inductor("L", "g", "s", 0.02).add_line("L1", "s", "r", **values(0.2e-3, 400.0, 5.0))
    net.add_resistor("R", "r", "0", 500)
    reference = qt.simulate(net, 50e-6, 2e-3)
    run = qt.simulate(net, 50e-6, 2e-3, solver=qt.HHLSolver(clock_qubits=9, refine_iters=3))
    assert run.max_error(reference) < 1e-3 * np.abs(reference.voltages).max()
    probe = qt.compare_histories(net, 50e-6, 1e-3, "lu", "r")
    assert probe.max_feedback_error_v == 0


def test_names_and_summary():
    net = qt.Circuit("names").add_voltage_source("V", "s", "0", 1.0, r_series=1)
    net.add_line("L1", "s", "r", **values(0.3e-3, 400.0)).add_resistor("R", "r", "0", 400)
    net.add_line("L2", ("s", "s", "s"), RECEIVING, **THREE)
    text = net.summary()
    assert "names': 4 elements, 5 nodes" in text
    assert "W L1       s -> r  87 km, 0.3 ms, 400 ohm" in text
    assert "W L2       s,s,s -> ra,rb,rc  87 km, 0.3 and 0.4 ms, 380 and 750 ohm" in text
    run = qt.simulate(net, 50e-6, 1e-3)
    assert run.i("L1.end")[-1] == pytest.approx(-run.v("r")[-1] / 400)
    with pytest.raises(KeyError, match="several currents: L2.start.a, L2.start.b"):
        run.i("L2")

    def ask(now):
        now.i("L2")

    with pytest.raises(KeyError, match="several currents: L2.start.a"):
        qt.simulate(net, 50e-6, 1e-3, control=ask)
    for name in ("L2", "L2.a", "L2.end.c", "L1.start"):
        with pytest.raises(ValueError, match="duplicate"):
            net.add_resistor(name, "s", "r", 1)
    with pytest.raises(ValueError, match="duplicate"):
        net.add_line("L1", "s", "r", **values(0.3e-3, 400.0))


@pytest.mark.parametrize("change, message", [
    (dict(start="s"), "one node name each, or three"),
    (dict(start=("s", "t"), end=("r", "u")), "one node name each, or three"),
    (dict(start=("s", "t", "")), "one node name each, or three"),
    (dict(end=("sa", "rb", "rc")), "on the same node"),
    (dict(start=("0", "sb", "sc"), end=("gnd", "rb", "rc")), "on the same node"),
    (dict(length_km=0), "length_km must be finite and positive"),
    (dict(r_ohm_per_km=0.05), "r_ohm_per_km needs two numbers"),
    (dict(r_ohm_per_km=(0.05, -0.1)), "r_ohm_per_km must be finite and not negative"),
    (dict(l_h_per_km=(1e-3, 0)), "l_h_per_km must be finite and positive"),
    (dict(c_f_per_km=(9e-9, float("nan"))), "c_f_per_km must be finite and positive"),
    (dict(l_h_per_km=(1e-6, 3e-6), c_f_per_km=(9e-12, 6e-12)), "faster than light"),
    (dict(r_ohm_per_km=(5, 0.3)), "of the positive sequence is 435 ohm, more than the surge impedance of 380 ohm"),
    (dict(name=""), "non-empty string"),
])
def test_rejects_wrong_data(change, message):
    net = qt.Circuit()
    given = {**dict(name="L1", start=SENDING, end=RECEIVING), **THREE, **change}
    with pytest.raises(ValueError, match=message):
        net.add_line(**given)
    assert not net.elements and not net._names


def test_one_conductor_has_one_number_and_slow_waves_warn():
    net = qt.Circuit()
    with pytest.raises(ValueError, match="r_ohm_per_km needs one number"):
        net.add_line("L1", "s", "r", length_km=1, r_ohm_per_km=(1, 2), l_h_per_km=1e-3, c_f_per_km=9e-9)
    with pytest.warns(RuntimeWarning, match="only 0.297 km/s. Check that l_h_per_km is in H"):
        net.add_line("L1", "s", "r", length_km=1, l_h_per_km=1.27, c_f_per_km=8.9)


@pytest.mark.parametrize("loop", LOOPS)
def test_a_wave_that_does_not_arrive_in_time(loop):
    """The run keeps no more samples than it has, however long the line is."""
    net = qt.Circuit().add_voltage_source("V", "s", "0", 1.0, r_series=100).add_resistor("R", "r", "0", 1)
    net.add_line("L1", "s", "r", length_km=1e8, l_h_per_km=1.3e-3, c_f_per_km=9e-9)
    run = qt.simulate(net, 10e-6, 1e-3, **loop)
    assert run.v("s")[-1] == pytest.approx(380.06 / 480.06, rel=1e-4)
    assert not run.v("r").any()


def test_says_what_does_not_work_with_lines():
    net = qt.Circuit().add_voltage_source("V", "s", "0", 1.0, r_series=1).add_resistor("R", "r", "0", 400)
    net.add_line("short", "s", "r", **values(30e-6, 400.0)).add_line("L1", "s", "r", **values(0.3e-3, 400.0))
    with pytest.raises(ValueError, match="crosses line 'short' in 3e-05 s, which is less than the time step of 5e-05 s"):
        qt.simulate(net, 50e-6, 1e-3)
    qt.simulate(net, 30e-6, 1e-3)  # just one step
    needs = "needs qtransient.simulate, without accuracy"
    with pytest.raises(ValueError, match=needs):
        qt.simulate(net, 10e-6, 1e-3, accuracy=qt.VoltageTolerance("r", 1e-3))
    with pytest.raises(ValueError, match=needs):
        qt.voltage_gain(net, 10e-6, 1e-3, "r")
    with pytest.raises(ValueError, match=needs):
        simulate_switched(net, 10e-6, 1e-3, [])
    with pytest.raises(ValueError, match=needs):
        switched_voltage_gain(net, 10e-6, 1e-3, [], "r")
    with pytest.raises(ValueError, match=needs):
        state_space(net, 10e-6, ["r"])
