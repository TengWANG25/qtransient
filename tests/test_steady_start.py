"""Runs that begin in steady state against phasors, exact solutions and long runs from rest."""

import importlib
from math import pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import qtransient as qt
from qtransient import _steady

ROOT = Path(__file__).resolve().parents[1]
#: The loop with a fixed step, and the one for controls, events and diodes.
LOOPS = [pytest.param({}, id="fixed"), pytest.param({"control": lambda now: None}, id="events")]
W, CYCLE = 2 * pi * 60, 400  # rad/s, steps per cycle
DT = 1 / 60 / CYCLE
SENDING, RECEIVING, LOAD = ("sa", "sb", "sc"), ("ra", "rb", "rc"), ("la", "lb", "lc")
VOLTS = 480 * sqrt(2 / 3)


def three_frequencies():
    """Coupled coils, an open switch, an ideal source, one behind a resistor and two current sources."""
    net = qt.Circuit("three frequencies")
    net.add_voltage_source("V", "s", "0", qt.sine(325, 60, 30))
    net.add_voltage_source("E", "m", "x", qt.constant(24), r_series=0.3)
    net.add_resistor("R1", "s", "p", 0.4).add_inductor("L1", "p", "q", 4e-3).add_resistor("R2", "q", "0", 9)
    net.add_inductor("L2", "x", "0", 9e-3).add_resistor("R3", "x", "0", 30).add_capacitor("C", "m", "0", 60e-6)
    net.add_mutual_inductance("L1", "L2", -4.5e-3)
    net.add_current_source("I3", "0", "q", qt.sine(3, 180, 70)).add_current_source("I0", "q", "0", -1.5)
    return net.add_switch("S", "q", "0", closed=False)


def line_and_transformer():
    """Waves arrive between two samples, the star point of the capacitors floats, and the load is not balanced."""
    net = qt.Circuit("line and transformer")
    for k, angle in enumerate((0, -120, 120)):
        net.add_voltage_source(f"V{k}", f"g{k}", "0", qt.sine(188e3, 60, angle), r_series=3.0)
        net.add_inductor(f"X{k}", f"g{k}", SENDING[k], 50e-3).add_capacitor(f"C{k}", LOAD[k], "star", 2e-6)
    net.add_line("line", SENDING, RECEIVING, length_km=90, r_ohm_per_km=(0.05, 0.35), l_h_per_km=(1.3e-3, 3.5e-3),
                 c_f_per_km=(9e-9, 6e-9))
    net.add_transformer("T1", RECEIVING, LOAD, "YNd1", rated_va=100e6, hv_v=230e3, lv_v=33e3, frequency_hz=60,
                        reactance_pu=0.1, resistance_pu=0.005, core_loss_pu=0.002)
    net.add_resistor("R1", "la", "lb", 20).add_resistor("R2", "lb", "lc", 60)
    return net.add_resistor("earth", "la", "0", 5e3)


def lossless_lines():
    """Only the resistors of the sources take energy, and the line at the end has no load."""
    net = qt.Circuit("lossless lines")
    for k, angle in enumerate((0, -120, 120)):
        net.add_voltage_source(f"V{k}", SENDING[k], "0", qt.sine(1.0, 60, angle), r_series=1.0)
    net.add_line("L3", SENDING, RECEIVING, length_km=150, l_h_per_km=(1.2e-3, 3.4e-3), c_f_per_km=(9.4e-9, 6e-9))
    return net.add_line("L1", "ra", "end", length_km=40, l_h_per_km=1.5e-3, c_f_per_km=8e-9)


def direct_current():
    """Constant sources, a node that only capacitors hold, coils in parallel, lines with and without a resistance."""
    net = qt.Circuit("direct current")
    net.add_voltage_source("V", "p", "0", 800, r_series=0.05).add_voltage_source("W", "far", "0", qt.step(750))
    net.add_line("L1", "p", "q", length_km=60, r_ohm_per_km=0.02, l_h_per_km=1e-3, c_f_per_km=12e-9)
    net.add_line("L2", "q", "u", length_km=50, l_h_per_km=1e-3, c_f_per_km=12e-9)
    net.add_inductor("A", "u", "w", 2e-3).add_inductor("B", "u", "w", 6e-3).add_resistor("Rw", "w", "far", 3)
    net.add_resistor("load", "q", "0", 40).add_current_source("I", "w", "0", 25)
    net.add_capacitor("C1", "q", "n", 30e-6).add_capacitor("C2", "n", "0", 10e-6)
    return net.add_capacitor("C3", "w", "n", 1e-6)


NETWORKS = [three_frequencies, line_and_transformer, lossless_lines, direct_current]


def samples(run):
    """All voltages in volts and currents in amperes, by time."""
    return np.column_stack([run.voltages, *run.currents.values()])


def feeder(source, r=2.0, henry=5e-3, load=10.0, farad=50e-6):
    net = qt.Circuit("feeder").add_voltage_source("V", "s", "0", source, r_series=r)
    return (net.add_inductor("L", "s", "out", henry).add_resistor("load", "out", "0", load)
            .add_capacitor("C", "out", "0", farad))


# ------------------------------------------------------------ the network stays as it is
@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("build", NETWORKS)
def test_every_cycle_repeats_the_first(build, loop):
    run = qt.simulate(build(), DT, 5 / 60, start="steady", **loop)
    values = samples(run)
    np.testing.assert_allclose(values[CYCLE:], values[:-CYCLE], atol=1e-10 * np.abs(values).max())
    assert np.abs(run.voltages[0]).max() > 0.1 * np.abs(run.voltages).max()
    assert run.residual.max() < 1e-10


@pytest.mark.parametrize("build", NETWORKS)
def test_both_loops_begin_alike(build):
    fixed, events = (samples(qt.simulate(build(), DT, 1 / 60, start="steady", **loop.values[0])) for loop in LOOPS)
    np.testing.assert_allclose(events, fixed, atol=1e-10 * np.abs(fixed).max())


@pytest.mark.parametrize("build, seconds", [(three_frequencies, 1), (direct_current, 2)])
def test_a_run_from_rest_arrives_there(build, seconds):
    rest, steady = qt.simulate(build(), DT, seconds), qt.simulate(build(), DT, 1 / 60, start="steady")
    np.testing.assert_allclose(samples(rest)[-CYCLE - 1:], samples(steady), atol=1e-9)


def test_only_the_flux_of_a_transformer_takes_longer():
    """After two seconds a constant part of the flux is left, which decays within a minute. All else has settled."""
    rest, steady = (qt.simulate(line_and_transformer(), DT, end, start=start)
                    for end, start in ((2.0, "rest"), (1 / 60, "steady")))
    left = samples(rest)[-CYCLE - 1:] - samples(steady)
    assert 5 < np.abs(left).max() < 20 and np.abs(left - left.mean(axis=0)).max() < 0.05
    assert np.abs(steady.voltages).max() > 1e5


def test_waves_on_their_way_arrive_in_a_short_run():
    """A wave needs 0.51 ms for the line, and the run ends before."""
    short, long = (qt.simulate(lossless_lines(), DT, end, start="steady") for end in (0.4e-3, 5e-3))
    np.testing.assert_allclose(samples(short), samples(long)[:len(short.t)], atol=1e-13)


# --------------------------------------------------------------------- circuit theory
def test_phasors_and_second_order():
    """The network follows the trapezoidal rule, so its steady state approaches the phasors like dt squared."""
    z = 2 + 1j * W * 5e-3 + 1 / (1 / 10 + 1j * W * 50e-6)
    amps, errors = 100 * np.exp(1j * np.radians(25 - 90)) / z, []
    for dt in (50e-6, 25e-6):
        run = qt.simulate(feeder(qt.sine(100, 60, 25)), dt, 0.05, start="steady")
        errors.append(np.abs(run.i("L") - (amps * np.exp(1j * W * run.t)).real).max())
    assert errors[0] < 1e-4 * abs(amps) and errors[0] / errors[1] == pytest.approx(4, abs=0.01)


@pytest.mark.parametrize("source, volts", [
    (12, 12), (qt.step(12), 12), (qt.step(12, t_on=-1), 12), (qt.step(12, t_on=1e-3), 0), (qt.sine(12, 0, 30), 6)])
def test_constant_source(source, volts):
    run = qt.simulate(feeder(source), 1e-5, 0.9e-3, start="steady")
    np.testing.assert_allclose(run.v("out"), volts * 10 / 12, atol=1e-12)
    np.testing.assert_allclose(run.i("L"), volts / 12, atol=1e-12)
    np.testing.assert_allclose(run.i("C"), 0, atol=1e-12)


def test_a_sine_can_turn_backwards():
    ways = [samples(qt.simulate(feeder(source), DT, 1e-3, start="steady"))
            for source in (qt.sine(10, -60, 40), qt.sine(-10, 60, -40))]
    np.testing.assert_allclose(*ways, atol=1e-12)


def test_direct_current_by_hand():
    run = qt.simulate(direct_current(), 1e-5, 1e-4, start="steady")
    # Node q: 0.05 + 1.2 ohm from 800 V, 40 ohm to ground, 3 ohm from 750 V behind the lossless line and the coils,
    # and 25 A that leave behind them
    q = (800 / 1.25 + 750 / 3 - 25) / (1 / 1.25 + 1 / 40 + 1 / 3)
    for node in "quw":
        np.testing.assert_allclose(run.v(node), q, rtol=1e-12)
    into = (q - 750) / 3 + 25
    np.testing.assert_allclose(run.i("L2.start"), into, rtol=1e-10)
    np.testing.assert_allclose(run.i("L2.end"), -into, rtol=1e-10)
    np.testing.assert_allclose([run.i("A"), run.i("B")], [[into * 3 / 4], [into / 4]] * np.ones(len(run.t)), rtol=1e-10)
    np.testing.assert_allclose(run.i("L1.start"), (800 - q) / 1.25, rtol=1e-10)
    np.testing.assert_allclose(run.v("n"), q * 31 / 41, rtol=1e-12)  # no charge ever reached this node


# ---------------------------------------------------------- what the sources were before
def sag(wave, start, end):
    def source(t):
        return wave(t) * (0.4 if start <= t < end else 1.0)
    return source


def test_a_function_tells_what_it_was_before():
    wave = qt.sine(325, 50, 10)
    source = sag(wave, 20e-3, 60e-3)
    with pytest.raises(ValueError, match="V: .*before_start"):
        qt.simulate(feeder(source), 1e-4, 0.1, start="steady")
    source.before_start = wave
    run, plain = (qt.simulate(feeder(given), 1e-4, 0.1, start="steady") for given in (source, wave))
    np.testing.assert_array_equal(samples(run)[:200], samples(plain)[:200])
    assert np.abs(run.v("out"))[300:600].max() < 0.5 * np.abs(plain.v("out")).max()


def test_several_waves_add_up():
    parts = [qt.sine(100, 50, 20), qt.sine(8, 250, 90), 3.0]
    source = lambda t: parts[0](t) + parts[1](t) + 3.0
    source.before_start = parts
    run = samples(qt.simulate(feeder(source), 1e-4, 0.1, start="steady"))
    np.testing.assert_allclose(run[200:], run[:-200], atol=1e-10)
    single = [samples(qt.simulate(feeder(part), 1e-4, 0.1, start="steady")) for part in parts]
    np.testing.assert_allclose(run, sum(single), atol=1e-10)


def test_the_function_has_to_continue_what_it_was():
    source = sag(qt.sine(325, 50, 10), 0.0, 1.0)
    source.before_start = qt.sine(325, 50, 10)
    with pytest.raises(ValueError, match="V: the source is 22.57.* at t = 0, but before_start gives 56.4"):
        qt.simulate(feeder(source), 1e-4, 0.1, start="steady")


@pytest.mark.parametrize("change, message", [
    (lambda net: net.add_voltage_source("E", "x", "0", 5).add_inductor("Lx", "x", "0", 1e-3),
     "constant voltage lies between 'x' and ground, and only inductors"),
    (lambda net: net.add_current_source("I", "0", "x", 1).add_capacitor("Cx", "x", "out", 1e-6),
     "constant current of a source has no way back except through capacitors"),
    (lambda net: net.add_voltage_source("E", "x", "0", qt.sine(1, 30e3), r_series=1),
     "too long for a source of 30000 Hz"),
])
def test_no_steady_state(change, message):
    net = feeder(qt.sine(100, 60))
    change(net)
    with pytest.raises(ValueError, match=message):
        qt.simulate(net, 2e-5, 1e-3, start="steady")


def test_resonance_without_losses(monkeypatch):
    dt = 1 / 60 / 4  # tan(w dt / 2) is 1 up to rounding. Then a coil and a capacitor of dt / 2 cancel each other
    monkeypatch.setattr(_steady, "math", SimpleNamespace(pi=pi, tan=lambda x: 1.0))
    net = qt.Circuit("resonance").add_current_source("I", "0", "x", qt.sine(1, 60))
    net.add_inductor("L", "x", "0", dt / 2).add_capacitor("C", "x", "0", dt / 2)
    with pytest.raises(ValueError, match="resonate at the 60 Hz"):
        qt.simulate(net, dt, 0.1, start="steady")


def test_names_of_the_starts():
    with pytest.raises(ValueError, match="'rest', 'steady' or 'pscad', not 'warm'"):
        qt.simulate(feeder(1.0), 1e-5, 1e-3, start="warm")


# ---------------------------------------------------- changes, solvers and voltage bounds
def test_a_node_without_a_connection_is_named():
    net = feeder(qt.sine(100, 60)).add_switch("S", "out", "x", closed=False).add_resistor("Rx", "x", "y", 1)
    with pytest.raises(ValueError, match="at t = 0 s node.*'x', 'y'.* no conductive path"):
        qt.simulate(net, 1e-5, 1e-3, start="steady", events=[qt.SwitchEvent(1e-4, "S", True)])


def test_the_first_sample_comes_before_a_change_at_the_start():
    net = feeder(12.0).add_switch("fault", "out", "0", on_ohm=0.1, closed=False)
    run = qt.simulate(net, 1e-5, 0.05, start="steady", events=[qt.SwitchEvent(0.0, "fault", True)])
    assert run.v("out")[0] == pytest.approx(10) and run.v("out")[-1] == pytest.approx(12 / (2 + 10 / 101) * 10 / 101)
    assert [(event.time_s, event.closed) for event in run.events] == [(0.0, True)]


def test_a_quantum_solver_goes_on_from_there():
    hhl = qt.DiagonalScaling(qt.HHLSolver(8, refine_iters=4))
    for net in (feeder(qt.sine(100, 60, 25)), direct_current()):
        run, exact = qt.simulate(net, 5e-5, 0.02, hhl, start="steady"), qt.simulate(net, 5e-5, 0.02, start="steady")
        np.testing.assert_allclose(samples(run), samples(exact), atol=1e-6 * np.abs(samples(exact)).max())


def test_voltage_bound():
    """The bound compares two runs that begin alike, so it also holds from the steady state."""
    net, target = feeder(qt.sine(100, 60, 25)), qt.VoltageTolerance("out", 1e-3, max_refinements=10, on_failure="raise")
    run = qt.simulate(net, 5e-5, 0.02, qt.HHLSolver(6), start="steady", accuracy=target)
    assert run.accuracy.met and run.max_error(qt.simulate(net, 5e-5, 0.02, start="steady"), "out") <= 1e-3
    with pytest.raises(ValueError, match="start='rest' or 'steady'"):
        qt.simulate(net, 5e-5, 0.02, start="pscad", accuracy=target)


# ------------------------------------------------------------ what joins the network at t = 0
def board():
    net = qt.Circuit("switchboard")
    for k, angle in enumerate((0, -120, 120)):
        net.add_voltage_source(f"V{k}", f"g{k}", "0", qt.sine(VOLTS, 60, angle), r_series=5e-3)
        net.add_inductor(f"X{k}", f"g{k}", LOAD[k], 30e-6).add_resistor(f"R{k}", LOAD[k], "0", 2.0)
    return net


MOTOR = dict(rated_va=50e3, rated_v=480, frequency_hz=60, poles=4, stator_r_pu=0.02, stator_x_pu=0.08,
             magnetizing_x_pu=3.0, rotor_r_pu=0.025, rotor_x_pu=0.1, inertia_s=0.3)


@pytest.mark.parametrize("join, current", [
    (lambda net: net.add_induction_motor("M", LOAD, **MOTOR), "M.a"),
    (lambda net: net.add_model("M", "la", lambda t, v: v / 5), "M"),
    (lambda net: net.add_diode("M", "la", "dc", forward_v=0.7).add_resistor("Rdc", "dc", "0", 5), "M"),
])
def test_machines_models_and_diodes_start_at_zero(join, current):
    net = board()
    join(net)
    run, alone = (qt.simulate(each, 5e-5, 0.05, start="steady") for each in (net, board()))
    assert run.v("la")[0] == pytest.approx(alone.v("la")[0], rel=1e-5)
    assert abs(run.i(current)[0]) < 1e-3 and np.abs(run.i(current)).max() > 10


def test_a_model_starts_like_one_that_a_switch_connects():
    """A resistor as a model joins right after the first sample, as if a switch closed."""
    net, other = board().add_model("M", "la", lambda t, v: v / 5), board().add_switch("M", "la", "0", 5, closed=False)
    run = qt.simulate(net, 1e-5, 0.02, start="steady")
    closed = qt.simulate(other, 1e-5, 0.02, start="steady", events=[qt.SwitchEvent(0.0, "M", True)])
    np.testing.assert_allclose(run.v("la"), closed.v("la"), atol=1e-9)


def test_battery_and_inverter_begin_in_step():
    """The battery has its voltage at once, and the inverter knows the angle and the size of the voltage."""
    net = board()
    net.add_battery("B", "plus", "0", open_circuit_v=[(0, 700), (1, 900)], capacity_ah=50, soc=0.6, r_ohm=0.02,
                    rc=[(0.03, 5.0)])
    net.add_capacitor("Cdc", "plus", "0", 5e-3).add_resistor("Rdc", "plus", "0", 100)
    net.add_grid_following_inverter("PV", LOAD, rated_va=50e3, rated_v=480, frequency_hz=60, dc=("plus", "0"),
                                    p_w=lambda t: 40e3 * np.interp(t, (0.05, 0.1), (0, 1)))
    run = qt.simulate(net, 2e-5, 0.15, start="steady")
    idle = run.t < 0.05
    np.testing.assert_allclose(run.v("plus")[idle], 820 * 100 / 100.05, rtol=1e-4)
    np.testing.assert_allclose(run.signals["PV.hz"][idle], 60, atol=0.02)
    np.testing.assert_allclose(run.signals["PV.p"][idle], 0, atol=100)
    assert run.signals["PV.p"][-1] == pytest.approx(40e3, rel=1e-3)
    assert run.signals["B.soc"][0] == 0.6 > run.signals["B.soc"][-1]


def test_a_grid_following_inverter_delivers_its_power_within_a_cycle():
    net = board().add_grid_following_inverter("PV", LOAD, rated_va=50e3, rated_v=480, frequency_hz=60, p_w=40e3)
    run = qt.simulate(net, 5e-5, 0.1, start="steady")
    np.testing.assert_allclose(run.signals["PV.p"][run.t > 1 / 60], 40e3, rtol=0.01)
    assert abs(run.signals["PV.p"][0]) < 100


def test_a_grid_forming_inverter_takes_over_the_voltage():
    """From rest it finds no voltage at t = 0 and has to build one up."""
    net = board().add_grid_forming_inverter("B", LOAD, rated_va=50e3, rated_v=480, frequency_hz=60, start_s=0)
    steady, rest = (qt.simulate(net, 5e-5, 0.1, start=start) for start in ("steady", "rest"))
    cycle = steady.t < 1 / 60
    np.testing.assert_allclose(steady.signals["B.v"][cycle], steady.signals["B.v"][0], rtol=1e-3)
    rated = sqrt(2) * 50e3 / (sqrt(3) * 480)
    steady, rest = (max(np.abs(run.i(f"B.{phase}")).max() for phase in "abc") for run in (steady, rest))
    assert steady < 0.1 * rated and rest > rated


# ------------------------------------------------------------------- the exact solutions
@pytest.fixture(scope="module")
def study():
    """The script that compares faults with exact solutions."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("validate_steady_start")


def test_faults_against_exact_solutions(study):
    rows = list(study.validate(steps=(40e-6, 20e-6)))
    coarse, fine = ({(row["case"], row["quantity"]): row for row in rows if row["dt_s"] == dt} for dt in (40e-6, 20e-6))
    assert len(coarse) == len(fine) == 7
    for key, row in fine.items():
        assert row["error_before"] <= 1e-6 * max(row["peak_before"], 1) and row["max_error"] < 5e-3 * row["peak"]
        if "line," not in key[0]:  # its travel times are no whole numbers of steps at 40 us
            assert 3 < coarse[key]["max_error"] / row["max_error"] < 5
