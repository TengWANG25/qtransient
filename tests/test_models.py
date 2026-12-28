"""Models that users write: against built-in elements, exact solutions and differential equations."""

import cmath
import csv
import importlib
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt
from qtransient.probe import voltage_probe
from qtransient.switching import simulate_switched

ROOT = Path(__file__).resolve().parents[1]
ABC = ("a", "b", "c")


class Resistor(qt.Model):
    def __init__(self, ohm):
        self.ohm = ohm

    def currents(self, t, v, x):
        return v / self.ohm


class Coil(qt.Model):
    """Resistor and inductor in series."""

    states = {"amps": 0.0}

    def __init__(self, ohm, henry):
        self.ohm, self.henry = ohm, henry

    def currents(self, t, v, x):
        return x[0]

    def derivatives(self, t, v, x):
        return (v - self.ohm * x[0]) / self.henry

    def outputs(self, t, v, x):
        return {"watts": v * x[0]}


class Snubber(qt.Model):
    """Resistor and capacitor in series."""

    states = {"volts": 0.0}

    def __init__(self, ohm, farad):
        self.ohm, self.farad = ohm, farad

    def currents(self, t, v, x):
        return (v - x[0]) / self.ohm

    def derivatives(self, t, v, x):
        return [(v - x[0]) / self.ohm / self.farad]


def feeder(farad=20e-6):
    """A sine source, an inductor and a capacitor. The models go to node a."""
    net = qt.Circuit("feeder")
    net.add_voltage_source("V", "s", "0", qt.sine(325, 50, 90), r_series=0.1)
    net.add_inductor("L", "s", "a", 1e-3)
    return net.add_capacitor("C", "a", "0", farad) if farad else net


def dc_bus(model=None, **options):
    net = qt.Circuit("380 V DC feeder")
    net.add_voltage_source("V", "in", "0", 380, r_series=0.05)
    net.add_inductor("L", "in", "bus", 50e-6)
    net.add_capacitor("C", "bus", "0", 5e-3)
    return net if model is None else net.add_model("servers", "bus", model, **options)


def servers(t, v, watts=20e3, lowest=200):
    return watts * v / np.maximum(v, lowest) ** 2


@pytest.fixture(scope="module")
def study():
    """The script that compares three models with differential equations."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("validate_models")


# ------------------------------------------------------------ against built-in elements
def busy(own):
    """Switches and a diode around three linear loads, which are models or built-in elements."""
    net = feeder()
    net.add_switch("S", "a", "b")
    net.add_inductor("Lb", "a", "b", 5e-3)
    net.add_resistor("Rb", "b", "0", 500)
    net.add_switch("F", "b", "0", on_ohm=0.2, closed=False)
    net.add_diode("D", "b", "d")
    net.add_capacitor("Cd", "d", "0", 100e-6)
    net.add_resistor("Rd", "d", "0", 40)
    if own:
        net.add_model("r", "b", Resistor(30.0))
        net.add_model("rl", "b", Coil(2.0, 20e-3))
        return net.add_model("rc", "b", Snubber(3.0, 50e-6), reference="a")
    net.add_resistor("r", "b", "0", 30.0)
    net.add_resistor("rl", "b", "m", 2.0).add_inductor("ll", "m", "0", 20e-3)
    return net.add_resistor("rc", "b", "n", 3.0).add_capacitor("cc", "n", "a", 50e-6)


@pytest.mark.parametrize("events", [False, True])
def test_linear_models_give_the_same_samples_as_elements(events):
    """Every kind of step takes part: trapezoidal ones and those after a change, also between two samples."""
    times = [(5.0123e-3, "S", False), (7.7e-3, "F", True), (9.991e-3, "F", False), (12e-3, "S", True)] if events else []
    events = [qt.SwitchEvent(*each) for each in times]
    theirs, ours = (qt.simulate(busy(own), 50e-6, 40e-3, events=events) for own in (False, True))
    for node in "abd":
        np.testing.assert_allclose(ours.v(node), theirs.v(node), atol=1e-8)
    for name in ("r", "rl", "rc", "V", "D"):
        np.testing.assert_allclose(ours.i(name), theirs.i(name), atol=1e-8)
    assert len(ours.events) == len(theirs.events) > 4
    for a, b in zip(ours.events, theirs.events):
        assert (a.resistor, a.closed) == (b.resistor, b.closed) and a.time_s == pytest.approx(b.time_s, abs=1e-12)
    assert ours.residual_inf_a.max() < 1e-8


@pytest.mark.parametrize("start", ["rest", "pscad"])
@pytest.mark.parametrize("solver", ["lu", qt.LUSolver()])
def test_the_same_with_another_start_or_solver(start, solver):
    def build(own):
        net = feeder()
        if own:
            return net.add_model("load", "a", Coil(2.0, 20e-3))
        return net.add_resistor("load", "a", "m", 2.0).add_inductor("Lm", "m", "0", 20e-3)

    ours = qt.simulate(build(True), 50e-6, 20e-3, solver=solver, start=start)
    theirs = qt.simulate(build(False), 50e-6, 20e-3, start=start)
    np.testing.assert_allclose(ours.v("a"), theirs.v("a"), atol=1e-8)
    np.testing.assert_allclose(ours.i("load"), theirs.i("load"), atol=1e-8)


def test_a_model_at_a_line_a_transformer_and_a_rectifier():
    def build(own):
        net = qt.Circuit("plant")
        high, low, far = (["%s%s" % (side, phase) for phase in ABC] for side in "hlf")
        for node, angle in zip(high, (0, -120, 120)):
            net.add_voltage_source(f"V{node}", f"s{node}", "0", qt.sine(11e3, 60, angle), r_series=0.1)
            net.add_inductor(f"L{node}", f"s{node}", node, 1e-3)
        net.add_line("W", high, far, length_km=20, r_ohm_per_km=(0.05, 0.36), l_h_per_km=(1.3e-3, 3.5e-3),
                     c_f_per_km=(9e-9, 6e-9))
        net.add_transformer("T", far, low, "Dyn1", rated_va=2.5e6, hv_v=13.8e3, lv_v=480, frequency_hz=60,
                            reactance_pu=0.06, resistance_pu=0.01)
        net.add_rectifier("R", low, "plus", "minus", forward_v=1)
        net.add_capacitor("Cdc", "plus", "minus", 5e-3).add_resistor("Rdc", "plus", "minus", 2.0)
        for node in low:
            if own:
                net.add_model(f"load {node}", node, Coil(0.3, 0.4e-3))
            else:
                net.add_resistor(f"load {node}", node, f"m{node}", 0.3).add_inductor(f"M{node}", f"m{node}", "0", 0.4e-3)
        return net

    ours, theirs = (qt.simulate(build(own), 50e-6, 50e-3) for own in (True, False))
    for name in ("load la", "W.start.b", "T.hv.c", "R.dc"):
        np.testing.assert_allclose(ours.i(name), theirs.i(name), atol=1e-6)
    np.testing.assert_allclose(ours.vdiff("plus", "minus"), theirs.vdiff("plus", "minus"), atol=1e-6)


def test_terminals_and_references():
    """Three terminals in delta, and the current that an ideal source delivers into a model."""
    def build(own):
        net = qt.Circuit("delta")
        for node, angle in zip(ABC, (0, -120, 120)):
            net.add_voltage_source(f"V{node}", node, "0", qt.sine(325, 50, angle))
        net.add_resistor("R", "a", "n", 5.0).add_resistor("Rn", "n", "0", 5.0)
        if own:
            net.add_model("two", ["b", "n"], Resistor(np.array([4.0, 8.0])), reference="a")
            return net.add_model("load", ABC, Resistor(np.array([10.0, 20.0, 30.0])), reference=["b", "c", "a"])
        for name, n1, n2, ohm in (("load.a", "a", "b", 10), ("load.b", "b", "c", 20), ("load.c", "c", "a", 30),
                                  ("two.1", "b", "a", 4), ("two.2", "n", "a", 8)):
            net.add_resistor(name, n1, n2, ohm)
        return net

    ours, theirs = (qt.simulate(build(own), 1e-4, 20e-3) for own in (True, False))
    for name in ("load.a", "load.b", "load.c", "two.1", "two.2", "Va", "Vb", "Vc"):
        np.testing.assert_allclose(ours.i(name), theirs.i(name), atol=1e-9)
    with pytest.raises(KeyError, match="load.a, load.b, load.c"):
        ours.i("load")


def test_names_of_the_terminals():
    class Named(Resistor):
        terminals = "in", "out"

    net = feeder().add_resistor("R", "a", "b", 1.0).add_model("X", ["a", "b"], Named(5.0))
    run = qt.simulate(net, 1e-4, 1e-3, control=lambda now: now.record("sum", now.i("X.in") + now.i("X.out")))
    np.testing.assert_allclose(run.signals["sum"], run.i("X.in") + run.i("X.out"))
    with pytest.raises(ValueError, match=r"Named has 2 terminals \(in, out\), but got 3 nodes"):
        net.add_model("Y", ["a", "b", "s"], Named(5.0))


# --------------------------------------------------------------------- nonlinear models
def test_constant_power_settles_at_the_exact_voltage():
    run = qt.simulate(dc_bus(servers), 10e-6, 50e-3)
    volts = (380 + sqrt(380 ** 2 - 4 * 0.05 * 20e3)) / 2
    assert run.v("bus")[-1] == pytest.approx(volts, abs=1e-6)
    assert run.i("servers")[-1] == pytest.approx(20e3 / volts, abs=1e-6)
    np.testing.assert_allclose(run.i("servers")[1:], servers(0, run.v("bus")[1:]), rtol=1e-7)


def test_one_model_can_stand_for_many_devices():
    """Models see each other through the network. Together or apart they give the same result."""
    watts = np.array([5e3, 12e3, 3e3, 8e3])

    def build(together):
        net, nodes = dc_bus(), [f"rack {k}" for k in range(4)]
        for k, node in enumerate(nodes):
            net.add_resistor(f"cable {k}", "bus", node, 0.01 * (k + 1)).add_capacitor(f"C{k}", node, "0", 1e-3)
        if together:
            return net.add_model("racks", nodes, lambda t, v: servers(t, v, watts))
        for k, node in enumerate(nodes):
            net.add_model(f"racks.{k + 1}", node, lambda t, v, k=k: servers(t, v, watts[k]))
        return net

    one, four = (qt.simulate(build(together), 20e-6, 30e-3) for together in (True, False))
    for k in range(4):
        np.testing.assert_allclose(one.i(f"racks.{k + 1}"), four.i(f"racks.{k + 1}"), atol=1e-7)
        assert one.v(f"rack {k}")[-1] * one.i(f"racks.{k + 1}")[-1] == pytest.approx(watts[k], rel=1e-9)


@pytest.mark.parametrize("exponent", [5, 25, 60])
def test_a_steep_characteristic_holds_at_every_sample(exponent):
    """A surge arrester at a node with inductors only, where nothing softens it."""
    def arrester(t, v):
        return 10 * np.sign(v) * abs(v / 400) ** exponent

    net = feeder(farad=None).add_resistor("R", "a", "0", 1e3).add_model("A", "a", arrester)
    run = qt.simulate(net, 20e-6, 40e-3, events=[qt.ResistanceEvent(8.013e-3, "R", 1e6)])
    np.testing.assert_allclose(run.i("A")[1:], arrester(0, run.v("a")[1:]), rtol=1e-6, atol=1e-7)
    assert run.residual_inf_a.max() < 1e-7


class Lag(qt.Model):
    """Current that follows the voltage with a time constant and saturates. The second state adds up the energy."""

    states = {"amps": 0.0, "joules": 0.0}

    def __init__(self, siemens, tau, limit):
        self.siemens, self.tau, self.limit = siemens, tau, limit

    def currents(self, t, v, x):
        return x[0] + 0.01 * self.siemens * v

    def derivatives(self, t, v, x):
        return [(self.limit * np.tanh(self.siemens * v / self.limit) - x[0]) / self.tau, v * x[0]]


def random_network(seed):
    """Up to six nodes with one to three different models and a fault. Return the network, its models and events."""
    rng = np.random.default_rng(seed)
    volts, amps, hertz, count = 10 ** rng.uniform(1, 5), 10 ** rng.uniform(0, 3), rng.choice([0, 50, 60]), rng.integers(2, 7)
    ohm = volts / amps
    net = qt.Circuit(f"random {seed}")
    sine = qt.sine(volts, hertz or 1, rng.uniform(0, 360))
    net.add_voltage_source("V", "s", "0", sine if hertz else lambda t: volts * (1 - np.exp(-1e3 * t)), 0.02 * ohm)
    net.add_inductor("Ls", "s", "0n", 0.05 * ohm / 314)
    for k in range(count):
        before, share = f"{rng.integers(0, max(k, 1))}n", 10 ** rng.uniform(-2, 0)
        if k and rng.random() < 0.5:
            net.add_resistor(f"R{k}", before, f"{k}n", ohm * share)
        elif k:
            net.add_inductor(f"L{k}", before, f"{k}n", ohm / 314 * share)
        if rng.random() < 0.6:
            net.add_capacitor(f"C{k}", f"{k}n", "0", 10 ** rng.uniform(-3, 0) / ohm / 314)
        net.add_resistor(f"G{k}", f"{k}n", "0", ohm * 10 ** rng.uniform(0, 3))
    kinds = []
    for m in range(rng.integers(1, 4)):
        kind, node = rng.choice(["arrester", "power", "resistor", "lag"]), f"{rng.integers(0, count)}n"
        a, b, exponent = rng.uniform(0, 1), 10 ** rng.uniform(-4, -2), rng.choice([3, 9, 25, 51])
        if kind == "arrester":
            model = lambda t, v, top=volts * (0.6 + 0.9 * a), e=exponent: amps * np.sign(v) * np.abs(v / top) ** e
        elif kind == "power":  # with a capacitor, as in a real converter
            low, watts = volts * (0.3 + 0.4 * a), 15 * b * volts * amps
            model = lambda t, v, low=low, watts=watts: watts * v / np.maximum(np.abs(v), low) ** 2
            net.add_capacitor(f"Cin{m}", node, "0", watts / low ** 2 * 5e-3)
        elif kind == "resistor":
            model = lambda t, v, g=10 ** (2 * a - 1) / ohm: v * g * (1 + 0.5 * np.sin(500 * t))
        else:
            model = Lag((0.05 + 0.45 * a) / ohm, b, amps * (1 - 0.9 * a))
        net.add_model(f"M{m}", node, model)
        kinds.append((f"M{m}", node, model))
    net.add_switch("F", f"{rng.integers(0, count)}n", "0", on_ohm=0.05 * ohm, closed=False)
    on, off = np.sort(rng.uniform(5e-3, 25e-3, 2))
    return net, kinds, [qt.SwitchEvent(on, "F", True), qt.SwitchEvent(off, "F", False)], rng.choice([10e-6, 50e-6, 100e-6])


@pytest.mark.parametrize("seed", [108, 170, 315, 334, 518, 532, 714, 836, 1070, 1318, 2059, 2114])
def test_random_networks_satisfy_the_equations_of_their_models(seed):
    """In these networks a simpler search finds no solution, or takes a wrong one for a solution."""
    net, models, events, dt = random_network(seed)
    run = qt.simulate(net, dt, 30e-3, events=events)
    largest = max(abs(run.i(name)).max() for name in ("V", *(name for name, *_ in models)))
    for name, node, model in models:
        states = (run.signals[f"{name}.amps"],) if isinstance(model, Lag) else ()
        given = model.currents(run.t, run.v(node), states) if states else model(run.t, run.v(node))
        np.testing.assert_allclose(run.i(name)[1:], given[1:], atol=1e-6 * largest)
    assert run.residual_inf_a.max() < 1e-6 * largest


def test_a_state_can_follow_a_steep_characteristic(study):
    """The energy in the arrester begins below 1e-290 J and ends at 28 kJ."""
    run = study.Line().run(50e-6)
    joules, power = run.signals["A1.joules"], run.v("a1") * run.i("A1")
    assert joules[-1] == pytest.approx(27.6e3, rel=0.03)
    assert joules[-1] == pytest.approx(np.sum(power) * run.t[1], rel=1e-3)
    assert 0 < joules[25] < 1e-20


def test_models_without_a_disturbance_stay_at_rest():
    """An inner voltage equal to that of the node leaves only rounding errors in the current."""
    class Inverter(Coil):
        def derivatives(self, t, v, x):
            return (v - 300.0 - self.ohm * x[0]) / self.henry

    net = qt.Circuit("standby").add_voltage_source("V", "a", "0", 300.0)
    net.add_resistor("R", "a", "b", 1.0).add_model("I", "b", Inverter(0.1, 1e-3))
    run = qt.simulate(net, 1e-5, 20e-3)
    assert abs(run.i("I")[-1]) < 1e-3 * abs(run.i("I")).max()


def test_errors_shrink_with_the_square_of_the_step(study):
    """Motor, servers and arrester against their differential equations, through faults between two samples."""
    ends = {"motor": 20e-3, "servers": 25e-3, "arrester": 15e-3}
    for name, end in ends.items():
        errors = {}
        case, options = study.CASES[name]
        for r in study.rows((50e-6, 20e-6), {name: (case, options)}, end):
            errors.setdefault(r["quantity"], []).append(r["max_error"] / r["peak"])
        assert len(errors) == len(case.quantities)
        for quantity, (coarse, fine) in errors.items():
            assert coarse < 0.05 and fine < 1.4 * coarse / 2.5 ** 2, (name, quantity, coarse, fine)


def test_a_control_with_a_source_acts_one_step_late(study):
    late, joint = (study.rows((10e-6,), {name: study.CASES[name]}, 25e-3)
                   for name in ("servers, one step late", "servers"))
    for a, b in zip(late, joint):
        assert a["quantity"] == b["quantity"] and a["max_error"] > 5 * b["max_error"]


def test_recorded_errors_match_the_script(study):
    with (ROOT / "benchmarks/models.csv").open(encoding="utf-8") as stream:
        recorded = {(r["case"], r["quantity"], round(1e6 * float(r["dt_s"]))): r for r in csv.DictReader(stream)}
    motor = study.CASES["motor"][0]
    assert len(recorded) == 4 * sum(len(case.quantities) for case, _ in study.CASES.values()) + 3 * len(motor.quantities)
    few = {name: study.CASES[name] for name in ("servers", "servers, one step late", "arrester")}
    for r in study.rows((20e-6,), few) + study.quantum((0, 1)):
        kept = recorded[r["case"], r["quantity"], round(1e6 * r["dt_s"])]
        assert float(kept["max_error"]) == pytest.approx(r["max_error"], rel=1e-3)
        assert float(kept["peak"]) == pytest.approx(r["peak"], rel=1e-4)
        assert int(kept["solves"]) == r["solves"]


def test_the_motor_reaches_its_equivalent_circuit(study):
    """In steady state current, torque and speed follow from one phase of the motor with its slip."""
    motor = study.InductionMotor(**study.MOTOR, load=lambda speed: 150.0 * (speed / 180) ** 2)
    motor.states["speed"] = 180.0
    net = qt.Circuit("motor")
    for phase, angle in zip(ABC, (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", phase, "0", qt.sine(460 * sqrt(2 / 3), 60, angle))
    net.add_resistor("R", "a", "n", 1.0).add_resistor("Rn", "n", "0", 1.0).add_model("M", ABC, motor)
    run = qt.simulate(net, 50e-6, 0.6)
    rpm, torque = run.signals["M.rpm"][-1], run.signals["M.torque"][-1]
    slip, w = 1 - rpm / 1800, 2 * pi * 60
    rotor = 0.228 / slip + 0.302j
    amps = 460 / sqrt(3) / (0.087 + 0.302j + 1 / (1 / 13.08j + 1 / rotor))
    cycle = run.t > 0.6 - 1 / 60 + 1e-6
    rms = sqrt(np.mean(run.i("M.a")[cycle] ** 2))
    assert rms == pytest.approx(abs(amps), rel=1e-3)
    through_rotor = abs(amps * 13.08j / (13.08j + rotor))
    assert torque == pytest.approx(3 * through_rotor ** 2 * 0.228 / slip / (w / 2), rel=1e-3)
    assert torque == pytest.approx(150 * (rpm * pi / 30 / 180) ** 2, rel=1e-3)
    assert 0.01 < slip < 0.05


# ------------------------------------------------------- changes during a run
class Tripping(Resistor):
    def __init__(self, ohm, at, after):
        super().__init__(ohm)
        self.at, self.after = at, after

    def update(self, t, v, x):
        if t > self.at - 1e-9:
            self.ohm = self.after


def test_update_and_set_act_like_an_event():
    """The load changes at a node with inductors only. An error at the jump would ring from sample to sample."""
    def build(model=None):
        net = feeder().add_inductor("L2", "a", "b", 2e-3).add_resistor("big", "b", "0", 5e3)
        return net.add_model("load", "b", model) if model else net.add_resistor("load", "b", "0", 20.0)

    def control(now):
        if now.step == 150:
            now.set("load.ohm", 200)

    exact = qt.simulate(build(), 20e-6, 10e-3, events=[qt.ResistanceEvent(3e-3, "load", 200.0)])
    net = build(Tripping(20.0, 3e-3, 200.0))
    for run in (qt.simulate(net, 20e-6, 10e-3), qt.simulate(net, 20e-6, 10e-3),  # the second run starts alike
                qt.simulate(build(Resistor(20.0)), 20e-6, 10e-3, control=control)):
        np.testing.assert_allclose(run.v("b"), exact.v("b"), atol=1e-8)
    # A given solver keeps its matrix and takes two half steps after the jump
    fine = qt.simulate(net, 1e-6, 10e-3).v("b")[-1]
    errors = [abs(qt.simulate(net, dt, 10e-3, solver=qt.LUSolver()).v("b")[-1] - fine) for dt in (20e-6, 10e-6)]
    assert errors[1] < 0.4 * errors[0] < 0.5


def test_every_run_starts_with_the_same_model():
    model = Tripping(20.0, 1e-3, 5.0)
    net = feeder().add_model("load", "a", model)
    qt.simulate(net, 1e-5, 2e-3, control=lambda now: now.set("load.after", 7.0))
    assert vars(model) == {"ohm": 20.0, "at": 1e-3, "after": 5.0}

    def broken(now):
        now.set("load.ohm", 1.0)
        if now.step == 5:
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        qt.simulate(net, 1e-5, 2e-3, control=broken)
    assert model.ohm == 20.0


def test_signals_and_settings():
    class Heater(qt.Model):
        states = {"kelvin": 293.0}
        gain = 2.0

        def __init__(self, shape):
            self.shape, self._hidden, self.label = shape, 1.0, "heater"

        def currents(self, t, v, x):
            return self.gain * self.shape(t) * v / 50

        def derivatives(self, t, v, x):
            return [v * self.currents(t, v, x) - 0.1 * (x[0] - 293)]

        def outputs(self, t, v, x):
            return {"watts": v * self.currents(t, v, x)}

    seen = []

    def control(now):
        seen.append((now.signal("H.kelvin"), now.signal("H.watts")))
        if now.step == 50:
            now.set("H.shape", 0.5)  # a function of time becomes a constant
            now.set("H.gain", 1)

    net = feeder().add_model("H", "a", Heater(lambda t: 1.0))
    run = qt.simulate(net, 1e-4, 10e-3, control=control)
    np.testing.assert_allclose(seen, np.column_stack([run.signals["H.kelvin"], run.signals["H.watts"]]))
    np.testing.assert_allclose(run.i("H")[1:51], run.v("a")[1:51] * 2 / 50, atol=1e-7)
    np.testing.assert_allclose(run.i("H")[51:], run.v("a")[51:] / 100, atol=1e-7)
    assert run.signals["H.kelvin"][0] == 293.0 and run.signals["H.kelvin"][-1] > 293.5
    for name in ("H.label", "H._hidden", "H.kelvin", "H.x", "X.gain"):
        with pytest.raises(KeyError, match="Set-points of this circuit: H.gain, H.shape"):
            qt.simulate(net, 1e-4, 1e-3, control=lambda now, name=name: now.set(name, 1.0))
    with pytest.raises(ValueError, match="'H.kelvin' is a signal of 'H' already"):
        qt.simulate(net, 1e-4, 1e-3, control=lambda now: now.record("H.kelvin", 1.0))


def test_a_jump_in_the_current_gives_a_warning():
    """No exact solution exists at the threshold. The run stays on one side of it and goes on."""
    def hard(t, v):
        return 20e3 / v if v > 200 else 0.0

    net = dc_bus()
    net.elements[-1] = qt.Circuit().add_capacitor("C", "bus", "0", 1e-3).elements[0]
    net.add_model("servers", "bus", hard)
    with pytest.warns(RuntimeWarning, match=r"'servers' jump with its voltages or states. So 1 of \d+ solutions"):
        run = qt.simulate(net, 10e-6, 50e-3)
    assert run.v("bus")[-1] == pytest.approx(377.35, abs=0.01)
    assert run.residual_inf_a.max() < 1e-6


def test_an_integrator_that_stops_at_a_limit():
    """The slope of the state jumps when the controller reaches its limit, and back when it leaves it."""
    class Controller(qt.Model):
        states = {"integral": 0.0}
        limit = 40.0

        def currents(self, t, v, x):
            return min(max(0.5 * (v - 370) + x[0], -self.limit), self.limit) if v > 300 else 0.0

        def derivatives(self, t, v, x):
            error = v - 370
            wanted = 0.5 * error + x[0]
            return 0.0 if v < 300 or (abs(wanted) > self.limit and wanted * error > 0) else 2000 * error

    def build():
        net = qt.Circuit("dc").add_voltage_source("V", "in", "0", lambda t: 372 + 8 * np.sin(200 * t), r_series=0.05)
        net.add_inductor("L", "in", "bus", 50e-6).add_capacitor("C", "bus", "0", 5e-3)
        return net.add_resistor("R", "bus", "0", 10).add_model("C1", "bus", Controller())

    with pytest.warns(RuntimeWarning, match="'C1' jump with its voltages or states"):
        coarse, fine = (qt.simulate(build(), dt, 80e-3) for dt in (50e-6, 5e-6))
    late = fine.t > 10e-3
    assert fine.i("C1")[late].max() == pytest.approx(40, abs=1e-6) and fine.i("C1")[late].min() < 39
    wanted = 0.5 * (fine.v("bus") - 370) + fine.signals["C1.integral"]
    assert 40 < wanted[late].max() < 42  # without the limit the integral would go on growing
    np.testing.assert_allclose(coarse.v("bus")[201:], fine.v("bus")[2010::10], atol=0.2)


# -------------------------------------------------------------------- other linear solvers
def small_motor(study):
    net = qt.Circuit("motor")
    for phase, angle in zip(ABC, (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(460 * sqrt(2 / 3), 60, angle), r_series=0.02)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, 0.2e-3)
    return net.add_model("M", ABC, study.InductionMotor(**study.MOTOR, load=study.pump))


def test_a_quantum_solver_solves_one_system_per_step(study):
    """The models stay out of the nodal matrix. So the solver prepares it once and needs one solve per step."""
    exact = qt.simulate(small_motor(study), 50e-6, 20e-3)
    solver = qt.DiagonalScaling(qt.HHLSolver(clock_qubits=8))
    run = qt.simulate(small_motor(study), 50e-6, 20e-3, solver=solver)
    assert run.solver["name"] == "diagonal(hhl)" and run.solver["quantum_calls"] == 400 + 3  # one for each terminal
    assert 1e-6 < abs(run.i("M.a") - exact.i("M.a")).max() < 1e-3 * abs(exact.i("M.a")).max()
    better = qt.DiagonalScaling(qt.HHLSolver(clock_qubits=8, refine_iters=2))
    run = qt.simulate(small_motor(study), 50e-6, 20e-3, solver=better)
    assert abs(run.i("M.a") - exact.i("M.a")).max() < 1e-6
    assert run.residual_inf_a.max() < 1e-5


def test_vqls_runs_a_model():
    exact, run = (qt.simulate(dc_bus(servers), 10e-6, 1e-3, solver=solver) for solver in ("lu", qt.VQLSSolver(seed=1)))
    assert run.solver["quantum_calls"] == 100 + 1 and run.max_error(exact) < 0.01


def test_a_model_does_not_magnify_the_error_of_a_solver():
    """The same load as a model and as a resistor in the nodal matrix."""
    errors = []
    for net in (dc_bus(Resistor(7.2)), dc_bus().add_resistor("servers", "bus", "0", 7.2)):
        exact, run = (qt.simulate(net, 10e-6, 5e-3, solver=solver) for solver in ("lu", qt.HHLSolver(clock_qubits=8)))
        errors.append(run.max_error(exact))
    assert errors[0] == pytest.approx(errors[1], rel=0.02) and errors[0] > 1


def test_controls_and_ready_made_models_run_with_other_solvers():
    """They only set sources, so the nodal matrix stays the same."""
    net = feeder()
    net.add_current_source("I", "a", "0", 0.0).add_resistor("R", "a", "0", 50.0)

    def control(now):
        now.source("I", 0.02 * now.v("a"))

    exact, run = (qt.simulate(net, 1e-5, 5e-3, solver=solver, control=control)
                  for solver in ("lu", qt.HHLSolver(clock_qubits=9, refine_iters=3)))
    assert run.max_error(exact) < 1e-2
    np.testing.assert_allclose(run.i("I")[2:], 0.02 * run.v("a")[1:-1], rtol=1e-12)

    net = qt.Circuit("battery storage")
    for phase, angle in zip(ABC, (0, -120, 120)):
        full = qt.sine(480 * sqrt(2 / 3), 60, angle)
        net.add_voltage_source(f"V{phase}", f"g{phase}", "0", lambda t, full=full: min(t / 0.02, 1) * full(t), 2e-3)
        net.add_inductor(f"L{phase}", f"g{phase}", phase, 100e-6)
    net.add_battery("B", "plus", "0", open_circuit_v=760.0, capacity_ah=100, r_ohm=5e-3, rise_s=5e-3)
    net.add_capacitor("Cdc", "plus", "0", 10e-3)
    net.add_grid_following_inverter("PV", ABC, rated_va=1e6, rated_v=480, frequency_hz=60, dc=("plus", "0"),
                                    p_w=lambda t: 8e5 * min(max((t - 0.04) / 0.02, 0), 1))
    better = qt.DiagonalScaling(qt.HHLSolver(clock_qubits=12, refine_iters=2))
    exact, run = (qt.simulate(net, 50e-6, 0.1, solver=solver) for solver in ("lu", better))
    assert run.max_error(exact) < 1e-3
    assert run.signals["PV.p"][-1] == pytest.approx(8e5, rel=1e-3)


@pytest.mark.parametrize("act", [lambda now: now.switch("S", False), lambda now: now.trip("S"),
                                 lambda now: now.resistance("S", 2.0), lambda now: now.switch("S", False, at=5e-4)])
def test_only_the_default_solver_can_switch(act):
    net = feeder().add_switch("S", "a", "0", on_ohm=10.0).add_model("load", "a", Resistor(5.0))
    with pytest.raises(ValueError, match="'S' can only change with the default solver"):
        qt.simulate(net, 1e-5, 1e-3, solver=qt.LUSolver(), control=act)
    with pytest.raises(ValueError, match="events and diodes need the default solver"):
        qt.simulate(net, 1e-5, 1e-3, solver=qt.LUSolver(), events=[qt.SwitchEvent(1e-4, "S", False)])


def test_a_benchmark_accepts_models():
    report = qt.benchmark(dc_bus(servers), 10e-6, 1e-3, "bus", {"refined": qt.HHLSolver(clock_qubits=8, refine_iters=2)},
                          current="servers")
    reference, refined = report.rows
    assert reference["max_error_v"] == 0 and 0 < refined["max_error_v"] < 0.1
    assert refined["max_error_a"] > 0 and refined["logical_calls"] >= 101


# ------------------------------------------------------------------- what users see
def test_summary_and_nodes():
    net = feeder().add_model("load", "a", Coil(1.0, 1e-3)).add_model("f", ["b", "c"], servers, reference="s")
    text = net.summary()
    assert text.startswith("Circuit 'feeder': 5 elements, 4 nodes")
    assert "X load     a -> 0  model Coil with 1 state\n" in text and "X f        b,c -> s  model servers" in text
    assert net.nodes == ["s", "a", "b", "c"]
    with pytest.raises(ValueError, match=r"node\(s\) \['b', 'c'\] have no conductive path"):
        qt.simulate(net, 1e-5, 1e-3)


class Bad(qt.Model):
    """Returns what the test asks for."""

    def __init__(self, currents=0.0, derivatives=None, outputs=None, states=None):
        self.given = currents, derivatives, outputs or {}
        self.states = states or {}

    def currents(self, t, v, x):
        return self.given[0](v) if callable(self.given[0]) else self.given[0]

    def derivatives(self, t, v, x):
        return self.given[1](v) if callable(self.given[1]) else self.given[1]

    def outputs(self, t, v, x):
        return self.given[2](t) if callable(self.given[2]) else self.given[2]


@pytest.mark.parametrize("model, error, message", [
    (Bad([1.0, 2.0]), ValueError, r"X: currents\(\) must return 1 values, one for each terminal, not 2"),
    (Bad(1j), TypeError, r"X: currents\(\) must return real numbers"),
    (Bad(None), TypeError, r"X: currents\(\) must return real numbers"),
    (Bad(float("nan")), ArithmeticError, "the model 'X' gives no finite values at t = 1e-05 s"),
    (Bad(0, 5.0, states={"p": 0, "q": 0}), ValueError, r"derivatives\(\) must return 2 values, one for each state, not 1"),
    (Bad(0, lambda v: 1 / v, states={"p": 0}), ValueError, r"X: derivatives\(\) must be finite at rest"),
    (Bad(outputs=[1.0]), TypeError, r"X: outputs\(\) must return a dictionary"),
    (Bad(outputs=lambda t: {"early" if t < 5e-5 else "late": 1.0}), ValueError, "must return the same names"),
    (Bad(0, 0.0, outputs={"p": 1.0}, states={"p": 0}), ValueError, "a state and an output have the same name"),
    (lambda t, v: 1e6 / float(v), ArithmeticError, "found no solution for the model 'X' and the network"),
    (qt.Model(), NotImplementedError, r"Model needs a method currents\(self, t, v, x\)"),
])
def test_mistakes_in_a_model(model, error, message):
    with pytest.raises(error, match=message):
        qt.simulate(feeder().add_model("X", "a", model), 1e-5, 1e-3)


def test_a_model_with_states_needs_derivatives():
    class Forgotten(qt.Model):
        states = {"p": 0.0}

        def currents(self, t, v, x):
            return x[0]

    with pytest.raises(NotImplementedError, match=r"Forgotten has states, so it needs a method derivatives"):
        qt.simulate(feeder().add_model("X", "a", Forgotten()), 1e-5, 1e-3)


def test_zero_can_stand_for_no_current_at_all():
    run = qt.simulate(feeder().add_resistor("R", "a", "b", 1.0).add_model("X", ["a", "b"], lambda t, v: 0), 1e-5, 1e-3)
    assert not run.i("X.1").any() and not run.i("X.2").any()


@pytest.mark.parametrize("change, error, message", [
    (dict(name=""), ValueError, "non-empty string"),
    (dict(name="L"), ValueError, "duplicate element name 'L'"),
    (dict(model=Coil), TypeError, r"give an object of the class, for example Coil\(...\)"),
    (dict(model=5), TypeError, r"a subclass of qtransient.Model or a function f\(t, v\)"),
    (dict(nodes=[]), ValueError, "give at least one node"),
    (dict(nodes=["a", 1]), ValueError, "node names must be non-empty strings"),
    (dict(nodes=["a", "s"], reference=["0"]), ValueError, "one reference for all nodes or one for each"),
    (dict(reference="a"), ValueError, "a node and its reference must differ"),
    (dict(nodes="gnd"), ValueError, "a node and its reference must differ"),
    (dict(model=Bad(states=["p"])), TypeError, "states must be a dictionary"),
    (dict(model=Bad(states={"a.b": 0})), ValueError, "'a.b' cannot be the name of a state"),
    (dict(model=Bad(states={"p": float("inf")})), ValueError, "every state needs a finite value at the start"),
])
def test_mistakes_in_a_call(change, error, message):
    net = feeder()
    with pytest.raises(error, match=message):
        net.add_model(**{**dict(name="X", nodes="a", model=Resistor(1.0)), **change})
    assert net.nodes == ["s", "a"] and not net._controlled


def test_one_object_for_each_device():
    model = Resistor(5.0)
    net = feeder().add_model("one", "a", model)
    with pytest.raises(ValueError, match="this model is in the circuit already"):
        net.add_model("two", "a", model)
    qt.simulate(feeder().add_model("other", "a", model), 1e-5, 1e-4)  # another circuit can have it


def test_studies_of_linear_circuits_refuse_a_model():
    def build(angle=0.0):
        return feeder().add_model("load", "a", Resistor(5.0))

    for call in (lambda: qt.voltage_gain(build(), 1e-5, 1e-3, "a"), lambda: voltage_probe(build(), 1e-5, 3, "a"),
                 lambda: simulate_switched(build(), 1e-5, 1e-3, []),
                 lambda: qt.compare_histories(build(), 1e-5, 1e-3, "lu", "a")):
        with pytest.raises(ValueError, match="a user-defined model needs qtransient.simulate"):
            call()
    with pytest.raises(ValueError, match="accuracy needs the fixed linear network"):
        qt.simulate(build(), 1e-5, 1e-3, accuracy=qt.VoltageTolerance("a", 1e-3))
    with pytest.raises(ValueError, match="superposition needs a linear circuit"):
        qt.closing_angle_peaks(build, [0.0, 45.0], 1e-5, 1e-3)
    peaks = qt.closing_angle_peaks(build, [0.0, 45.0], 1e-5, 1e-3, method="simulate")
    assert peaks.shape == (2,) and (peaks > 0).all()


def test_space_vectors_of_the_example(study):
    """The motor takes currents that add up to zero, and positive power while it speeds up."""
    run = study.Motor().run(50e-6, 40e-3)
    amps = np.array([run.i(f"M.{phase}") for phase in ABC])
    np.testing.assert_allclose(amps.sum(axis=0), 0, atol=1e-9)
    vector = 2 / 3 * sum(run.i(f"M.{phase}") * cmath.exp(2j * pi * k / 3) for k, phase in enumerate(ABC))
    assert abs(vector).max() > 400 and run.signals["M.speed"][-1] > 5
