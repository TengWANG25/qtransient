"""Runs that keep only the results that the user chooses."""

import tracemalloc

import numpy as np
import pytest

import qtransient as qt
from qtransient import _record

MOTOR = dict(rated_va=50e3, rated_v=480, frequency_hz=60, poles=4, stator_r_pu=0.02, stator_x_pu=0.1,
             magnetizing_x_pu=3.0, rotor_r_pu=0.02, rotor_x_pu=0.1, inertia_s=0.2, load_pu=0.5)
MACHINE = dict(rated_va=200e3, rated_v=480, frequency_hz=60, poles=4, xd_pu=1.8, xq_pu=1.7, xd1_pu=0.3, xq1_pu=0.55,
               xd2_pu=0.25, xq2_pu=0.25, xl_pu=0.2, ra_pu=0.003, td10_s=8.0, tq10_s=0.4, td20_s=0.03, tq20_s=0.05,
               inertia_s=2.0)
PHASES = list(zip("abc", (0, -120, 120)))


class Servers(qt.Model):
    """A load whose current follows its power with a delay, and which counts the energy."""

    states = {"amps": 0.0, "_joules": 0.0}

    def __init__(self, watts):
        self.watts = watts

    def currents(self, t, v, x):
        return x[0]

    def derivatives(self, t, v, x):
        return [(self.watts / max(v, 100.0) - x[0]) / 1e-3, v * x[0]]

    def outputs(self, t, v, x):
        return {"volts": v, "watts": v * x[0]}


def grid(net, volts=480, ohm=0.01):
    """A source with an impedance at the nodes a, b and c."""
    for phase, angle in PHASES:
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(volts * np.sqrt(2 / 3), 60, angle), r_series=ohm)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, ohm / 30)
        net.add_resistor(f"load.{phase}", phase, "0", 100 * ohm)
    return net


def fixed():
    """A network that never changes, with every kind of source, a line and a transformer."""
    net = qt.Circuit("fixed")
    for phase, angle in PHASES:
        net.add_voltage_source(f"ideal {phase}", f"s{phase}", "0", qt.sine(100, 60, angle))
        net.add_resistor(f"R{phase}", f"s{phase}", f"p{phase}", 1.0)
        net.add_resistor(f"load.{phase}", f"q{phase}", "0", 20.0)
        net.add_capacitor(f"C{phase}", f"q{phase}", "0", 1e-5)
    net.add_transformer("T", ["pa", "pb", "pc"], ["ka", "kb", "kc"], "Dyn1", rated_va=1e3, hv_v=120, lv_v=120,
                        frequency_hz=60, reactance_pu=0.1, resistance_pu=0.01, lv_neutral="0")
    net.add_line("line", ["ka", "kb", "kc"], ["qa", "qb", "qc"], length_km=30, r_ohm_per_km=(0.05, 0.36),
                 l_h_per_km=(1.3e-3, 3.5e-3), c_f_per_km=(8.9e-9, 6.2e-9))
    net.add_voltage_source("norton", "x", "0", qt.sine(50, 60), r_series=2.0)
    net.add_inductor("coil", "x", "qa", 0.1)
    net.add_current_source("I", "0", "qb", qt.sine(1, 60))
    return net, {}


def switched():
    """Breakers, a rectifier with diodes and a control that reads and records."""
    net = grid(qt.Circuit("switched"))
    net.add_rectifier("D", ["a", "b", "c"], "plus", "minus")
    net.add_capacitor("C", "plus", "minus", 1e-3)
    net.add_resistor("dc.load", "plus", "minus", 5.0)
    net.add_resistor("ground", "minus", "0", 1e4)
    net.add_switch("fault", "a", "0", on_ohm=0.05, closed=False)

    def control(now):
        now.record("ripple", now.vdiff("plus", "minus"))
        if now.step % 50 == 0:
            now.record("load", now.i("dc.load"))
        if now.i("fault") > 1000:
            now.trip("fault")

    return net, dict(control=control, events=[qt.SwitchEvent(6.0123e-3, "fault", True)])


def machines():
    """Generators with different controls, motors, inverters, a battery and a user-defined model."""
    net = grid(qt.Circuit("machines"))
    nodes = ["a", "b", "c"]
    net.add_synchronous_generator("G1", nodes, **MACHINE, p_w=80e3, exciter=qt.SEXS(), governor=qt.TGOV1(),
                                  stabilizer=qt.IEEEST())
    net.add_synchronous_generator("G2", nodes, **MACHINE, p_w=50e3, hold_s=0.05, neutral="0")
    net.add_induction_motor("M", nodes, **MOTOR, running=True)
    net.add_grid_following_inverter("PV", nodes, rated_va=50e3, rated_v=480, frequency_hz=60, p_w=30e3)
    net.add_grid_forming_inverter("GFM", nodes, rated_va=50e3, rated_v=480, frequency_hz=60, p_w=20e3, start_s=0.02)
    net.add_battery("B", "plus", "minus", open_circuit_v=900.0, capacity_ah=50, soc=0.6, r_ohm=0.02,
                    rc=[(0.01, 10.0)])
    net.add_resistor("ground", "minus", "0", 1e4)
    net.add_grid_following_inverter("BESS", nodes, rated_va=50e3, rated_v=480, frequency_hz=60, p_w=25e3,
                                    dc=("plus", "minus"))
    net.add_model("servers", "a", Servers(5e3), reference="b")

    def control(now):
        if now.step == 700:
            now.set("PV.p", 10e3)
        now.record("speed", now.signal("G1.rpm") + now.signal("M.rpm"))

    return net, dict(control=control)


#: Each network with its time step. In 1500 steps every inverter and generator has begun to work.
STUDIES = {"fixed": (fixed, 20e-6), "switched": (switched, 20e-6), "machines": (machines, 50e-6)}


def names_of(run):
    return [*run.nodes, *run.currents, *run.signals]


def compare(part, full, keep):
    """The chosen results are those of the full run, bit by bit and in the same order."""
    keep = set(keep)
    assert part.nodes == [name for name in full.nodes if name in keep]
    assert list(part.currents) == [name for name in full.currents if name in keep]
    assert part.voltages.shape == (len(full.t), len(part.nodes))
    for name in part.nodes:
        np.testing.assert_array_equal(part.v(name), full.v(name))
    for name in part.currents:
        np.testing.assert_array_equal(part.i(name), full.i(name))
    for name in part.signals:
        np.testing.assert_array_equal(part.signals[name], full.signals[name])
    for name in ("t", "residual", "residual_inf_a"):
        np.testing.assert_array_equal(getattr(part, name), getattr(full, name))
    assert part.events == full.events


@pytest.fixture(scope="module", params=STUDIES)
def study(request):
    """A run that kept everything."""
    build, dt = STUDIES[request.param]
    net, more = build()
    full = qt.simulate(net, dt, 1500 * dt, **more)
    assert full.keep is None and len(full.t) == 1501

    def again(keep):
        net, more = build()
        return qt.simulate(net, dt, 1500 * dt, keep=keep, **more)

    recorded = [name for name in full.signals if name in ("ripple", "load", "speed")]
    return full, again, recorded


@pytest.mark.parametrize("seed", range(4))
def test_chosen_results_are_those_of_the_full_run(study, seed):
    full, again, recorded = study
    choose = np.random.default_rng(seed)
    keep = [name for name in names_of(full) if name not in recorded and choose.random() < 0.3]
    # A name also stands for what follows it after a dot, so leave out those that would bring others
    keep = [name for name in keep if not any(other.startswith(name + ".") for other in names_of(full))]
    part = again(choose.permutation(keep).tolist())
    compare(part, full, keep)
    assert list(part.signals) == [name for name in full.signals if name in {*keep, *recorded}]
    assert sorted(part.keep) == sorted(keep)


def test_only_what_a_control_records_remains(study):
    full, again, recorded = study
    part = again([])
    compare(part, full, [])
    assert part.nodes == [] and part.currents == {} and list(part.signals) == recorded and part.keep == ()


@pytest.mark.parametrize("rows", [1, 64, 128])
def test_results_do_not_depend_on_the_size_of_the_tables(study, rows, monkeypatch):
    """The samples move to the results in portions. Their number is a matter of speed only."""
    full, again, _ = study
    sizes = []
    monkeypatch.setattr(_record, "MOST", max(rows, 64))
    monkeypatch.setattr(_record, "BATCH", min(rows, 64))
    monkeypatch.setattr(_record, "NUMBERS", 1 if rows == 1 else 10**9)
    monkeypatch.setattr(_record.Record, "move", lambda self, move=_record.Record.move: (
        sizes.append(self.size), move(self)))
    part = again(None)
    assert set(sizes) == {rows} and len(sizes) == int(np.ceil(len(full.t) / rows))
    assert part.nodes == full.nodes and list(part.currents) == list(full.currents)
    assert list(part.signals) == list(full.signals) and part.events == full.events
    np.testing.assert_array_equal(part.voltages, full.voltages)
    for name in full.currents:
        np.testing.assert_array_equal(part.i(name), full.i(name))
    for name in full.signals:  # generators calculate theirs for several samples at once
        np.testing.assert_allclose(part.signals[name], full.signals[name], rtol=1e-13, atol=1e-9)
    np.testing.assert_allclose(part.residual, full.residual, rtol=0, atol=1e-12)


@pytest.mark.parametrize("steps", [1, 62, 63, 64, 65, 127, 128])
@pytest.mark.parametrize("control", [None, lambda now: now.record("last", now.step)])
def test_runs_of_any_length(steps, control, monkeypatch):
    monkeypatch.setattr(_record, "NUMBERS", 1)
    net = qt.Circuit()
    net.add_voltage_source("V", "a", "0", lambda t: t, r_series=1.0)
    net.add_resistor("R", "a", "0", 3.0)
    run = qt.simulate(net, 1.0, steps, control=control)
    np.testing.assert_allclose(run.v("a"), 0.75 * run.t, rtol=1e-14)
    np.testing.assert_allclose(run.i("V"), 0.25 * run.t, rtol=1e-14)
    if control:
        np.testing.assert_array_equal(run.signals["last"], np.arange(steps + 1))


@pytest.mark.parametrize("start", ["rest", "steady", "pscad"])
def test_every_start_and_the_first_sample(start):
    net, _ = fixed()
    full = qt.simulate(net, 20e-6, 5e-3, start=start)
    looped = qt.simulate(net, 20e-6, 5e-3, start=start, control=lambda now: None)
    keep = ["qa", "norton", "ideal b", "T.hv.a", "line.end.c", "I"]
    for run, more in ((full, {}), (looped, dict(control=lambda now: None))):
        compare(qt.simulate(net, 20e-6, 5e-3, start=start, keep=keep, **more), run, keep)


@pytest.mark.parametrize("sections", [3, 120])  # with dense and with sparse matrices
def test_free_nodes_that_only_lines_connect(sections):
    """No resistor, inductor or capacitor ends at a free node here, and no current source at all."""
    net = qt.Circuit()
    net.add_voltage_source("V", "n0", "0", qt.sine(1e3, 50))
    net.add_resistor("R", "n0", "0", 10.0)
    for k in range(sections):
        net.add_line(f"line{k}", f"n{k}", f"n{k + 1}", length_km=20, r_ohm_per_km=0.05, l_h_per_km=1.3e-3,
                     c_f_per_km=8.9e-9)
    keep = ["n2", "V", "line1.end"]
    full = qt.simulate(net, 20e-6, 5e-3, control=lambda now: None)
    compare(qt.simulate(net, 20e-6, 5e-3, control=lambda now: None, keep=keep), full, ["n2", "V", "line1.end"])
    np.testing.assert_allclose(full.voltages, qt.simulate(net, 20e-6, 5e-3).voltages, atol=1e-9)
    assert full.residual_inf_a.max() < 1e-12


def test_quantum_solvers_and_the_accuracy_bound():
    net = qt.Circuit()
    net.add_voltage_source("V", "a", "0", 1.0, r_series=1.0)
    net.add_resistor("R", "a", "b", 1.0)
    net.add_capacitor("C", "b", "0", 1e-3)
    target = qt.VoltageTolerance("b", atol_v=1e-6)
    more = dict(solver=qt.HHLSolver(clock_qubits=6), accuracy=target)
    full, part = qt.simulate(net, 1e-3, 5e-3, **more), qt.simulate(net, 1e-3, 5e-3, keep="C", **more)
    compare(part, full, ["C"])
    assert part.accuracy.met and part.accuracy.error_bound_v == full.accuracy.error_bound_v
    assert part.keep == ("C",)


def test_names_and_patterns():
    net, more = machines()

    def kept(*keep):
        run = qt.simulate(net, 20e-6, 1e-3, keep=keep, **more)
        return [name for name in names_of(run) if name != "speed"]

    everything = [name for name in names_of(qt.simulate(net, 20e-6, 1e-3, **more)) if name != "speed"]
    assert len(everything) > 100 and kept("*") == everything
    assert kept("a") == ["a"]
    assert kept("M.rpm", "G1.rpm", "M.rpm") == ["G1.rpm", "M.rpm"]
    assert kept("M") == ["M.a", "M.b", "M.c", "M.rpm", "M.load", "M.torque", "M.p", "M.q"]
    assert kept("G?.efd") == ["G1.efd", "G2.efd"]
    assert kept("*.rpm") == ["G1.rpm", "G2.rpm", "M.rpm"]
    assert kept("G1.?") == ["G1.a", "G1.b", "G1.c", "G1.v", "G1.p", "G1.q"]
    assert kept("B") == ["B", "B.soc"]  # a current and a signal, but no node inside the battery
    assert kept("load") == ["load.a", "load.b", "load.c"]
    assert kept("?") == [name for name in everything if len(name.split(".")[0]) == 1]
    assert kept("0", "gnd", "servers.watts") == ["servers.watts"]


def test_signs_and_wildcards_in_names():
    net = qt.Circuit()
    net.add_voltage_source("V", "bus[1]", "0", 1.0, r_series=1.0)
    for node in ("bus1", "x*y", "xzy", "n+"):
        net.add_resistor(f"to {node}", "bus[1]", node, 1.0)
        net.add_resistor(f"from {node}", node, "0", 1.0)
    for keep, nodes in (("bus[1]", ["bus[1]"]), ("x*y", ["x*y"]), ("x?y", ["x*y", "xzy"]), ("n+", ["n+"])):
        assert qt.simulate(net, 1e-3, 2e-3, keep=keep).nodes == nodes
    assert qt.simulate(net, 1e-3, 2e-3, keep=(f"to {node}" for node in ("n+", "bus1"))).keep == ("to n+", "to bus1")


def test_unknown_names_stop_before_the_run():
    net, more = machines()
    calls = []
    more["control"] = calls.append
    for keep, message in ((["G1.rpn"], "named 'G1.rpn'. Did you mean 'G1.rpm'"), ("G3", "named 'G3'. Did you mean 'G"),
                          (["a", "*.speed"], r"fits '\*.speed'"), ([""], "named ''"),
                          (["peak"], "What a control records is kept in any case")):
        with pytest.raises(ValueError, match=message):
            qt.simulate(net, 20e-6, 1e-3, keep=keep, **more)
    assert not calls
    net, _ = fixed()
    with pytest.raises(ValueError, match="no node, element or signal is named 'T.hv.x'. Did you mean 'T.hv"):
        qt.simulate(net, 20e-6, 1e-3, keep=["T.hv.x"])
    for keep in (3, ["qa", 3], [None], b"qa"):
        with pytest.raises(TypeError, match="keep must be a name or a sequence of names"):
            qt.simulate(net, 20e-6, 1e-3, keep=keep)


def test_a_result_says_what_it_did_not_keep():
    net, _ = fixed()
    run = qt.simulate(net, 20e-6, 1e-3, keep=["qa", "load"])
    with pytest.raises(KeyError, match="did not keep the voltage of 'qb', only those of .'qa'"):
        run.v("qb")
    with pytest.raises(KeyError, match="did not keep the current of 'Ra', only those of .'load.a'"):
        run.i("Ra")
    with pytest.raises(KeyError, match="'load' has several currents"):
        run.i("load")
    np.testing.assert_array_equal(run.v("0"), 0.0)
    full = qt.simulate(net, 20e-6, 1e-3)
    assert run.max_error(full) == 0.0
    with pytest.raises(KeyError, match="no node named 'zz'; nodes are"):
        full.v("zz")


def ladder(sections=300):
    net = qt.Circuit("ladder")
    net.add_voltage_source("V", "n0", "0", qt.sine(1e3, 50), r_series=1.0)
    for k in range(sections):
        net.add_resistor(f"R{k}", f"n{k}", f"m{k}", 0.01)
        net.add_inductor(f"L{k}", f"m{k}", f"n{k + 1}", 1e-5)
        net.add_capacitor(f"C{k}", f"n{k + 1}", "0", 1e-8)
    return net


@pytest.mark.parametrize("control", [None, lambda now: now.record("last", now.v("n300"))])
def test_memory(control):
    """A run needs little more memory than its results. With a choice they no longer grow with the network."""
    net = ladder()

    def peak(steps, **more):
        tracemalloc.start()
        try:
            run = qt.simulate(net, 1e-6, steps * 1e-6, control=control, **more)
            return tracemalloc.get_traced_memory()[1], run
        finally:
            tracemalloc.stop()

    peak(10)  # what stays in memory after the first run does not count
    most, full = peak(2500)
    size = 8 * 2501 * len(names_of(full))
    assert size > 30e6
    assert size < most < 1.3 * size
    short, part = peak(1000, keep="n300")
    long, _ = peak(5000, keep="n300")
    np.testing.assert_array_equal(part.v("n300"), full.v("n300")[:1001])
    assert max(short, long) < 0.3 * size
    assert (long - short) / 4000 < 100  # bytes for each step, and all results have 12,000


def test_results_that_do_not_fit_into_memory():
    nodes = {f"n{k}": k for k in range(1000)}
    with pytest.raises(MemoryError, match=r"1000 voltages, currents and signals of this run need 8e\+07 GB.*keep"):
        _record.Record(None, 10**13, nodes, {}, 1000)
