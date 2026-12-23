"""Three-phase transformers against nameplate tests, sequence networks and hand-built coils."""

import importlib
import itertools
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt
from qtransient.switching import simulate_switched
from qtransient.transformer import connections

HV, LV = ("ha", "hb", "hc"), ("la", "lb", "lc")
RATING = dict(rated_va=100e6, hv_v=230e3, lv_v=33e3, frequency_hz=60, reactance_pu=0.1)
LOSSES = dict(resistance_pu=0.006, magnetizing_pu=0.01, core_loss_pu=0.002)
OPERATOR = np.exp(2j * np.pi / 3)
GROUPS = [high + low + str(clock) for high, low in itertools.product(("D", "Y", "YN"), ("d", "y", "yn"))
          for clock in range(12) if ((high == "D") != (low == "d")) == (clock % 2 == 1)]


def network(group, *, source_v=230e3, ohm=1.0, loads=(), at=HV, **values):
    """Three sources behind a resistance on the nodes ``at`` of a transformer, and loads to ground."""
    net = qt.Circuit(group)
    for node, angle in zip(at, (0, -120, 120)):
        net.add_voltage_source("V" + node, node, "0", qt.sine(source_v * (2 / 3) ** 0.5, 60, angle), r_series=ohm)
    for node, load in loads:
        net.add_resistor("R" + node, node, "0", load)
    return net.add_transformer("T1", HV, LV, group, **{**RATING, **values})


def phasors(run, waves):
    """RMS phasors of the last 60 Hz cycle."""
    count = round(1 / 60 / (run.t[1] - run.t[0]))
    turn = np.exp(-2j * np.pi * 60 * run.t[-count:])
    return np.array([2 ** 0.5 * np.mean(wave[-count:] * turn) for wave in waves])


@pytest.mark.parametrize("group", GROUPS)
def test_clock_number_and_ratio(group):
    net = network(group, loads=[(node, 1e6) for node in LV])
    run = qt.simulate(net, 1 / 60 / 120, 0.05)
    high, low = (phasors(run, [run.v(node) for node in side]) @ [1, OPERATOR, OPERATOR ** 2] for side in (HV, LV))
    ratio = low / high * 230 / 33
    lag = -np.degrees(np.angle(ratio * np.exp(1j * np.pi / 6 * int(group.lstrip("DYNdyn")))))
    assert abs(lag) < 0.5
    assert abs(ratio) == pytest.approx(1, abs=0.01)


def test_every_winding_shares_its_core_with_one_other():
    for group in GROUPS:
        partners = [j for j, _ in connections(group)[2]]
        assert sorted(partners) == [0, 1, 2]


@pytest.mark.parametrize("group", ["YNyn0", "YNd1", "Dyn11", "Dd6"])
@pytest.mark.parametrize("fed", ["hv", "lv"])
def test_open_and_short_circuit_tests_give_the_nameplate_back(group, fed):
    values = dict(resistance_pu=0.02, magnetizing_pu=0.03, core_loss_pu=0.01)
    at, other, volts = (HV, LV, 230e3) if fed == "hv" else (LV, HV, 33e3)
    base = 100e6 / (3 ** 0.5 * volts)  # rated line current

    def measure(loads, source_v):
        net = network(group, source_v=source_v, ohm=1e-3, loads=loads, at=at, **values)
        run = qt.simulate(net, 1 / 60 / 400, 0.6)
        v, i = (phasors(run, waves) for waves in
                ([run.v(node) for node in at], [run.i(f"T1.{fed}.{phase}") for phase in "abc"]))
        return v, i

    v, i = measure([(node, 1e9) for node in other], volts)  # open circuit at the rated voltage
    assert (v @ i.conj()).real == pytest.approx(0.01 * 100e6, rel=0.01)
    assert (v @ i.conj()).imag == pytest.approx(0.03 * 100e6, rel=0.01)

    v, i = measure([(node, 1e-6) for node in other], 0.12 * volts)  # short circuit at a reduced voltage
    impedance = v / i / (volts / 3 ** 0.5 / base)
    assert impedance.real == pytest.approx(np.full(3, 0.02), rel=0.02)
    assert impedance.imag == pytest.approx(np.full(3, 0.1), rel=0.01)


def test_ground_fault_follows_the_sequence_networks():
    """A fault to ground behind a delta-wye transformer looks like a fault between two phases."""
    net = network("Dyn11", ohm=1e-3, loads=[("la", 1e-6), ("lb", 1e9), ("lc", 1e9)],
                  resistance_pu=0.02, magnetizing_pu=1e-4)
    run = qt.simulate(net, 1 / 60 / 400, 0.6)
    base = 100e6 / (3 ** 0.5 * np.array([230e3, 33e3]))
    fault, = abs(phasors(run, [run.i("Rla")])) / base[1]
    # The impedance of the transformer is the same in the positive, negative and zero sequence.
    assert fault == pytest.approx(3 / abs(3 * (0.02 + 0.1j)), rel=0.01)
    lines = phasors(run, [run.i("T1.hv." + phase) for phase in "abc"]) / base[0]
    assert abs(lines) == pytest.approx([fault / 3 ** 0.5, fault / 3 ** 0.5, 0], abs=0.01 * fault)
    assert abs(lines[0] + lines[1]) < 1e-3 * fault


def by_hand():
    """The transformer of the next tests, made of coupled coils and resistors with other names."""
    net = qt.Circuit("by hand")
    base_h, base_l = 230e3 ** 2 / 100e6, 3 * 33e3 ** 2 / 100e6  # wye and delta, ohm per winding
    omega = 2 * np.pi * 60
    mutual = (1 / 0.01 - 0.05) * (base_h * base_l) ** 0.5 / omega
    for node, angle in zip(HV, (0, -120, 120)):
        net.add_voltage_source("V" + node, node, "0", qt.sine(230e3 * (2 / 3) ** 0.5, 60, angle), r_series=1)
    for node, load in zip(LV, (12, 15, 20)):
        net.add_resistor("R" + node, node, "0", load)
    for k, (start, end) in enumerate((("la", "lb"), ("lb", "lc"), ("lc", "la"))):  # YNd1
        net.add_resistor(f"rh{k}", HV[k], f"h{k}", 0.003 * base_h).add_inductor(f"H{k}", f"h{k}", "0", 100 * base_h / omega)
        net.add_resistor(f"rl{k}", start, f"l{k}", 0.003 * base_l).add_inductor(f"L{k}", f"l{k}", end, 100 * base_l / omega)
        net.add_resistor(f"ch{k}", HV[k], "0", 1000 * base_h).add_resistor(f"cl{k}", start, end, 1000 * base_l)
        net.add_mutual_inductance(f"H{k}", f"L{k}", mutual)
    return net


@pytest.mark.parametrize("run", [
    lambda net: qt.simulate(net, 50e-6, 0.02),
    lambda net: qt.simulate(net, 50e-6, 0.02, start="pscad"),
    lambda net: qt.simulate(net, 50e-6, 0.02, control=lambda now: None),
    lambda net: qt.simulate(net, 50e-6, 0.02, events=[qt.ResistanceEvent(9.99e-3, "Rla", 1.0)]),
    lambda net: simulate_switched(net, 50e-6, 0.02, [qt.ResistanceEvent(10e-3, "Rla", 1.0)]),
], ids=["fixed", "pscad", "control", "events", "switched"])
def test_every_loop_agrees_with_coils_by_hand(run):
    ours = run(network("YNd1", loads=zip(LV, (12, 15, 20)), **LOSSES))
    hand = run(by_hand())
    for node in HV + LV:
        np.testing.assert_allclose(ours.v(node), hand.v(node), atol=1e-9 * 230e3)
    for k, phase in enumerate("abc"):
        after = "bca"[k]
        np.testing.assert_allclose(ours.i(f"T1.hv.{phase}"), hand.i(f"H{k}") + hand.i(f"ch{k}"), atol=1e-6)
        np.testing.assert_allclose(ours.i(f"T1.lv.{phase}{after}"), hand.i(f"L{k}") + hand.i(f"cl{k}"), atol=1e-6)
        np.testing.assert_allclose(ours.i(f"T1.lv.{phase}"), -hand.i(f"R{LV[k]}"), atol=1e-6)


def test_currents_that_a_control_sees():
    seen = []
    names = ["T1.hv.a", "T1.hv.ca", "T1.lv.b", "T1.lv.n"]
    net = network("Dyn11", loads=zip(LV, (12, 15, 20)), **LOSSES)
    run = qt.simulate(net, 50e-6, 0.01, control=lambda now: seen.append([now.i(name) for name in names]))
    np.testing.assert_allclose(seen, np.column_stack([run.i(name) for name in names]))
    phases = sum(run.i("T1.lv." + phase) for phase in "abc")
    np.testing.assert_allclose(run.i("T1.lv.n"), -phases, atol=1e-6)
    np.testing.assert_allclose(run.i("T1.hv.a"), run.i("T1.hv.ab") - run.i("T1.hv.ca"), atol=1e-6)
    np.testing.assert_allclose(sum(run.i("T1.hv." + phase) for phase in "abc"), 0, atol=1e-6)
    assert not any(":" in name for name in run.currents)
    with pytest.raises(KeyError, match="T1.hv.a, T1.hv.b"):
        run.i("T1")
    with pytest.raises(KeyError, match="T1.lv.n"):
        qt.simulate(net, 50e-6, 1e-3, control=lambda now: now.i("T1"))


def test_neutrals():
    loads = list(zip(LV, (12, 15, 20)))
    solid = qt.simulate(network("YNyn0", loads=loads), 50e-6, 0.02)
    net = network("YNyn0", loads=loads, hv_neutral="star").add_resistor("Rn", "star", "0", 1e-9)
    np.testing.assert_allclose(qt.simulate(net, 50e-6, 0.02).v("la"), solid.v("la"), rtol=1e-6, atol=1e-3)
    net = network("YNyn0", loads=loads, hv_neutral="star").add_resistor("Rn", "star", "0", 40)
    run = qt.simulate(net, 50e-6, 0.02)
    np.testing.assert_allclose(run.v("star"), -40 * run.i("T1.hv.n"), atol=1e-6)
    isolated = qt.simulate(network("Yyn0", loads=loads), 50e-6, 0.02)
    assert abs(isolated.v("T1.hv.n")).max() > 10e3  # the unbalanced load shifts the free star point
    np.testing.assert_allclose(sum(isolated.i("T1.hv." + phase) for phase in "abc"), 0, atol=1e-6)
    with pytest.raises(KeyError):
        isolated.i("T1.hv.n")


def test_a_delta_side_behind_an_open_breaker_needs_a_path_to_ground():
    def feeder(farad):
        net = qt.Circuit("energization")
        for node, angle in zip(HV, (90, -30, 210)):
            net.add_voltage_source("V" + node, "s" + node, "0", qt.sine(230e3 * (2 / 3) ** 0.5, 60, angle), r_series=1)
            net.add_switch("B" + node, "s" + node, node, closed=False)
            if farad:
                net.add_capacitor("C" + node, node, "0", farad)
        for node in LV:
            net.add_resistor("R" + node, node, "0", 20)
        return net.add_transformer("T1", HV, LV, "Dyn11", **RATING)

    close = [qt.SwitchEvent(5e-3, "B" + node, True) for node in HV]
    with pytest.raises(ValueError, match="small capacitor to ground"):
        qt.simulate(feeder(0), 20e-6, 0.04, events=close)
    run = qt.simulate(feeder(2e-9), 20e-6, 0.04, events=close)
    assert abs(run.v("la")[run.t < 5e-3]).max() == 0
    assert abs(run.v("la")[run.t > 0.02]).max() > 25e3


def test_summary_shows_one_line_for_a_transformer():
    net = network("Dyn11", loads=[("la", 5)])
    text = net.summary()
    assert "Circuit 'Dyn11': 5 elements" in text
    assert "T T1       ha,hb,hc -> la,lb,lc  Dyn11, 100 MVA, 230 kV to 33 kV, 60 Hz, 10 % reactance" in text
    assert ":coil" not in text


@pytest.mark.parametrize("change, message", [
    (dict(group="DYn11"), "unknown vector group"), (dict(group="Dyn12"), "unknown vector group"),
    (dict(group="Dzn0"), "unknown vector group"), (dict(group=11), "unknown vector group"),
    (dict(group="Dyn0"), "odd clock number"), (dict(group="Yy1"), "even clock number"),
    (dict(lv_v=231e3), "exchange hv and lv"), (dict(rated_va=0), "rated_va"),
    (dict(frequency_hz=np.nan), "frequency_hz"), (dict(reactance_pu=0), "reactance_pu"),
    (dict(resistance_pu=-0.1), "resistance_pu"), (dict(magnetizing_pu=0), "magnetizing_pu"),
    (dict(core_loss_pu=np.inf), "core_loss_pu"), (dict(magnetizing_pu=25), "below 2"),
    (dict(hv=("ha", "hb")), "three node names"), (dict(lv=("la", "lb", "")), "three node names"),
    (dict(lv=("la", "lb", "la")), "must differ"), (dict(lv=("0", "lb", "gnd")), "must differ"),
    (dict(hv_neutral="n"), "brings out no neutral"), (dict(lv_neutral="la"), "must differ"),
    (dict(lv_neutral=0), "node name"),
    (dict(lv=("la", "lb", "0")), "must differ"), (dict(name="Rx"), "duplicate"), (dict(name=""), "non-empty"),
])
def test_mistakes(change, message):
    net = qt.Circuit().add_resistor("Rx", "x", "0", 1)
    call = {**dict(name="T1", hv=HV, lv=LV, group="Dyn11"), **RATING, **change}
    with pytest.raises(ValueError, match=message):
        net.add_transformer(call.pop("name"), call.pop("hv"), call.pop("lv"), call.pop("group"), **call)
    assert len(net.elements) == 1 and net.summary().count("\n") == 1  # nothing was added


def test_names_are_taken():
    net = network("Dyn11")
    for name in ("T1", "T1.hv.a", "T1.lv.n"):
        with pytest.raises(ValueError, match="duplicate"):
            net.add_resistor(name, "x", "0", 1)
    with pytest.raises(ValueError, match="duplicate"):
        net.add_transformer("T1", HV, LV, "Dyn11", **RATING)
    with pytest.raises(ValueError, match="existing inductors"):
        net.add_mutual_inductance("T1", "T1.hv.a", 1)


def test_a_grounded_corner_of_a_delta():
    net = network("Dd0", loads=[("la", 12), ("lb", 12)])
    net = qt.Circuit("corner")
    for node, angle in zip(HV, (0, -120, 120)):
        net.add_voltage_source("V" + node, node, "0", qt.sine(230e3 * (2 / 3) ** 0.5, 60, angle), r_series=1)
    net.add_transformer("T1", HV, ("la", "lb", "0"), "Dd0", **RATING)
    net.add_resistor("Rab", "la", "lb", 30).add_resistor("Rb", "lb", "0", 30).add_resistor("Ra", "la", "0", 30)
    run = qt.simulate(net, 50e-6, 0.05)
    assert abs(phasors(run, [run.v("la")])) == pytest.approx(33e3, rel=0.02)  # the full voltage between phases
    np.testing.assert_allclose(sum(run.i("T1.lv." + phase) for phase in "abc"), 0, atol=1e-6)


@pytest.fixture(scope="module")
def against_pscad():
    """The script that compares the package with the archived PSCAD output."""
    folder = Path(__file__).resolve().parents[1] / "examples" / "pscad"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        yield importlib.import_module("compare_transformer_with_pscad")


@pytest.mark.parametrize("case", ["yn_yn", "y_yn", "yn_d_1", "yn_d_2", "d_yn_1", "d_yn_2", "d_d", "distribution"])
def test_same_samples_as_pscad(against_pscad, case):
    """A change of a loss by a thousandth of itself would show up at a few parts in ten million."""
    settings = next(row[1:] for row in against_pscad.CASES if row[0] == case)
    for quantity, (worst, peak) in against_pscad.compare(case, *settings).items():
        assert worst < 1e-9 * peak, quantity


def test_simulated_quantum_solver_runs_a_transformer():
    net = network("YNyn0", loads=zip(LV, (12, 15, 20)), magnetizing_pu=0.05)
    reference = qt.simulate(net, 100e-6, 2e-3)
    run = qt.simulate(net, 100e-6, 2e-3, solver=qt.HHLSolver(clock_qubits=10, refine_iters=3))
    assert run.max_error(reference) < 1e-3 * abs(reference.voltages).max()
