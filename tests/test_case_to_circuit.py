"""Circuits with three phases from power flow cases."""

import importlib
import re
import warnings
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt
from qtransient import powerflow as pf

ROOT = Path(__file__).resolve().parents[1]
TURN, W, KV, OHM = np.exp(2j * pi / 3), 2 * pi * 60, 100.0, 100.0  # the base of the small cases is 100 kV and 100 MVA
DT = 50e-6
TO_SEQUENCES = np.array([[1, TURN, 1 / TURN], [1, 1 / TURN, TURN], [1, 1, 1]]) / 3  # positive, negative, zero


@pytest.fixture
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module


def ieee(number):
    api = pytest.importorskip("pypower.api")
    return pf.from_ppc(getattr(api, f"case{number}")(), f"case{number}")


def small(branch, *, loads=(), gens=((1, 0.0, 1.02),), shunts=(), kv=(), buses=None, **more):
    """A case whose bus 1 is the reference. ``branch`` has f, t, r, x, b and optionally the ratio and the angle."""
    count = buses or max(max(row[:2]) for row in branch)
    bus = np.array([[k, 1, 0, 0, 0, 0, 1, 1, 0, KV, 1, 1.1, 0.9] for k in range(1, count + 1)], dtype=float)
    for k, volts in dict(kv).items():
        bus[k - 1, 9] = volts
    for columns, rows in (((2, 3), loads), ((4, 5), shunts)):
        for k, *power in rows:
            bus[k - 1, columns] = power
    gen = np.array([[k, p, 0, 999, -999, v, 100, 1, 9999, 0] for k, p, v in gens], dtype=float)
    for k, *_ in gens:
        bus[k - 1, 1] = 3 if k == 1 else 2
    rows = [[f, t, r, x, b, 0, 0, 0, *(rest or (0,)), *(0,) * (2 - max(len(rest), 1)), 1, -360, 360]
            for f, t, r, x, b, *rest in branch]
    return pf.Case("small", 100.0, bus, gen, np.array(rows, dtype=float), frequency_hz=60.0, **more)


def phasors(run, names, read="v", since=0.0):
    """Peak phasors of a run that is in steady state from ``since`` on. An angle counts from a sine."""
    at = run.t >= since
    waves = np.column_stack([np.sin(W * run.t[at]), np.cos(W * run.t[at])])
    return np.array([complex(*np.linalg.lstsq(waves, getattr(run, read)(name)[at], rcond=None)[0]) for name in names])


def sequences(run, name, read="v"):
    return TO_SEQUENCES @ phasors(run, [f"{name}{phase}" for phase in "abc"], read)


def begin(net, dt=DT, steps=40, **options):
    return qt.simulate(net, dt, steps * dt, start="steady", **options)


def volts(run, case):
    """Voltages of all buses in per unit."""
    return np.array([sequences(run, f"{row[0]:.0f}")[0] / (row[9] * 1e3 * sqrt(2 / 3)) for row in case.bus])


def solved(case):
    flow = pf.newton_power_flow(case, tol=1e-12)
    assert flow.converged
    return flow.vm * np.exp(1j * np.radians(flow.va))


# ------------------------------------------------------------------------------ whole networks
def test_networks_begin_at_their_power_flow(examples):
    pytest.importorskip("pypower")
    study = examples("validate_case_to_circuit")
    rows = list(study.flow_rows(numbers=(9, 14, 39, 57), steps=(DT,)))
    assert len(rows) == 40
    for row in rows:
        close = "pi sections" in row["case"]
        limit = {"voltage": 1e-5 if close else 1e-4, "angle": 3e-3 if close else 0.03}[row["quantity"]]
        assert row["max_error"] < limit, row


def test_fault_currents_against_symmetrical_components(examples):
    pytest.importorskip("pypower")
    study = examples("validate_case_to_circuit")
    rows = list(study.short_circuits(steps=(20e-6,), buses=(0, 15, 17, 30, 38)))
    assert len(rows) == 4 and all(row["max_error"] < 5e-5 * row["peak"] for row in rows)


def test_nothing_moves_without_a_disturbance(examples):
    pytest.importorskip("pypower")
    study = examples("validate_case_to_circuit")
    for row in study.still_rows(numbers=(9,), end=0.2):
        assert row["max_error"] < 1e-8, row


def test_the_example_against_andes(examples):
    """The fault and 0.12 s after it. The programs differ by up to 0.05 Hz, while the frequencies rise by 0.36 Hz."""
    pytest.importorskip("pypower")
    study = examples("ieee39_fault")
    case = study.load_case()
    run, other = study.simulate(case, end=0.3), np.genfromtxt(study.ANDES, delimiter=",", names=True)
    opened = study.opened(run)
    assert len(opened) == 6 and all(study.TRIP < t < study.TRIP + 9e-3 for t in opened.values())
    shown = other["t_s"] < 0.305
    at = np.rint(other["t_s"][shown] / study.DT).astype(int)
    for unit in study.units(case):
        np.testing.assert_allclose(study.frequency(run, unit)[at], other[f"hz_{unit}"][shown], atol=0.05)
    assert max(study.frequency(run, unit).max() for unit in study.units(case)) > 60.35


# --------------------------------------------------------------------------- lines in both sequences
def driven(net, name, wave):
    """Connect a source to three nodes. ``wave`` has the peak and the angle of every phase."""
    for phase, (size, angle) in zip("abc", wave):
        net.add_voltage_source(f"source {phase}", f"{name}{phase}", "0", qt.sine(size, 60, angle))
    return net


ALIKE, BALANCED, REVERSED = ([(1e3, angle) for angle in angles]
                             for angles in ((0, 0, 0), (0, -120, 120), (0, 120, -120)))


@pytest.mark.parametrize("waves", [None, 10e-6])
def test_a_line_in_both_sequences(waves):
    """The admittances at one end with a short circuit at the other one, against the exact line."""
    r, x, b = 0.0, 0.1, 0.05
    case = small([(1, 2, r, x, b)], loads=[(2, 10, 0)])
    half = np.arcsinh(np.sqrt(1j * x * 1j * b) / 2)  # of the angle that the line turns a wave by
    surge = 1j * x / np.sinh(2 * half)
    for drive, factors in ((BALANCED, (1, 1)), (REVERSED, (1, 1)), (ALIKE, (2.5, 0.7))):
        net = pf.to_circuit(case, waves_from_s=waves, zero_sequence=(1, 2.5, 0.7), leave_out=["generator 1", "load 2"])
        driven(net, "1", drive)
        for phase in "abc":
            net.add_resistor(f"short {phase}", f"2{phase}", "0", 1e-9)
        run = begin(net, dt=5e-6, steps=200)
        amps, across = (phasors(run, [f"{name}{phase}" for phase in "abc"], read)
                        for name, read in (("line 1-2.start.", "i"), ("1", "v")))
        if waves is None:
            wanted = 1 / (1j * x * factors[0]) + 0.5j * b * factors[1]
        else:
            wanted = 1 / (surge * sqrt(factors[0] / factors[1]) * np.tanh(2 * half * sqrt(factors[0] * factors[1])))
        np.testing.assert_allclose(amps / across * OHM, wanted, rtol=1e-4)


def test_a_long_line_keeps_the_data_of_the_case():
    """Its series impedance and its charging, from runs with equal and with opposite voltages at both ends."""
    r, x, b = 0.05, 0.4, 0.8
    case, half = small([(1, 2, r, x, b)], loads=[(2, 10, 0)]), []
    for sign in (1, -1):
        net = driven(pf.to_circuit(case, leave_out=["generator 1", "load 2"]), "1", BALANCED)
        for phase, (size, angle) in zip("abc", BALANCED):
            net.add_voltage_source(f"far {phase}", f"2{phase}", "0", qt.sine(sign * size, 60, angle))
        net.add_resistor("R1", "1a", "idle", 1).add_resistor("R2", "idle", "0", 1)  # a run needs a free node
        run = begin(net, dt=1e-6, steps=300)
        half.append(phasors(run, ["line 1-2.start.a"], "i")[0] / phasors(run, ["1a"])[0] * OHM)
    assert 2 / (half[1] - half[0]) == pytest.approx(r + 1j * x, rel=1e-5)
    assert 2 * half[0].imag == pytest.approx(b, rel=1e-5)
    assert half[0].real == pytest.approx(r / 4 * (b / 2) ** 2, rel=0.15)  # the charging current in a quarter of r
    milliseconds = pf.to_circuit(case).summary().split("km, ")[1].split(" and")[0]
    assert float(milliseconds) == pytest.approx(1e3 * 2 * np.arcsin(sqrt(x * b) / 2) / W, rel=5e-3)


@pytest.mark.parametrize("r, x, b", [(0.8, 0.4, 0.8), (0.05, 2.0, 2.2), (0.0, 0.5, 9.0)])
def test_lines_that_no_line_with_waves_can_be(r, x, b):
    """Too much resistance for the model of the line, or no line with these data at 60 Hz. They become pi sections."""
    net = pf.to_circuit(small([(1, 2, r, x, b)]))
    assert "line 1-2" in net._models and not net._lines


def test_unusual_branches():
    """A series capacitor, a branch without an impedance and one without charging, next to an ordinary line."""
    case = small([(1, 2, 0.01, 0.2, 0.1), (2, 3, 0.0, -0.05, 0.0), (3, 4, 0.0, 0.0, 0.0), (4, 5, 0.01, 0.1, -0.02),
                  (1, 5, 0.03, 0.0, 0.0)], loads=[(4, 30, 20), (5, 20, -10)])
    case.branch[2, 3] = 1e-6  # the power flow needs an impedance
    net = pf.to_circuit(case, waves_from_s=None)
    flow = pf.newton_power_flow(case)
    np.testing.assert_allclose(volts(begin(net, dt=1e-6), case), flow.vm * np.exp(1j * np.radians(flow.va)), atol=1e-6)
    assert "line 2-3:X a" in {element.name for element in net.elements if element.kind == "C"}


# ----------------------------------------------------------------------------- transformers
@pytest.mark.parametrize("angle", [30.0, -10.0, 90.0, 180.0])
def test_a_phase_shifter_turns_each_sequence(angle):
    """Without a load the positive sequence at the start is ahead, the negative one behind, the zero one unchanged."""
    case = small([(1, 2, 0.0, 0.1, 0.0, 1.1, angle)], kv={2: 20.0}, loads=[(2, 1, 0)])
    for drive, sign in ((BALANCED, 1), (REVERSED, -1), (ALIKE, 0)):
        net = driven(pf.to_circuit(case, leave_out=["generator 1", "load 2"]), "1", drive)
        ratio = phasors(begin(net), ["1a", "1b", "1c"]) / phasors(begin(net), ["2a", "2b", "2c"])
        np.testing.assert_allclose(ratio, 1.1 * 5 * np.exp(1j * np.radians(sign * angle)), rtol=1e-6)


def test_a_network_with_phase_shifters_begins_at_its_power_flow():
    case = small([(1, 2, 0.002, 0.1, 0.02, 0.95, 12.0), (1, 3, 0.01, 0.2, 0.0), (3, 2, 0.0, 0.05, 0.0, 1.0, -5.0)],
                 loads=[(2, 60, 20), (3, 10, 5)], kv={2: 20.0})
    net = pf.to_circuit(case, waves_from_s=None)
    np.testing.assert_allclose(volts(begin(net, dt=1e-6), case), solved(case), atol=1e-6)
    assert {"transformer 1-2", "transformer 3-2", "line 1-3", "shunt 1", "shunt 2"} <= net._names


def test_a_vector_group_turns_the_angles():
    """A YNd1 transformer in the place of the one that shifts nothing. The rest keeps the angles of the power flow."""
    case = small([(1, 2, 0, 0.1, 0.02), (2, 3, 0, 0.1, 0, 1.0), (4, 2, 0, 0.1, 0, 0.9), (2, 5, 0, 0.1, 0.02)],
                 kv={3: 20.0, 4: 13.8}, gens=[(1, 0, 1.02), (3, 40, 1.01), (4, 30, 1.0)], loads=[(5, 90, 30)])
    v = solved(case)
    groups = {"transformer 2-3": "YNd1", "transformer 4-2": "YNd11"}  # bus 2 has the higher voltage of both
    for machines in (None, "typical"):
        found = volts(begin(pf.to_circuit(case, groups=groups, machines=machines, waves_from_s=None), dt=5e-6), case)
        turned = np.exp(1j * np.radians([0, 0, -30, 30, 0]))
        np.testing.assert_allclose(found, v * turned, atol=1e-5)
    # A transformer of the case that shifts by 30 degrees already is such a transformer, so nothing changes
    case.branch[1, 9] = 30.0
    found = volts(begin(pf.to_circuit(case, groups={"transformer 2-3": "YNd1"}, waves_from_s=None), dt=5e-6), case)
    np.testing.assert_allclose(found, solved(case), atol=1e-5)
    case.branch[1, 9] = 0.0
    case.branch = np.vstack([case.branch, case.branch[1]])  # a second one in parallel
    with pytest.raises(ValueError, match="loop with 'transformer 2-3 [12]'"):
        pf.to_circuit(case, groups={"transformer 2-3 1": "YNd1"})
    pf.to_circuit(case, groups={"transformer 2-3 1": "YNd1", "transformer 2-3 2": "YNd1"})


def three_windings(x, r=(0.0, 0.0, 0.0), **changes):
    """Windings for 100, 50 and 20 kV that meet at bus 5. One branch begins there."""
    rows = [(1, 5, r[0], x[0], 0, 1.05), (2, 5, r[1], x[1], 0, 1.0), (5, 3, r[2], x[2], 0, 1 / 0.98)]
    return small([*rows, (1, 4, 0, 0.1, 0)], kv={2: 50.0, 3: 20.0, 5: 1.0}, loads=[(2, 60, 20), (3, 20, 5), (4, 5, 0)],
                 **changes)


@pytest.mark.parametrize("x, r", [((0.12, -0.02, 0.1), (0.003, 0.002, 0.004)), ((0.1, 0.2, -0.05), (0, 0, 0)),
                                  ((0.12, 0.05, 0.1), (0.003, 0.002, 0.004))])
def test_three_windings(x, r):
    case = three_windings(x, r)
    net, v = pf.to_circuit(case, waves_from_s=None), solved(case)
    run, here = begin(net, dt=1e-6), [0, 1, 2, 3]
    found = np.array([sequences(run, f"{k + 1}")[0] / (case.bus[k, 9] * 1e3 * sqrt(2 / 3)) for k in here])
    np.testing.assert_allclose(found, v[here], atol=1e-6)
    whole = "transformer 5" in net._names
    assert whole == (min(x) < 0) == ("5a" not in run.nodes)
    if whole:  # the power that leaves it is that of the load
        amps, across = (phasors(run, [f"{name}{phase}" for phase in "abc"], read)
                        for name, read in (("transformer 5.2.", "i"), ("2", "v")))
        power = across @ amps.conj() / 2
        assert power == pytest.approx(-60e6 - 20e6j, rel=1e-4)


def test_a_negative_resistance_of_a_winding():
    """The losses between this winding and each of the others stay, as measured with a short circuit."""
    x, r = (0.12, -0.02, 0.1), (0.003, -0.001, 0.004)
    case = three_windings(x, r)
    leave_out = ["generator 1", "line 1-4", "load 2", "load 3", "load 4"]
    third = (r[2] + 1j * x[2]) / 0.98 ** 2  # its ratio acts on the other side of this impedance
    for shorted, wanted in ((2, r[0] + r[1] + 1j * (x[0] + x[1])), (3, r[0] + 1j * x[0] + third - 0.002)):
        net = driven(pf.to_circuit(case, leave_out=leave_out), "1", BALANCED)
        for phase in "abc":
            net.add_resistor(f"short {phase}", f"{shorted}{phase}", "0", 1e-9)
            net.add_resistor(f"open {phase}", f"{5 - shorted}{phase}", "0", 1e9)
        run = begin(net, dt=2e-6, steps=300)
        ohm = phasors(run, ["1a"])[0] / phasors(run, ["transformer 5.1.a"], "i")[0]
        assert ohm / OHM / 1.05 ** 2 == pytest.approx(wanted, rel=1e-4)


def test_branches_that_no_element_can_be():
    """All of them are named at once, and can be left out."""
    case = three_windings((0.12, -0.08, 0.1))  # these three fit no transformer
    case.branch = np.vstack([case.branch, small([(1, 4, -0.01, 0.1, 0), (1, 4, 0.01, -0.1, 0, 1.05)]).branch])
    names = ["transformer 5", "line 1-4 2", "transformer 1-4"]
    with pytest.raises(ValueError, match="transformer 5, transformer 1-4, line 1-4 2|transformer 5, line 1-4 2, trans"):
        pf.to_circuit(case)
    net = pf.to_circuit(case, leave_out=names)
    assert "line 1-4 1" in net._names and not set(names) & net._names


# ---------------------------------------------------------------------- loads and generators
def test_loads_and_shunts_take_their_power():
    """One of the loads feeds power into the network, so it is an inverter."""
    case = small([(1, 2, 0.01, 0.1, 0), (2, 3, 0.01, 0.1, 0)], loads=[(2, 50, -20), (3, -15, 4)],
                 shunts=[(2, 2, 10), (3, -1, -5)])
    net, v = pf.to_circuit(case), solved(case)
    run = begin(net, dt=5e-6)
    np.testing.assert_allclose(volts(run, case), v, atol=2e-6)
    for name, wanted in (("load 2", 50 - 20j), ("shunt 2", (2 - 10j) * abs(v[1]) ** 2),
                         ("shunt 3", 5j * abs(v[2]) ** 2)):
        amps = phasors(run, [f"{name}.{phase}" for phase in "abc"], "i")
        power = phasors(run, [f"{name[-1]}{phase}" for phase in "abc"]) @ amps.conj() / 2e6
        assert power == pytest.approx(wanted, rel=1e-4)
    # The shunt with a negative conductance gives its power through the inverter as well
    assert run.signals["load 3.p"][0] / 1e6 == pytest.approx(15 + abs(v[2]) ** 2, rel=1e-4)
    assert run.signals["load 3.q"][0] / 1e6 == pytest.approx(-4, rel=1e-4)


def test_composite_loads_begin_at_the_power_flow():
    """All loads that take active power, or those of some buses. A capacitor bank stays what it is."""
    case = small([(1, 2, 0.01, 0.1, 0.02), (2, 3, 0.01, 0.1, 0.02), (3, 4, 0.01, 0.1, 0.0, 1.02)], gens=[(1, 0, 1.03)],
                 loads=[(2, 40, 10), (3, 5, -20), (4, 30, 12)], shunts=[(2, 0, 5)], kv={4: 34.5})
    v = solved(case)
    with pytest.warns(UserWarning, match="small: load 3 stays an impedance, because the reactive power is larger"):
        net = pf.to_circuit(case, machines="typical", loads=qt.CMLD(fmd=0.3))
    assert {"load 2", "load 4", "generator 1"} == net._controlled.keys()
    run = begin(net, steps=400)
    np.testing.assert_allclose(volts(run, case), v, atol=2e-4)
    for bus, wanted in ((2, 40 + 10j), (3, 5 - 20j), (4, 30 + 12j)):
        amps = phasors(run, [f"load {bus}.{phase}" for phase in "abc"], "i", since=1 / 60)
        power = phasors(run, [f"{bus}{phase}" for phase in "abc"], since=1 / 60) @ amps.conj() / 2e6
        assert power == pytest.approx(wanted, rel=1e-3)
    for name in ("load 2.v", "load 4.p", "load 4.A.speed", "generator 1.rpm"):
        assert np.ptp(run.signals[name]) < 1e-7 * run.signals[name][0], name
    # The voltages inside of the loads are where the start looked for them
    for node, wanted in net._expected.items():
        if node.startswith("load 4"):
            assert phasors(run, [node], since=1 / 60)[0] == pytest.approx(1j * wanted, rel=1e-3)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        some = pf.to_circuit(case, loads={2: qt.CMLD(), 3: None})
    assert some._controlled.keys() == {"load 2"} and {"load 3", "load 4"} <= some._names
    np.testing.assert_allclose(volts(begin(some, steps=400), case), v, atol=2e-4)


def test_data_centers_begin_at_the_power_flow():
    """Instead of a load, or as a new one with an ID of its own next to the others."""
    case = small([(1, 2, 0.01, 0.1, 0.02), (2, 3, 0.01, 0.1, 0.02)], gens=[(1, 0, 1.03)],
                 loads=[(2, 40, 10), (3, 30, -5)])
    new = case.with_load(2, 20.0, 3.0)
    assert [load[:2] + load[-2:] for load in new.loads] == [(2, "1", 40, 10), (3, "1", 30, -5), (2, "DC", 20, 3)]
    assert new.bus[1, 2:4].tolist() == [60, 13] and case.bus[1, 2:4].tolist() == [40, 10] and case.loads is None
    v = solved(new)
    model = qt.DataCenter(lockout=3)
    net = pf.to_circuit(new, machines="typical", loads={(2, "DC"): model, (2, "1"): qt.CMLD(), 3: qt.DataCenter()})
    assert net._controlled.keys() == {"load 2", "data center 2", "data center 3", "generator 1"}
    run = begin(net, steps=400)
    np.testing.assert_allclose(volts(run, new), v, atol=2e-4)
    for name, wanted in (("load 2", 40 + 10j), ("data center 2", 20 + 3j), ("data center 3", 30 - 5j)):
        amps = phasors(run, [f"{name}.{phase}" for phase in "abc"], "i", since=1 / 60)
        power = phasors(run, [f"{name[-1]}{phase}" for phase in "abc"], since=1 / 60) @ amps.conj() / 2e6
        assert power == pytest.approx(wanted, rel=1e-3), name
    for name in ("data center 2.p", "data center 3.it.p", "load 2.v"):
        assert np.ptp(run.signals[name]) < 1e-7 * run.signals[name][0], name
    for node, wanted in net._expected.items():  # the start looks for the voltages where they are
        if node.startswith("data center 3"):
            assert phasors(run, [node], since=1 / 60)[0] == pytest.approx(1j * wanted, rel=1e-3), node

    # The other loads of the bus stay what they would be without these data
    net = pf.to_circuit(new, loads={(2, "DC"): model})
    assert net._controlled.keys() == {"data center 2"} and {"load 2", "load 3"} <= net._names
    net = pf.to_circuit(new, loads={(2, "DC"): model, 2: qt.CMLD()})
    assert net._controlled.keys() == {"data center 2", "load 2"}
    assert pf.to_circuit(case, loads=qt.DataCenter())._controlled.keys() == {"data center 2", "data center 3"}
    for loads, message in (({(2, "XY"): model}, "there is no load 'XY' at bus 2 that takes active power"),
                           ({(7, "DC"): model}, "there is no bus 7 in service")):
        with pytest.raises(ValueError, match=message):
            pf.to_circuit(new, loads=loads)
    for bus, power, message in ((2, 5.0, "bus 2 has a load 'DC' already"), (8, 5.0, "there is no bus 8"),
                                (3, float("nan"), "must be finite")):
        with pytest.raises(ValueError, match=message):
            new.with_load(bus, power)


def shared(**changes):
    """Three generators at bus 1, one of them out of service, and two at bus 2."""
    case = small([(1, 2, 0.01, 0.1, 0.02)], loads=[(2, 200, 60)],
                 gens=[(1, 50, 1.02), (1, 30, 1.02), (1, 20, 1.02), (2, 40, 1.0), (2, 0, 1.0)], **changes)
    case.gen[1, 7] = 0
    case.gen[:, 6] = 100, 100, 50, 60, 20
    case.gen[:, 8] = 9999, 9999, 80, 45, 0
    return case


@pytest.mark.parametrize("options", [{}, dict(machines="typical"), dict(inverters=[2]),
                                     dict(machines=[1], inverters={2: dict(rated_va=2e8)})])
def test_generators_at_one_bus(options):
    """The first at the reference bus gives what is left. The others keep their power, and all share the var."""
    case = shared()
    flow = pf.newton_power_flow(case, tol=1e-12)
    v = flow.vm * np.exp(1j * np.radians(flow.va))
    given = (v * (pf.make_ybus(case) @ v).conj()) * 100 + case.bus[:, 2] + 1j * case.bus[:, 3]
    net = pf.to_circuit(case, waves_from_s=None, flow=flow, **options)
    run = begin(net, dt=5e-6)
    assert "generator 1 2" not in net._names
    power = {}
    for name in ("generator 1 1", "generator 1 3", "generator 2 1", "generator 2 2"):
        amps = phasors(run, [f"{name}.{phase}" for phase in "abc"], "i")
        power[name] = phasors(run, [f"{name.split()[1]}{phase}" for phase in "abc"]) @ amps.conj() / 2e6
    # Ratings of 100 (or the present power), 80, 60 and 20 MVA
    first = given[0].real - 20
    sizes = {"generator 1 1": max(100, first), "generator 1 3": 80, "generator 2 1": 60, "generator 2 2": 20}
    for name, active in (("generator 1 1", first), ("generator 1 3", 20), ("generator 2 1", 40), ("generator 2 2", 0)):
        k = int(name.split()[1])
        whole = sum(size for other, size in sizes.items() if int(other.split()[1]) == k)
        assert power[name].real == pytest.approx(active, abs=0.02)
        if not (k == 1 and options.get("machines")):  # machines at one bus find their own shares
            assert power[name].imag == pytest.approx(given[k - 1].imag * sizes[name] / whole, abs=0.05)
    assert power["generator 1 1"] + power["generator 1 3"] == pytest.approx(given[0], abs=0.05)


def test_every_unit_can_deliver_its_power():
    """Inverters limit their current, so their ratings have to cover it. Otherwise a run begins somewhere else."""
    case = small([(1, 2, 0.01, 0.1, 0), (2, 3, 0.01, 0.2, 0)], loads=[(2, 30, 10), (3, -20, 60)],
                 gens=[(1, 0, 1.02), (2, 40, 0.88), (2, 0, 0.88)])
    case.gen[1:, 6] = 40, 60  # both share the var in this ratio, but only the first one has active power
    v = solved(case)
    assert abs(v[2]) < 0.8  # there the current of the load that feeds power is larger than at the rated voltage
    given = 1j * (v * (pf.make_ybus(case) @ v).conj())[1].imag * 100 + 10j
    net = pf.to_circuit(case, inverters=[2])
    np.testing.assert_allclose(volts(begin(net, dt=5e-6), case), v, atol=2e-6)
    first, second = (float(re.search(name + r".* ([\d.]+) MVA", net.summary())[1])
                     for name in ("generator 2 1", "generator 2 2"))
    assert first == pytest.approx(abs(40 + 0.4 * given) / 0.88, rel=1e-4)
    assert second == pytest.approx(60 * abs(40 + 0.4 * given) / 40, rel=1e-4)  # it grows with the other one


def test_inverters_begin_at_this_power_flow_and_not_at_another_one():
    """Loads are impedances, so inverters can deliver the same power at other voltages, too. Without the voltages of
    the power flow the search ends there."""
    case = small([(1, 2, 0, 0.39, 0), (2, 3, 0, 0.57, 0)], loads=[(2, 192, 0), (3, 40, 0)],
                 gens=[(1, 0, 0.99), (2, 147, 0.96), (3, 139, 1.01)])
    net = pf.to_circuit(case, inverters=[2, 3])
    net.add_grid_following_inverter("more", ["3a", "3b", "3c"], rated_va=1e6, rated_v=100e3, frequency_hz=60, p_w=0)
    np.testing.assert_allclose(volts(begin(net), case), solved(case), atol=1e-4)


def test_who_sets_the_frequency():
    """The machine at the reference bus. If an inverter is there, the next one."""
    case = small([(1, 2, 0, 0.1, 0), (2, 3, 0, 0.1, 0)], loads=[(3, 100, 20)],
                 gens=[(1, 0, 1.02), (2, 30, 1.0), (3, 20, 1)])

    def loose(**options):
        net = pf.to_circuit(case, **options)
        return {name for name in ("generator 1", "generator 2", "generator 3")
                if getattr(getattr(net._controlled.get(name), "model", None), "_loose", False)}

    assert loose(machines="typical") == {"generator 1"}
    assert loose(machines="typical", inverters=[1]) == {"generator 2"}
    assert loose(machines=[2, 3]) == loose() == set()  # bus 1 keeps its voltage source
    assert loose(machines=[2, 3], leave_out=["generator 1"]) == set()  # something else will be there
    assert loose(machines=[1, 2], leave_out=["generator 3"]) == {"generator 1"}
    with pytest.raises(ValueError, match="only grid-following inverters feed the part of the network with bus 1"):
        pf.to_circuit(case, inverters=[1, 2, 3])


def test_angles_of_the_generators_do_not_decide_on_the_result():
    """Without voltages from a power flow the search begins at these angles. With angles of 0 it ends where all
    voltages have the other sign, and has to turn them."""
    case = ieee(39)
    flow = pf.newton_power_flow(case, tol=1e-10)
    found = []
    for data, told in (({}, True), ({}, False), ({"angle_deg": 0}, False)):
        net = pf.to_circuit(case, frequency_hz=60, flow=flow, machines={int(bus): data for bus in case.gen[:, 0]})
        if not told:
            net._expected.clear()
        found.append(volts(begin(net, steps=8), case))
    np.testing.assert_allclose(found[1:], [found[0]] * 2, atol=1e-9)
    np.testing.assert_allclose(np.degrees(np.angle(found[0])), flow.va, atol=0.02)


def test_an_impedance_of_a_source_comes_from_the_file():
    """In per unit of the base of the generator. If this is zero, the base of the case counts. The value j stands for no
    data."""
    branch = [(1, 2, 0, 0.1, 0)]
    typical = 0.002 + 0.2j
    for z, option, size, wanted in (([0.01 + 0.3j], None, 250, (0.01 + 0.3j) / 2.5), ([1j], None, 250, typical / 2.5),
                                    ([0.01 + 0.3j], 0.1j, 250, 0.1j / 2.5), (None, None, 50, None),
                                    ([0.01 + 0.3j], None, 0, 0.01 + 0.3j), (None, None, 0, typical)):
        case = small(branch, loads=[(2, 80, 0)], gen_z_pu=z)
        case.gen[0, 6] = size
        v = solved(case)
        net = pf.to_circuit(case, source_z_pu=option)
        delivered = abs(v[0] * ((v[0] - v[1]) / 0.1j).conjugate())  # 80 MW and some Mvar, more than its base
        wanted = wanted or typical / delivered
        values = {element.name: element for element in net.elements}
        source, coil = values["generator 1:emf a"], values["generator 1:L a"]
        assert (source.r_series or 0) + 1j * W * coil.value == pytest.approx(wanted * OHM)


# --------------------------------------------------------------------------------- the options
def test_your_own_device_takes_the_place_of_an_element():
    case = small([(1, 2, 0.01, 0.1, 0.02), (2, 3, 0.01, 0.1, 0.02)], loads=[(2, 40, 10), (3, 20, 5)])
    v, plain = solved(case), pf.to_circuit(case)
    net = pf.to_circuit(case, leave_out=["load 3", "line 1-2"])
    assert {"load 3", "line 1-2"} == {name for name in plain._names - net._names if name[-2:] in (" 3", "-2")}
    net.add_grid_following_inverter("mine", ["3a", "3b", "3c"], rated_va=30e6, rated_v=100e3, frequency_hz=60,
                                    p_w=-20e6, q_var=-5e6)
    net.add_line("my line", ["1a", "1b", "1c"], ["2a", "2b", "2c"], length_km=30, r_ohm_per_km=(1 / 30, 3 / 30),
                 l_h_per_km=(10 / 30 / W, 30 / 30 / W), c_f_per_km=(0.02 / OHM / 30 / W, 0.012 / OHM / 30 / W))
    np.testing.assert_allclose(volts(begin(net, dt=10e-6), case), v, atol=1e-4)


def test_a_transformer_leaves_with_its_charging():
    case = small([(1, 2, 0.01, 0.1, 0), (1, 2, 0.01, 0.1, 0.06, 0.95)], loads=[(2, 40, 10)])
    net = pf.to_circuit(case)
    np.testing.assert_allclose(volts(begin(net, dt=5e-6), case), solved(case), atol=2e-6)
    assert {"shunt 1", "shunt 2"} == {name for name in net._names if name[:5] == "shunt" and ":" not in name
                                      and "." not in name}
    net = pf.to_circuit(case, leave_out=["transformer 1-2"])
    assert not any(name.startswith(("shunt", "transformer")) for name in net._names)


def test_breakers_cut_a_branch_off():
    """Behind the open breakers the fault carries no current. All poles have their names from the branch."""
    case = small([(1, 2, 0.01, 0.1, 0.05), (1, 2, 0.01, 0.1, 0.05), (2, 3, 0, 0.1, 0, 1.0)], loads=[(3, 40, 10)])
    names = ["line 1-2 2", "transformer 2-3"]
    net = pf.to_circuit(case, breakers=names)
    poles = [f"breaker {name}.{end}.{phase}" for name in names for end in ("start", "end") for phase in "abc"]
    assert poles == [element.name for element in net.elements if element.name.startswith("breaker")]
    np.testing.assert_allclose(volts(begin(net), case), solved(case), atol=1e-4)
    net.add_switch("fault", "line 1-2 2.end.a", "0", closed=False)

    def relay(now):
        for pole in poles[:6] if now.t >= 0.02 else ():
            now.trip(pole)

    run = begin(net, steps=1200, control=relay, events=[qt.SwitchEvent(0.005, "fault", True)])
    assert np.abs(run.i("fault")[run.t < 0.02]).max() > 1e3
    late = run.t > 0.045
    assert np.abs(run.i("fault")[late]).max() < 20  # the charge that is left on the line
    assert np.abs(run.i("line 1-2 1.start.a")[late]).max() > 100
    assert abs(phasors(run, ["2a"], since=0.045)[0]) / (100e3 * sqrt(2 / 3)) == pytest.approx(0.98, abs=0.03)


def test_what_is_out_of_service_is_not_there():
    case = small([(1, 2, 0, 0.1, 0.01), (1, 2, 0, 0.2, 0.01), (2, 3, 0, 0.1, 0.01), (1, 4, 0, 0.1, 0)], buses=5,
                 loads=[(2, 20, 0), (3, 10, 0), (4, 5, 0)], gens=[(1, 0, 1), (3, 5, 1)])
    case.branch[1, 10], case.bus[2, 1], case.bus[4, 1] = 0, 4, 4
    before = [getattr(case, field).copy() for field in ("bus", "gen", "branch")]
    net = pf.to_circuit(case)
    assert sorted(node for node in net.nodes if node[1:] == "a") == ["1a", "2a", "4a"]
    assert {"line 1-2 1", "line 1-4", "load 2", "load 4", "generator 1"} <= net._names
    assert not {"line 1-2 2", "line 2-3", "load 3", "generator 3"} & net._names
    for field, old in zip(("bus", "gen", "branch"), before):
        np.testing.assert_array_equal(getattr(case, field), old)
    assert pf.to_circuit(case, machines="typical")._controlled.keys() == {"generator 1"}


@pytest.mark.parametrize("options, message", [
    (dict(groups={"line 1-2": "YNd1"}), "groups: there is no transformer 'line 1-2' in service"),
    (dict(groups={"transformer 2-3": "YNd2"}), "odd clock number"),
    (dict(breakers="line 2-1"), "breakers: there is no line or transformer 'line 2-1'"),
    (dict(leave_out=["load 1"]), "leave_out: there is no element 'load 1'"),
    (dict(machines=[2]), "machines: no generator is in service at bus 2"),
    (dict(inverters={9: {}}), "inverters: no generator is in service at bus 9"),
    (dict(machines=[1], inverters=[1]), "bus 1 is in machines and in inverters"),
    (dict(machines="all"), "expected bus numbers or 'typical', not 'all'"),
    (dict(inverters="typical"), "inverters: expected bus numbers, not 'typical'"),
    (dict(zero_sequence=(3, 3)), "three positive numbers"),
    (dict(zero_sequence=(3, 3, 1.2)), "at most 1"),
    (dict(waves_from_s=0), "waves_from_s"),
    (dict(source_z_pu=0.2), "positive reactance"),
    (dict(frequency_hz=-60), "rated frequency"),
    (dict(loads={9: qt.CMLD()}), "loads: there is no bus 9 in service"),
    (dict(loads={1: qt.CMLD()}), "loads: there is no load at bus 1 that takes active power"),
])
def test_errors_of_the_options(options, message):
    case = small([(1, 2, 0, 0.1, 0.01), (2, 3, 0, 0.1, 0, 1.0)], loads=[(3, 20, 0)])
    with pytest.raises(ValueError, match=message):
        pf.to_circuit(case, **options)


@pytest.mark.parametrize("loads", ["typical", {3: dict(fmd=0.3)}, [3]])
def test_loads_need_data(loads):
    case = small([(1, 2, 0, 0.1, 0.01), (2, 3, 0, 0.1, 0, 1.0)], loads=[(3, 20, 0)])
    with pytest.raises(TypeError, match="loads: expected a qtransient.CMLD, a qtransient.DataCenter or a dictionary"):
        pf.to_circuit(case, loads=loads)


def test_errors_of_the_case():
    case = small([(1, 2, 0, 0.1, 0.01)], loads=[(2, 20, 0)])
    case.frequency_hz = None
    with pytest.raises(ValueError, match="give the rated frequency"):
        pf.to_circuit(case)
    case.bus[1, 9] = 0
    with pytest.raises(ValueError, match="1 buses have no base voltage, the first one is bus 2"):
        pf.to_circuit(case, frequency_hz=60)
    assert "2a" in pf.to_circuit(case, frequency_hz=60, base_kv=100).nodes
    other = small([(1, 2, 0, 0.1, 0.01), (2, 3, 0, 0.1, 0)], loads=[(3, 20, 0)])
    with pytest.raises(ValueError, match="flow must be the solution of this case"):
        pf.to_circuit(other, flow=pf.newton_power_flow(small([(1, 2, 0, 0.1, 0)])))
    other.bus[2, 2] = 5000
    with pytest.raises(ValueError, match="does not converge"):
        pf.to_circuit(other)
    with pytest.raises(ValueError, match="gen_z_pu needs one impedance for each row"):
        small([(1, 2, 0, 0.1, 0)], gen_z_pu=[0.2j, 0.3j])
