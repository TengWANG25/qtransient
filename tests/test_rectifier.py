"""Rectifiers against textbook formulas, diodes placed by hand, exact solutions and PSCAD."""

import importlib
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
AC = ("a", "b", "c")
SNUBBER = dict(snubber_ohm=500.0, snubber_f=0.1e-6)


def supply(phases=AC):
    """480 V sources behind coils on the AC nodes, and a capacitor and a load between plus and minus."""
    net = qt.Circuit("supply")
    for phase, angle in zip(phases, (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(480 * sqrt(2 / 3), 60, angle), r_series=5e-3)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, 100e-6)
    return net.add_capacitor("C", "plus", "minus", 5e-3).add_resistor("load", "plus", "minus", 1.6)


@pytest.fixture(scope="module")
def study():
    """The script that compares with closed forms and with matrix exponentials."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("validate_rectifier")


def test_constant_current_follows_the_textbook(study):
    line, overlap = study.constant_current_case(20e-6)
    assert line["max_error"] < 1e-4 * line["peak"]
    assert overlap["max_error"] < 2e-3 and 17 < overlap["peak"] < 18  # degrees
    # The commutation takes 3/pi times reactance and current from the mean voltage.
    cycle = 2400  # steps
    run = qt.simulate(study.constant_current_circuit(), 1 / 60 / cycle, 3 / 60)
    mean = 3 / pi * (sqrt(3) * study.VOLTS - study.W * study.HENRY * study.DC_AMPS)
    assert run.vdiff("plus", "minus")[-cycle:].mean() == pytest.approx(mean, rel=5e-4)


@pytest.mark.parametrize("snubber", [{}, SNUBBER], ids=["bare", "snubbers"])
@pytest.mark.parametrize("ac", [AC, ("a", "0")], ids=["three-phase", "single-phase"])
def test_same_as_diodes_by_hand(ac, snubber):
    data = dict(on_ohm=2e-3, off_ohm=1e5, forward_v=0.8)
    ours, hand = (supply([node for node in ac if node != "0"]) for _ in range(2))
    ours.add_rectifier("R1", ac, "plus", "minus", **data, **snubber)
    for phase, node in zip("abc", ac):
        for side, anode, cathode in (("+", node, "plus"), ("-", "minus", node)):
            hand.add_diode(f"D{phase}{side}", anode, cathode, **data)
            if snubber:
                hand.add_resistor(f"r{phase}{side}", anode, f"n{phase}{side}", snubber["snubber_ohm"])
                hand.add_capacitor(f"c{phase}{side}", f"n{phase}{side}", cathode, snubber["snubber_f"])
    ours, hand = (qt.simulate(net, 20e-6, 0.03) for net in (ours, hand))
    for node in ("a", "plus", "minus"):
        np.testing.assert_allclose(ours.v(node), hand.v(node), atol=1e-7)
    dc = 0
    for phase, _ in zip("abc", ac):
        up, down = (hand.i(f"D{phase}{side}") + (hand.i(f"r{phase}{side}") if snubber else 0) for side in "+-")
        np.testing.assert_allclose(ours.i(f"R1.{phase}"), up - down, atol=1e-6)
        np.testing.assert_allclose(ours.i(f"R1.{phase}-"), hand.i(f"D{phase}-"), atol=1e-6)
        dc = dc + up
    np.testing.assert_allclose(ours.i("R1.dc"), dc, atol=1e-6)
    assert ([(event.resistor[-2:], event.closed) for event in ours.events]
            == [(event.resistor[-2:], event.closed) for event in hand.events])
    assert [event.time_s for event in ours.events] == pytest.approx([event.time_s for event in hand.events], abs=1e-12)


def test_currents_that_a_control_sees():
    names = ["R1.a", "R1.b", "R1.c", "R1.dc", "R1.a+", "R1.c-"]
    net = supply().add_rectifier("R1", AC, "plus", "minus", **SNUBBER)
    seen, states = [], []

    def look(now):
        seen.append([now.i(name) for name in names])
        states.append(now.closed("R1.a+"))

    run = qt.simulate(net, 20e-6, 0.03, control=look)
    np.testing.assert_array_equal(seen, np.column_stack([run.i(name) for name in names]))
    np.testing.assert_allclose(sum(run.i(f"R1.{phase}") for phase in "abc"), 0, atol=1e-6)
    np.testing.assert_allclose(run.i("R1.a"), run.i("La"), atol=1e-6)
    np.testing.assert_allclose(run.i("R1.dc"), run.i("C") + run.i("load"), atol=1e-6)
    assert (run.i("R1.a+")[states] > -1e-3).all() and np.abs(run.i("R1.a+")[~np.array(states)]).max() < 1e-3
    assert not any(":" in name for name in run.currents)
    with pytest.raises(KeyError, match="several currents: .*R1.a, R1.b, R1.c, R1.dc"):
        run.i("R1")


def test_twelve_pulses_cancel_the_fifth_and_seventh_harmonic():
    """Two bridges in series behind a wye and a delta winding, which are 30 degrees apart."""
    net = qt.Circuit("twelve pulses")
    for phase, angle in zip("abc", (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"h{phase}", "0", qt.sine(13.8e3 * sqrt(2 / 3), 60, angle), r_series=1e-3)
    for k, (group, plus, minus) in enumerate((("Yy0", "plus", "0"), ("Yd1", "0", "minus"))):
        low = [f"{phase}{k}" for phase in "abc"]
        net.add_transformer(f"T{k}", ("ha", "hb", "hc"), low, group, rated_va=500e3, hv_v=13.8e3, lv_v=480,
                            frequency_hz=60, reactance_pu=0.05)
        net.add_rectifier(f"R{k}", low, plus, minus)
    net.add_current_source("load", "plus", "minus", lambda t: 600 * min(t / 5e-3, 1))
    cycle = 720  # steps
    run = qt.simulate(net, 1 / 60 / cycle, 6 / 60)
    spectrum = lambda name: np.abs(np.fft.rfft(run.i(name)[-cycle:])) / cycle * 2
    one, both = spectrum("T0.hv.a"), spectrum("Va")
    assert both[1] == pytest.approx(2 * one[1], rel=1e-3)
    assert one[5] > 0.15 * one[1] and one[7] > 0.08 * one[1]
    assert max(both[5], both[7]) < 2e-3 * both[1]
    assert 0.03 * both[1] < both[11] < both[1] / 11


@pytest.mark.parametrize("ground", ["plus", "minus"])
def test_a_pole_on_ground(ground):
    """Behind a delta-wye transformer with an isolated star point either pole can be grounded."""
    net = qt.Circuit("grounded pole")
    for phase, angle in zip("abc", (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"h{phase}", "0", qt.sine(4160 * sqrt(2 / 3), 60, angle), r_series=1e-2)
    net.add_transformer("T1", ("ha", "hb", "hc"), AC, "Dy1", rated_va=500e3, hv_v=4160, lv_v=480, frequency_hz=60,
                        reactance_pu=0.05)
    ends = {"plus": ("gnd", "pole"), "minus": ("pole", "gnd")}[ground]
    net.add_rectifier("R1", AC, *ends).add_resistor("load", "pole", "0", 100)
    run = qt.simulate(net, 20e-6, 0.05)
    mean = run.v("pole")[run.t > 0.05 - 1 / 60].mean()
    assert mean == pytest.approx({"plus": -1, "minus": 1}[ground] * 3 * sqrt(2) / pi * 480, rel=0.01)


def test_second_order_through_a_sag(study, monkeypatch):
    """The limits fall with the square of the step. The line current is within 0.05 % and 0.007 % of its peak value."""
    monkeypatch.setattr(study, "STEPS", (50e-6, 10e-6))
    rows = study.sag_cases()
    assert len(rows) == 4
    for row in rows:
        share = {50: 5e-4, 10: 7e-5}[round(row["dt_s"] * 1e6)]
        assert row["max_error"] < min(share, study.limit(row)) * row["peak"]


@pytest.fixture(scope="module")
def against_pscad():
    """The script that compares the package and the archived PSCAD output with the exact solution."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples" / "pscad"))
        yield importlib.import_module("compare_rectifier_with_pscad")


@pytest.mark.parametrize("case", ["resistor", "capacitor", "choke", "snubbers", "single_phase", "transformer"])
def test_same_waveforms_as_pscad(against_pscad, case):
    """Both programs approach the exact solution as the step shrinks, and each other."""
    rows = against_pscad.compare(case, dict(against_pscad.CASES)[case])
    assert len(rows) == 8
    for _, step, quantity, _, pscad, ours, apart, peak in rows:
        allowed = 1e-3 * peak * (float(step) / 20) ** 1.5
        assert max(pscad, ours, apart) < allowed, (step, quantity)
        assert ours < 1.02 * pscad, (step, quantity)


def test_summary_and_names():
    net = supply().add_rectifier("R1", AC, "plus", "minus", forward_v=1)
    net.add_rectifier("R2", ("a", "b"), "p2", "n2", **SNUBBER)
    text = net.summary()
    assert "Circuit 'supply': 10 elements" in text
    assert "  B R1       a,b,c -> plus,minus  6 diodes, on 0.001 ohm and 1 V, off 1e+06 ohm\n" in text
    assert "  B R2       a,b -> p2,n2  4 diodes, on 0.001 ohm and 0 V, off 1e+06 ohm, " \
           "snubbers of 500 ohm and 1e-07 F" in text
    assert "R1.a+" not in text
    for name in ("R1", "R1.a", "R1.dc", "R1.b-", "R2.a+:r"):
        with pytest.raises(ValueError, match="duplicate"):
            net.add_resistor(name, "x", "0", 1)
    with pytest.raises(ValueError, match="duplicate"):
        net.add_rectifier("R1", AC, "p3", "n3")


@pytest.mark.parametrize("change, message", [
    (dict(ac=("a",)), "three node names for phases a, b and c, or two"),
    (dict(ac=("a", "b", "c", "n")), "three node names"), (dict(ac="abc"), "three node names"),
    (dict(ac=("a", "b", "")), "three node names"), (dict(plus=None), "plus and minus one each"),
    (dict(ac=("a", "b", "a")), "must all differ"), (dict(plus="c"), "must all differ"),
    (dict(ac=("a", "0"), minus="gnd"), "must all differ"), (dict(plus="minus"), "must all differ"),
    (dict(snubber_ohm=5000), "needs both"), (dict(snubber_f=1e-9), "needs both"),
    (dict(snubber_ohm=5000, snubber_f=0), "snubber_f must be a positive"),
    (dict(snubber_ohm=-1, snubber_f=1e-9), "snubber_ohm must be a positive"),
    (dict(on_ohm=0), "on_ohm must be a positive"), (dict(off_ohm=1e-3), "off_ohm must be larger"),
    (dict(forward_v=-0.7), "forward_v must be"),
    (dict(name=""), "non-empty string"), (dict(name="Rx"), "duplicate element name 'Rx'"),
])
def test_rejects_wrong_data(change, message):
    net = qt.Circuit().add_resistor("Rx", "x", "0", 1)
    given = {**dict(name="R1", ac=AC, plus="plus", minus="minus"), **change}
    with pytest.raises(ValueError, match=message):
        net.add_rectifier(given.pop("name"), given.pop("ac"), given.pop("plus"), given.pop("minus"), **given)
    assert len(net.elements) == 1 and net._names == {"Rx"}  # nothing was added
