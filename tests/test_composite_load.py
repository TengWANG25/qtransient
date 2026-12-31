"""Composite loads against their equations, a phasor model, closed forms and published results."""

import csv
import importlib
from math import acos, exp, pi, sqrt, tan
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt
from qtransient.motor import windings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W = 2 * pi * 60
ABC = "abc"
#: Loads directly at the bus, with one kind alone or with others
BARE = dict(xxf_pu=0.0, rfdr_pu=0.0, xfdr_pu=0.0)
NONE = dict(fma=0.0, fmb=0.0, fmc=0.0, fmd=0.0, fel=0.0)
#: Contactors that never open and air conditioners without relays
CALM = dict(vc1off_pu=0.0, vc2off_pu=0.0, vc1on_pu=0.0, vc2on_pu=0.0, fuvr=0.0)


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations and with phasors."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("validate_composite_load")


def grid(model=qt.CMLD(), p=50e6, q=10e6, *, z=0.01 + 0.1j, volts=115e3, size=None, hertz=60.0, **options):
    """A load behind an impedance in per unit of 50 MVA, whose bus has its rated voltage at the start.

    ``size`` changes the voltage of the source as a function of time. With ``z=0`` the bus has this voltage.
    """
    net, ohm, emf = qt.Circuit("load"), volts ** 2 / 50e6, 1 + z * complex(p, -q) / 50e6
    for k, x in enumerate(ABC):
        peak, angle = sqrt(2 / 3) * volts * abs(emf), np.angle(emf) - 2 * pi / 3 * k
        steady = qt.sine(peak, hertz, 90 + np.degrees(angle))
        if size is None:
            wave = steady
        else:
            def wave(t, steady=steady):
                return size(t) * steady(t)
            wave.before_start = steady
        net.add_voltage_source(f"V{x}", f"s{x}" if z else x, "0", wave, r_series=z.real * ohm or 1e-3)
        if z:
            net.add_inductor(f"L{x}", f"s{x}", x, z.imag * ohm / W)
    return net.add_composite_load("LOAD", list(ABC), p_w=p, q_var=q, rated_v=volts, frequency_hz=60, model=model,
                                  **options)


def powers(run):
    """Active and reactive power that the load takes from the bus."""
    v, i = (np.array([wave(name) for name in names]) for wave, names in (
        (run.v, ABC), (run.i, [f"LOAD.{x}" for x in ABC])))
    return (v * i).sum(axis=0), ((v[1] - v[2]) * i[0] + (v[2] - v[0]) * i[1] + (v[0] - v[1]) * i[2]) / sqrt(3)


def levels(*points):
    """A voltage that jumps to a value at every time of the pairs (time, value)."""
    return lambda t: [value for begin, value in points if begin <= t][-1]


# --------------------------------------------------------------------- against independent solutions
@pytest.mark.parametrize("name", ["sag to 30 %, motors stall", "one phase at 10 %"])
def test_second_order_against_the_equations_of_the_specification(study, name):
    """Waveforms, speeds and relays, while air conditioners stall and restart in all phases or in one."""
    plant, times = study.CASES[name], study.LOOK * np.arange(1, 1001)
    exact = plant.solve(times)
    errors = []
    for dt in (100e-6, 50e-6):
        ours = study.found(plant.run(dt, end=0.2), times)
        errors.append({key: np.abs(ours[key] - exact[key]).max() / np.abs(exact[key]).max() for key in exact})
    assert exact["stalled"].max() > 0.25 and exact["air"].min() < 0.7  # the case shows something
    for key in ("amps", "volts", "power", "speed"):
        assert errors[1][key] < 3.5e-3
        assert errors[0][key] / errors[1][key] == pytest.approx(4, rel=0.1)
    assert max(errors[1][key] for key in ("on", "air", "stalled", "electronic")) < 5e-4


def test_slow_recovery_is_that_of_a_phasor_model(study):
    """Stalled motors hold the voltage down until their thermal protection has tripped them one after the other.

    They heat up fifteen times faster here than in the script.
    """
    case = study.Phasors(qt.CMLD(fmd=0.35, tth_s=1.0), end=2.6, size=study.sag(0.1, 0.1 + 5 / 60, 0.2),
                         z=0.005 + 0.12j)
    times, ours, phasors = study.recovery(case)
    late = times > 0.6
    for level in (0.7, 0.8, 0.9):
        when = [np.interp(level, each["size"][late], times[late]) for each in (ours, phasors)]
        assert 0.7 < when[0] < 1.3 and abs(when[0] - when[1]) < 0.04, level
    at = lambda t: round(t / times[0]) - 1
    assert phasors["size"][at(0.4)] < 0.67 and phasors["size"][-1] > 0.97  # delayed, but complete
    assert ours["size"][-1] == pytest.approx(phasors["size"][-1], abs=1e-4)
    np.testing.assert_allclose(ours["on"][-1], phasors["on"][-1], atol=1e-6)


@pytest.mark.parametrize("motor", [
    qt.CMLDMotor(), qt.CMLD().motor_b, qt.CMLD().motor_c,
    qt.CMLDMotor(rs_pu=0.0138, ls_pu=3.1, lp_pu=0.1384, lpp_pu=0.121, tpo_s=0.1028, tppo_s=0.0028),
    qt.CMLDMotor(tppo_s=0.0), qt.CMLDMotor(lpp_pu=0.12, ls_pu=2.5)])
def test_motors_have_the_reactances_and_time_constants_of_their_data(study, motor):
    """The windings give the operational inductance of the block diagram at all frequencies."""
    ohms, x = motor._windings(W)
    single = motor.tppo_s <= 0 or motor.lpp_pu >= motor.lp_pu
    assert len(ohms) == (2 if single else 3)
    block = None if single else study.Motors.__new__(study.Motors)
    if block:
        block.d, block.leak = motor, 0.8 * motor.lpp_pu
        block.gap = motor.lp_pu - block.leak
    for s in 1j * np.geomspace(1e-3, 1e4, 30):
        if single:
            wanted = motor.lp_pu + (motor.ls_pu - motor.lp_pu) / (1 + s * motor.tpo_s)
        else:
            a = np.array([block.cages(0, *unit) for unit in np.eye(2)]).T
            states = np.linalg.solve(s * np.eye(2) - a, np.array(block.cages(1.0, 0.0, 0.0)))
            wanted = motor.lpp_pu + block.behind(*states)
        cages = np.linalg.solve(s / W * x[1:, 1:] + np.diag(ohms[1:]), -s / W * x[1:, 0])
        assert x[0, 0] + x[0, 1:] @ cages == pytest.approx(wanted, rel=1e-9)
    # With the rotor blocked and the resistances small, only the subtransient reactance is left
    (flux, *_), (amps, *_) = windings([1e-9] * len(ohms), x.tolist(), 1.0, 0.0, 1.0)
    assert (flux / amps).real == pytest.approx(motor.lp_pu if single else motor.lpp_pu, rel=1e-6)


# ------------------------------------------------------------------------------ the start
SINGLE = qt.CMLDMotor(tppo_s=0.0, lpp_pu=0.12)


@pytest.mark.parametrize("model, options", [
    (qt.CMLD(), {}),
    (qt.CMLD(**BARE), {}),
    (qt.CMLD(xxf_pu=0.0, xfdr_pu=0.0), dict(volts=13.8e3)),
    (qt.CMLD(rfdr_pu=0.0, bss_pu=0.1), dict(group="YNyn0", feeder_v=24.9e3)),
    (qt.CMLD(mva=80, tfixhs=1.02, tfixls=0.98, rcmp_pu=0.01, xcmp_pu=0.02), dict(q=-15e6)),
    (qt.CMLD(ltc=0, rfdr_pu=0.1, xfdr_pu=0.2), dict(q=30e6)),
    (qt.CMLD(motor_a=SINGLE, motor_b=SINGLE, pfel=0.95, pfs=-0.99, comppf=0.9, lfmd=0.9), dict(group="YNd11")),
    (qt.CMLD(**{**NONE, "fmc": 0.7, "fmd": 0.7}), dict(p=0.2e6, q=0.05e6)),
])
def test_takes_the_given_power_from_the_first_sample_on(model, options):
    net = grid(model, **options)
    p, q = options.get("p", 50e6), options.get("q", 10e6)
    run = qt.simulate(net, 50e-6, 0.05, start="steady")
    taken = powers(run)
    np.testing.assert_allclose(taken[0], p, rtol=1e-4)
    np.testing.assert_allclose(taken[1], q, atol=1e-4 * p)
    np.testing.assert_allclose(run.v("a")[0], sqrt(2 / 3) * options.get("volts", 115e3), rtol=1e-5)
    signals = {name[5:]: wave for name, wave in run.signals.items()}
    for name, wave in signals.items():
        assert np.ptp(wave) < 1e-8 * max(np.abs(signals[name[-1]] if name[-1] in "pqv" else wave).max(), 1e-3), name
    # The shares hold at the end of the feeder, and larger ones than 1 together shrink
    shares = np.array([model.fma, model.fmb, model.fmc, model.fmd, model.fel])
    shares = np.append(shares, max(1 - shares.sum(), 0)) / max(shares.sum(), 1)
    np.testing.assert_allclose([signals[f"{kind}.p"][0] for kind in "ABCDES"], shares * signals["p"][0],
                               atol=1e-4 * p)
    assert all(signals[f"{kind}.on"][0] == 1 for kind in "ABCDE")
    for letter, motor in zip("ABC", (model.motor_a, model.motor_b, model.motor_c)):
        assert 0.9 < signals[f"{letter}.speed"][0] < 1


def test_tap_and_feeder_give_the_voltages_that_the_specification_asks_for():
    """The tap brings the feeder closest to the middle of the range. A long feeder shrinks until 0.95 is left."""
    def at(run, name):
        return np.sqrt(sum(run.v(f"LOAD.{name}.{x}")[0] ** 2 for x in ABC)) / 12.47e3

    run = qt.simulate(grid(), 50e-6, 1e-3, start="steady")
    behind = abs(1 - 0.08j * (1 - 0.2j))
    tap = 1 + 0.00625 * round((1 / behind - 1) / 0.00625)
    assert at(run, "low") == pytest.approx(behind * tap, rel=1e-5) and abs(at(run, "low") - 1) < 0.00625 / 2
    long = qt.simulate(grid(qt.CMLD(rfdr_pu=0.1, xfdr_pu=0.1)), 50e-6, 1e-3, start="steady")
    assert at(long, "end") == pytest.approx(0.95, rel=1e-5) and at(run, "end") > 0.95
    # A tap changer that is off, or whose limit is too close, leaves the voltage low
    low = qt.simulate(grid(qt.CMLD(ltc=0)), 50e-6, 1e-3, start="steady")
    assert at(low, "low") == pytest.approx(behind, rel=1e-5)
    near = qt.simulate(grid(qt.CMLD(tmax=1.0125)), 50e-6, 1e-3, start="steady")
    assert at(near, "low") == pytest.approx(1.0125 * behind, rel=1e-5)


def test_start_from_zero_reaches_the_same_point():
    """Nothing trips while the voltages build up, and then the load works like after a start in steady state."""
    steady = qt.simulate(grid(), 100e-6, 1e-3, start="steady")
    run = qt.simulate(grid(hold_s=0.1), 100e-6, 0.8)
    for name, wave in run.signals.items():
        assert wave[-1] == pytest.approx(steady.signals[name][0], rel=1e-4, abs=1e-4), name
        if name.endswith(".on"):
            assert (wave == 1).all()
    # Without that time the load meets a voltage that begins at zero, and a part of the electronics trips
    assert qt.simulate(grid(hold_s=0.0), 100e-6, 0.1).signals["LOAD.E.on"][-1] == pytest.approx(0.8, abs=1e-6)


# --------------------------------------------------------------------- relays and protection
def test_contactors_like_those_in_the_test_report():
    """They begin to open at 0.45 and stay as they are until the voltage meets the line for closing.

    The settings are those of table 8 in the Air Conditioner Motor Model Test Report of WECC.
    """
    model = qt.CMLD(**{**BARE, **NONE, **CALM, "fmd": 1.0, "vc1off_pu": 0.45, "vc2off_pu": 0.35, "vc1on_pu": 0.5,
                       "vc2on_pu": 0.4, "tstall_s": 9999.0, "th2t": 0.0})
    volts = [1.0, 0.46, 0.42, 0.39, 0.42, 0.43, 0.45, 0.48, 0.55]
    wanted = [1.0, 1.0, 0.7, 0.4, 0.4, 0.4, 0.5, 0.8, 1.0]
    run = qt.simulate(grid(model, z=0, size=levels(*((0.2 * k, v) for k, v in enumerate(volts)))), 100e-6, 1.8,
                      start="steady")
    ends = np.rint((0.2 * np.arange(1, 10) - 1e-3) / 100e-6).astype(int)
    np.testing.assert_allclose(run.signals["LOAD.D.on"][ends], wanted, atol=1e-3)


def test_stalled_air_conditioners_take_the_power_of_the_test_report():
    """100 MW of them take 435 MW and 400 Mvar at 1 per unit after they have stalled, says its section 7."""
    model = qt.CMLD(**{**BARE, **NONE, **CALM, "fmd": 1.0, "rstall_pu": 0.124, "xstall_pu": 0.114, "comppf": 0.97,
                       "vstall_pu": 0.6, "th2t": 0.0, "frst": 0.0})
    run = qt.simulate(grid(model, 100e6, 100e6 * tan(acos(0.97)), z=0, size=levels((0, 1), (0.05, 0.4), (0.15, 1))),
                      100e-6, 0.4, start="steady")
    square = 0.124 ** 2 + 0.114 ** 2
    for name, ohm, published in (("p", 0.124, 435e6), ("q", 0.114, 400e6)):
        assert run.signals[f"LOAD.D.{name}"][-1] == pytest.approx(100e6 * ohm / square, rel=1e-4)
        assert run.signals[f"LOAD.D.{name}"][-1] == pytest.approx(published, rel=5e-3)
    assert run.signals["LOAD.D.stalled"][-1] == run.signals["LOAD.D.on"][-1] == 1


def test_air_conditioners_stall_restart_and_do_not_stall_again():
    """After ``tstall_s`` below ``vstall_pu`` they stall. The part that restarts does so once."""
    model = qt.CMLD(**{**BARE, **NONE, **CALM, "fmd": 1.0, "th2t": 0.0, "frst": 0.3, "vstall_pu": 0.6,
                       "tstall_s": 0.05, "vrst_pu": 0.9, "trst_s": 0.1})
    size = levels((0, 1), (0.1, 0.5), (0.14, 1), (0.3, 0.5), (0.4, 1), (0.8, 0.5), (0.9, 1))
    run = qt.simulate(grid(model, z=0, size=size), 100e-6, 1.2, start="steady")
    stalled, t = run.signals["LOAD.D.stalled"], run.t
    assert (stalled[t < 0.35] == 0).all()  # the first sag is too short
    first, back = t[np.argmax(stalled > 0)], t[np.flatnonzero(np.diff(stalled) < 0)[0]]
    assert 0.35 < first < 0.36 and 0.5 < back < 0.52  # the voltage needs a few milliseconds through the filter
    np.testing.assert_allclose(stalled[(t > 0.39) & (t < 0.5)], 1, atol=1e-6)
    np.testing.assert_allclose(stalled[t > 0.55], 0.7, atol=1e-6)  # also after the third sag
    inverse = qt.CMLD(**{**vars(model), "tstall_s": -1.0})
    run = qt.simulate(grid(inverse, z=0, size=levels((0, 1), (0.1, 0.52), (0.5, 1))), 100e-6, 0.45, start="steady")
    cycles = np.interp(0.52, [0.49, 0.55], [3, 12])
    assert run.t[np.argmax(run.signals["LOAD.D.stalled"] > 0)] == pytest.approx(0.1 + cycles / 60, abs=8e-3)


def test_thermal_protection_follows_the_heat():
    """The temperature is a first-order lag of the heat, and the share that trips grows with it in a straight line."""
    model = qt.CMLD(**{**BARE, **NONE, **CALM, "fmd": 1.0, "frst": 0.0, "tth_s": 1.0, "vstall_pu": 0.6})
    run = qt.simulate(grid(model, z=0, size=levels((0, 1), (0.1, 0.4), (0.2, 0.8))), 100e-6, 0.95, start="steady")
    on, t = run.signals["LOAD.D.on"], run.t
    warm, heat = 1.9 - on * (1.9 - 0.7), 0.8 ** 2 * 0.1 / (0.1 ** 2 + 0.1 ** 2)
    begin, end = np.searchsorted(t, 0.6), np.searchsorted(t, 0.9)
    assert 0 < on[end] < on[begin] < 1 and on[t < 0.35].min() > 1 - 1e-12
    assert (heat - warm[end]) / (heat - warm[begin]) == pytest.approx(exp(-(t[end] - t[begin])), rel=1e-4)
    # Motors that run at a low voltage for a long time are warm already when they stall
    slow = qt.simulate(grid(model, z=0, size=levels((0, 1), (0.1, 0.72), (0.6, 0.4), (0.7, 0.8))), 100e-6, 1.4,
                       start="steady")
    p, q = 1 + 12 * 0.14 ** 3.2, tan(acos(0.98)) - 6 * 0.14 ** 2 + 11 * 0.14 ** 2.5
    gentle = (p ** 2 + q ** 2) / 0.72 ** 2 * 0.1
    start = (1 + tan(acos(0.98)) ** 2) * 0.1
    stalled = slow.t[np.argmax(slow.signals["LOAD.D.stalled"] > 0)]
    warm = gentle + (start - gentle) * exp(-0.5)
    for length, volts in ((0.7 - stalled, 0.4), (1.3 - 0.7, 0.8)):
        hot = volts ** 2 * 5
        warm = hot + (warm - hot) * exp(-length)
    k = np.searchsorted(slow.t, 1.3)
    assert slow.signals["LOAD.D.on"][k] == pytest.approx((1.9 - warm) / 1.2, abs=0.02)


def test_undervoltage_relays():
    """Two levels for the motors A, whose second share comes back, and one for air conditioners, which stay off."""
    model = qt.CMLD(**{**BARE, **NONE, **CALM, "fma": 0.3, "fmd": 0.3, "fuvr": 0.4, "tstall_s": 9999.0, "th2t": 0.0,
                       "vtr1_pu": 0.55, "ttr1_s": 0.05})
    run = qt.simulate(grid(model, z=0, size=levels((0, 1), (0.1, 0.6), (0.3, 0.4), (0.4, 1))), 100e-6, 0.7,
                      start="steady")
    a, d, t = run.signals["LOAD.A.on"], run.signals["LOAD.D.on"], run.t
    for when, before, after in ((0.2, 1.0, 0.8), (0.32, 0.8, 0.05), (0.5, 0.05, 0.8)):
        k = np.flatnonzero(np.abs(a - (before + after) / 2) < abs(before - after) / 4)
        assert ((t[k] > when) & (t[k] < when + 0.02)).any(), when
        assert a[np.searchsorted(t, when) - 1] == pytest.approx(before, abs=1e-6)
        assert a[np.searchsorted(t, when + 0.03)] == pytest.approx(after, abs=1e-5)
    assert d[np.searchsorted(t, 0.35)] == 1 and d[-1] == pytest.approx(0.6)


def test_electronic_load_comes_back_in_part():
    """It falls in a straight line between both voltages, and later returns with 80 % of what it lost."""
    model = qt.CMLD(**{**BARE, **NONE, "fel": 0.6, "pfel": 0.98})
    size = levels((0, 1), (0.05, 0.6), (0.2, 0.55), (0.35, 0.62), (0.5, 1), (0.65, 0.3), (0.8, 1))
    run = qt.simulate(grid(model, z=0, size=size), 100e-6, 0.95, start="steady")
    ends = np.rint((np.array([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]) - 1e-3) / 100e-6).astype(int)
    down = lambda v: (v - 0.5) / 0.15
    wanted = [1, down(0.6), down(0.55), down(0.55) + 0.8 * 0.07 / 0.15, down(0.55) + 0.8 * 0.1 / 0.15, 0, 0.8]
    # After a jump the filter shows for a moment 0.1 % less than the voltage, and the lowest value counts
    np.testing.assert_allclose(run.signals["LOAD.E.on"][ends], wanted, atol=6e-3)
    np.testing.assert_allclose(run.signals["LOAD.E.p"][ends], 0.6 * 50e6 * np.array(wanted), atol=6e-3 * 30e6)
    np.testing.assert_allclose(run.signals["LOAD.E.q"][ends], run.signals["LOAD.E.p"][ends] * tan(acos(0.98)))


def test_powers_follow_voltage_and_frequency():
    """Static load and air conditioners at 0.9 and 1.05 per unit, and at 57 Hz from the first sample on."""
    model = qt.CMLD(**{**BARE, **NONE, "fmd": 0.4, "pfs": 0.95, "pfrq": 2.0, "qfrq": -1.5})
    start = qt.simulate(grid(model, z=0), 100e-6, 1e-3, start="steady")
    p0, q0 = (start.signals[f"LOAD.S.{x}"][0] for x in "pq")
    pd, qd = (start.signals[f"LOAD.D.{x}"][0] for x in "pq")
    assert qd == pytest.approx(pd * tan(acos(0.98)), rel=1e-4) and q0 == pytest.approx(p0 * tan(acos(0.95)), rel=1e-4)

    for v in (0.9, 1.05):
        run = qt.simulate(grid(model, z=0, size=levels((0, 1), (0.02, v))), 100e-6, 0.3, start="steady")
        assert run.signals["LOAD.S.p"][-1] == pytest.approx(p0 * (0.3 * v ** 2 + 0.7 * v), rel=1e-4)
        assert run.signals["LOAD.S.q"][-1] == pytest.approx(q0 * (-0.5 * v ** 2 + 1.5 * v), rel=1e-4)
        assert run.signals["LOAD.D.p"][-1] == pytest.approx(pd, rel=1e-4)
        assert run.signals["LOAD.D.q"][-1] == pytest.approx(
            qd + pd * 6 * ((v - 0.86) ** 2 - (1 - 0.86) ** 2), rel=1e-4)
    slow = qt.simulate(grid(model, z=0, hertz=57.0), 100e-6, 0.1, start="steady")
    for name, wanted in (("S.p", p0 * 0.9), ("S.q", q0 * 1.075), ("D.p", pd * 0.95), ("D.q", qd * 1.165)):
        np.testing.assert_allclose(slow.signals[f"LOAD.{name}"], wanted, rtol=1e-4)


# --------------------------------------------------------------------------- in a circuit
def test_a_breaker_disconnects_the_load_and_closes_again():
    """The motors keep their flux for a while. Then the voltage is gone, and air conditioners stall when it returns."""
    net = qt.Circuit("breaker")
    for k, x in enumerate(ABC):
        net.add_voltage_source(f"V{x}", f"s{x}", "0", qt.sine(sqrt(2 / 3) * 115e3, 60, 90 - 120 * k), r_series=1.0)
        net.add_switch(f"B{x}", f"s{x}", x, on_ohm=1e-3)
    net.add_composite_load("LOAD", list(ABC), p_w=20e6, q_var=4e6, rated_v=115e3, frequency_hz=60)
    run = qt.simulate(net, 100e-6, 0.8, start="steady", events=[
        qt.SwitchEvent(t, f"B{x}", closed) for t, closed in ((0.05, False), (0.4, True)) for x in ABC])
    gone = (run.t > 0.06) & (run.t < 0.39)
    amps = np.abs([run.i(f"LOAD.{x}") for x in ABC])
    assert amps[:, gone].max() < 1e-4 * amps.max()
    assert run.signals["LOAD.v"][np.searchsorted(run.t, 0.39)] < 100
    assert run.signals["LOAD.D.on"][np.searchsorted(run.t, 0.39)] < 1e-9
    assert run.signals["LOAD.D.stalled"][-1] == pytest.approx(0.9) and run.signals["LOAD.v"][-1] > 0.8 * 12.47e3


def test_loads_with_different_data_do_not_mix():
    """Three loads in one circuit do the same as each of them alone."""
    options = [(qt.CMLD(fmd=0.4), 30e6, 5e6), (qt.CMLD(motor_a=SINGLE, tstall_s=-1.0, bss_pu=0.05), 80e6, 20e6),
               (qt.CMLD(**{**BARE, "fel": 0.5, "mva": 20.0}), 10e6, -2e6)]

    def build(which):
        net = qt.Circuit("loads")
        for j in which:
            model, p, q = options[j]
            for k, x in enumerate(ABC):
                wave = qt.sine(sqrt(2 / 3) * 115e3, 60, 90 - 120 * k)

                def sagging(t, wave=wave):
                    return wave(t) * (0.45 if 0.02 <= t < 0.1 else 1.0)
                sagging.before_start = wave
                net.add_voltage_source(f"V{j}{x}", f"s{j}{x}", "0", sagging, r_series=2.0)
                net.add_inductor(f"L{j}{x}", f"s{j}{x}", f"{j}{x}", 0.02)
            net.add_composite_load(f"Z{j}", [f"{j}{x}" for x in ABC], p_w=p, q_var=q, rated_v=115e3, frequency_hz=60,
                                   model=model)
        return qt.simulate(net, 100e-6, 0.2, start="steady")

    together = build(range(3))
    for j in range(3):
        alone = build([j])
        for name, wave in alone.signals.items():
            np.testing.assert_allclose(together.signals[name], wave, rtol=1e-6, atol=1e-6 * max(1, np.abs(wave).max()))
        amps = alone.i(f"Z{j}.b")
        np.testing.assert_allclose(together.i(f"Z{j}.b"), amps, atol=1e-5 * np.abs(amps).max())


def test_quantum_solver():
    """The load does not enter the matrix of the network, so every linear solver works with it."""
    net = grid(qt.CMLD(**BARE))
    exact = qt.simulate(net, 100e-6, 0.02)
    run = qt.simulate(net, 100e-6, 0.02, solver=qt.HHLSolver(clock_qubits=12))
    assert run.solver["quantum_calls"] > 200
    assert np.abs(run.i("LOAD.a") - exact.i("LOAD.a")).max() < 1e-3 * np.abs(exact.i("LOAD.a")).max()


def test_controls_read_its_signals_and_a_run_can_keep_them_alone():
    """Names with two dots work in controls, and ``keep`` takes the name of the load."""
    seen = []

    def control(now):
        seen.append((now.signal("LOAD.D.on"), now.signal("LOAD.v")))
        now.record("LOAD.D.lost", 1 - seen[-1][0])
        if now.step == 5:
            with pytest.raises(KeyError, match="no signal named 'LOAD.D.off'"):
                now.signal("LOAD.D.off")
            with pytest.raises(ValueError, match="'LOAD.D.on' is a signal of 'LOAD' already"):
                now.record("LOAD.D.on", 0.0)

    size = levels((0, 1), (0.02, 0.3))
    run = qt.simulate(grid(size=size), 100e-6, 0.06, start="steady", control=control, keep=["LOAD"])
    np.testing.assert_array_equal([on for on, _ in seen], run.signals["LOAD.D.on"])
    np.testing.assert_array_equal([v for _, v in seen], run.signals["LOAD.v"])
    np.testing.assert_allclose(run.signals["LOAD.D.lost"], 1 - run.signals["LOAD.D.on"])
    assert run.signals["LOAD.D.on"][-1] < 0.5 and sorted(run.currents) == ["LOAD.a", "LOAD.b", "LOAD.c"]
    assert set(run.signals) == {"LOAD.D.lost", "LOAD.v", "LOAD.p", "LOAD.q", "LOAD.S.p", "LOAD.S.q", *(
        f"LOAD.{motor}.{name}" for motor in "ABC" for name in ("p", "q", "speed", "on")), *(
        f"LOAD.{name}" for name in ("D.p", "D.q", "D.on", "D.stalled", "E.p", "E.q", "E.on"))}


def test_recorded_powers_add_up():
    """The powers of all kinds of loads and of their compensation give that of the load, also during a sag."""
    run = qt.simulate(grid(size=levels((0, 1), (0.02, 0.5), (0.1, 1))), 50e-6, 0.4, start="steady")
    s, late = run.signals, run.t > 0.3
    total = sum(s[f"LOAD.{kind}.p"] for kind in "ABCDES")
    np.testing.assert_allclose(total[late], s["LOAD.p"][late], rtol=2e-3)
    assert (s["LOAD.D.stalled"] <= s["LOAD.D.on"] + 1e-12).all()


# --------------------------------------------------------------------------------- data and errors
def test_data_show_what_is_not_default():
    assert repr(qt.CMLD()) == "CMLD()"
    assert repr(qt.CMLD(fmd=0.4, motor_a=qt.CMLDMotor(h_s=0.2))) == "CMLD(fmd=0.4, motor_a=CMLDMotor(h_s=0.2))"
    assert qt.CMLD(fmd=0.4) == qt.CMLD(fmd=0.4) != qt.CMLD() and len({qt.CMLD(), qt.CMLD()}) == 1
    net = grid(qt.CMLD(fmd=0.4))
    assert "composite load, 50 MW and 10 Mvar at 115 kV, 25 % A, 15 % B, 5 % C, 40 % D, 10 % E, 5 % S" in net.summary()


@pytest.mark.parametrize("given, message", [
    (dict(fmd=-0.1), "CMLD: fmd must be finite and not negative"),
    (dict(rstall_pu=0.0, xstall_pu=0.0), "CMLD: xstall_pu must be finite and positive"),
    (dict(comppf=0.0), "CMLD: comppf must lie between -1 and 1 and not be 0"),
    (dict(frst=1.2), "CMLD: frst must lie between 0 and 1"),
    (dict(vd1_pu=0.4), "CMLD: vd2_pu must not be larger than vd1_pu"),
    (dict(step=float("nan")), "CMLD: step must be finite and positive"),
])
def test_wrong_data(given, message):
    with pytest.raises(ValueError, match=message):
        qt.CMLD(**given)


def test_wrong_motors_and_places():
    with pytest.raises(TypeError, match="motor_a must be a CMLDMotor"):
        qt.CMLD(motor_a=dict(lf=0.7))
    with pytest.raises(TypeError, match="fmd must be a number, not '15 %'"):
        qt.CMLD(fmd="15 %")
    with pytest.raises(ValueError, match="CMLD.motor_b: the reactances have to rise in the order"):
        qt.CMLD(motor_b=qt.CMLDMotor(lp_pu=2.0))
    with pytest.raises(ValueError, match="ftr1 and ftr2 must not add up to more than 1"):
        qt.CMLD(motor_c=qt.CMLDMotor(ftr1=0.5, ftr2=0.6))
    with pytest.raises(ValueError, match="LOAD: motors A can take at most .* less than their load factor 9"):
        grid(qt.CMLD(motor_a=qt.CMLDMotor(lf=9.0)))
    with pytest.raises(ValueError, match="LOAD: transformer and feeder take more than 5e\\+06 W"):
        grid(p=5e6, q=-60e6)
    with pytest.raises(TypeError, match="LOAD: model must be a qtransient.CMLD"):
        grid(model="CMLDBLU2")
    net = qt.Circuit("x")
    same = dict(p_w=1e6, rated_v=12e3, frequency_hz=60)
    for nodes, message in ((["a", "b"], "three node names"), (["a", "b", "b"], "must differ"),
                           (["a", "b", "0"], "none of them can be ground")):
        with pytest.raises(ValueError, match=message):
            net.add_composite_load("L", nodes, **same)
    with pytest.raises(ValueError, match="L: p_w must be finite and positive"):
        net.add_composite_load("L", list(ABC), **{**same, "p_w": 0.0})
    net.add_composite_load("L", list(ABC), **same)
    with pytest.raises(ValueError, match="duplicate element name 'L"):
        net.add_composite_load("L", list(ABC), **same)


def test_validation_table_is_current(study):
    """The table in the repository has a row for every case, quantity and time step of the script."""
    with (EXAMPLES.parent / "benchmarks" / "composite_load.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(row["case"], row["quantity"], float(row["dt_s"])) for row in rows}
    wanted = {(case, quantity, dt) for case in study.CASES for quantity, _ in study.QUANTITIES.values()
              for dt in study.STEPS}
    assert wanted <= keys and len(rows) == len(wanted) + 4
