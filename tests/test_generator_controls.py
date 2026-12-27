"""Exciters, governors, stabilizers and the saturation of synchronous generators."""

import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest
import validate_generator_controls as study

import qtransient as qt
from qtransient.regulators import KINDS, SIGNALS

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/generator_controls.md").read_text(encoding="utf-8")
EXCITERS = [qt.SEXS(), qt.SEXS(bus_fed=True), qt.EXST1(), qt.ESDC1A(), qt.ESDC1A(ke=1.0, vrmax_pu=6), qt.ESDC2A(),
            qt.ESDC2A(emin_pu=None), qt.ESAC1A()]
GOVERNORS = [qt.TGOV1(dt_pu=0.3), qt.GAST(), qt.HYGOV(), qt.IEEEG1(), qt.IEEEG1(t1_s=0.2, t2_s=0.1, t7_s=0.4, k7=0.3)]


# ------------------------------------------------------------------------------ the whole machine
@pytest.mark.parametrize("name", study.CASES)
def test_generators_approach_their_differential_equations(name):
    case, end = study.CASES[name], 0.3
    times = study.GRID * np.arange(1, round(end / study.GRID) + 1)
    exact, errors = case.solve(times), []
    for dt in (100e-6, 50e-6):
        ours = study.found(case.run(dt, end), times)
        errors.append({key: np.abs(ours[key] - exact[key]).max() for key in study.shown(case)})
    for key in study.shown(case):  # the resistors from the terminals to ground, which only the package has, remain
        assert errors[0][key] < 1e-3 * np.ptp(exact[key])
        assert errors[1][key] < errors[0][key] / 3 + 5e-7 * np.abs(exact[key]).max()


def test_the_guide_has_the_recorded_results():
    with (ROOT / "benchmarks/generator_controls.csv").open(encoding="utf-8", newline="") as stream:
        rows = {(r["case"], r["quantity"], float(r["dt_s"])): r for r in csv.DictReader(stream)}
    assert {case for case, *_ in rows} == set(study.CASES)
    for (case, quantity, dt), row in rows.items():
        if dt < 100e-6:
            before = float(rows[case, quantity, 100e-6]["max_error"])
            assert float(row["max_error"]) < before / (100e-6 / dt)
    scale = {"kA": 1e3, "kW": 1e3, "MW": 1e6}
    for case in study.CASES:
        line = next(line for line in GUIDE.splitlines() if line.startswith(f"| {case} |"))
        cells = [cell.strip() for cell in line.split("|")[2:-1]]
        for quantity, cell in zip(("phase current", "speed", "field voltage", "turbine power"), cells):
            if cell == "constant":
                assert (case, quantity, 50e-6) not in rows
                continue
            error, unit, size, last = re.fullmatch(r"([\d.]+) ?(\w*) of ([\d.]+) ([\w ]+)", cell).groups()
            row = rows[case, quantity, 50e-6]
            assert float(error) * scale.get(unit, 1) == pytest.approx(float(row["max_error"]), rel=0.13)
            assert float(size) * scale.get(last, 1) == pytest.approx(float(row["swing"]), rel=0.03)


def test_the_guide_has_the_default_values():
    blocks = [text for language, text in re.findall(r"^```(\w*)\n(.*?)^```", GUIDE, re.S | re.M) if not language]
    shown = [eval(call, {"qt": qt}) for call in re.findall(r"^qt\.\w+\(.*?\)$", "\n".join(blocks), re.S | re.M)]
    assert all(control == type(control)() for control in shown)
    known = {kind for kinds in KINDS.values() for kind in kinds}
    assert {type(control) for control in shown} == known - {qt.SEXS, qt.TGOV1}


def generator(nodes="abc", **options):
    data = {**study.STEAM, "frequency_hz": 60, "poles": 2, **options}
    net = qt.Circuit("generator")
    return net.add_synchronous_generator("G", list(nodes), **data)


@pytest.mark.parametrize("kind", ["GENROU", "GENROE", "GENSAL", "GENSAE"])
@pytest.mark.parametrize("volts, factor", [(1.0, 1.1), (1.2, 1.2 * 1.4)])
def test_field_current_without_a_load(kind, volts, factor):
    data = {} if kind in ("GENROU", "GENROE") else dict(xq1_pu=None, tq10_s=None)
    run = qt.simulate(generator(saturation=kind, v_pu=volts, **data), 100e-6, 0.01)
    for name in ("ifd", "efd"):
        np.testing.assert_allclose(run.signals[f"G.{name}"], factor, rtol=1e-8)
    np.testing.assert_allclose(run.signals["G.v"][1:], volts * 20e3, rtol=1e-8)


def strong_grid(net, ohm, volts, sag=None):
    for k, phase in enumerate("abc"):
        wave = qt.sine(volts * 20e3 * math.sqrt(2 / 3), 60, -120 * k)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", wave, r_series=0.02 * ohm)
        net.add_inductor(f"line {phase}", f"grid {phase}", phase, 0.3 * ohm / study.W)
    return net


def test_a_machine_without_dampers_keeps_its_internal_voltage():
    """Equal reactances and a field that keeps its flux linkage give the classical model."""
    x, ohm = 0.3, 20e3 ** 2 / 900e6
    net = generator(xd_pu=2 * x, xq_pu=x, xd1_pu=x, xd2_pu=x, xq1_pu=None, xq2_pu=x, xl_pu=x / 2, td10_s=math.inf,
                    td20_s=1, tq10_s=None, tq20_s=1, s10=0, s12=0, p_w=600e6, ra_pu=0.02)
    strong_grid(net, ohm, 1.0)
    for phase in "abc":
        net.add_switch(f"S{phase}", phase, f"load {phase}", closed=False)
        net.add_resistor(f"R{phase}", f"load {phase}", "0", 2 * ohm)
    run = qt.simulate(net, 100e-6, 0.8, start="steady", events=[qt.SwitchEvent(0.01, f"S{p}", True) for p in "abc"])
    v, p, q = run.signals["G.v"] / 20e3, run.signals["G.p"] / 900e6, run.signals["G.q"] / 900e6
    inside = np.abs(v + (0.02 + 1j * x) * (p - 1j * q) / v)
    late = run.t > 0.6
    assert np.ptp(p) > 0.1 and np.ptp(run.signals["G.rpm"]) > 1
    np.testing.assert_allclose(inside[late], inside[0], rtol=2e-3)


CONTROLLED = dict(exciter=qt.EXST1(kc=0, tb_s=0, tc_s=0), governor=qt.TGOV1(t1_s=0.1))


@pytest.mark.parametrize("kind", SIGNALS)
def test_what_a_stabilizer_hears(kind):
    damper = qt.IEEEST(kind, a1=0, a2=0, t1_s=0, t2_s=0, t3_s=0, t4_s=0, t5_s=0.5, t6_s=0.4, ks=0.2, lsmax_pu=9,
                       lsmin_pu=-9)
    net = strong_grid(generator(**CONTROLLED, stabilizer=damper, p_w=600e6), 20e3 ** 2 / 900e6, 1.0)
    dt = 100e-6
    run = qt.simulate(net, dt, 0.3, start="steady", control=lambda now: now.set("G.v_pu", 1.0 + 0.02 * (now.t > 0.05)))
    own = {name: run.signals[f"G.{name}"] for name in ("rpm", "v", "p", "pm", "vs")}
    power, driven = own["p"] / 900e6, own["pm"] / 900e6
    u = {"speed": own["rpm"] / 3600 - 1, "voltage": own["v"] / 20e3, "power": power,
         "accelerating power": driven - power}[kind]
    slow = np.empty_like(u)  # the washout, by the trapezoidal rule
    slow[0], share = u[0], dt / 2 / 0.4
    for k in range(1, u.size):
        slow[k] = ((1 - share) * slow[k - 1] + share * (u[k] + u[k - 1])) / (1 + share)
    wanted = 0.2 * 0.5 / 0.4 * (u - slow)
    assert np.ptp(wanted) > 1e-5
    np.testing.assert_allclose(own["vs"], wanted, atol=2e-3 * np.ptp(wanted))


def test_all_controls_rest_after_a_start_with_a_load():
    """The generator is a source until 0.5 s, and then a machine in steady state."""
    net = generator(p_w=700e6, exciter=qt.ESAC1A(tr_s=0.01, tb_s=1, tc_s=0.2), governor=qt.HYGOV(),
                    stabilizer=qt.IEEEST("accelerating power", a3=0.02, a4=1e-4))
    strong_grid(net, 20e3 ** 2 / 900e6, 1.0)
    run = qt.simulate(net, 100e-6, 0.6)
    after = run.t > 0.501
    assert np.abs(run.signals["G.rpm"][after] - 3600).max() < 0.05
    for name, size in (("efd", 0.02), ("pm", 1e-3 * 700e6), ("vs", 4e-3)):
        assert np.ptp(run.signals[f"G.{name}"][after]) < size
    assert not run.signals["G.vs"][~after][:-20].any()


@pytest.mark.parametrize("controls, message", [
    (dict(exciter=qt.ESDC2A(vrmax_pu=1)), r"in steady state the load needs a regulator output of \d\.\d+ per unit, but "
                                          r"ESDC2A gives -4.9 to 1"),
    (dict(exciter=qt.EXST1(vrmax_pu=1.5)), "needs a regulator output .* EXST1 gives -6.7 to 1.5"),
    (dict(exciter=qt.EXST1(ka=10, vimax_pu=0.1)), "a field voltage of .* needs a voltage error of"),
    (dict(governor=qt.GAST(at_pu=0.6)), "needs a turbine power of 0.6.* GAST gives 0 to 0.6"),
    (dict(governor=qt.HYGOV(gmax_pu=0.5)), "needs a gate opening of 0.6.* HYGOV gives 0 to 0.5"),
    (dict(governor=qt.IEEEG1(pmax_pu=0.5)), "needs a valve opening of 0.6.* IEEEG1 gives 0 to 0.5"),
])
def test_a_load_beyond_a_limit_ends_the_run(controls, message):
    net = strong_grid(generator(p_w=600e6, **controls), 20e3 ** 2 / 900e6, 1.0)
    with pytest.raises(ValueError, match=message):
        qt.simulate(net, 100e-6, 0.01, start="steady")


def test_a_limit_gives_way_to_a_small_miss():
    net = generator(p_w=600e6, ra_pu=0, governor=qt.TGOV1(vmax_pu=600 / 900 - 5e-4))
    run = qt.simulate(strong_grid(net, 20e3 ** 2 / 900e6, 1.0), 100e-6, 0.05, start="steady")
    np.testing.assert_allclose(run.signals["G.pm"], 600e6, rtol=1e-6)


# --------------------------------------------------------------------------- the controls alone
@pytest.mark.parametrize("exciter", EXCITERS, ids=lambda c: type(c).__name__)
@pytest.mark.parametrize("volts, efd", [(1.0, 0.3), (1.0, 2.2), (0.93, 3.1)])
def test_exciters_rest_in_steady_state(exciter, volts, efd):
    exciter = exciter._completed(efd)
    reference, states = exciter._at_rest(volts, efd)
    assert len(states) == len(exciter._states) == len(exciter._seconds)
    np.testing.assert_allclose(exciter._drives(reference, volts, efd, states), 0, atol=1e-12)
    assert exciter._field(volts, efd, states) == pytest.approx(efd, rel=1e-12)
    assert exciter._beyond(volts, efd) is None


@pytest.mark.parametrize("governor", GOVERNORS, ids=lambda c: type(c).__name__)
@pytest.mark.parametrize("faster, power", [(0.0, 0.7), (0.004, 0.2), (-0.01, 0.9)])
def test_governors_rest_in_steady_state(governor, faster, power):
    reference, states = governor._at_rest(faster, power)
    np.testing.assert_allclose(governor._drives(reference, faster, states), 0, atol=1e-12)
    assert governor._power(faster, states) == pytest.approx(power, rel=1e-12)
    # The droop tells how the speed changes with the power
    slower, _ = governor._at_rest(faster, power + 1e-6)
    assert governor._at_rest(faster - 1e-6 * governor._droop, power + 1e-6)[0] == pytest.approx(
        reference, abs=1e-7), slower


@pytest.mark.parametrize("control, load", [
    *((exciter, (1.0, 25.0)) for exciter in EXCITERS if getattr(exciter, "ke", 0) is not None),
    *((exciter, (0.9, -9.0)) for exciter in EXCITERS if getattr(exciter, "ke", 0) is not None),
    *((governor, (0.0, 1.5)) for governor in GOVERNORS)], ids=lambda c: type(c).__name__)
def test_a_limit_can_move_to_a_load(control, load):
    upper, value = control._beyond(*load)
    assert upper == (load[1] > 0)
    moved = control._with_end(upper, value)
    assert moved._beyond(*load) is None and moved != control


def response(damper, w):
    """Frequency response of a stabilizer, from its equations. They are linear while no limit holds."""
    n = len(damper._states)
    zero = damper._drives(0.0, [0.0] * n)
    assert not any(zero) and not damper._signal(0.0, 1.0, [0.0] * n)
    seconds = np.array(damper._seconds)
    unit = np.eye(n)
    a = np.column_stack([damper._drives(0.0, list(row)) for row in unit]) / seconds[:, None]
    b = np.array(damper._drives(1.0, [0.0] * n)) / seconds
    c = np.array([damper._signal(0.0, 1.0, list(row)) for row in unit])
    d = damper._signal(1.0, 1.0, [0.0] * n)
    return c @ np.linalg.solve(1j * w * np.eye(n) - a, b) + d


@pytest.mark.parametrize("data", [
    {}, dict(a1=0, a2=0), dict(a1=0.1, a2=0), dict(a3=0.03, a4=4e-4), dict(a3=0.03, a4=4e-4, a5=0.07, a6=2e-3),
    dict(a1=0.05, a2=0, a3=0.2, a5=0.3), dict(a1=0, a2=0, t2_s=0, t4_s=0), dict(a3=0.05, a6=0.01, t2_s=0)])
def test_blocks_of_the_stabilizer(data):
    s = qt.IEEEST(lsmax_pu=1e9, lsmin_pu=-1e9, **{"t1_s": 0.2, "t3_s": 0.4, "t5_s": 3, "t6_s": 5, **data})
    for w in (0.1, 2.0, 7.0, 40.0, 300.0):
        p = 1j * w
        wanted = (s.ks * p * s.t5_s / (1 + p * s.t6_s) * (1 + s.a5 * p + s.a6 * p ** 2)
                  / (1 + s.a1 * p + s.a2 * p ** 2) / (1 + s.a3 * p + s.a4 * p ** 2))
        for lead, lag in ((s.t1_s, s.t2_s), (s.t3_s, s.t4_s)):
            wanted *= (1 + p * lead) / (1 + p * lag) if lag else 1
        assert response(s, w) == pytest.approx(wanted, rel=1e-9)
    states = s._at_rest(0.3)
    np.testing.assert_allclose(s._drives(0.3, states), 0, atol=1e-12)
    assert s._signal(0.3, 1.0, states) == pytest.approx(0, abs=1e-7)


def test_a_stabilizer_stops_outside_its_voltages():
    damper = qt.IEEEST("speed", a1=0, a2=0, ks=1, vcu_pu=1.1, vcl_pu=0.8)
    states = [0.0] * len(damper._states)
    assert [bool(damper._signal(0.01, volts, states)) for volts in (0.7, 0.9, 1.05, 1.2)] == [False, True, True, False]
    assert damper._signal(1.0, 1.0, states) == 0.05 and damper._signal(-1.0, 1.0, states) == -0.05


def test_the_rectifier_of_esac1a_loses_voltage():
    """Its characteristic has three parts that meet without a jump."""
    exciter = qt.ESAC1A(kc=1.0)
    loads = {0: 1, 0.2: 1 - 0.577 * 0.2, 0.432999: 0.750159, 0.433001: 0.75, 0.6: math.sqrt(0.39), 0.7501: 0.4328,
             0.9: 0.1732, 1: 0, 2: 0}
    for load, share in loads.items():
        assert exciter._field(1.0, load, [0, 0, 0, 1.0, 0]) == pytest.approx(share, abs=2e-4)


@pytest.mark.parametrize("make, message", [
    (lambda: qt.EXST1(ka=0), "EXST1: ka must be finite and positive"),
    (lambda: qt.EXST1(vrmin_pu=8), "EXST1: vrmin_pu must be smaller than vrmax_pu"),
    (lambda: qt.EXST1(vimin_pu=1, vimax_pu=1), "vimin_pu must be smaller than vimax_pu"),
    (lambda: qt.ESDC1A(te_s=math.nan), "te_s must be finite and positive"),
    (lambda: qt.ESDC1A(se2=0.05), "ESDC1A: the saturation must grow with the voltage, so se2 at e2_pu must fit"),
    (lambda: qt.ESAC1A(kd=-1), "kd must be finite and not negative"),
    (lambda: qt.ESAC1A(vrmin_pu=7), "ESAC1A: vrmin_pu must be smaller than vrmax_pu"),
    (lambda: qt.GAST(t3_s=0), "GAST: t3_s must be finite and positive"),
    (lambda: qt.HYGOV(gmin_pu=1), "gmin_pu must be smaller than gmax_pu"),
    (lambda: qt.IEEEG1(uc_pu=0.1), "uc_pu must be negative"),
    (lambda: qt.IEEEG1(k1=0, k3=0, k5=0), "shares k1, k3, k5 and k7 must have a positive sum"),
    (lambda: qt.IEEEST("frequency"), "signal must be one of 'speed', 'power', 'accelerating power', 'voltage'"),
    (lambda: qt.IEEEST(a1=0, a2=0, a5=0.1), "numerator of the filter must not have a higher order"),
    (lambda: qt.IEEEST(t6_s=0), "t6_s must be finite and positive"),
    (lambda: generator(s10=0.4, s12=0.1), "G: s12 must be larger than s10"),
    (lambda: generator(s10=-0.1), "G: s10 must be finite and not negative"),
    (lambda: generator(saturation="GENTPJ"), "G: saturation must be one of GENROU, GENROE, GENSAL, GENSAE"),
    (lambda: generator(stabilizer=qt.IEEEST()), "G: a stabilizer acts through an exciter, so it needs one"),
    (lambda: generator(exciter=qt.TGOV1()), "G: exciter must be one of qtransient.SEXS, .*, or None"),
    (lambda: generator(exciter=qt.SEXS(), stabilizer=qt.GAST()), "G: stabilizer must be one of qtransient.IEEEST"),
])
def test_wrong_data(make, message):
    with pytest.raises((ValueError, TypeError), match=message):
        make()
