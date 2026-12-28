"""Synchronous generators against their windings, phasors, closed forms and PSCAD."""

import csv
import importlib
from math import pi, radians, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

import qtransient as qt

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W = 2 * pi * 60
ABC = ("a", "b", "c")
#: Controls without slow parts, so that a run reaches its steady state soon
QUICK = dict(exciter=qt.SEXS(k=200, tb_s=0, te_s=0.02), governor=qt.TGOV1(t1_s=0.05, t2_s=0, t3_s=0, vmax_pu=1.2))


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations for the windings."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("validate_generator")


def generator(net, data, name="G", nodes=ABC, **options):
    return net.add_synchronous_generator(name, nodes, frequency_hz=60, **{**data, **options})


def grid(data, x, r=None, pu=1.0):
    """Three sources behind resistance and reactance in per unit of the machine."""
    net, ohm = qt.Circuit("generator"), data["rated_v"] ** 2 / data["rated_va"]
    for node, angle in zip(ABC, (0, -120, 120)):
        net.add_voltage_source(f"V{node}", f"s{node}", "0", qt.sine(pu * data["rated_v"] * sqrt(2 / 3), 60, angle),
                               r_series=(x / 10 if r is None else r) * ohm)
        net.add_inductor(f"L{node}", f"s{node}", node, x * ohm / W)
    return net


def load(net, data, p, q=0.0, tag="", scale=(1, 1, 1)):
    """Resistors and inductors in parallel that take p and q in per unit of the machine at rated voltage."""
    ohm = data["rated_v"] ** 2 / data["rated_va"]
    for node, share in zip(ABC, scale):
        net.add_resistor(f"R{tag}{node}", node, "0", ohm / p / share)
        if q:
            net.add_inductor(f"X{tag}{node}", node, "0", ohm / q / share / W)
    return net


# ------------------------------------------------------------------- against exact solutions
def test_windings_of_the_turbine_generator(study):
    """Kundur gives both sets of data for this machine in example 4.1. The second one is also listed at
    https://build.openmodelica.org/Documentation/PowerGrids.Electrical.Test.SynchronousMachine4Windings.html
    """
    net = generator(qt.Circuit("x"), study.TURBINE)
    machine = net._controlled["G"].model
    book = dict(_xad=1.66, _xfd=0.165, _rfd=0.000605, _x1d=0.1713, _r1d=0.0284, _xaq=1.61, _x1q=0.7252, _r1q=0.00619,
                _x2q=0.125, _r2q=0.02368)
    assert {key: getattr(machine, key) for key in book} == pytest.approx(book, rel=1e-3)


def test_second_order_against_the_windings(study):
    """Faults and overloads with every parameter of the machine and its controls, and limits at both ends."""
    straight, on = study.straight, study.straight((0, 1), (1, 1))
    sag = straight((0, 1), (30e-3, 1), (32e-3, 0.2), (80e-3, 0.2), (82e-3, 1))
    swell = straight((0, 1), (20e-3, 1), (22e-3, 1.25), (70e-3, 1.25), (72e-3, 0.9))
    plants = [
        study.Plant(study.GENSET, [study.Branch(0.02, 0.03, on=20e-3, phases="a")], end=0.1, x0=0.04),
        study.Plant({**study.TURBINE, "damping_pu": 3.0}, [study.Branch(0.03, 0.2, sizes=(sag, on, on))], end=0.1,
                    x0=0.1, exciter=qt.SEXS(k=300, tb_s=1, te_s=0.01, tr_s=0.01, emin_pu=0, emax_pu=3),
                    governor=qt.TGOV1(r_pu=0.04, t1_s=0.05, t2_s=0.1, t3_s=0.3, dt_pu=1.0),
                    power=straight((0, 0), (10e-3, 0), (40e-3, 0.9))),
        study.Plant({**study.GENSET, "inertia_s": 0.1}, [study.Branch(1.2, 0.3, on=10e-3)], end=0.15,
                    exciter=qt.SEXS(k=200, tb_s=1, te_s=0.02, emin_pu=0, emax_pu=2.5),
                    governor=qt.TGOV1(t1_s=0.02, t2_s=0.05, t3_s=0.1, vmax_pu=0.4)),
        study.Plant({**study.GENSET, "inertia_s": 0.2}, [study.Branch(0.05, 0.3, sizes=(swell,) * 3)], end=0.12,
                    exciter=qt.SEXS(tb_s=1, te_s=0.02, emin_pu=0, emax_pu=2.5),
                    governor=qt.TGOV1(t1_s=0.02, t2_s=0.05, t3_s=0.1, vmax_pu=0.6)),
    ]
    for plant in plants:
        times = 100e-6 * np.arange(1, round(plant.end / 100e-6) + 1)
        exact, errors = plant.solve(times), []
        for dt in (100e-6, 50e-6):
            ours = study.found(plant.run(dt), times)
            errors.append({key: np.abs(ours[key] - exact[key]).max() / np.abs(exact[key]).max()
                           for key in study.shown(plant)})
        for key, coarse in errors[0].items():
            assert coarse < 6e-4 and errors[1][key] < coarse / 3.3, key


def test_recorded_results(study):
    """The table holds every case, step and quantity, and the errors shrink with the square of the step."""
    with (EXAMPLES.parent / "benchmarks" / "generator.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(study.STEPS) * sum(len(study.shown(case)) for case in study.CASES.values())
    for name, case in study.CASES.items():
        for quantity, _ in study.shown(case).values():
            table = [r for r in rows if (r["case"], r["quantity"]) == (name, quantity)]
            steps, errors = (np.array([float(r[key]) for r in table]) for key in ("dt_s", "max_error"))
            assert tuple(steps) == study.STEPS and errors[0] < 1e-3 * float(table[0]["peak"])
            assert (errors < 1.6 * errors[0] * (steps / steps[0]) ** 2).all()


def phasors(data, p, v, x):
    """A generator that delivers p at the voltage v to a grid with the voltage 1 behind r + jx."""
    z = complex(x / 10, x)

    def at(angle):
        u = v * np.exp(1j * angle)
        return u, (u - 1) / z

    angle = brentq(lambda angle: (at(angle)[0] * at(angle)[1].conjugate()).real - p, -0.2, 1.2, xtol=1e-14)
    u, i = at(angle)
    delta = np.angle(u + complex(data["ra_pu"], data["xq_pu"]) * i)  # of the q axis
    v_q, i_q, i_d = (u * np.exp(-1j * delta)).real, (i * np.exp(-1j * delta)).real, -(i * np.exp(-1j * delta)).imag
    return dict(p=p, q=(u * i.conjugate()).imag, v=v, delta=np.degrees(delta), pm=p + data["ra_pu"] * abs(i) ** 2,
                efd=v_q + data["ra_pu"] * i_q + data["xd_pu"] * i_d)


@pytest.mark.parametrize("machine, p, v, x", [("TURBINE", 0.8, 1.0, 0.3), ("TURBINE", 0.6, 1.04, 0.1),
                                              ("GENSET", 0.7, 1.0, 0.2), ("GENSET", 0.3, 0.97, 0.5)])
def test_a_generator_starts_in_steady_state(study, machine, p, v, x):
    """At the handover the source has the power and the voltage asked for, and the machine goes on without a jump."""
    data = getattr(study, machine)
    net = generator(grid(data, x), data, p_w=p * data["rated_va"], v_pu=v, exciter=qt.SEXS(k=200), governor=qt.TGOV1())
    run = qt.simulate(net, 100e-6, 0.7)
    exact, after = phasors(data, p, v, x), run.t > 0.5
    units = dict(p=data["rated_va"], q=data["rated_va"], pm=data["rated_va"], v=data["rated_v"], delta=1, efd=1)
    for key, unit in units.items():
        found, room = run.signals[f"G.{key}"] / unit, 3e-4 * (30 if key == "delta" else 1)
        assert found[after] == pytest.approx(exact[key], abs=room), key
        assert found[run.t > 0.45][0] == pytest.approx(exact[key], abs=room), key
    assert run.signals["G.ifd"][after] == pytest.approx(exact["efd"], abs=3e-4)
    synchronous = 120 * 60 / data["poles"]
    np.testing.assert_allclose(run.signals["G.rpm"][after], synchronous, rtol=1e-5)
    nm = data["rated_va"] / (synchronous * pi / 30)
    assert run.signals["G.torque"][after] == pytest.approx(exact["pm"] * nm, abs=5e-4 * nm)


def test_short_circuit_current_has_the_classical_form(study):
    """Three phases of an unloaded machine are short-circuited. The formula takes the time constants one by one."""
    data = {**study.TURBINE, "ra_pu": 0.001, "inertia_s": 1e6}
    net = generator(qt.Circuit("short circuit"), data)
    for node in ABC:
        net.add_switch(f"S{node}", node, "0", on_ohm=1e-7, closed=False)
    begin = 1 / 60  # the voltage of phase a is zero, so its current has the largest offset
    run = qt.simulate(net, 50e-6, 0.4, events=[qt.SwitchEvent(begin, f"S{node}", True) for node in ABC])
    t = run.t[run.t > begin + 1e-6] - begin
    xd, xd1, xd2, xq2 = (data[key] for key in ("xd_pu", "xd1_pu", "xd2_pu", "xq2_pu"))
    slow, fast = data["td10_s"] * xd1 / xd, data["td20_s"] * xd2 / xd1
    armature = 2 * xd2 * xq2 / (W * data["ra_pu"] * (xd2 + xq2))
    envelope = (1 / xd2 - 1 / xd1) * np.exp(-t / fast) + (1 / xd1 - 1 / xd) * np.exp(-t / slow) + 1 / xd
    offset = np.exp(-t / armature) / 2
    exact = (-envelope * np.cos(W * t) + offset * (1 / xd2 + 1 / xq2)
             + offset * (1 / xd2 - 1 / xq2) * np.cos(2 * W * t))
    amps = run.i("G.a")[-t.size:] / (data["rated_va"] / data["rated_v"] * sqrt(2 / 3))
    assert abs(amps).max() > 7.5
    np.testing.assert_allclose(amps, exact, atol=0.03 * abs(exact).max())


def test_voltage_without_a_load(study):
    """It is a sine from the first step on, and a step of the field voltage changes it with the time constants."""
    data, peak = study.TURBINE, study.TURBINE["rated_v"] * sqrt(2 / 3)
    net = generator(qt.Circuit("no load"), data, angle_deg=25, v_pu=0.9)
    run = qt.simulate(net, 100e-6, 0.8, control=lambda now: now.step == 1000 and now.set("G.efd_pu", 1.9))
    t = run.t
    early = (t > 0) & (t < 0.1)
    np.testing.assert_allclose(run.v("a")[early], 0.9 * peak * np.sin(W * t[early] + radians(25)), atol=2e-5 * peak)
    np.testing.assert_allclose(run.signals["G.v"][early], 0.9 * data["rated_v"], rtol=1e-5)
    # Two windings with a common core. The core has 1.66 per unit, see the first test
    core, x, r = 1.66, np.array([0.164901, 0.171429]), np.array([0.000605087, 0.0284205])
    slopes = -W * np.diag(r) @ np.linalg.inv(np.diag(x) + core)
    rates, shapes = np.linalg.eig(slopes)
    drive = np.linalg.solve(shapes, [W * r[0] / core, 0.0])  # flux linkages for one per unit of field voltage
    later = t[t >= 0.1] - 0.1
    flux = shapes @ (drive[:, None] * np.expm1(rates[:, None] * later) / rates[:, None])
    volts = 0.9 + core * np.linalg.solve(np.diag(x) + core, flux).sum(0)
    np.testing.assert_allclose(run.signals["G.v"][t >= 0.1] / data["rated_v"], volts, atol=2e-4)
    assert volts[-1] > 0.96


def test_speed_without_a_load(study):
    """The power P of the turbine turns into kinetic energy: H speed^2 grows by P per second."""
    data = study.GENSET
    net = generator(qt.Circuit("run up"), data, p_w=lambda t: 0.1 * data["rated_va"] * (t >= 0.1), ra_pu=0)
    run = qt.simulate(net, 100e-6, 0.5)
    speed = np.sqrt(1 + 0.1 * np.maximum(run.t - 0.1 + 50e-6, 0) / data["inertia_s"])
    np.testing.assert_allclose(run.signals["G.rpm"], 1800 * speed, rtol=2e-6)


def test_voltage_dips_of_a_data_sheet():
    """The manufacturer lists loads with a power factor of 0.4 and how far each of them pulls the voltage down."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        example = importlib.import_module("standby_generator")  # names the source
    for kva, percent in ((463, 2.5), (950, 5), (2006, 10), (4513, 20), (12034, 40)):
        net, ohm = qt.Circuit("load step"), example.VOLTS ** 2 / (1e3 * kva)
        net.add_synchronous_generator("G", ABC, **example.GENERATOR, exciter=example.EXCITER, governor=example.GOVERNOR)
        for x in ABC:
            net.add_switch(f"S{x}", x, f"m{x}", closed=False).add_resistor(f"R{x}", f"m{x}", f"n{x}", 0.4 * ohm)
            net.add_inductor(f"L{x}", f"n{x}", "0", sqrt(1 - 0.4 ** 2) * ohm / W)
        run = qt.simulate(net, 200e-6, 0.3, events=[qt.SwitchEvent(0.05, f"S{x}", True) for x in ABC])
        dip = 100 * (1 - run.signals["G.v"][run.t > 0.067].min() / example.VOLTS)
        assert dip == pytest.approx(percent, abs=0.7), kva


# ----------------------------------------------------------------------------- several machines
def test_generators_share_a_load_by_their_droop(study):
    """The frequency falls until both governors together deliver the load that was added."""
    data = {**study.GENSET, "inertia_s": 0.3}
    small = {**data, "rated_va": 1e6}
    net, ohm = load(qt.Circuit("island"), data, 0.3, 0.1), data["rated_v"] ** 2 / data["rated_va"]
    share = dict(G=(data, 0.05), H=(small, 0.03))
    for name, (rating, droop) in share.items():
        nodes = [f"{name}{x}" for x in ABC]
        governor = qt.TGOV1(r_pu=droop, t1_s=0.05, t2_s=0, t3_s=0)
        generator(net, rating, name, nodes, hold_s=0.3, exciter=qt.SEXS(k=200, tb_s=0), governor=governor)
        for node, x in zip(nodes, ABC):
            net.add_inductor(f"L{node}", node, x, 0.05 * ohm / W)
    for x in ABC:
        net.add_switch(f"more {x}", x, "0", on_ohm=2.0 * ohm, closed=False)
    run = qt.simulate(net, 200e-6, 1.7, events=[qt.SwitchEvent(0.4, f"more {x}", True) for x in ABC])
    handover, after = np.searchsorted(run.t, 0.3 + 1e-9), run.t > 1.5
    added = {name: run.signals[f"{name}.pm"][after].mean() - run.signals[f"{name}.pm"][handover] for name in share}
    slower = 1 - run.signals["G.rpm"][after].mean() / 1800
    assert run.signals["H.rpm"][after].mean() == pytest.approx(run.signals["G.rpm"][after].mean(), rel=1e-4)
    assert sum(added.values()) > 0.4 * data["rated_va"] and slower > 0.01
    for name, (rating, droop) in share.items():
        assert added[name] == pytest.approx(slower / droop * rating["rated_va"], rel=1e-2)


def test_start_in_an_island(study):
    """The load takes more than p_w. So the source begins at the frequency at which the governor gives the rest."""
    data = study.GENSET
    net = load(qt.Circuit("island"), data, 0.6, 0.2)
    generator(net, data, p_w=0.4 * data["rated_va"], exciter=qt.SEXS(k=200), governor=qt.TGOV1(r_pu=0.04))
    run = qt.simulate(net, 100e-6, 1.0)
    after = run.t > 0.5
    more = run.signals["G.pm"][after] / data["rated_va"] - 0.4
    assert more == pytest.approx(0.2 + 0.0032, abs=3e-4)  # the load and the losses in the stator
    np.testing.assert_allclose(run.signals["G.rpm"][after], 1800 * (1 - 0.04 * 0.2), rtol=1e-4)
    np.testing.assert_allclose(run.signals["G.v"][run.t > 0.4], 480, rtol=2e-3)


def test_unbalanced_load_with_a_neutral(study):
    """The star point carries the sum of the currents. Without a neutral that sum is zero."""
    data = study.GENSET
    for neutral in ("0", "n", None):
        net = load(qt.Circuit("four wires"), data, 0.5, 0.1, scale=(1, 0.8, 0.4))
        if neutral == "n":
            net.add_resistor("Rn", "n", "0", 1e-3)
        star = {} if neutral is None else dict(neutral=neutral, x0_pu=0.03)
        generator(net, data, hold_s=0.3, exciter=qt.SEXS(k=200), **star)
        run = qt.simulate(net, 200e-6, 0.5)
        total = sum(run.i(f"G.{x}") for x in ABC)
        if neutral is None:
            np.testing.assert_allclose(total, 0, atol=1e-6)
        else:
            loads = sum(run.i(f"{kind}{x}") for kind in "RX" for x in ABC)
            np.testing.assert_allclose(total, loads, atol=0.1)
            assert abs(total[run.t > 0.4]).max() > 700
        if neutral == "n":
            np.testing.assert_allclose(run.i("Rn"), -total, atol=0.1)
        # The handover changes neither the voltage nor the power
        v = run.signals["G.v"]
        assert v[(run.t > 0.28) & (run.t < 0.3)].mean() == pytest.approx(v[run.t > 0.48].mean(), rel=2e-3)


# ------------------------------------------------------------------------------------ controls
def test_set_points_change_during_a_run(study):
    """Set by a control or as functions of time, power and voltage follow, as far as the droop of the exciter allows."""
    data = study.GENSET
    runs = []
    for own in (True, False):
        def control(now):
            if now.step == 2000:
                now.set("G.p_w", 0.7 * data["rated_va"])
                now.set("G.v_pu", 1.02)

        later = lambda before, after: lambda t: before if t < 0.4 + 1e-9 else after
        points = dict(p_w=0.4 * data["rated_va"], v_pu=1.0) if own else dict(
            p_w=later(0.4 * data["rated_va"], 0.7 * data["rated_va"]), v_pu=later(1.0, 1.02))
        net = generator(grid(data, 0.3), {**data, "inertia_s": 0.3}, hold_s=0.3, damping_pu=20, **points, **QUICK)
        runs.append(qt.simulate(net, 200e-6, 1.3, control=control if own else None))
    for run in runs:
        assert run.signals["G.p"][run.t < 0.4][-1] == pytest.approx(0.4 * data["rated_va"], rel=1e-3)
        assert run.signals["G.p"][-1] == pytest.approx(0.7 * data["rated_va"], rel=1e-2)  # there are more losses
        raised = run.signals["G.efd"][-1] - run.signals["G.efd"][run.t < 0.4][-1]
        assert run.signals["G.v"][-1] / 480 == pytest.approx(1.02 - raised / 200, abs=2e-4)
    np.testing.assert_allclose(runs[0].signals["G.p"], runs[1].signals["G.p"], atol=2e-3 * data["rated_va"])


def test_names_of_set_points(study):
    net = generator(qt.Circuit("x"), study.GENSET)
    with pytest.raises(KeyError, match="Set-points of this circuit: G.p_w, G.efd_pu"):
        qt.simulate(net, 100e-6, 1e-3, control=lambda now: now.set("G.v_pu", 1.0))
    net = generator(qt.Circuit("x"), study.GENSET, exciter=qt.SEXS())
    with pytest.raises(KeyError, match="Set-points of this circuit: G.p_w, G.v_pu"):
        qt.simulate(net, 100e-6, 1e-3, control=lambda now: now.set("G.efd_pu", 1.0))


def test_blocks_of_the_controls():
    """Each block against its transfer function, for a constant input that begins at t = 0."""
    from scipy.integrate import solve_ivp

    def response(control, start, *signal):
        drives = lambda t, x: control._slopes(control._drives(*signal, *[0.0] * isinstance(control, qt.SEXS), x), 0)
        return solve_ivp(drives, (0, 2.0), start, rtol=1e-10, atol=1e-12, max_step=0.01)

    # 0.01 of voltage error passes (1 + s) / (1 + 10 s), then 100 / (1 + 0.05 s)
    s = response(qt.SEXS(), [1.0, 0.0, 0.0], 1.01, 1.0)
    share = (10 - 1) / (10 - 0.05)
    exact = 1 - share * np.exp(-s.t / 10) - (1 - share) * np.exp(-s.t / 0.05)
    np.testing.assert_allclose(s.y[2], exact, atol=1e-7)
    # Without the lead-lag block, and with a filter of 20 ms in the measurement
    s = response(qt.SEXS(tb_s=0, tr_s=0.02), [0.0, 0.0, 0.0], 1.0, 1.0)
    exact = 100 * (np.exp(-s.t / 0.05) - np.exp(-s.t / 0.02)) * 0.02 / (0.05 - 0.02)
    np.testing.assert_allclose(s.y[2], exact, atol=1e-5)
    # 2 % of speed over a droop of 5 % closes the valve. The turbine follows with (1 + 3 s) / (1 + 10 s)
    governor = qt.TGOV1(dt_pu=0.5)
    s = response(governor, [0.8, 0.8], 0.8, 0.02)
    power = np.array([governor._power(0.02, x) for x in s.y.T])
    share = (10 - 3) / (10 - 0.5)
    exact = 0.8 - 0.4 * (1 - share * np.exp(-s.t / 10) - (1 - share) * np.exp(-s.t / 0.5)) - 0.5 * 0.02
    np.testing.assert_allclose(power, exact, atol=1e-7)
    assert qt.TGOV1(t2_s=0, t3_s=0)._power(0.0, [0.3, 0.7]) == 0.3


def test_a_run_leaves_the_circuit_as_it_was(study):
    """Set-points, limits and the start as a source belong to the run."""
    data = study.GENSET
    exciter, governor = qt.SEXS(k=200, tb_s=0.1, emin_pu=1.0, emax_pu=2.0), qt.TGOV1(t1_s=0.05, vmax_pu=0.55)
    net = generator(grid(data, 0.3), data, p_w=0.5 * data["rated_va"], hold_s=0.1, exciter=exciter, governor=governor)

    def control(now):
        if now.step == 1200:
            now.set("G.v_pu", 1.1)
            now.set("G.p_w", 0.9 * data["rated_va"])

    first, second = (qt.simulate(net, 100e-6, 0.2, control=control) for _ in range(2))
    assert first.signals["G.efd"].max() == pytest.approx(2.0) and first.signals["G.pm"].max() < 0.6 * data["rated_va"]
    for name in first.signals:
        np.testing.assert_array_equal(first.signals[name], second.signals[name])


# ------------------------------------------------------------------------- the rest of the package
def test_results_and_summary(study):
    data = study.GENSET
    net = generator(load(qt.Circuit("x"), data, 0.5, 0.2), data, hold_s=0.1, **QUICK)
    assert "S G        a,b,c  synchronous generator, 2.5e+06 VA, 480 V, 4 poles, SEXS, TGOV1" in net.summary()
    run = qt.simulate(net, 100e-6, 0.3)
    assert set(run.signals) == {f"G.{x}" for x in ("rpm", "delta", "v", "p", "q", "efd", "ifd", "torque", "pm")}
    assert sorted(run.currents) == ["G.a", "G.b", "G.c", "Ra", "Rb", "Rc", "Xa", "Xb", "Xc"]
    for x in ABC:  # what is missing flows through the resistors to ground inside of the element
        np.testing.assert_allclose(run.i(f"G.{x}"), run.i(f"R{x}") + run.i(f"X{x}"), atol=1e-3)
    power = sum(run.v(x) * run.i(f"G.{x}") for x in ABC)
    np.testing.assert_allclose(run.signals["G.p"], power, atol=1e-6 * data["rated_va"])


def test_every_linear_solver(study):
    """The generator does not enter the matrix, so the solver prepares it once, also through the handover."""
    data = study.GENSET
    net = generator(grid(data, 0.2, 0.05), data, p_w=0.5 * data["rated_va"], hold_s=0.05, **QUICK)
    runs = [qt.simulate(net, 100e-6, 0.08, solver=solver) for solver in (qt.LUSolver(), qt.HHLSolver(clock_qubits=12))]
    exact, ours = (run.i("G.a") for run in runs)
    assert abs(exact).max() > 2e3
    np.testing.assert_allclose(ours, exact, atol=1e-3 * abs(exact).max())


def test_other_start_and_functions(study):
    data = study.GENSET
    net = generator(grid(data, 0.2), data)
    for start, most in (("rest", 0.01), ("pscad", 10)):  # nothing flows between two equal voltages. But in PSCAD the
        run = qt.simulate(net, 50e-6, 20e-3, start=start)  # sources begin half a step after the generator
        assert abs(run.i("G.a")).max() < most
    with pytest.raises(ValueError, match="a generator or a user-defined model needs qtransient.simulate"):
        qt.voltage_gain(net, 50e-6, 1e-3, "a")
    with pytest.raises(ValueError, match="motors, generators and user-defined models"):
        qt.simulate(net, 50e-6, 1e-3, accuracy=qt.VoltageTolerance("a", 1.0))


@pytest.mark.parametrize("options, message", [
    (dict(p_w=1.3), "needs a turbine power of 1.31 per unit, but TGOV1 gives 0 to 1"),
    (dict(p_w=0.8, exciter=qt.SEXS(emax_pu=2)), "needs a field voltage of 2.3 per unit, but SEXS gives -5 to 2"),
])
def test_a_load_that_the_controls_cannot_carry(study, options, message):
    data = study.GENSET
    options = {**dict(exciter=qt.SEXS(), governor=qt.TGOV1()), **options, "p_w": options["p_w"] * data["rated_va"]}
    net = generator(grid(data, 0.1), data, hold_s=0.4, **options)
    with pytest.raises(ValueError, match=f"G: at t = 0.4 s the load {message}"):
        qt.simulate(net, 100e-6, 0.5)


@pytest.mark.parametrize("change, message", [
    (dict(rated_va=0), "rated_va must be finite and positive"),
    (dict(rated_v=float("nan")), "rated_v must be finite and positive"),
    (dict(frequency_hz=-60), "frequency_hz must be finite and positive"),
    (dict(poles=3), "poles must be an even number"),
    (dict(xd1_pu=3.0), "xd_pu > xd1_pu >= xd2_pu > xl_pu"),
    (dict(xl_pu=0.13), "xd_pu > xd1_pu >= xd2_pu > xl_pu"),
    (dict(xq2_pu=1.7), "xq_pu >= xq2_pu > xl_pu"),
    (dict(xq1_pu=0.2, tq10_s=0.5), "xq_pu >= xq1_pu >= xq2_pu > xl_pu"),
    (dict(xq1_pu=0.5), "needs both xq1_pu and tq10_s"),
    (dict(tq10_s=0.5), "needs both xq1_pu and tq10_s"),
    (dict(xl_pu=0), "xl_pu must be finite and positive"),
    (dict(ra_pu=-0.1), "ra_pu must be finite and not negative"),
    (dict(td20_s=0), "td20_s must be finite and positive"),
    (dict(inertia_s=0), "inertia_s must be finite and positive"),
    (dict(damping_pu=-1), "damping_pu must be finite and not negative"),
    (dict(hold_s=-1), "hold_s must be finite and not negative"),
    (dict(hold_s=0.01), "hold_s must be 0 or at least 0.05 s, which is 3 cycles"),
    (dict(hold_s=0, p_w=1e6), "with hold_s=0 the generator starts without a load, so p_w must start at 0"),
    (dict(angle_deg=float("inf")), "angle_deg must be finite"),
    (dict(neutral="a"), "neutral must be the name of a node that is not a phase"),
    (dict(neutral=3), "neutral must be the name of a node that is not a phase"),
    (dict(neutral="0", x0_pu=0), "x0_pu must be finite and positive"),
    (dict(x0_pu=0.1), "x0_pu has no effect without a neutral"),
    (dict(nodes=("a", "b")), "three different nodes"),
    (dict(nodes=("a", "0", "gnd")), "three different nodes"),
    (dict(name=""), "non-empty string"),
    (dict(name="R"), "duplicate element name 'R'"),
])
def test_wrong_generators(study, change, message):
    net = qt.Circuit("x").add_resistor("R", "a", "0", 1.0)
    with pytest.raises(ValueError, match=message):
        net.add_synchronous_generator(**{**dict(name="G", nodes=ABC, frequency_hz=60), **study.GENSET, **change})
    assert net.nodes == ["a"] and len(net.elements) == 1


@pytest.mark.parametrize("control, change, message", [
    (qt.SEXS, dict(k=0), "SEXS: k must be finite and positive"),
    (qt.SEXS, dict(tb_s=-1), "SEXS: tb_s must be finite and not negative"),
    (qt.SEXS, dict(emax_pu=float("inf")), "SEXS: emax_pu must be finite"),
    (qt.SEXS, dict(emin_pu=6), "SEXS: emin_pu must be smaller than emax_pu"),
    (qt.TGOV1, dict(r_pu=0), "TGOV1: r_pu must be finite and positive"),
    (qt.TGOV1, dict(vmin_pu=1), "TGOV1: vmin_pu must be smaller than vmax_pu"),
    (qt.TGOV1, dict(t3_s=0), "TGOV1: t3_s must be positive if t2_s is"),
])
def test_wrong_controls(control, change, message):
    with pytest.raises(ValueError, match=message):
        control(**change)


def test_exciter_and_governor_have_their_own_types(study):
    for wrong in (dict(exciter=qt.TGOV1()), dict(exciter="SEXS")):
        with pytest.raises(TypeError, match="G: exciter must be one of qtransient.SEXS, .*, or None"):
            generator(qt.Circuit("x"), study.GENSET, **wrong)
    with pytest.raises(TypeError, match="G: governor must be one of qtransient.TGOV1, .*, or None"):
        generator(qt.Circuit("x"), study.GENSET, governor=qt.SEXS())


# ------------------------------------------------------------------------------ against PSCAD
@pytest.fixture(scope="module")
def against_pscad(study):
    """The script that compares the package and the archived PSCAD output with the exact solution."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        patch.syspath_prepend(str(EXAMPLES / "pscad"))
        yield importlib.import_module("compare_generator_with_pscad")


def recorded_with_pscad(case):
    with (EXAMPLES / "pscad" / "pscad_generator_summary.csv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["case"] == case]


@pytest.mark.parametrize("case", ["two_phases", "load", "swing"])
def test_pscad_approaches_the_same_solution(against_pscad, study, case):
    """PSCAD's machine and control blocks see the step before, so their error shrinks with the step."""
    quantities = [name for name, _ in study.shown(against_pscad.build(dict(against_pscad.CASES)[case])).values()]
    rows = recorded_with_pscad(case)
    assert len(rows) == 4 * len(quantities)
    for quantity in quantities:
        table = {float(row["step_us"]): row for row in rows if row["quantity"] == quantity}
        pscad, ours = ({step: float(row[f"{program}_error"]) for step, row in table.items()}
                       for program in ("pscad", "qtransient"))
        assert pscad[5.0] == pytest.approx(pscad[10.0] / 2, rel=0.13) and pscad[10.0] < pscad[50.0] / 4
        assert pscad[50.0] < 0.08 * float(table[50.0]["peak"]) and ours[50.0] < 1e-3 * float(table[50.0]["peak"])
        assert ours[5.0] < ours[50.0] / 50


def test_comparison_with_pscad(against_pscad):
    """The coarsest step of one case. The script itself compares all steps of all cases."""
    case = "two_phases"
    now = against_pscad.compare(case, dict(against_pscad.CASES)[case], (50.0,))
    recorded = [row for row in recorded_with_pscad(case) if row["step_us"] == "50"]
    assert len(now) == len(recorded) == 4
    for (*names, pscad, ours, _), row in zip(now, recorded):
        assert names == [row[key] for key in ("case", "step_us", "quantity", "unit")]
        assert (pscad, ours) == pytest.approx((float(row["pscad_error"]), float(row["qtransient_error"])), rel=1e-2)
