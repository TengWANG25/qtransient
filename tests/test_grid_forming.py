"""Grid-forming inverters against phasors, closed forms, differential equations, eigenvalues and PSCAD."""

import csv
import importlib
import warnings
from math import atan2, degrees, hypot, pi, sqrt

import numpy as np
import pytest

import qtransient as qt
from test_grid_following import ABC, DATA, HZ, OHM, PEAK_A, ROOT, VA, VOLTS, grid, ramp

QUICK = dict(voltage_loop_s=0.03, start_s=0.0, rise_s=0.02)  # the voltage settles soon after the start
Z = 0.005 + 0.15j  # the filter at the rated frequency, per unit
SHUNT = 1 / (0.5 + 1 / 0.05j)  # admittance of the filter capacitor with its resistor, per unit
# The controls take the current of the capacitors at rated frequency. Within 1 Hz of it the errors stay below these.
NEAR_P, NEAR_Q = 5e-5, 1e-3


def island(p=0.5, q=0.0, *, name="G", net=None, **options):
    """An inverter with a load that takes this power at rated voltage, per unit."""
    net = net or qt.Circuit("island")
    s = complex(p, q)
    if s:
        load = (1 / s.conjugate()) * OHM  # resistance and reactance in series
        for x in ABC:
            net.add_resistor(f"R{x}", x, f"r{x}" if q else "0", load.real)
            if q:
                net.add_inductor(f"X{x}", f"r{x}", "0", load.imag / (2 * pi * HZ))
    return net.add_grid_forming_inverter(name, ABC, **{**DATA, **QUICK, **options})


def current(run, name="G"):
    """Magnitude of the current of the bridge, per unit."""
    return np.hypot(run.signals[f"{name}.id"], run.signals[f"{name}.iq"]) / PEAK_A


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations and with eigenvalues."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("validate_grid_forming")


# ------------------------------------------------------------------- steady states
def test_an_island_follows_the_droops():
    """Frequency and voltage obey the droops, and the bridge gives what phasors ask for."""
    order = dict(p_w=0.3 * VA, q_var=0.1 * VA, p_droop_pu=0.02, q_droop_pu=0.04)
    run = qt.simulate(island(0.6, 0.3, **order), 100e-6, 0.8)
    p, q, v, hz, i_d, i_q, e = (run.signals["G." + name][-1] for name in ("p", "q", "v", "hz", "id", "iq", "e"))
    assert hz / HZ == pytest.approx(1 + 0.02 * (0.3 - p / VA), abs=0.02 * NEAR_P)
    assert v / VOLTS == pytest.approx(1 - 0.04 * (q / VA - 0.1), abs=0.04 * NEAR_Q)
    load, v = 1 / complex(0.6, -0.3), v / VOLTS
    power = v ** 2 / complex(load.real, -load.imag * hz / HZ)  # the reactance falls with the frequency
    assert complex(p, q) / VA == pytest.approx(power, abs=5e-5)
    # The current of the bridge is that of the load and that of the capacitor with its resistor
    bridge = power.conjugate() / v + v / (0.5 + 1 / (0.05j * hz / HZ))
    behind = v + bridge * complex(Z.real, Z.imag * hz / HZ)
    assert e / VOLTS == pytest.approx(abs(behind), abs=1e-5)
    turn = behind.conjugate() / abs(behind)
    assert complex(i_d, i_q) / PEAK_A == pytest.approx(bridge * turn, abs=5e-5)


@pytest.mark.parametrize("hz, order", [(60.0, 0.7), (59.9, 0.2), (60.0, -0.5)])
def test_on_a_grid_the_droop_sets_the_power(hz, order):
    """The frequency is that of the grid, so its deviation shifts the power along the droop."""
    net = grid(0.02 * OHM, 0.2 * OHM / 377, hz=hz)
    net.add_grid_forming_inverter("G", ABC, **DATA, p_w=ramp(order * VA, 0.06, 0.1), p_droop_pu=0.02,
                                  voltage_loop_s=0.03)
    run = qt.simulate(net, 100e-6, 0.8)
    p, q, v = (run.signals["G." + name][-1] for name in "pqv")
    assert run.signals["G.hz"][-1] == pytest.approx(hz, abs=2e-4)
    assert p / VA == pytest.approx(order + (1 - hz / HZ) / 0.02, abs=2e-3)
    assert v / VOLTS == pytest.approx(1 - 0.05 * q / VA, abs=1e-4)


# ------------------------------------------------------------------- the start
def test_joins_the_voltage_that_it_finds():
    """On a live grid the bridge takes over magnitude, angle and frequency, so hardly any current flows."""
    net = qt.Circuit("live grid")
    for phase, angle in zip(ABC, (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(0.97 * VOLTS * sqrt(2 / 3), 59.8, 130 + angle),
                               r_series=0.02 * OHM)
        net.add_inductor(f"L{phase}", f"s{phase}", phase, 0.1 * OHM / 377)
    net.add_grid_forming_inverter("G", ABC, **DATA, start_s=0.05)
    run = qt.simulate(net, 50e-6, 0.06)
    before, start = run.t < 0.05 - 1e-9, round(0.05 / 50e-6) + 1
    for name in ("id", "iq", "e", "delta"):
        np.testing.assert_array_equal(run.signals["G." + name][before], 0)
    np.testing.assert_allclose(run.signals["G.hz"][before], HZ)
    angle = 130 - 360 * 0.2 * run.t[start]  # of the grid, in the frame that turns with 60 Hz
    assert run.signals["G.delta"][start] == pytest.approx(angle, abs=0.2)
    assert run.signals["G.e"][start] == pytest.approx(run.signals["G.v"][start], rel=1e-3)
    assert current(run)[run.t < 0.055].max() < 0.02
    # Until the start the capacitors are the only load of the grid
    q = run.signals["G.q"][before][-1] / VA
    assert q == pytest.approx(-SHUNT.conjugate().imag * (run.signals["G.v"][before][-1] / VOLTS) ** 2, rel=0.01)


def test_builds_up_a_voltage_of_its_own():
    """Without any voltage the bridge starts at the angle that the user gives."""
    run = qt.simulate(island(0.4, start_s=0.03, rise_s=0.04, angle_deg=-90.0, voltage_loop_s=0.17), 50e-6, 0.08)
    e, t = run.signals["G.e"] / VOLTS, run.t
    np.testing.assert_allclose(e[t < 0.03 + 1e-9], 0, atol=1e-12)
    rising = (t > 0.031) & (t < 0.0699)
    np.testing.assert_allclose(e[rising], (t[rising] - 0.03) / 0.04, atol=1e-3)
    assert run.signals["G.v"][-1] / VOLTS == pytest.approx(1, abs=0.02)
    # Phase a starts at this angle and is behind the source by the drop across the filter only
    delta, lag = run.signals["G.delta"], degrees(atan2(0.4 * Z.imag, 1))
    assert delta[round(0.03 / 50e-6) + 1] == pytest.approx(-90, abs=1e-3)
    vector = 2 / 3 * sum(run.v(x)[-1] * np.exp(2j * pi / 3 * k) for k, x in enumerate(ABC))
    angle = degrees(np.angle(vector * np.exp(-1j * (2 * pi * HZ * t[-1] - pi / 2))))
    assert angle == pytest.approx(delta[-1] - lag, abs=0.3)
    at_once = qt.simulate(island(0.4, rise_s=0.0), 50e-6, 0.03)
    np.testing.assert_allclose(at_once.signals["G.v"][at_once.t > 5e-3] / VOLTS, 1, atol=0.01)


# ------------------------------------------------------------------- differential equations
def test_second_order_against_the_equations(study):
    rows = study.rows((100e-6, 50e-6))
    errors = {}
    for r in rows:
        errors.setdefault((r["case"], r["quantity"]), []).append(r["max_error"] / r["peak"])
    assert len(errors) == 18
    for key, (coarse, fine) in errors.items():
        inrush = "battery" in key[0] and key[1] in ("battery current", "DC voltage")  # of the empty DC capacitor
        assert fine < (0.01 if key[0] == "island with a short circuit" or inrush else 1e-3), key
        assert fine < 0.45 * coarse, key


def test_recorded_results(study):
    """The recorded errors are small and shrink with the square of the step."""
    with open(ROOT / "benchmarks" / "grid_forming.csv", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["case"] for row in rows} == set(study.CASES) and len(rows) == 4 * 18
    for key in {(row["case"], row["quantity"]) for row in rows}:
        errors = {float(row["dt_s"]): float(row["max_error"]) for row in rows if (row["case"], row["quantity"]) == key}
        assert errors[5e-6] < errors[50e-6] / 10 ** 1.7, key


def test_a_fast_power_measurement_is_unstable_on_a_strong_grid(study):
    grows, decays = study.stability_rows((50e-6,), (2e-3, 10e-3))
    assert grows["growth_eigenvalue"] > 10 and decays["growth_eigenvalue"] < -10  # 1/s
    for row in (grows, decays):
        assert row["growth_run"] == pytest.approx(row["growth_eigenvalue"], abs=0.3)
        assert row["hz_run"] == pytest.approx(row["hz_eigenvalue"], abs=0.1)


# ------------------------------------------------------------------- PSCAD
@pytest.fixture(scope="module")
def against_pscad(study):
    """The script that compares the package and the archived PSCAD output with the exact solution."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        patch.syspath_prepend(str(ROOT / "examples" / "pscad"))
        module = importlib.import_module("compare_grid_forming_with_pscad")
        yield lambda name: module.compare(name, dict(module.CASES)[name], (50, 20))


def test_pscad_approaches_the_same_solution(against_pscad):
    """In the island PSCAD's error is proportional to the step."""
    rows, *_ = against_pscad("island")
    assert len(rows) == 6
    for _, step, quantity, _, pscad, ours, peak in rows:
        assert pscad < 1.2e-3 * peak * float(step) / 50, (step, quantity)
        assert ours < 0.15 * pscad, (step, quantity)


def test_the_delay_explains_the_error_of_pscad(against_pscad):
    """At the current limit PSCAD is furthest off. A copy of the controls that is just as late makes the same error."""
    rows, delay, _ = against_pscad("sag")
    assert all(ours < 0.01 * pscad for *_, pscad, ours, _ in rows)
    assert [row[0] for row in delay] == ["50", "20"]
    for _, pscad, copy, apart in delay:
        assert pscad > 150 and copy == pytest.approx(pscad, rel=0.01) and apart < 0.02 * pscad


def test_pscad_shows_the_instability_on_a_strong_grid(against_pscad):
    *_, growth = against_pscad("fast_filter")
    for step, eigenvalue, exact, pscad, ours, *_ in growth:
        assert exact == pytest.approx(eigenvalue, abs=0.6) and ours == pytest.approx(exact, abs=0.01)
        assert exact - 0.012 * float(step) < pscad < exact


# ------------------------------------------------------------------- the limits
def test_current_limit_in_a_short_circuit():
    """The current keeps its limit at every instant, and the filter seems to have grown but keeps its angle."""
    net = island(0.5, current_limit_pu=1.5)
    for x in ABC:
        net.add_switch(f"F{x}", x, "0", on_ohm=0.05 * OHM, closed=False)
    changes = [qt.SwitchEvent(at, f"F{x}", closed) for at, closed in ((0.1, True), (0.4, False)) for x in ABC]
    run = qt.simulate(net, 50e-6, 0.7, events=changes)
    size, t = current(run), run.t
    assert size.max() < 1.5 * (1 + 1e-6)
    during = (t > 0.15) & (t < 0.4)
    np.testing.assert_allclose(size[during], 1.5, rtol=1e-4)
    k = round(0.399 / 50e-6)
    i = complex(run.signals["G.id"][k], run.signals["G.iq"][k]) / PEAK_A
    v = i / (1 / 0.05 + 0.5 + SHUNT)
    assert run.signals["G.v"][k] / VOLTS == pytest.approx(abs(v), rel=1e-3)
    # The source is on the real axis. The rest of its voltage falls across the filter, which has grown to this multiple
    grown = -v.imag / (Z * i).imag
    source = (v + grown * Z * i).real
    assert grown > 4
    # The control of the voltage sees what the filter alone would leave at the terminals, so it does not wind up
    assert abs(source - Z * i) == pytest.approx(1, abs=1e-3)
    assert run.signals["G.v"][t > 0.41].max() / VOLTS < source
    assert run.signals["G.v"][-1] / VOLTS == pytest.approx(1, abs=1e-4)


def test_overload_lowers_the_voltage():
    """A load that asks for twice the rated current gets 1.2 times this current."""
    run = qt.simulate(island(2.0), 50e-6, 0.5)
    i = complex(run.signals["G.id"][-1], run.signals["G.iq"][-1]) / PEAK_A
    assert abs(i) == pytest.approx(1.2, rel=1e-5)
    assert run.signals["G.v"][-1] / VOLTS == pytest.approx(1.2 / abs(2.0 + SHUNT), rel=1e-4)


def test_the_dc_side_gives_the_power_and_limits_the_voltage():
    """With enough voltage the DC side only has to give the power. With too little the bridge gives all it can."""
    def plant(volts):
        net = island(0.8, dc=("plus", "0"), start_s=0.05)
        net.add_battery("B", "plus", "0", open_circuit_v=volts, capacity_ah=1e3, r_ohm=5e-3, rise_s=5e-3)
        return qt.simulate(net.add_capacitor("Cdc", "plus", "0", 10e-3), 50e-6, 0.5)

    free, enough, low = qt.simulate(island(0.8, start_s=0.05), 50e-6, 0.5), plant(800.0), plant(682.0)
    late = free.t > 0.1
    np.testing.assert_allclose(enough.v("a")[late], free.v("a")[late], atol=1e-3)
    dc, p = enough.v("plus")[-1], enough.signals["G.p"][-1]
    shunt = enough.signals["G.v"][-1] / VOLTS * PEAK_A / (0.5 + 1 / (0.05j * enough.signals["G.hz"][-1] / HZ))
    coil = complex(enough.signals["G.id"][-1], enough.signals["G.iq"][-1])
    losses = 1.5 * OHM * (0.005 * abs(coil) ** 2 + 0.5 * abs(shunt) ** 2)
    assert dc * enough.i("G.dc")[-1] == pytest.approx(p + losses, rel=1e-6)
    assert enough.signals["G.m"][-1] == pytest.approx(enough.signals["G.e"][-1] * sqrt(2) / dc, rel=1e-9)
    # The low voltage reaches the peak of 480 V at the start, but not with the load
    dc, e, v = low.v("plus")[-1], low.signals["G.e"][-1], low.signals["G.v"][-1]
    assert low.signals["G.m"][-1] == pytest.approx(1, abs=1e-12)
    assert e == pytest.approx(dc / sqrt(2), rel=1e-9) and v < enough.signals["G.v"][-1] - 3
    assert v == pytest.approx(e / abs(1 + Z * (0.8 + SHUNT)), rel=1e-4)


def test_the_bridge_waits_for_the_dc_voltage():
    net = island(0.3, dc=("plus", "0"), voltage_loop_s=0.17)
    net.add_battery("B", "plus", "0", open_circuit_v=760.0, capacity_ah=10, r_ohm=5e-3, rise_s=60e-3)
    run = qt.simulate(net, 50e-6, 0.12)
    on = np.flatnonzero(run.signals["G.m"])[0] - 1
    assert run.v("plus")[on] >= sqrt(2) * VOLTS > run.v("plus")[on - 1]
    assert run.signals["G.v"][-1] / VOLTS == pytest.approx(1, abs=0.03)


# ------------------------------------------------------------------- together with others
def test_inverters_share_a_load_by_their_droop():
    """Equal droops in per unit share the load in proportion to the ratings, also behind different impedances."""
    net = qt.Circuit("two inverters")
    for x in ABC:
        net.add_resistor(f"R{x}", x, "0", OHM / 0.9)
        for name, reactance in (("one", 0.05), ("two", 0.15)):
            net.add_inductor(f"{name}{x}", x, f"{name} {x}", reactance * OHM / 377)
    for name, size in (("one", 1.0), ("two", 0.5)):
        net.add_grid_forming_inverter(name, [f"{name} {x}" for x in ABC], **{**DATA, "rated_va": size * VA}, **QUICK,
                                      p_droop_pu=0.03)
    run = qt.simulate(net, 100e-6, 1.0)
    one, two = (run.signals[f"{name}.p"][-1] for name in ("one", "two"))
    assert one / two == pytest.approx(2, rel=1e-3)
    assert run.signals["one.hz"][-1] == pytest.approx(run.signals["two.hz"][-1], abs=1e-4)
    assert run.signals["one.hz"][-1] == pytest.approx(HZ * (1 - 0.03 * one / VA), abs=HZ * 0.03 * NEAR_P)


def test_two_halves_make_one():
    whole, halves = island(0.8, 0.2), island(0.8, 0.2, name="one", rated_va=VA / 2)
    island(0, name="two", net=halves, rated_va=VA / 2)
    whole, halves = (qt.simulate(net, 50e-6, 0.1) for net in (whole, halves))
    np.testing.assert_allclose(halves.v("a"), whole.v("a"), atol=1e-6)
    np.testing.assert_allclose(halves.i("one.b") + halves.i("two.b"), whole.i("G.b"), atol=1e-5)


def test_a_solar_inverter_follows_the_grid_that_it_forms():
    """The island needs less power from the battery when the sun shines, and the frequency rises."""
    net = island(0.7, p_droop_pu=0.02)
    net.add_grid_following_inverter("PV", ABC, **{**DATA, "rated_va": 0.6 * VA}, p_w=ramp(0.5 * VA, 0.1, 0.15))
    run = qt.simulate(net, 100e-6, 0.6)
    assert run.signals["PV.p"][-1] == pytest.approx(0.5 * VA, rel=1e-4)
    p = run.signals["G.p"][-1]
    assert p + run.signals["PV.p"][-1] == pytest.approx(0.7 * VA * (run.signals["G.v"][-1] / VOLTS) ** 2, rel=1e-5)
    assert run.signals["PV.hz"][-1] == pytest.approx(HZ * (1 - 0.02 * p / VA), abs=1e-3)


def test_a_slow_power_measurement_acts_like_inertia():
    """After a step of the load the frequency falls like that of a machine with H = T / (2 droop)."""
    droop, seconds, on = 0.05, 0.05, 0.5
    net = island(0.4, p_droop_pu=droop, p_filter_s=seconds, p_w=0.4 * VA)
    for x in ABC:
        net.add_switch(f"S{x}", x, f"s{x}", closed=False).add_resistor(f"M{x}", f"s{x}", "0", OHM / 0.3)
    run = qt.simulate(net, 100e-6, 0.8, events=[qt.SwitchEvent(on, f"S{x}", True) for x in ABC])
    hz, p, inertia = run.signals["G.hz"], run.signals["G.p"] / VA, seconds / (2 * droop)
    before, after = round(on / 100e-6), round((on + 2e-3) / 100e-6)
    assert hz[before] == pytest.approx(HZ, abs=2e-3)
    # The swing equation of a machine whose governor and damping together have this droop
    f, expected = hz[after] / HZ, []
    for power in p[after:]:
        expected.append(f)
        f += 100e-6 * (0.4 - power - (f - 1) / droop) / (2 * inertia)
    np.testing.assert_allclose(hz[after:] / HZ, expected, atol=2e-5)
    slope = (hz[after + 50] - hz[after]) / 5e-3
    assert slope == pytest.approx(-(p[after] - 0.4) * HZ / (2 * inertia), rel=0.1)


# ------------------------------------------------------------------- what users do
def test_a_control_moves_the_set_points():
    """now.set acts like a function of time that changes there, also down to no voltage at all."""
    changes = {2000: ("p_w", 0.5 * VA), 3000: ("v_pu", 0.95), 4000: ("q_var", 0.2 * VA), 6000: ("v_pu", 0.0)}

    def control(now):
        if now.step in changes:
            name, value = changes[now.step]
            now.set("G." + name, value)

    run = qt.simulate(island(0.4, 0.1), 100e-6, 1.0, control=control)
    hz, v, q = (run.signals["G." + name] for name in ("hz", "v", "q"))
    assert hz[3000] - hz[1999] == pytest.approx(HZ * 0.01 * 0.5, abs=1e-3)
    assert v[4000] / VOLTS == pytest.approx(0.95 - 0.05 * q[4000] / VA, abs=1e-3)  # after three time constants
    assert v[6000] / VOLTS == pytest.approx(0.95 - 0.05 * (q[6000] / VA - 0.2), abs=1e-4)
    assert v[-1] / VOLTS < 0.02
    again = qt.simulate(island(0.4, 0.1), 100e-6, 0.01)
    np.testing.assert_array_equal(again.v("a"), run.v("a")[:101])
    for name in ("hz", "x"):
        with pytest.raises(KeyError, match="G"):
            qt.simulate(island(), 1e-4, 1e-3, control=lambda now, name=name: now.set("G." + name, 1.0))


def test_unbalanced_faults_without_a_ground():
    """An island without a ground keeps running while one phase touches it."""
    net = island(0)
    for x, y in ("ab", "bc", "ca"):
        net.add_resistor(f"R{x}", x, y, 3 * OHM / 0.6)
    net.add_switch("F", "a", "0", closed=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = qt.simulate(net, 50e-6, 0.4, events=[qt.SwitchEvent(0.3, "F", True)])
    before, after = ((run.t > end - 1 / 60 - 1e-9) & (run.t < end) for end in (0.3, 0.4))
    rms = lambda x, part: sqrt((x[part] ** 2).mean())
    assert rms(run.v("b"), before) == pytest.approx(VOLTS / sqrt(3), rel=0.02)
    assert rms(run.v("b"), after) == pytest.approx(VOLTS, rel=0.02)
    assert rms(run.vdiff("b", "c"), after) == pytest.approx(rms(run.vdiff("b", "c"), before), rel=0.01)
    assert np.abs(run.i("F")).max() < 1  # A, through the resistor at the star point


def test_names_and_summary():
    net = island(0.5, damping_pu=0.0)
    text = net.summary()
    assert "G G        a,b,c  grid-forming inverter, 1 MVA, 480 V, 60 Hz, droop 1 %, at most 1.2 times" in text
    assert "G:" not in text and "4 elements" in text
    first, second = (qt.simulate(net, 50e-6, 0.03) for _ in range(2))
    for x in ABC:
        np.testing.assert_array_equal(first.i(f"G.{x}"), second.i(f"G.{x}"))
        np.testing.assert_allclose(first.i(f"G.{x}"), first.i(f"R{x}"), atol=1e-2)
    assert set(first.signals) == {f"G.{name}" for name in ("p", "q", "v", "hz", "delta", "id", "iq", "e")}
    assert not [name for name in first.currents if ":" in name]
    assert first.residual.max() < 1e-9
    with pytest.raises(ValueError, match="duplicate"):
        net.add_grid_forming_inverter("G", ABC, **DATA)
    with pytest.raises(ValueError, match="duplicate"):
        net.add_resistor("G.a", "a", "0", 1.0)


@pytest.mark.parametrize("change, message", [
    (dict(nodes="abc"), "three node names"), (dict(nodes=["a", "b"]), "three node names"),
    (dict(nodes=["a", "b", "b"]), "must differ"), (dict(nodes=["a", "b", "gnd"]), "ground"),
    (dict(name=""), "non-empty"), (dict(name="La"), "duplicate"),
    (dict(rated_va=0.0), "rated_va must be finite and positive"), (dict(rated_v=float("nan")), "rated_v"),
    (dict(frequency_hz=-60), "frequency_hz"), (dict(filter_x_pu=0), "filter_x_pu"),
    (dict(filter_r_pu=-1), "filter_r_pu must be finite and not negative"), (dict(capacitor_pu=0), "capacitor_pu"),
    (dict(damping_pu=-0.1), "damping_pu"), (dict(p_droop_pu=-0.01), "p_droop_pu"), (dict(q_droop_pu=-1), "q_droop_pu"),
    (dict(p_filter_s=0), "p_filter_s"), (dict(q_filter_s=0), "q_filter_s"),
    (dict(voltage_filter_s=0), "voltage_filter_s"), (dict(voltage_loop_s=0), "voltage_loop_s"),
    (dict(current_limit_pu=0), "current_limit_pu"), (dict(current_loop_s=0), "current_loop_s"),
    (dict(start_s=-1), "start_s"), (dict(rise_s=-1), "rise_s"), (dict(angle_deg=float("inf")), "angle_deg"),
    (dict(dc="p"), "two node names"), (dict(dc=("p", "p")), "different nodes"), (dict(dc=("0", "gnd")), "different")])
def test_rejects_wrong_data(change, message):
    net = grid(henry=1e-4)
    before = net.summary()
    with pytest.raises(ValueError, match=message):
        net.add_grid_forming_inverter(**{**dict(name="G", nodes=ABC, **DATA), **change})
    assert net.summary() == before
    with pytest.raises(TypeError, match="waveform"):
        net.add_grid_forming_inverter("G", ABC, **DATA, p_w="full")


def test_every_linear_solver():
    """The nodal matrix stays the same, so quantum solvers can run it too. With refinement HHL agrees with LU."""
    net = island(0.8, rise_s=5e-3)
    exact = qt.simulate(net, 50e-6, 5e-3, solver=qt.LUSolver())
    assert exact.max_error(qt.simulate(net, 50e-6, 5e-3)) < 0.5
    with pytest.raises(ValueError, match="accuracy needs the fixed linear network"):
        qt.simulate(net, 1e-5, 1e-4, accuracy=qt.VoltageTolerance("a", 0.1))
    pytest.importorskip("qiskit")
    run = qt.simulate(net, 50e-6, 5e-3, solver=qt.HHLSolver(clock_qubits=8, refine_iters=2))
    assert run.max_error(exact) < 1e-3
    assert run.solver["quantum_calls"] > 300


def test_the_example_of_the_data_center():
    """After the grid has failed the battery supplies the loads alone, at the frequency of the droop."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        example = importlib.import_module("data_center_island")
        patch.setattr(example, "END", 0.7)
        patch.setattr(example, "DT", 100e-6)
        run = example.simulate(True)
    assert 4e-3 < example.alone(run) - example.FAULT < 15e-3
    volts = run.signals["BESS.v"] / example.LOW
    assert (volts[run.t > example.FAULT] < 0.9).sum() * 100e-6 < 30e-3
    assert volts[-1] == pytest.approx(1, abs=0.02)
    p = run.signals["BESS.p"][-1]
    assert run.signals["BESS.hz"][-1] == pytest.approx(60 * (1 - 0.01 * p / 2e6), abs=0.02)
    assert hypot(run.signals["BESS.id"][-1], run.signals["BESS.iq"][-1]) < 2 * 1.2 * PEAK_A
