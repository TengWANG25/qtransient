"""Batteries and the DC side of an inverter against closed forms, phasors, differential equations and PSCAD."""

import importlib
from math import sqrt

import numpy as np
import pytest

import qtransient as qt
from test_grid_following import ABC, DATA, OHM, PEAK_A, ROOT, VA, VOLTS, grid, ramp

EXAMPLES = ROOT / "examples"
TABLE = [(0.0, 530.0), (0.1, 735.0), (0.5, 760.0), (1.0, 820.0)]
SHUNT = 1 / (0.5 + 1 / 0.05j)  # admittance of the filter capacitor with its resistor, per unit


def plant(volts=800.0, *, p=0.8, q=0.0, r_ohm=5e-3, ah=1000.0, soc=0.5, farad=10e-3, ohm=0.02 * OHM,
          henry=0.2 * OHM / 377, **options):
    """A battery, a capacitor and an inverter on a grid. The voltage of the grid rises within 20 ms."""
    net = grid(ohm, henry, size=ramp(1.0, 0.0, 0.02))
    net.add_battery("B", "plus", "0", open_circuit_v=volts, capacity_ah=ah, soc=soc, r_ohm=r_ohm, rise_s=5e-3)
    net.add_capacitor("Cdc", "plus", "0", farad)
    return net.add_grid_following_inverter("PV", ABC, **DATA, p_w=ramp(p * VA, 0.05, 0.08), q_var=q * VA,
                                           dc=("plus", "0"), **options)


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations and with the roots of the DC side."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("validate_battery")


# --------------------------------------------------------------- the battery alone
def test_constant_current():
    """The charge falls in a straight line, and every RC pair settles with its own time constant."""
    amps, ah, pairs = 300.0, 0.4, [(4e-3, 5.0), (2e-3, 50.0)]
    net = qt.Circuit("battery")
    net.add_battery("B", "p", "0", open_circuit_v=TABLE, capacity_ah=ah, soc=0.6, r_ohm=10e-3, rc=pairs, rise_s=0.0)
    net.add_current_source("I", "p", "0", amps)
    dt = 1e-3
    run = qt.simulate(net, dt, 1.5)
    t = run.t[1:] - dt / 2  # every run starts at rest, so the current grows during the first step
    soc, volts = run.signals["B.soc"][1:], run.v("p")[1:]
    np.testing.assert_allclose(run.i("B")[1:], amps)
    np.testing.assert_allclose(soc, 0.6 - amps * t / (3600 * ah), rtol=1e-12)
    assert soc[-1] < 0.3
    settled = sum(r * amps * -np.expm1(-t / (r * c)) for r, c in pairs)
    np.testing.assert_allclose(volts[2:], (np.interp(soc, *zip(*TABLE)) - 10e-3 * amps - settled)[2:], atol=2e-3)


def test_resistor_on_a_small_battery():
    """The open-circuit voltage falls with the charge, so the current decays exponentially."""
    a, b, r, load, ah = 400.0, 200.0, 0.05, 2.0, 0.05
    net = qt.Circuit("battery")
    net.add_battery("B", "p", "0", open_circuit_v=lambda soc: a + b * soc, capacity_ah=ah, soc=0.9, r_ohm=r, rise_s=0.0)
    net.add_resistor("R", "p", "0", load)
    rate, errors = b / ((r + load) * 3600 * ah), []
    for dt in (20e-3, 5e-3):
        run = qt.simulate(net, dt, 0.4)
        assert run.i("B")[1] == pytest.approx((a + b * 0.9) / (r + load))
        late = run.t > 0.099
        t, amps = run.t[late], run.i("B")[late]
        errors.append(np.abs(amps / (amps[0] * np.exp(-rate * (t - t[0]))) - 1).max())
    assert errors[0] < 1e-5 and errors[1] < 1.1 * errors[0] / 4 ** 2


def test_charging_and_the_sign_of_the_current():
    net = qt.Circuit("charger")
    net.add_voltage_source("V", "s", "0", 450.0, r_series=0.1)
    net.add_switch("S", "s", "p", closed=False)
    net.add_battery("B", "p", "0", open_circuit_v=400.0, capacity_ah=1.0, r_ohm=0.05, rise_s=0.0)
    run = qt.simulate(net, 1e-3, 0.2, events=[qt.SwitchEvent(0.1, "S", True)])
    assert run.i("B")[50] == pytest.approx(0, abs=1e-9)
    assert run.i("B")[-1] == pytest.approx(-50 / 0.151)
    assert run.signals["B.soc"][-1] == pytest.approx(0.5 + 0.1 * 50 / 0.151 / 3600, rel=1e-3)


def test_a_battery_that_runs_empty_stops_the_run():
    net = qt.Circuit("battery")
    net.add_battery("B", "p", "0", open_circuit_v=TABLE, capacity_ah=0.1, soc=0.2, r_ohm=10e-3)
    net.add_resistor("R", "p", "0", 1.0)
    with pytest.raises(ValueError, match="'B' is empty at t = 0.1"):
        qt.simulate(net, 1e-3, 1.0)

    # A control sees the state of charge and opens the switch in time
    net = qt.Circuit("battery")
    net.add_battery("B", "p", "0", open_circuit_v=TABLE, capacity_ah=0.1, soc=0.2, r_ohm=10e-3)
    net.add_switch("S", "p", "load").add_resistor("R", "load", "0", 1.0)

    def protect(now):
        if now.signal("B.soc") < 0.1:
            now.switch("S", False)

    run = qt.simulate(net, 1e-3, 1.0, control=protect)
    assert 0.09 < run.signals["B.soc"][-1] < 0.1 and run.i("B")[-1] == 0
    assert run.v("p")[-1] == pytest.approx(np.interp(run.signals["B.soc"][-1], *zip(*TABLE)))


# ------------------------------------------------------- the DC side of the inverter
def test_a_stiff_dc_source_changes_nothing():
    """With enough voltage the AC side does not see where the power comes from."""
    free = grid(0.02 * OHM, 0.2 * OHM / 377, size=ramp(1.0, 0.0, 0.02)).add_grid_following_inverter(
        "PV", ABC, **DATA, p_w=ramp(0.8 * VA, 0.05, 0.08), q_var=0.2 * VA)
    a, b = qt.simulate(plant(q=0.2), 20e-6, 0.2), qt.simulate(free, 20e-6, 0.2)
    late = a.t > 0.1  # the start differs, because the DC voltage also has to grow
    for x in ABC:
        np.testing.assert_allclose(a.i("PV." + x)[late], b.i("PV." + x)[late], atol=1e-5 * PEAK_A)
    for name in ("p", "q", "v", "hz", "id", "iq", "e"):
        np.testing.assert_allclose(a.signals["PV." + name][late], b.signals["PV." + name][late], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("p, q", [(0.9, 0.1), (-0.7, -0.3)])
def test_the_battery_gives_the_power_of_the_terminals_and_the_losses(p, q):
    r = 5e-3
    run = qt.simulate(plant(p=p, q=q, r_ohm=r), 20e-6, 0.4)
    ac, dc, volts = run.signals["PV.p"][-1], run.i("PV.dc")[-1], run.v("plus")[-1]
    coil = complex(run.signals["PV.id"][-1], run.signals["PV.iq"][-1])
    shunt = run.signals["PV.v"][-1] / VOLTS * SHUNT * PEAK_A
    losses = 1.5 * OHM * (0.005 * abs(coil) ** 2 + 0.5 * abs(shunt) ** 2)
    assert ac == pytest.approx(p * VA, rel=1e-5)
    assert volts * dc == pytest.approx(ac + losses, rel=1e-6)
    assert run.i("B")[-1] == pytest.approx(dc, rel=1e-6)
    assert volts == pytest.approx(800 - r * dc, rel=1e-9)
    assert run.signals["PV.m"][-1] == pytest.approx(run.signals["PV.e"][-1] * sqrt(2) / volts, rel=1e-9)


def test_reactive_power_gives_way_when_the_voltage_is_low():
    """The active power stays. The reactive power is what phasors allow with 98 % of the largest bridge voltage."""
    run = qt.simulate(plant(volts=700.0, q=0.3), 20e-6, 0.4)
    p, q, v = (run.signals["PV." + name][-1] for name in "pqv")
    assert p == pytest.approx(0.8 * VA, rel=1e-5) and q < 0
    assert run.signals["PV.m"][-1] == pytest.approx(0.98, abs=1e-5)
    e, v = run.signals["PV.e"][-1] / VOLTS, v / VOLTS
    assert e == pytest.approx(0.98 * run.v("plus")[-1] / sqrt(2) / VOLTS, rel=1e-5)
    bridge = complex(p, -q) / VA / v + v * SHUNT  # current of the coil
    assert abs(v + bridge * (0.005 + 0.15j)) == pytest.approx(e, rel=1e-5)
    # The other solution of this circle needs more reactive power, not less
    assert abs(v + (bridge - 0.01j) * (0.005 + 0.15j)) > e


def test_the_bridge_waits_for_the_dc_voltage():
    net = grid(0.02 * OHM, 0.2 * OHM / 377, size=ramp(1.0, 0.0, 0.02))
    net.add_battery("B", "plus", "0", open_circuit_v=760.0, capacity_ah=10, r_ohm=5e-3, rise_s=60e-3)
    net.add_grid_following_inverter("PV", ABC, **DATA, q_var=0.1 * VA, dc=("plus", "0"))
    run = qt.simulate(net, 20e-6, 0.1)
    on = np.flatnonzero(run.signals["PV.m"])[0]
    assert run.v("plus")[on] >= sqrt(2) * run.signals["PV.v"][on] > run.v("plus")[on - 1]
    assert 0.05 < run.t[on] < 0.06 and not run.i("PV.dc")[:on + 1].any()
    assert run.signals["PV.q"][-1] == pytest.approx(0.1 * VA, rel=1e-3)


def test_second_order_through_an_empty_battery_and_a_short_circuit(study):
    errors = {}
    for r in study.rows((50e-6, 20e-6)):
        errors.setdefault((r["case"], r["quantity"]), []).append(r["max_error"] / r["peak"])
    assert len(errors) == 14
    for key, (coarse, fine) in errors.items():
        assert coarse < (2e-2 if key[0] == "short circuit" else 3e-3), key
        assert fine < 1.4 * coarse / 2.5 ** 2, key


def test_a_load_of_constant_power_can_make_the_dc_side_unstable(study):
    decays, grows = study.stability_rows((20e-6,), (0.1e6, 0.7e6))
    assert decays["growth_roots"] < -30 and grows["growth_roots"] > 60  # 1/s
    for row in (decays, grows):
        assert row["growth_run"] == pytest.approx(row["growth_roots"], abs=0.2)
        assert row["hz_run"] == pytest.approx(row["hz_roots"], rel=1e-3)


@pytest.fixture(scope="module")
def against_pscad(study):
    """The script that compares the package and the archived PSCAD output with the exact solution."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        patch.syspath_prepend(str(EXAMPLES / "pscad"))
        script = importlib.import_module("compare_battery_with_pscad")
        patch.setattr(script, "STEPS_US", (50.0, 20.0))  # the script itself runs all four
        yield script


def test_pscad_has_the_same_battery_but_counts_one_step_late(against_pscad):
    data = dict(against_pscad.CASES)["discharge"]
    for _, step, quantity, _, pscad, ours, _ in against_pscad.compare("discharge", data):
        late = 1200 * float(step) * 1e-6 / (3600 * data["ah"])  # charge of one step at 1.2 kA
        if quantity == "state of charge":
            assert pscad == pytest.approx(100 * late, abs=1e-5)
        elif quantity == "DC voltage":  # it falls fastest between 10 % and 5 %, by 632 V per unit of charge
            assert pscad == pytest.approx(632 * late, rel=0.01)
        assert ours < 1e-6, (step, quantity)


def test_pscad_approaches_the_same_storage(against_pscad):
    """PSCAD's controls act one step late, so its error is proportional to the step."""
    rows = against_pscad.compare("storage", dict(against_pscad.CASES)["storage"])
    assert len(rows) == 12
    for _, step, quantity, _, pscad, ours, peak in rows:
        assert pscad < 0.08 * peak * float(step) / 50, (step, quantity)
        assert ours < 0.02 * pscad, (step, quantity)


def test_two_inverters_on_one_battery_without_ground():
    """One inverter sends power through the other one. The middle of the battery is grounded by two resistors."""
    net = grid(0.02 * OHM, 0.2 * OHM / 377, size=ramp(1.0, 0.0, 0.02))
    net.add_battery("B", "plus", "minus", open_circuit_v=800.0, capacity_ah=100, r_ohm=5e-3, rise_s=5e-3)
    net.add_resistor("Rp", "plus", "0", 1e4).add_resistor("Rm", "minus", "0", 1e4)
    net.add_capacitor("Cdc", "plus", "minus", 10e-3)
    for name, p in (("one", 0.5), ("two", -0.5)):
        net.add_grid_following_inverter(name, ABC, **DATA, p_w=ramp(p * VA, 0.05, 0.08), dc=("plus", "minus"))
    run = qt.simulate(net, 20e-6, 0.3)
    assert run.v("plus")[-1] == pytest.approx(-run.v("minus")[-1], rel=1e-6)
    assert run.signals["one.p"][-1] == pytest.approx(0.5 * VA, rel=1e-4)
    assert run.signals["two.p"][-1] == pytest.approx(-0.5 * VA, rel=1e-4)
    leak = 800 / 2e4
    assert run.i("B")[-1] == pytest.approx(run.i("one.dc")[-1] + run.i("two.dc")[-1] + leak, rel=1e-3)
    assert 0 < run.i("B")[-1] < 0.02 * run.i("one.dc")[-1]  # it covers the losses only


# ------------------------------------------------------------------- what users see
def test_results_and_summary_show_the_models_and_not_their_parts():
    net = plant(volts=TABLE)
    run = qt.simulate(net, 50e-6, 1e-3)
    assert {"B", "PV.a", "PV.b", "PV.c", "PV.dc", "Cdc"} <= set(run.currents)
    assert not [name for name in run.currents if ":" in name]
    text = net.summary()
    assert "battery, 1000 Ah, 760 V at a state of charge of 0.5" in text
    assert "at most 1.1 times the rated current, DC side plus -> 0" in text and ":" not in text.split("\n", 1)[1]


@pytest.mark.parametrize("change, message", [
    (dict(r_ohm=0), "r_ohm must be finite and positive"),
    (dict(capacity_ah=-1), "capacity_ah must be finite and positive"),
    (dict(soc=1.1), "soc must be between 0 and 1"),
    (dict(rise_s=-1), "rise_s must be finite and not negative"),
    (dict(rc=[(1e-3, 0)]), "the capacitance of an RC pair must be finite and positive"),
    (dict(rc=(1e-3, 5.0)), "rc needs pairs of a resistance and a capacitance"),
    (dict(open_circuit_v=0.0), "open_circuit_v must be finite and positive"),
    (dict(open_circuit_v=[(0, 700)]), "needs pairs of a state of charge and a voltage"),
    (dict(open_circuit_v=[(0, 700), (0, 710)]), "must rise from pair to pair"),
    (dict(open_circuit_v=[(0, 700), (50, 710)]), "within 0 and 1"),
    (dict(open_circuit_v=[(0.6, 700), (1, 710)]), "soc must be between 0.6 and 1"),
    (dict(open_circuit_v=lambda soc: float("nan")), "must give a positive number of volts"),
    (dict(minus="p"), "both terminals are on the same node"),
    (dict(name=""), "non-empty string"),
    (dict(name="R"), "duplicate element name 'R'"),
])
def test_wrong_batteries(change, message):
    data = dict(name="B", plus="p", minus="0", open_circuit_v=700.0, capacity_ah=100.0, r_ohm=0.01)
    net = qt.Circuit("x").add_resistor("R", "p", "0", 1.0)
    with pytest.raises(ValueError, match=message):
        net.add_battery(**{**data, **change})
    assert net.nodes == ["p"] and len(net.elements) == 1


def test_wrong_dc_sides():
    for dc, message in (("p", "two node names"), (("p",), "two node names"), (("p", 1), "two node names"),
                        (("p", "p"), "different nodes"), (("0", "gnd"), "different nodes")):
        with pytest.raises(ValueError, match=message):
            grid().add_grid_following_inverter("PV", ABC, **DATA, dc=dc)
    net = grid().add_grid_following_inverter("PV", ABC, **DATA, dc=("p", "0"))
    with pytest.raises(ValueError, match="no conductive path"):
        qt.simulate(net, 50e-6, 1e-3)


def test_batteries_run_with_every_solver():
    net = qt.Circuit("x").add_battery("B", "p", "0", open_circuit_v=12.0, capacity_ah=50, r_ohm=0.01)
    net.add_resistor("R", "p", "0", 1.0)
    exact, run = (qt.simulate(net, 1e-5, 1e-3, solver=solver) for solver in ("lu", "hhl"))
    assert run.max_error(exact) < 1e-9  # one unknown voltage
    with pytest.raises(ValueError, match="is a signal of 'B' already"):
        qt.simulate(net, 1e-5, 1e-4, control=lambda now: now.record("B.soc", 1.0))
