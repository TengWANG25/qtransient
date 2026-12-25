"""Grid-following inverters against phasors, closed forms, differential equations, eigenvalues and PSCAD."""

import importlib
from math import pi, radians, sqrt
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
ABC = ("a", "b", "c")
VA, VOLTS, HZ = 1e6, 480.0, 60.0
PEAK_V, PEAK_A = VOLTS * sqrt(2 / 3), VA / VOLTS * sqrt(2 / 3)
OHM = VOLTS ** 2 / VA
DATA = dict(rated_va=VA, rated_v=VOLTS, frequency_hz=HZ)


def grid(ohm=0.0, henry=0.0, *, size=lambda t: 1.0, hz=HZ, net=None):
    """Three sources, with a coil each if they have an inductance, on the nodes a, b and c."""
    net = net or qt.Circuit("grid")
    for phase, angle in zip(ABC, (0, -120, 120)):
        def volts(t, angle=radians(angle)):
            return PEAK_V * size(t) * np.cos(2 * pi * hz * t + angle)
        net.add_voltage_source(f"V{phase}", f"s{phase}" if henry else phase, "0", volts, r_series=ohm or None)
        if henry:
            net.add_inductor(f"L{phase}", f"s{phase}", phase, henry)
    return net


def ramp(level, start, end):
    return lambda t: level * float(np.interp(t, (start, end), (0, 1)))


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations and with eigenvalues."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("validate_grid_following")


@pytest.mark.parametrize("p, q", [(0.9, 0.3), (0.5, -0.4), (-0.6, 0.0)])
def test_steady_state_is_the_power_flow(p, q):
    """The terminals carry the set-points, and their voltage is the one that phasors give."""
    ohm, henry = 0.02 * OHM, 0.2 * OHM / (2 * pi * HZ)
    net = grid(ohm, henry).add_grid_following_inverter("PV", ABC, **DATA, p_w=ramp(p * VA, 0.02, 0.05), q_var=q * VA)
    run = qt.simulate(net, 50e-6, 0.5)
    signals = {name: run.signals["PV." + name][-1] for name in ("p", "q", "v", "hz", "id", "iq", "e")}
    # S = V conj((V - E) / Z) gives |V|^2 - V conj(E) = S conj(Z), one equation for V with E = 1
    s, z = complex(p, q), 0.02 + 0.2j
    drop = s * z.conjugate()
    square = max(np.roots([1, -(1 + 2 * drop.real), abs(drop) ** 2]).real)
    v = square - drop
    assert abs(v) == pytest.approx(sqrt(square))
    assert signals["p"] == pytest.approx(p * VA, abs=2e-5 * VA)
    assert signals["q"] == pytest.approx(q * VA, abs=2e-5 * VA)
    assert signals["v"] == pytest.approx(abs(v) * VOLTS, rel=1e-5)
    assert signals["hz"] == pytest.approx(HZ, abs=1e-4)
    # The current of the bridge is that of the terminals and that of the capacitor with its resistor
    bridge = s.conjugate() / abs(v) + abs(v) / (0.5 + 1 / 0.05j)
    assert complex(signals["id"], signals["iq"]) == pytest.approx(bridge * PEAK_A, abs=1e-4 * PEAK_A)
    assert signals["e"] == pytest.approx(abs(abs(v) + bridge * (0.005 + 0.15j)) * VOLTS, rel=1e-5)
    # and the phasor of the current out of the terminals fits to that of the source
    turned = np.exp(-2j * pi * HZ * run.t[-1])
    current = 2 / 3 * sum(run.i("PV." + x)[-1] * np.exp(2j * pi / 3 * k) for k, x in enumerate(ABC)) * turned
    assert current == pytest.approx((v - 1) / z * PEAK_A, abs=2e-4 * PEAK_A)


@pytest.mark.parametrize("dt", [100e-6, 20e-6])
def test_current_follows_like_a_first_order_lag(dt):
    """On ideal sources the voltage never changes, so every sample has a closed form."""
    lag, on = 1.5e-3, 0.05
    net = grid().add_grid_following_inverter("PV", ABC, **DATA, p_w=qt.step(0.8 * VA, on), current_loop_s=lag,
                                             filter_x_pu=0.2, filter_r_pu=0.01)
    run = qt.simulate(net, dt, 0.06)
    after = run.t > on - dt / 2
    grown = -np.expm1(-(run.t[after] - on) / lag)
    still = 1 / (0.5 + 1 / 0.05j)  # the current of the capacitor
    np.testing.assert_allclose(run.signals["PV.id"][after], (0.8 * grown + still.real) * PEAK_A, atol=1e-6 * PEAK_A)
    np.testing.assert_allclose(run.signals["PV.iq"][after], still.imag * PEAK_A, atol=1e-6 * PEAK_A)
    # The bridge drives this current through its inductor
    i = 0.8 * grown + still
    slope = 0.8 * (1 - grown) / lag / (2 * pi * HZ)
    volts = np.abs(1 + i * (0.01 + 0.2j) + 0.2 * slope) * VOLTS
    np.testing.assert_allclose(run.signals["PV.e"][after], volts, rtol=1e-6)


def test_second_order_through_sags_and_jumps(study):
    rows = study.sag_rows((50e-6, 20e-6))
    errors = {}
    for r in rows:
        errors.setdefault((r["case"], r["quantity"]), []).append(r["max_error"] / r["peak"])
    assert len(errors) == 8
    for key, (coarse, fine) in errors.items():
        assert coarse < (2.5e-3 if key[1] in ("voltage", "bridge voltage") else 1e-3), key
        assert fine < 1.3 * coarse / 2.5 ** 2, key


def test_oscillation_on_a_weak_grid(study):
    """A growth rate between those of eigenvalues that differ in their sign."""
    grows, decays = study.stability_rows((20e-6,), (1.7, 1.8))
    assert grows["growth_eigenvalue"] > 10 and decays["growth_eigenvalue"] < -10  # 1/s
    for row in (grows, decays):
        assert row["growth_run"] == pytest.approx(row["growth_eigenvalue"], abs=0.5)
        assert row["hz_run"] == pytest.approx(row["hz_eigenvalue"], rel=1e-3)


@pytest.fixture(scope="module")
def against_pscad(study):
    """The script that compares the package and the archived PSCAD output with the exact solution."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        patch.syspath_prepend(str(ROOT / "examples" / "pscad"))
        yield importlib.import_module("compare_grid_following_with_pscad")


@pytest.mark.parametrize("case", ["sag", "one_phase"])
def test_pscad_approaches_the_same_solution(against_pscad, case):
    """PSCAD's controls act one step late, so its error is proportional to the step."""
    rows, _ = against_pscad.compare(case, dict(against_pscad.CASES)[case])
    assert len(rows) == 12
    for _, step, quantity, _, pscad, ours, peak in rows:
        assert pscad < 0.045 * peak * float(step) / 50, (step, quantity)
        assert ours < 0.1 * pscad, (step, quantity)


def test_delay_in_pscad_hides_an_instability(against_pscad):
    """The oscillation on the weak grid dies out in PSCAD, but not at the rate for a step of zero."""
    _, growth = against_pscad.compare("weak_grid", dict(against_pscad.CASES)["weak_grid"])
    assert [row[0] for row in growth] == ["50", "20", "10", "5"]
    for _, eigenvalue, exact, pscad, ours, *_ in growth:
        assert pscad < -10 < 0 < eigenvalue
        assert ours == pytest.approx(exact, abs=1.2) and exact == pytest.approx(eigenvalue, abs=0.5)
    _, eigenvalue, _, pscad, ours, hz, _, pscad_hz, _ = against_pscad.without_step(growth)
    assert pscad == pytest.approx(eigenvalue, abs=1) and pscad_hz == pytest.approx(hz, abs=1)


@pytest.mark.parametrize("priority", ["q", "p"])
def test_current_limit_and_its_priority(priority):
    """At 40 % voltage both set-points ask for more than the limit allows."""
    sag = lambda t: float(np.interp(t, (0.1, 0.105), (1, 0.4)))
    net = grid(size=sag).add_grid_following_inverter("PV", ABC, **DATA, p_w=0.8 * VA, q_var=0.3 * VA,
                                                    current_limit_pu=1.2, priority=priority)
    run = qt.simulate(net, 50e-6, 0.3)
    i = complex(run.signals["PV.id"][-1], run.signals["PV.iq"][-1]) / PEAK_A
    assert abs(i) == pytest.approx(1.2, rel=1e-5)
    assert np.abs(run.signals["PV.id"] + 1j * run.signals["PV.iq"]).max() < 1.2 * PEAK_A * (1 + 1e-4)
    capacitor = 0.4 / (0.5 + 1 / 0.05j)
    if priority == "q":
        assert i.imag == pytest.approx(-0.3 / 0.4 + capacitor.imag, rel=1e-4) and i.real > 0
    else:
        assert i == pytest.approx(1.2, abs=1e-4)  # 0.8 / 0.4 = 2 alone exceeds the limit


def test_loop_finds_the_frequency_of_the_grid():
    net = grid(0.01 * OHM, 0.1 * OHM / 377, hz=59.0)
    net.add_grid_following_inverter("PV", ABC, **DATA, p_w=0.7 * VA, q_var=0.2 * VA)
    run = qt.simulate(net, 50e-6, 0.5)
    assert run.signals["PV.hz"][-1] == pytest.approx(59.0, abs=1e-4)
    # The reference for the capacitor is made for 60 Hz, which leaves 1/60 of its 5 %
    assert run.signals["PV.p"][-1] == pytest.approx(0.7 * VA, abs=1e-3 * VA)
    assert run.signals["PV.q"][-1] == pytest.approx(0.2 * VA, abs=1.2e-3 * VA)


def test_no_voltage_and_back():
    """A short circuit at the terminals leaves nothing to follow. The current stays at the limit."""
    size = lambda t: float(np.interp(t, (0.1, 0.101, 0.2, 0.201), (1, 0, 0, 1)))
    net = grid(size=size).add_grid_following_inverter("PV", ABC, **DATA, p_w=0.8 * VA)
    run = qt.simulate(net, 50e-6, 0.5)
    dark = (run.t > 0.15) & (run.t < 0.19)
    np.testing.assert_allclose(np.hypot(run.signals["PV.id"], run.signals["PV.iq"])[dark], 1.1 * PEAK_A, rtol=1e-6)
    np.testing.assert_allclose(run.signals["PV.hz"][dark], run.signals["PV.hz"][dark][0], atol=1e-6)
    assert run.signals["PV.p"][-1] == pytest.approx(0.8 * VA, rel=1e-5)


def test_waits_for_the_voltage():
    """Behind an open breaker the inverter does nothing. It starts with the angle that it finds."""
    net = grid(0.01 * OHM, 0.1 * OHM / 377)
    for phase in ABC:
        net.add_switch(f"breaker {phase}", phase, f"t{phase}", closed=False)
    net.add_grid_following_inverter("PV", [f"t{x}" for x in ABC], **DATA, p_w=ramp(0.5 * VA, 0.1, 0.12))
    # Without a load the terminals need a path to ground while the breaker is open
    net.add_resistor("ground", "ta", "0", 1e4)
    closing = [qt.SwitchEvent(0.0503, f"breaker {phase}", True) for phase in ABC]
    run = qt.simulate(net, 50e-6, 0.4, events=closing)
    before = run.t < 0.05
    for name in ("p", "q", "v", "id", "iq", "e"):
        np.testing.assert_allclose(run.signals["PV." + name][before], 0, atol=1e-9)
    np.testing.assert_allclose(run.signals["PV.hz"][before], 60)
    assert run.signals["PV.p"][-1] == pytest.approx(0.5 * VA, rel=1e-4)


def test_two_halves_make_one():
    whole, halves = (grid(0.02 * OHM, 0.2 * OHM / 377) for _ in range(2))
    order = dict(p_w=ramp(0.8 * VA, 0.02, 0.03), q_var=qt.step(0.2 * VA, 0.06))
    whole.add_grid_following_inverter("PV", ABC, **DATA, **order)
    for name in ("one", "two"):
        halves.add_grid_following_inverter(name, ABC, rated_va=VA / 2, rated_v=VOLTS, frequency_hz=HZ,
                                           **{key: lambda t, f=f: f(t) / 2 for key, f in order.items()})
    whole, halves = (qt.simulate(net, 50e-6, 0.1) for net in (whole, halves))
    np.testing.assert_allclose(halves.v("a"), whole.v("a"), atol=1e-8)
    np.testing.assert_allclose(halves.i("one.b") + halves.i("two.b"), whole.i("PV.b"), atol=1e-7)
    np.testing.assert_allclose(halves.signals["two.hz"], whole.signals["PV.hz"], atol=1e-10)


def test_a_control_moves_the_set_points():
    """now.set acts like a step of the function of time, and now.signal reads what the inverter measures."""
    def net(**order):
        return grid(0.02 * OHM, 0.2 * OHM / 377).add_grid_following_inverter("PV", ABC, **DATA, **order)

    seen, bridge = [], []

    def control(now):
        bridge.append(now.signal("PV.e"))
        if now.step == 800:
            now.set("PV.p", 0.8 * VA)
        if now.step == 1200:
            now.set("PV.q", -0.2 * VA)
        seen.append([now.signal("PV." + name) for name in ("p", "v", "hz")])
        now.record("twice", 2 * now.step)
        assert now.signal("twice") == 2 * now.step

    ours = qt.simulate(net(), 50e-6, 0.1, control=control)
    steps = qt.simulate(net(p_w=qt.step(0.8 * VA, 0.04), q_var=qt.step(-0.2 * VA, 0.06)), 50e-6, 0.1)
    for name in ABC:
        np.testing.assert_allclose(ours.i("PV." + name), steps.i("PV." + name), atol=1e-9)
    np.testing.assert_array_equal(np.array(seen).T, [ours.signals["PV." + name] for name in ("p", "v", "hz")])
    # The voltage of the bridge follows a set-point at once, so the result has the value after the change
    np.testing.assert_allclose(ours.signals["PV.e"], steps.signals["PV.e"], atol=1e-9)
    assert bridge[1000] == ours.signals["PV.e"][1000] and bridge[800] != ours.signals["PV.e"][800]


def test_a_volt_var_control_closes_the_loop():
    """Reactive power that follows the voltage settles where the droop and the grid agree."""
    x, slope = 0.2, 4.0  # per unit
    net = grid(henry=x * OHM / (2 * pi * HZ), size=lambda t: 0.95)
    net.add_grid_following_inverter("PV", ABC, **DATA)

    lag = {"q": 0.0}

    @qt.control.every(1e-3)
    def volt_var(now):
        wanted = slope * (1 - now.signal("PV.v") / VOLTS)
        lag["q"] += 0.02 * (wanted - lag["q"])
        now.set("PV.q", lag["q"] * VA)

    run = qt.simulate(net, 50e-6, 0.6, control=volt_var)
    # q = slope (1 - v) and q = v (v - 0.95) / x
    v = max(np.roots([1, slope * x - 0.95, -slope * x]).real)
    assert run.signals["PV.v"][-1] / VOLTS == pytest.approx(v, abs=1e-4)
    assert run.signals["PV.q"][-1] / VA == pytest.approx(slope * (1 - v), abs=1e-3)


def test_summary_names_and_repeated_runs():
    net = grid(0.02 * OHM, 0.2 * OHM / 377)
    net.add_grid_following_inverter("PV", ABC, **DATA, p_w=0.5 * VA, damping_pu=0.0)
    text = net.summary()
    assert "G PV       a,b,c  grid-following inverter, 1 MVA, 480 V, 60 Hz, at most 1.1 times" in text
    assert "PV:" not in text and "7 elements" in text
    first, second = (qt.simulate(net, 50e-6, 0.05) for _ in range(2))
    for phase in ABC:
        np.testing.assert_array_equal(first.i(f"PV.{phase}"), second.i(f"PV.{phase}"))
        np.testing.assert_allclose(first.i(f"PV.{phase}"), -first.i(f"L{phase}"), atol=1e-9)
    assert set(first.signals) == {f"PV.{name}" for name in ("p", "q", "v", "hz", "id", "iq", "e")}
    assert all(len(signal) == len(first.t) for signal in first.signals.values())
    with pytest.raises(KeyError):
        first.i("PV:ia")
    with pytest.raises(ValueError, match="duplicate"):
        net.add_grid_following_inverter("PV", ABC, **DATA)
    with pytest.raises(ValueError, match="duplicate"):
        net.add_resistor("PV.a", "a", "0", 1.0)


@pytest.mark.parametrize("change, message", [
    (dict(nodes="abc"), "three node names"), (dict(nodes=["a", "b"]), "three node names"),
    (dict(nodes=["a", "b", "b"]), "must differ"), (dict(nodes=["a", "b", "gnd"]), "ground"),
    (dict(name=""), "non-empty"), (dict(rated_va=0.0), "rated_va must be finite and positive"),
    (dict(rated_v=float("nan")), "rated_v"), (dict(frequency_hz=-60), "frequency_hz"),
    (dict(filter_x_pu=0), "filter_x_pu"), (dict(filter_r_pu=-1), "filter_r_pu must be finite and not negative"),
    (dict(capacitor_pu=0), "capacitor_pu"), (dict(damping_pu=-0.1), "damping_pu"),
    (dict(current_loop_s=0), "current_loop_s"), (dict(pll_hz=0), "pll_hz"),
    (dict(voltage_filter_s=0), "voltage_filter_s"), (dict(current_limit_pu=0), "current_limit_pu"),
    (dict(priority="d"), "priority"), (dict(name="La"), "duplicate")])
def test_rejects_wrong_data(change, message):
    net = grid(henry=1e-4)
    before = net.summary()
    data = dict(name="PV", nodes=ABC, **DATA) | change
    with pytest.raises(ValueError, match=message):
        net.add_grid_following_inverter(**data)
    assert net.summary() == before


def test_rejects_wrong_set_points():
    net = grid(henry=1e-4)
    with pytest.raises(TypeError, match="waveform"):
        net.add_grid_following_inverter("PV", ABC, **DATA, p_w="full")
    net.add_grid_following_inverter("PV", ABC, **DATA)
    for error, call in [(KeyError, lambda now: now.set("PV.x", 1.0)), (KeyError, lambda now: now.set("W.p", 1.0)),
                        (ValueError, lambda now: now.set("PV.p", float("inf"))),
                        (KeyError, lambda now: now.signal("PV.x")), (ValueError, lambda now: now.record("PV.p", 0.0))]:
        with pytest.raises(error, match="PV|W.p"):
            qt.simulate(net, 1e-5, 1e-4, control=call)


def test_other_solvers_and_studies():
    """Every linear solver can run it, because the nodal matrix stays the same. Bounds for linear circuits cannot."""
    def build(angle=0.0):
        return grid(henry=1e-4).add_grid_following_inverter("PV", ABC, **DATA)

    exact, run = (qt.simulate(build(), 1e-5, 1e-3, solver=solver) for solver in ("lu", qt.LUSolver()))
    assert run.max_error(exact) < 1e-8
    report = qt.benchmark(build(), 1e-5, 1e-3, "a", {"other": qt.LUSolver()})
    assert report.rows[1]["max_error_v"] == 0
    with pytest.raises(ValueError, match="accuracy needs the fixed linear network"):
        qt.simulate(build(), 1e-5, 1e-4, accuracy=qt.VoltageTolerance("a", 0.1))
    with pytest.raises(ValueError, match="needs qtransient.simulate, without accuracy"):
        qt.voltage_gain(build(), 1e-5, 1e-4, "a")
    with pytest.raises(ValueError, match="linear circuit"):
        qt.closing_angle_peaks(build, [0.0, 45.0], 1e-5, 1e-4, method="superposition")
