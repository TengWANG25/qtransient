"""All generators of a circuit are calculated together. Each of them must behave as if it were alone."""

import dataclasses
import math

import numpy as np
import pytest
import two_area_stabilizer
import validate_generator_controls as study

import qtransient as qt
from qtransient import _coupling, regulators
from qtransient._events import Stepper

STEAM = {**study.STEAM, "frequency_hz": 60, "poles": 2}
HYDRO = {**study.HYDRO, "frequency_hz": 60, "poles": 20}
#: Generators that differ in what decides how they are calculated: windings, core, controls and neutral.
KINDS = {
    "steam": {**STEAM, "s10": 0.1, "s12": 0.4, "exciter": qt.EXST1(), "governor": qt.TGOV1(),
              "stabilizer": qt.IEEEST()},
    "weaker": {**STEAM, "s10": 0.05, "s12": 0.3, "exciter": qt.EXST1(ka=80, ta_s=0.05),
               "governor": qt.TGOV1(r_pu=0.04)},
    "older": {**STEAM, "s10": 0.1, "s12": 0.4, "saturation": "GENROE", "exciter": qt.ESDC1A(ke=1.0, vrmax_pu=6),
              "governor": qt.GAST(), "stabilizer": qt.IEEEST(signal="power", ks=0.2)},
    "hydro": {**HYDRO, "s10": 0.1, "s12": 0.4, "exciter": qt.SEXS(tr_s=0.02), "governor": qt.HYGOV(),
              "neutral": "0", "x0_pu": 0.1},
    "plain": {**HYDRO},
    "source": {**STEAM, "exciter": qt.ESAC1A(), "governor": qt.IEEEG1(), "hold_s": 0.07},
}


def island(net, name, **data):
    """A generator with a load of its own. Later a second one in two phases is added, too small to reach any limit."""
    ohm = data["rated_v"] ** 2 / data["rated_va"]
    nodes = [f"{name} {phase}" for phase in "abc"]
    net.add_synchronous_generator(name, nodes, **{"hold_s": 0.05, **data}, p_w=0.6 * data["rated_va"])
    for node in nodes:
        net.add_resistor(f"load {node}", node, "0", ohm / 0.6)
    for node in nodes[:2]:
        net.add_switch(f"switch {node}", node, f"{node} more", closed=False)
        net.add_resistor(f"more {node}", f"{node} more", "0", 20 * ohm)
    return [qt.SwitchEvent(0.08, f"switch {node}", True) for node in nodes[:2]]


def clock(net):
    """A switch that acts whenever one of the generators becomes a machine. So all runs have the same damped steps."""
    net.add_resistor("tick", "tick", "0", 1.0).add_switch("tock", "tick", "0", closed=False)
    return [qt.SwitchEvent(0.05, "tock", True), qt.SwitchEvent(0.07, "tock", False)]


def test_a_generator_does_not_notice_the_others():
    both = qt.Circuit("six islands")
    events = clock(both)
    for name, data in KINDS.items():
        events += island(both, name, **data)
    heard = []
    together = qt.simulate(both, 100e-6, 0.2, events=events, control=lambda now: heard.append(now.i("hydro.b")))
    np.testing.assert_allclose(heard, together.i("hydro.b"), rtol=1e-12, atol=1e-9)
    for name, data in KINDS.items():
        net = qt.Circuit(name)
        alone = qt.simulate(net, 100e-6, 0.2, events=clock(net) + island(net, name, **data))
        assert [signal for signal in together.signals if signal.startswith(f"{name}.")] == list(alone.signals)
        for phase in "abc":
            a, b = (run.i(f"{name}.{phase}") for run in (alone, together))
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-8 * np.abs(a).max())
        for signal, a in alone.signals.items():
            size = np.abs(a).max() if not signal.endswith(".q") else data["rated_va"]
            np.testing.assert_allclose(together.signals[signal], a, rtol=0, atol=1e-6 * size, err_msg=signal)


@pytest.mark.parametrize("control", [
    qt.SEXS(), qt.SEXS(bus_fed=True, tr_s=0.01), qt.EXST1(kf=0.1), qt.ESDC1A(ke=0.1), qt.ESDC1A(ke=1.0, vrmax_pu=6),
    qt.ESDC2A(), qt.ESDC2A(emin_pu=None, tb_s=1.0, tc_s=0.2), qt.ESAC1A(), qt.TGOV1(dt_pu=0.3), qt.GAST(), qt.HYGOV(),
    qt.IEEEG1(), qt.IEEEG1(t1_s=0.2, t2_s=0.1, t7_s=0.4, k7=0.3), qt.IEEEST(),
    qt.IEEEST(a3=0.03, a4=4e-4, vcu_pu=1.1, vcl_pu=0.9)], ids=lambda control: type(control).__name__)
def test_equations_for_many_controls_at_once(control):
    """The same shape and other data."""
    rng, many = np.random.default_rng(7), [control]
    known = {name for name, value in vars(control).items() if isinstance(value, float) and value}
    changed = [field.name for field in dataclasses.fields(control) if field.name in known and field.name[-3:] != "_pu"]
    for share in (0.9, 0.8, 0.95):
        many.append(dataclasses.replace(control, **{name: share * getattr(control, name) for name in changed}))
    assert len({each._shape() for each in many}) == 1 and qt.SEXS(tb_s=0)._shape() != qt.SEXS()._shape()
    inputs = 3 if isinstance(control, regulators._Exciter) else 2
    given, states = rng.uniform(0.7, 1.2, (inputs, 4)), rng.uniform(0.2, 0.9, (len(control._states), 4))
    out, drives = regulators.together(many)._work(*given, list(states))
    for k, each in enumerate(many):
        one, own = each._work(*given[:, k], list(states[:, k]))
        np.testing.assert_allclose(np.broadcast_to(out, 4)[k], one, rtol=1e-14)
        np.testing.assert_allclose([np.broadcast_to(drive, 4)[k] for drive in drives], own, rtol=1e-12, atol=1e-14)


GENSET = dict(rated_va=3.125e6, rated_v=480, frequency_hz=60, poles=4, xd_pu=2.8673, xd1_pu=0.1804, xd2_pu=0.1194,
              xq_pu=1.2709, xq2_pu=0.1139, xl_pu=0.07, ra_pu=0.0075, td10_s=5.393, td20_s=0.0079, tq20_s=0.067,
              inertia_s=1, exciter=qt.SEXS(k=100, ta_tb=5, tb_s=0.05, te_s=0.258, emin_pu=0, emax_pu=7))
MOTOR = dict(rated_va=1e6, rated_v=480, frequency_hz=60, poles=4, stator_r_pu=0.01, stator_x_pu=0.1, magnetizing_x_pu=3,
             rotor_r_pu=0.01, rotor_x_pu=0.1, inertia_s=1)


def test_an_open_generator_keeps_its_voltage():
    """Nearly no current flows. So the smallest error of it would show in the voltage, already in the first steps."""
    net = qt.Circuit("open").add_synchronous_generator("G", list("abc"), **GENSET)
    for dt in (20e-6, 50e-6, 100e-6):
        run = qt.simulate(net, dt, 100 * dt)
        np.testing.assert_allclose(run.signals["G.v"][1:], 480, rtol=1e-7)


@pytest.mark.parametrize("generators, motors, loaded", [(1, 0, False), (3, 1, True), (0, 2, True), (14, 2, True)])
def test_a_correction_solves_the_linear_equations(monkeypatch, generators, motors, loaded):
    """Those of the models with their derivatives, which turn with the generators, and those of the network."""
    net = qt.Circuit("linear")
    for k in range(generators):
        net.add_synchronous_generator(f"G{k}", [f"{phase}{k}" for phase in "abc"], **{**GENSET, "xq2_pu": 0.15})
    for k in range(motors):
        net.add_induction_motor(f"M{k}", [f"{phase}{k}" for phase in "abc"], **MOTOR)
    for phase, angle in zip("abc", (0, -120, 120)) if loaded else ():
        net.add_voltage_source(f"V{phase}", phase, "0", qt.sine(480 * (2 / 3) ** 0.5, 60, angle))
        for k in range(max(generators, motors)):
            net.add_inductor(f"L{phase}{k}", phase, f"{phase}{k}", 20e-6)
    correction, seen, rng = _coupling.Coupling.correction, [], np.random.default_rng(5)

    def checked(self, response, given):
        for left in (given, self.sizes[1] * rng.normal(size=given.size)):
            step, change = correction(self, response, left)
            n, found = self.count, np.empty(left.size)
            for family, derivatives in zip(self.families, self.derivatives):
                for k, own in enumerate(derivatives):
                    places = np.concatenate((family.own[k], family.outer[k]))
                    if family.turns and self.angle is not None:
                        turn, c, s = np.eye(len(places)), self.angle[k].real, self.angle[k].imag
                        for at in (slice(2), slice(family.width, family.width + 2)):
                            turn[at, at] = [[c, -s], [s, c]]
                        own = turn @ own @ turn.T
                    found[places] = own @ step[places]
            states = step[:n] - response.w * change[:n] - left[:n]
            volts = step[n:] + response.z @ change[n:] - left[n:]
            seen.append((response.whole is not None, isinstance(response.first, np.ndarray),
                         np.abs(states).max() / np.abs(step[:n]).max(),
                         np.abs(volts).max() / (np.abs(step[n:]).max() + np.abs(left[n:]).max()),
                         (np.abs(change - found) / (np.abs(change) + np.abs(found).max() + 1e-300)).max()))
        return correction(self, response, given)

    monkeypatch.setattr(_coupling.Coupling, "correction", checked)
    qt.simulate(net, 100e-6, 2e-3)
    whole, full, states, volts, models = map(np.array, zip(*seen))
    assert whole.all() == (generators == 0) and full.all() == (generators < 10)
    assert states.max() < 1e-10 and volts.max() < 1e-8 and models.max() < 1e-7


def test_most_steps_need_one_evaluation(monkeypatch):
    evaluate, count = _coupling.Coupling.evaluate, []

    def counted(self, t, *more):
        count.append(t)
        return evaluate(self, t, *more)

    monkeypatch.setattr(_coupling.Coupling, "evaluate", counted)
    net = two_area_stabilizer.build_circuit()
    for phase in "abc":
        net.add_switch(f"fault {phase}", f"8{phase}", "0", on_ohm=1.0, closed=False)
    changes = [qt.SwitchEvent(t, f"fault {phase}", closed) for t, closed in ((0.05, True), (0.1, False))
               for phase in "abc"]
    run = qt.simulate(net, 100e-6, 0.2, start="steady", events=changes)
    before = sum(t < 0.05 for t in count)
    assert before <= 0.05 / run.t[1] + 5 and len(count) < 2.5 * len(run.t)


def test_the_solution_is_as_exact_as_promised(monkeypatch):
    """Most solutions rest on an estimate of the error. With a smaller tolerance hardly anything changes."""
    runs = []
    for enough in (1e-10, 1e-13):
        monkeypatch.setattr(_coupling, "ENOUGH", enough)
        net = two_area_stabilizer.build_circuit()
        for phase in "ab":
            net.add_switch(f"fault {phase}", f"8{phase}", "0", on_ohm=1.0, closed=False)
        changes = [qt.SwitchEvent(t, f"fault {phase}", closed) for t, closed in ((5e-3, True), (55e-3, False))
                   for phase in "ab"]
        runs.append(qt.simulate(net, 100e-6, 0.1, start="steady", events=changes))
    run, exact = runs
    np.testing.assert_allclose(run.voltages, exact.voltages, rtol=0, atol=1e-8 * np.abs(exact.voltages).max())
    for name, wave in exact.signals.items():
        size = np.abs(wave).max()
        np.testing.assert_allclose(run.signals[name], wave, rtol=0, atol=1e-6 * size, err_msg=name)


def test_the_first_guess_continues_a_line_and_a_wave():
    net = qt.Circuit("grid")
    for phase, angle in zip("abc", (0, -120, 120)):
        net.add_voltage_source(f"V{phase}", phase, "0", qt.sine(11e3, 60, angle), r_series=0.1)
    net.add_synchronous_generator("G", list("abc"), **HYDRO, neutral="0")
    net.add_induction_motor("M", list("abc"), **{**MOTOR, "rated_v": 13.8e3})
    dt, rng = 100e-6, np.random.default_rng(3)
    coupling = Stepper(net, dt, ()).coupling
    size, slow, w = coupling.here.size, np.zeros(coupling.here.size), 2 * math.pi * 60
    speed = [coupling.place["M.a"]]  # so that the test knows one place of each kind
    fast = np.isclose(coupling.ahead, 2 + 2 * math.cos(w * dt))
    assert fast.sum() == 2 + 1 + 3 + 6 + 3 and fast[coupling.count + speed[0]]  # currents, fluxes and voltages
    waves, (level, slope, size_, angle) = np.where(fast, w, 2 * w), rng.uniform(-1, 1, (4, size))
    for even, slope in ((3, 30 * slope), (2, slow)):
        def value(t):
            return level + slope * t + size_ * np.cos(waves * t + 3 * angle)

        coupling.path = [(k * dt, value(k * dt), 2 * value(k * dt)) for k in range(even + 1)][-4:]
        coupling.even = even
        amps = coupling.predict((even + 1) * dt)
        exact = value((even + 1) * dt)
        np.testing.assert_allclose(coupling.guess[0], exact, rtol=0, atol=1e-13)
        np.testing.assert_allclose(amps, 2 * exact[coupling.count:], rtol=0, atol=1e-13)


def test_trust():
    trust = _coupling.Trust()
    assert trust.enough(_coupling.ENOUGH) and not trust.enough(1.1 * _coupling.ENOUGH)
    trust.begin()
    assert not trust.measure(1e-4, 1e-9)  # too early for new derivatives
    assert trust.enough(1e-8) and not trust.enough(1e-6)  # 100 times the share 1e-5 may remain
    assert not trust.enough(1e-3)  # a larger error leaves a larger share
    for _ in range(_coupling.OFTEN):
        trust.begin()
    assert not trust.enough(1e-8)  # the share has to be measured again
    assert trust.measure(1e-4, 1e-9) and trust.wait == 2 * _coupling.WAIT
    trust.renewed()
    assert not trust.measure(1e-9, 1e-18) and not trust.enough(1e-8)  # new derivatives look too good at first
    trust.begin()
    assert not trust.measure(1e-6, 1e-13) and trust.wait == _coupling.WAIT and trust.enough(1e-6)


def test_a_load_function_may_have_corners():
    net = qt.Circuit("motors").add_induction_motor("M1", list("abc"), **MOTOR, load_pu=0.5)
    net.add_induction_motor("M2", list("abc"), **MOTOR, load_pu=lambda t, speed: max(speed, 0.5))
    assert [net._controlled[name].kind.smooth for name in ("M1", "M2")] == [True, False]
