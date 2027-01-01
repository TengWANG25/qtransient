"""Data centers against differential equations, ideal diodes, a published pseudo-code, phasors, PSCAD and an event."""

import csv
import importlib
import math
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt
from qtransient.data_center import Cycle
from qtransient.perc import Connection, Electronics

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
W, ABC, RATED = 2 * pi * 60, "abc", 230e3
QUICK = qt.PERC1(vcease_pu=0.7, tcease_s=0.02, vrecon_pu=0.9, trecon_s=0.05, tramp_s=0.1)


@pytest.fixture(scope="module")
def study():
    """The script that compares with differential equations, the pseudo-code and phasors."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        yield importlib.import_module("validate_data_center")


def grid(model=qt.DataCenter(), p=100e6, *, z=0.0025 + 0.05j, uneven=0.0, hertz=60.0, fault_ohm=1.0, **options):
    """A data center behind an impedance in per unit of 100 MVA, with 50 MW of resistors beside it.

    ``uneven`` makes the voltage of phase a smaller by this share. Switches connect every phase with ground.
    """
    net, ohm = qt.Circuit("campus"), RATED ** 2 / 100e6
    for k, x in enumerate(ABC):
        peak = sqrt(2 / 3) * RATED * (1 - uneven * (x == "a"))
        net.add_voltage_source(f"V{x}", f"s{x}", "0", qt.sine(peak, hertz, 90 - 120 * k), r_series=z.real * ohm)
        net.add_inductor(f"L{x}", f"s{x}", x, z.imag * ohm / W)
        net.add_resistor(f"R{x}", x, "0", 2 * ohm)
        net.add_switch(f"fault {x}", x, "0", on_ohm=fault_ohm, closed=False)
    return net.add_data_center("DC", list(ABC), p_w=p, rated_v=RATED, frequency_hz=60, model=model, **options)


def faults(*times, phases=ABC):
    """Events for faults between these pairs of times. Without a second time a fault stays."""
    return [qt.SwitchEvent(t, f"fault {x}", closed) for pair in times for t, closed in zip(pair, (True, False))
            for x in phases]


def powers(run, name="DC", nodes=ABC):
    """Active and reactive power that the data center takes from the bus."""
    v, i = (np.array([wave(each) for each in names]) for wave, names in (
        (run.v, nodes), (run.i, [f"{name}.{x}" for x in ABC])))
    return (v * i).sum(axis=0), ((v[1] - v[2]) * i[0] + (v[2] - v[0]) * i[1] + (v[0] - v[1]) * i[2]) / sqrt(3)


def at(run, name, t):
    return run.signals[f"DC.{name}"][np.searchsorted(run.t, t - 1e-9)]


# --------------------------------------------------------------------- against independent solutions
@pytest.mark.parametrize("name, share", [("voltage dip to 35 %", 5e-3), ("one phase to ground", 5e-3),
                                         ("droop, wash-outs, leads", 3e-3), ("pulses of the IT load", 2e-5)])
def test_second_order_against_differential_equations(study, name, share, monkeypatch):
    """The errors fall by a factor of about four with half the time step."""
    monkeypatch.setattr(study, "CASES", {name: study.CASES[name]})
    rows = study.rows(steps=(50e-6, 25e-6), end=0.3)
    assert len(rows) == 2 * 8
    for quantity, (coarse, fine) in errors(rows).items():
        if "connected" in quantity:
            assert fine < 2e-3, quantity
        else:
            assert coarse < share and fine < max(coarse / 2.4, 5e-6), (quantity, coarse, fine)


def errors(rows):
    """Largest errors of both time steps over the largest value, by quantity."""
    return {row["quantity"]: (row["max_error"] / row["peak"], other["max_error"] / other["peak"])
            for row, other in zip(rows[:len(rows) // 2], rows[len(rows) // 2:])}


@pytest.mark.parametrize("name, share", [("diode bridge, dip to 35 %", 5e-3),
                                         ("diode bridge, one phase to ground", 2e-2)])
def test_drives_against_ideal_diodes(study, name, share, monkeypatch):
    """SciPy finds the instant at which each diode changes. The errors include those of the start with harmonics."""
    monkeypatch.setattr(study, "CASES", {name: study.CASES[name]})
    monkeypatch.setattr(study, "CYCLES", 9)
    rows = study.rows(steps=(50e-6, 25e-6), end=0.2)
    assert len(rows) == 2 * 9
    for quantity, (coarse, fine) in errors(rows).items():
        assert coarse < share and fine < max(coarse / 2, 5e-4), (quantity, coarse, fine)


def test_the_logic_of_perc1_is_the_published_one(study):
    (row,) = study.random_rows(400)
    assert row["max_error"] < 1e-12


def test_a_long_dip_is_like_that_of_a_phasor_model(study):
    voltage, power, ceases, returns = study.phasor_rows(dt=100e-6)
    assert voltage["max_error"] < 0.003 * voltage["peak"] and power["max_error"] < 0.015 * power["peak"]
    assert ceases["max_error"] < 6e-3 and returns["max_error"] < 6e-3


def dip(logic, volts, seconds, h=1e-3, after=1.0, hertz=60.0):
    """Give the logic one dip or swell. Return the smallest share and the one at the end."""
    shares = []
    for k in range(round((0.1 + seconds + after) / h)):
        inside = 0.1 <= k * h + h / 2 < 0.1 + seconds
        logic.follow(k * h, *([volts if inside else 1.0] * 2), hertz if inside else 60.0)
        shares.append(logic.share)
    return min(shares), shares[-1]


def test_the_curve_that_ercot_asks_for():
    """A load with these limits stays on as long as the rule wants it to, for every depth and duration."""
    curve = [(0.2, 0.15), (0.5, 0.25), (0.8, 0.5), (0.9, 2.0)]
    data = qt.PERC2(vcease_pu=0.2, tcease_s=0.15, low=curve[1:], vrecon_pu=0.9, trecon_s=0.1, tramp_s=0.1,
                    vhcease_pu=1.2, high=[(1.1, 2.0)], vhrecon_pu=1.1)
    for volts in (0.05, 0.19, 0.21, 0.49, 0.51, 0.79, 0.81, 0.89, 0.91):
        most = min((seconds for limit, seconds in curve if volts < limit), default=math.inf)
        for seconds in (0.1, 0.14, 0.16, 0.24, 0.26, 0.49, 0.51, 1.9, 2.1):
            least, last = dip(Connection(data), volts, seconds)
            assert least == (0.0 if seconds > most else 1.0), (volts, seconds)
            assert last == 1.0
    for volts, seconds, least in ((1.09, 3, 1), (1.15, 1.9, 1), (1.15, 2.1, 0), (1.25, 0.14, 1), (1.25, 0.16, 0)):
        assert dip(Connection(data), volts, seconds)[0] == least


def test_ways_back_of_perc2():
    """Every kind of reason has its own times, a longer one replaces a short one, and a frequency ends it."""
    data = qt.PERC2(vcease_pu=0.5, tcease_s=0.01, low=[(0.8, 0.3)], high=[(1.15, 0.2)], vrecon_pu=0.85, vhrecon_pu=1.1,
                    trecon_s=0.05, tramp_s=0.1, trecon_low_s=0.4, tramp_low_s=0.2, trecon_high_s=0.2, tramp_high_s=0.0,
                    slow=(58.0, 0.1), fast=(62.0, 0.1), fcease=0.9, frecon=0.5)

    def back(volts, seconds):
        """Seconds from the end of the event until the load begins to return, and until it is back."""
        logic, begin, h = Connection(data), None, 1e-3
        for k in range(3000):
            inside = 0.1 <= k * h + h / 2 < 0.1 + seconds
            logic.follow(k * h, *([volts if inside else 1.0] * 2), 60.0)
            if not inside and k * h > 0.1:
                begin = begin or (k * h if logic.mode == logic.RAMP or logic.mode == logic.ON else None)
                if logic.mode == logic.ON:
                    assert logic.share == pytest.approx(0.1 + 0.9 * 0.5)
                    return begin - 0.1 - seconds, k * h - 0.1 - seconds
    assert back(0.3, 0.1) == pytest.approx((0.05, 0.15), abs=2e-3)
    assert back(0.7, 0.4) == pytest.approx((0.4, 0.6), abs=2e-3)
    assert back(0.3, 0.4) == pytest.approx((0.4, 0.6), abs=2e-3)  # below 0.8 for more than 0.3 s as well
    assert back(1.2, 0.3) == pytest.approx((0.2, 0.2), abs=2e-3)
    for hertz in (57.9, 62.1):
        assert dip(Connection(data), 1.0, 0.09, hertz=hertz) == (1.0, 1.0)
        assert dip(Connection(data), 1.0, 0.11, hertz=hertz, after=3.0) == pytest.approx((0.1, 0.1))


def test_the_limit_of_the_whole_current_leaves_room_for_active_current_first():
    part = Electronics(qt.PERC2(qpratio=0.7, imax_pu=1.0, iqmax_pu=0.7), 1e-3, lambda t: 1.0)
    assert part.draws(1.0) == pytest.approx(0.8 - 0.56j)
    assert part.draws(0.9) == pytest.approx(0.8 / 0.9 - 1j * sqrt(1 - (0.8 / 0.9) ** 2))
    assert part.draws(0.7) == pytest.approx(1.0)
    assert Electronics(qt.PERC1(qpratio=0.7, iqmax_pu=0.7), 1e-3, lambda t: 1.0).draws(0.7) == pytest.approx(1 - 0.7j)


#: Begin and duration of the voltage dips of 10 July 2024 after 19:00:23.351 from NERC's review
EVENT = [(0.000, 0.042), (0.532, 0.066), (15.860, 0.058), (21.279, 0.050), (76.249, 0.066), (81.665, 0.059)]


@pytest.mark.parametrize("lockout, returns", [(0, True), (3, False), (5, True), (7, True)])
def test_six_faults_of_a_real_event(lockout, returns):
    """With a counter of three dips in a minute the load leaves for good at the third one, as many did that day."""
    model, shares, h = qt.DataCenter(lockout=lockout), [], 1e-3
    part = Electronics(model.it, h, lambda t: 1.0, most=model.lockout, window_s=model.window_s)
    part.settle(1.0, 0.0)
    for k in range(120_000):
        t = k * h
        part.measure(t, 0.3 if any(begin + 1 <= t < begin + 1 + seconds for begin, seconds in EVENT) else 1.0, 0.0, 60)
        part.plan(t)
        shares.append(part.logic.share)
    on = [shares[round((begin + 1) / h) - 1] for begin, _ in EVENT]
    assert on[0] == 1 and on[1] == 0 and on[2] > 0.99
    assert (shares[-1] == 1) is returns and (on[4] == 1) is (lockout != 3)
    assert not returns or shares[-1] == 1


# ------------------------------------------------------------------------------------ steady state
@pytest.mark.parametrize("model, options", [
    (qt.DataCenter(), {}), (qt.DataCenter(), dict(q_var=30e6)), (qt.DataCenter(), dict(q_var=-20e6, group="YNd11")),
    (qt.DataCenter(xxf_pu=0.0), {}), (qt.DataCenter(xxf_pu=0.0, rfdr_pu=0.01, xfdr_pu=0.04), dict(q_var=5e6)),
    (qt.DataCenter(fit=0.6, fcooling=0.3, rfdr_pu=0.02, ltc=0, watch="phases"), dict(group="YNyn0")),
    (qt.DataCenter(fit=0.9, fcooling=0.0, damping_pu=0.0, it=qt.PERC1(qpratio=0.1, np=1, nq=2)), dict(low_v=34.5e3)),
    (qt.DataCenter(fit=0.0, fcooling=0.7, cooling=qt.PERC1(kdroop=3, tbp_s=0.02, kvp=0.1)), {}),
])
def test_takes_the_given_power_from_the_first_sample_on(model, options):
    """The bus has its rated voltage at the start, so the power there is exactly the given one."""
    net = grid(model, **options)
    for x in ABC:  # a source without impedance
        net.add_voltage_source(f"bus {x}", x, "0", qt.sine(sqrt(2 / 3) * RATED, 60, 90 - 120 * ABC.index(x)))
    run = qt.simulate(net, 50e-6, 0.05, start="steady")
    p, q = powers(run)
    np.testing.assert_allclose(p, 100e6, rtol=1e-5)
    if "q_var" in options:
        np.testing.assert_allclose(q, options["q_var"], atol=1e3)
    for name, signal in run.signals.items():
        size = 1e8 if name.endswith((".p", ".q", ".backup", ".missing")) else max(abs(signal[0]), 1.0)
        share = 1e-5 if name[-4:] in ("it.v", "ng.v") and model.watch == "phases" else 1e-7
        assert np.ptp(signal) < share * size, name
    own = [run.signals[f"DC.{label}.p"][0]
           for label, share in (("it", model.fit), ("cooling", model.fcooling)) if share]
    total = run.signals["DC.p"][0]
    losses = 0.002 * 100e6 * sum(share / data.lfm for share, data in (
        (model.fit, model.it), (model.fcooling, model.cooling), (1 - model.fit - model.fcooling, qt.PERC1(lfm=1.0))))
    assert sum(own) == pytest.approx((model.fit + model.fcooling) * (total - losses), rel=2e-4)
    assert total == pytest.approx(100e6, rel=0.03) and total < 100e6 * (1 + 1e-6)


def test_the_loads_take_only_what_their_power_factors_say_without_a_given_reactive_power():
    run = qt.simulate(grid(qt.DataCenter(it=qt.PERC1(qpratio=0.2), cooling=qt.PERC1(qpratio=-0.1))), 50e-6, 0.01,
                      start="steady")
    s = run.signals
    assert s["DC.it.q"][0] == pytest.approx(0.2 * s["DC.it.p"][0])
    assert s["DC.cooling.q"][0] == pytest.approx(-0.1 * s["DC.cooling.p"][0])


def test_an_uneven_voltage_and_another_frequency_at_the_start():
    run = qt.simulate(grid(qt.DataCenter(watch="phases"), uneven=0.1), 50e-6, 0.1, start="steady")
    volts = sqrt(3) * np.array([np.sqrt(np.mean(run.v(f"DC.low.{x}")[-1000:] ** 2)) for x in ABC]) / 480
    assert np.ptp(volts) > 0.05 and np.ptp(run.signals["DC.it.v"]) < 1e-3
    assert run.signals["DC.it.v"][-1] == pytest.approx(volts.min(), rel=5e-4)
    model = qt.DataCenter(it=qt.PERC1(kdroop=5.0, dbfl_pu=-0.002))
    run = qt.simulate(grid(model, hertz=59.4), 50e-6, 0.05, start="steady")
    s = run.signals
    assert s["DC.hz"][0] == pytest.approx(59.4) and np.ptp(s["DC.it.p"]) < 1e-6 * s["DC.it.p"][0]
    assert s["DC.it.backup"][0] == pytest.approx(s["DC.it.p"][0] * 0.04 / 0.76, rel=1e-6)  # 5 (0.01 - 0.002)


def test_a_limit_can_make_the_start_impossible():
    model = qt.DataCenter(it=qt.PERC1(ipmax_pu=0.75))
    with pytest.raises(ValueError, match="the IT equipment of 'DC' needs a current of 0.8.* but its limit is 0.75"):
        qt.simulate(grid(model), 50e-6, 0.01, start="steady")


def test_start_from_zero_reaches_the_same_point():
    """Nothing ceases while the voltages build up."""
    steady = qt.simulate(grid(), 50e-6, 0.01, start="steady")
    run = qt.simulate(grid(), 50e-6, 0.4)
    assert run.signals["DC.it.on"].min() == run.signals["DC.cooling.on"].min() == 1
    for name in ("p", "v", "it.p", "cooling.p"):
        assert run.signals[f"DC.{name}"][-1] == pytest.approx(steady.signals[f"DC.{name}"][0], rel=1e-5)


# ------------------------------------------------------------------------------------ what it does
def test_power_supplies_change_to_their_batteries_and_return():
    run = qt.simulate(grid(qt.DataCenter(it=QUICK)), 50e-6, 0.6, start="steady", events=faults((0.1, 0.18)))
    s, total = run.signals, run.signals["DC.it.p"][0]
    ceased, back = run.t[np.argmax(s["DC.it.on"] == 0)], run.t[np.argmax(np.diff(s["DC.it.on"]) > 0)]
    assert 0.12 < ceased < 0.14 and at(run, "it.p", 0.17) < 0.05 * total
    assert back - 0.18 == pytest.approx(QUICK.trecon_s, abs=0.06) and back > 0.18 + QUICK.trecon_s
    np.testing.assert_allclose(s["DC.it.p"] + s["DC.it.backup"], total)  # the equipment gets its power all the time
    assert at(run, "it.on", back + 0.05) == pytest.approx(0.5, abs=2e-3)
    assert s["DC.it.p"][-1] == pytest.approx(total, rel=1e-3) and s["DC.dips"][-1] == 1
    # The drives have ceased as well, but they wait for a minute
    assert s["DC.cooling.on"][-1] == 0 and s["DC.cooling.missing"][-1] == pytest.approx(0.25 * total, rel=1e-3)


def test_the_current_grows_in_a_shallow_dip_until_its_limit():
    """The power stays constant down to 0.8 per unit of voltage, and then falls with it."""
    for ohm, limited in ((300, False), (70, True)):
        run = qt.simulate(grid(qt.DataCenter(it=qt.PERC1(vcease_pu=0.1)), fault_ohm=ohm, z=0.01 + 0.15j), 50e-6, 0.5,
                          start="steady", events=faults((0.1,)))
        s = run.signals
        volts = s["DC.v"][-1] / 480
        assert bool(volts < 0.8) is limited
        wanted = min(1.0, volts / 0.8) * s["DC.it.p"][0]
        assert s["DC.it.p"][-1] == pytest.approx(wanted, rel=1e-3) and s["DC.it.on"][-1] == 1


def test_phases_notice_a_fault_that_the_positive_sequence_hides():
    left = {}
    for watch in ("positive", "phases"):
        run = qt.simulate(grid(qt.DataCenter(watch=watch), fault_ohm=30), 50e-6, 0.3, start="steady",
                          events=faults((0.1, 0.2), phases="a"))
        left[watch] = run.signals["DC.it.on"][-1], run.signals["DC.it.v"].min()
    assert left["positive"][0] == 1 and left["positive"][1] > 0.75
    assert left["phases"][0] == 0 and left["phases"][1] < 0.7


def test_rms_values_over_one_cycle():
    """They are exact for a sine whose period is no multiple of the step, and follow a jump within one cycle."""
    dt, sizes = 70e-6, (1.0, 0.8, 0.5)
    cycle = Cycle(dt, 60)
    cycle.fill([size * np.exp(1j * k) for k, size in enumerate(sizes)], W)
    for n in range(1, 900):
        least, most = cycle.step([size * math.cos(W * n * dt + k) for k, size in enumerate(sizes)])
        assert least == pytest.approx(0.5 / sqrt(2), rel=2e-4) and most == pytest.approx(1 / sqrt(2), rel=2e-4)
    for n in range(900, 900 + math.ceil(1 / 60 / dt) + 1):
        least, most = cycle.step([0.3 * math.cos(W * n * dt)] * 3)
    assert least == pytest.approx(most) == pytest.approx(0.3 / sqrt(2), rel=2e-3)


def test_a_breaker_cuts_it_off_and_connects_it_again():
    """Without a grid there is no power, and the voltage stays below the limit of the rectifiers."""
    net = qt.Circuit("breaker")
    for k, x in enumerate(ABC):
        net.add_voltage_source(f"V{x}", f"s{x}", "0", qt.sine(sqrt(2 / 3) * RATED, 60, 90 - 120 * k), r_series=1.0)
        net.add_inductor(f"L{x}", f"s{x}", f"h{x}", 50e-3)
        net.add_switch(f"B{x}", f"h{x}", x, on_ohm=1e-3)
    net.add_data_center("DC", list(ABC), p_w=100e6, rated_v=RATED, frequency_hz=60, model=qt.DataCenter(it=QUICK))

    def relay(now):
        for x in ABC:
            if 0.1 <= now.t < 0.35:
                now.trip(f"B{x}")
            elif now.t >= 0.35 and not now.closed(f"B{x}"):
                now.switch(f"B{x}", True)
    run = qt.simulate(net, 50e-6, 0.8, start="steady", control=relay)
    s, off = run.signals, (run.t > 0.115) & (run.t < 0.345)
    assert s["DC.v"][run.t < 0.35].max() < 1.35 * 480
    assert np.abs(s["DC.p"][off]).max() < 2e6 and s["DC.p"][run.t < 0.35].min() > -20e6
    assert at(run, "v", 0.34) < 0.6 * at(run, "v", 0.12)  # it dies out
    assert at(run, "it.on", 0.3) == at(run, "cooling.on", 0.3) == 0
    assert s["DC.it.p"][-1] == pytest.approx(s["DC.it.p"][0], rel=2e-3) and s["DC.cooling.on"][-1] == 0


def test_random_data_stay_within_bounds():
    """Random loads, grids and faults that end at current zeros. No voltage goes far beyond the rated one."""
    rng = np.random.default_rng(7)

    def one_of(*values):
        return values[rng.integers(len(values))]

    def load(kind):
        low = rng.uniform(0.5, 0.85)
        more = dict(low=[(0.9, 0.1)], high=[(1.2, 0.02)], imax_pu=1.3) if kind is qt.PERC2 else {}
        return kind(lfm=one_of(0.5, 0.8), qpratio=one_of(0, 0.2, -0.1), vcease_pu=low, vrecon_pu=rng.uniform(low, 0.95),
                    tcease_s=one_of(0, 0.02), tdelay_s=one_of(0, 0.03), trecon_s=one_of(0, 0.05), fcease=one_of(1, 0.6),
                    tramp_s=one_of(0, 0.05), frecon=one_of(1, 0.5), np=one_of(0, 1, 2), nq=one_of(0, 1, 2),
                    kdroop=one_of(0, 5), kvp=one_of(0, 0.3), tap_s=one_of(0, 0.05), tbp_s=one_of(0, 0.1),
                    tt_s=one_of(0, 0.005, 0.02), tv_s=one_of(0.005, 0.02), **more)

    for _ in range(25):
        model = qt.DataCenter(it=load(one_of(qt.PERC1, qt.PERC2)), cooling=load(qt.PERC1), fit=rng.uniform(0.2, 0.9),
                              fcooling=0.1, lockout=one_of(0, 2), watch=one_of("positive", "phases"),
                              xxf_pu=one_of(0, 0.05, 0.1), capacitor_pu=one_of(0.02, 0.1), damping_pu=one_of(0, 0.5))
        phases, z = one_of("abc", "a", "bc"), complex(0.1, 1) * rng.uniform(0.03, 0.3)
        net = grid(model, z=z, fault_ohm=10 ** rng.uniform(-1, 2))

        def clear(now, phases=phases):
            if now.t >= 0.12:
                for x in phases:
                    now.trip(f"fault {x}")

        run = qt.simulate(net, one_of(50e-6, 100e-6), 0.3, start=one_of("steady", "rest"),
                          events=[qt.SwitchEvent(0.05, f"fault {x}", True) for x in phases], control=clear)
        rated = sqrt(2 / 3) * (480 if model.xxf_pu else RATED)
        nodes = [f"DC.low.{x}" if model.xxf_pu else x for x in ABC]
        assert max(np.abs(run.v(node)).max() for node in nodes) < 1.7 * rated, model
        assert all(np.isfinite(signal).all() for signal in run.signals.values()), model
        assert all(0 <= run.signals[f"DC.{name}.on"].min() <= run.signals[f"DC.{name}.on"].max() <= 1 + 1e-12
                   for name in ("it", "cooling")), model


def test_set_points():
    """The IT load follows a function of time, and a control can change both loads."""
    net = grid(qt.DataCenter(fit=0.5, fcooling=0.5), it_load=lambda t: 1.0 if t < 0.1 else 0.4, cooling_load=0.8)

    def control(now):
        if now.t >= 0.25:
            now.set("DC.cooling", 0.3)
    run = qt.simulate(net, 50e-6, 0.5, start="steady", control=control)
    rated = run.signals["DC.it.p"][0]
    assert at(run, "cooling.p", 0.0) == pytest.approx(0.8 * rated)
    assert at(run, "it.p", 0.24) == pytest.approx(0.4 * rated, rel=3e-3)
    assert at(run, "cooling.p", 0.24) == pytest.approx(0.8 * rated, rel=1e-4)
    assert at(run, "cooling.p", 0.5) == pytest.approx(0.3 * rated, rel=1e-3)
    # The converter follows with its time constant of 20 ms
    assert at(run, "it.p", 0.12) == pytest.approx((0.4 + 0.6 * math.exp(-0.02 / 0.02)) * rated, rel=0.02)
    with pytest.raises(KeyError, match="Set-points of this circuit: DC.it, DC.cooling"):
        qt.simulate(net, 50e-6, 0.01, control=lambda now: now.set("DC.ups", 1))


def test_quantum_solver():
    """The data center does not enter the matrix of the network, so every linear solver works with it."""
    net = grid(qt.DataCenter(xxf_pu=0.0))
    exact = qt.simulate(net, 100e-6, 0.02)
    run = qt.simulate(net, 100e-6, 0.02, solver=qt.HHLSolver(clock_qubits=12))
    assert run.solver["quantum_calls"] >= 200
    assert np.abs(run.i("DC.a") - exact.i("DC.a")).max() < 1e-2 * np.abs(exact.i("DC.a")).max()


def test_names_of_results():
    run = qt.simulate(grid(), 50e-6, 1e-3, start="steady", keep=["DC"])
    assert sorted(run.currents) == ["DC.a", "DC.b", "DC.c"]
    assert set(run.signals) == {f"DC.{name}" for name in (
        "p", "q", "v", "hz", "dips", "it.p", "it.q", "it.on", "it.v", "it.backup", "cooling.p", "cooling.q",
        "cooling.on", "cooling.v", "cooling.missing")}
    (line,) = [line for line in grid(qt.DataCenter(fit=0.7)).summary().splitlines() if "data center" in line]
    assert "100 MW and" in line and line.endswith("Mvar at 230 kV, 70 % IT, 20 % cooling, 10 % other")
    assert repr(qt.DataCenter()) == "DataCenter()"
    assert repr(qt.DataCenter(lockout=3, it=qt.PERC1(np=1))) == "DataCenter(it=PERC1(np=1), lockout=3)"


@pytest.mark.parametrize("kind, given, message", [
    (qt.PERC1, dict(vcease_pu=0.9, vrecon_pu=0.8), "PERC1: vcease_pu must not be larger than vrecon_pu"),
    (qt.PERC1, dict(ipmin_pu=2.0), "PERC1: ipmin_pu must not be larger than ipmax_pu"),
    (qt.PERC1, dict(fcease=1.1), "PERC1: fcease must lie between 0 and 1"),
    (qt.PERC1, dict(lfm=0), "PERC1: lfm must be positive"),
    (qt.PERC1, dict(tt_s=-1), "PERC1: tt_s must be finite and not negative"),
    (qt.PERC1, dict(np=math.nan), "PERC1: np must be finite"),
    (qt.PERC1, dict(dbfl_pu=0.1), "PERC1: dbfl_pu must not be positive"),
    (qt.PERC1, dict(kvq=1, tvq_s=0), "PERC1: with kvq the time constant tvq_s must be positive"),
    (qt.PERC2, dict(low=[(0.9,)]), "PERC2: low needs a limit and a time in seconds for every point"),
    (qt.PERC2, dict(high=[(1.1, -1)]), "PERC2: high needs positive limits and times that are not negative"),
    (qt.PERC2, dict(slow=58), "PERC2: slow needs a limit and a time in seconds$"),
    (qt.PERC2, dict(vhrecon_pu=0.6), "PERC2: vhrecon_pu and vhcease_pu must be larger than vrecon_pu"),
    (qt.PERC2, dict(imax_pu=0), "PERC2: imax_pu must be positive"),
    (qt.DataCenter, dict(fit=0.9), "DataCenter: fit and fcooling together must be more than 0 and at most 1"),
    (qt.DataCenter, dict(fit=0, fcooling=0), "DataCenter: fit and fcooling together must be more than 0"),
    (qt.DataCenter, dict(watch="phase"), "DataCenter: watch must be 'positive' or 'phases', not 'phase'"),
    (qt.DataCenter, dict(lockout=1.5), "DataCenter: lockout must be a whole number"),
    (qt.DataCenter, dict(pll_hz=0), "DataCenter: pll_hz must be finite and positive"),
])
def test_wrong_data(kind, given, message):
    with pytest.raises(ValueError, match=message):
        kind(**given)


def test_wrong_types_and_places():
    for kind, given in ((qt.PERC1, dict(vcease_pu="low")), (qt.PERC2, dict(imax_pu=True)), (qt.DataCenter, dict(it=1)),
                        (qt.DataCenter, dict(xxf_pu=None))):
        with pytest.raises(TypeError, match="must be a"):
            kind(**given)
    with pytest.raises(TypeError, match="DC: model must be a qtransient.DataCenter, not PERC1"):
        grid(qt.PERC1())
    for options, message in ((dict(p=0), "p_w must be finite and positive"), (dict(q_var=math.inf), "q_var must be"),
                             (dict(hold_s=-1), "hold_s must be finite and not negative"),
                             (dict(group="Yn"), "group"), (dict(q_var=2e9), "per unit of voltage would be left")):
        with pytest.raises(ValueError, match=message):
            grid(**options)
    net = grid()
    with pytest.raises(ValueError, match="duplicate element name 'DC'"):
        net.add_data_center("DC", list(ABC), p_w=1e6, rated_v=RATED, frequency_hz=60)
    for nodes in ("abc", ["a", "b"], ["a", "a", "b"], ["a", "b", "0"]):
        with pytest.raises(ValueError, match="node"):
            net.add_data_center("X", nodes, p_w=1e6, rated_v=RATED, frequency_hz=60)


def test_validation_table_is_current(study):
    """The table in the repository has a row for every case, quantity and time step of the script."""
    with (EXAMPLES.parent / "benchmarks" / "data_center.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(row["case"], row["quantity"], float(row["dt_s"])) for row in rows}
    wanted = {(case, quantity, dt) for case, (_, model, _) in study.CASES.items()
              for quantity, _ in study.quantities(model) for dt in study.STEPS}
    assert wanted <= keys and len(rows) == len(wanted) + 5


# --------------------------------------------------------------------- a detailed model in PSCAD
@pytest.fixture(scope="module")
def against_pscad():
    """The script that compares with the archived results of DC-EMT, a model with 40 power supplies and 40 drives."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES / "pscad"))
        yield importlib.import_module("compare_data_center_with_pscad")


def test_the_power_is_that_of_a_detailed_model_in_pscad(against_pscad):
    """The diode bridge of the drives explains what a constant power does not show."""
    row, pscad, ours = against_pscad.compare("ride_through", bridge=True)
    assert float(row["largest_mw"]) < 2.5 and np.abs(ours["mP_pcc"] - pscad["mP_pcc"]).mean() < 0.5
    assert 79 < float(row["highest_mw"]) < 80 and 79 < float(row["highest_pscad_mw"]) < 80
    assert float(row["largest_dc_v"]) < 5  # of 674 V
    assert not pscad["UPS_mode"].any() and not ours["UPS_mode"].any()
    alone, *_ = against_pscad.compare("ride_through", bridge=False)
    assert 20 < float(alone["largest_mw"]) < 30 and float(alone["highest_mw"]) < 58


def test_archived_comparison_with_pscad(against_pscad):
    """In all dips the power supplies leave and return at the same time. The table in the repository is complete."""
    with (EXAMPLES / "pscad" / "pscad_data_center_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [name for name, _ in against_pscad.CASES if name != "half_step"]
    assert [(row["case"], row["drives"]) for row in rows] == [
        (name, drives) for name in names for drives in ("constant power", "diode bridge")]
    for row in rows:
        for event in ("leave", "return"):
            ours, pscad = row[f"{event}_s"], row[f"{event}_pscad_s"]
            assert ours == pscad == "" if row["case"] == "ride_through" else abs(float(ours) - float(pscad)) < 2e-3
        assert float(row["largest_mw"]) < (5 if row["drives"] == "diode bridge" else 30)
