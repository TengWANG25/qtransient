"""Drives with a diode bridge in a data center: harmonics, DC link, start in steady state, logic and neighbors.

test_data_center.py compares them with ideal diodes and with PSCAD.
"""

from math import pi, sqrt

import numpy as np
import pytest

import qtransient as qt
from qtransient import _harmonics
from test_data_center import ABC, RATED, at, faults, grid, powers

N = 360  # steps per cycle
DT = 1 / 60 / N
VFD = qt.VFD()
QUICK = qt.VFD(trecon_s=0.05, tramp_s=0.1)
ALL = dict(fit=0.0, fcooling=1.0)  # no IT equipment


def cycle(wave, k):
    """The samples of a cycle. Negative numbers count from the end."""
    return wave[:-1].reshape(-1, N)[k]


def distortion(wave):
    """Total harmonic distortion of the last cycle, and the shares of the harmonics."""
    parts = np.abs(np.fft.rfft(cycle(wave, -1)))
    return sqrt((parts[2:] ** 2).sum()) / parts[1], parts / parts[1]


# --------------------------------------------------------------------------------- physics
@pytest.mark.parametrize("reactor_pu, least, most", [(0.03, 0.38, 0.46), (0.05, 0.30, 0.37)])
def test_harmonics_are_those_of_published_drives(reactor_pu, least, most):
    """Manufacturers name 30 to 45 % for bridges with six pulses, and 35 % with reactors of 5 %."""
    for lfm in (0.8, 1.0):
        model = qt.DataCenter(cooling=qt.VFD(lfm=lfm, reactor_pu=reactor_pu), xxf_pu=0.0, **ALL)
        run = qt.simulate(grid(model, z=1e-5 + 1e-4j), DT, 2 / 60, start="steady")
        total, parts = distortion(run.i("DC.cooling.a"))
        assert least < total < most
        assert parts[5] > parts[7] > parts[13] and parts[[2, 3, 4, 6, 8, 9, 10, 12]].max() < 2e-3


def test_a_phase_shift_of_30_degrees_cancels_harmonics():
    """Two data centers at one bus, one of them behind a transformer with another vector group."""
    shares = {}
    for group in ("Dyn1", "YNyn0"):
        net = grid(qt.DataCenter(cooling=VFD), p=50e6)
        net.add_data_center("DC2", list(ABC), p_w=50e6, rated_v=RATED, frequency_hz=60, group=group,
                            model=qt.DataCenter(cooling=VFD))
        run = qt.simulate(net, DT, 3 / 60, start="steady")
        shares[group] = distortion(run.i("La"))[1]
    assert shares["Dyn1"][5] > 0.03 and shares["Dyn1"][7] > 0.01
    assert shares["YNyn0"][[5, 7]].max() < 5e-4 and shares["YNyn0"][11] > 1e-3


def test_the_capacitors_supply_the_motors():
    """Without a grid the DC voltage falls as the energy of the capacitors tells, until the inverters stop."""
    net, model = qt.Circuit("breaker"), qt.DataCenter(cooling=qt.VFD(storage_s=0.05), xxf_pu=0.0, **ALL)
    for k, x in enumerate(ABC):
        net.add_voltage_source(f"V{x}", f"s{x}", "0", qt.sine(480 * sqrt(2 / 3), 60, -120 * k), r_series=1e-4)
        net.add_inductor(f"L{x}", f"s{x}", f"h{x}", 1e-6).add_switch(f"B{x}", f"h{x}", x, on_ohm=1e-5)
    net.add_data_center("DC", list(ABC), p_w=1e6, rated_v=480, frequency_hz=60, model=model)

    def relay(now):
        if now.t >= 0.05:
            for x in ABC:
                now.trip(f"B{x}")
    run = qt.simulate(net, 50e-6, 0.15, start="steady", control=relay)
    s, drives = run.signals, net._controlled["DC"].drives
    amps = np.abs([run.i(f"DC.cooling.{x}") for x in ABC]).max(axis=0)
    last, stop = np.flatnonzero(amps > 1e-2 * amps.max())[-1], np.argmax(s["DC.cooling.on"] == 0)
    seconds = (s["DC.cooling.v"][last] ** 2 - 0.65 ** 2) * 0.05 / drives.motors
    assert run.t[stop] - run.t[last] == pytest.approx(seconds, rel=0.02) and 0.03 < seconds < 0.04
    assert s["DC.cooling.v"][-1] == pytest.approx(0.65, abs=2e-3)  # nothing discharges the capacitors afterwards
    assert s["DC.cooling.missing"][-1] == pytest.approx(drives.motors * drives.va)


def test_diodes_block_in_a_dip_and_charge_the_capacitors_after_it():
    """The voltage falls to 80 % for 0.2 s. The motors get their power all the time."""
    net = qt.Circuit("dip")
    for k, x in enumerate(ABC):
        def wave(t, sine=qt.sine(sqrt(2 / 3) * RATED, 60, -120 * k)):
            return sine(t) * (0.8 if 0.1 <= t < 0.3 else 1)
        wave.before_start = qt.sine(sqrt(2 / 3) * RATED, 60, -120 * k)
        net.add_voltage_source(f"V{x}", f"s{x}", "0", wave, r_series=1.0).add_inductor(f"L{x}", f"s{x}", x, 40e-3)
    net.add_data_center("DC", list(ABC), p_w=100e6, rated_v=RATED, frequency_hz=60,
                        model=qt.DataCenter(cooling=VFD))
    run = qt.simulate(net, DT, 0.5, start="steady")
    s, motors = run.signals, net._controlled["DC"].drives.motors * net._controlled["DC"].drives.va
    p = s["DC.cooling.p"][:-1].reshape(-1, N).mean(axis=1) / motors
    assert p[0] == pytest.approx(1.01, abs=2e-3)  # 1 % are losses
    assert p[6] < 0.2 and p[7:18] == pytest.approx(1.015, abs=0.03)
    assert p.max() == p[18] > 1.8 and p[20:] == pytest.approx(1.01, abs=5e-3)
    assert s["DC.cooling.on"].min() == 1 and np.abs(s["DC.cooling.missing"]).max() < 2e-3 * motors
    assert 0.7 < s["DC.cooling.v"].min() < 0.8 * s["DC.cooling.v"][0]


def losses(run, drives):
    """Losses in the reactors and diodes in the first cycle."""
    return 0.01 * drives.low_v ** 2 / drives.va * sum((run.i(f"DC.cooling.{x}")[:N] ** 2).mean() for x in ABC)


def test_the_power_goes_to_the_motors_and_into_losses():
    net = grid(qt.DataCenter(cooling=VFD, fit=0.5, fcooling=0.5))
    run, drives = qt.simulate(net, DT, 2 / 60, start="steady"), net._controlled["DC"].drives
    taken = cycle(run.signals["DC.cooling.p"], 0).mean()
    assert taken == pytest.approx(drives.motors * drives.va + losses(run, drives), rel=5e-4)
    assert taken == pytest.approx(50e6, rel=5e-3)


def test_inverters_stop_and_return():
    """They wait until the DC voltage has been high for some time. The capacitors charge before that."""
    run = qt.simulate(grid(qt.DataCenter(cooling=QUICK)), 50e-6, 0.5, start="steady", events=faults((0.1, 0.18)))
    s = run.signals
    stop, back = run.t[np.argmax(s["DC.cooling.on"] == 0)], run.t[np.argmax(np.diff(s["DC.cooling.on"]) > 0)]
    charged = run.t[np.argmax((run.t > 0.18) & (s["DC.cooling.v"] >= 0.9))]
    assert 0.11 < stop < 0.14 and back - charged == pytest.approx(QUICK.trecon_s, abs=2e-3)
    assert at(run, "cooling.on", back + 0.05) == pytest.approx(0.5, abs=2e-3)
    assert at(run, "cooling.p", 0.175) < 1e4 < 1e6 < s["DC.cooling.p"][(run.t > 0.18) & (run.t < 0.2)].max()
    assert s["DC.cooling.on"][-1] == 1 and s["DC.cooling.missing"][0] == pytest.approx(0, abs=1)
    assert s["DC.cooling.missing"][round(0.17 / 50e-6)] == pytest.approx(0.79 * s["DC.cooling.p"][:333].mean() / 0.8,
                                                                         rel=0.01)


# --------------------------------------------------------------------------- start in steady state
STARTS = {
    "default": (dict(), dict()),
    "reactive power": (dict(), dict(q_var=-20e6, group="YNd11")),
    "feeder": (dict(xxf_pu=0.0, rfdr_pu=0.01, xfdr_pu=0.04, watch="phases"), dict()),
    "no transformer": (dict(xxf_pu=0.0, damping_pu=0.0), dict()),
    "only drives": (dict(xxf_pu=0.0, **ALL), dict()),
    "59.4 Hz": (dict(), dict(hertz=59.4)),
    "half load": (dict(fit=0.5, fcooling=0.5), dict(cooling_load=0.5)),
    "no reactor": (dict(cooling=qt.VFD(reactor_pu=0.0)), dict()),
    # Filter and transformer are close to resonance with the fifth and the seventh harmonic
    "resonance": (dict(cooling=qt.VFD(lfm=1.0, reactor_pu=0.01, ipmax_pu=2.0), fit=0.4, fcooling=0.6, xxf_pu=0.1,
                       rfdr_pu=0.01, xfdr_pu=0.03, capacitor_pu=0.1), dict(z=0.01 + 0.1j)),
}


@pytest.mark.parametrize("name", STARTS)
def test_every_cycle_is_like_the_first(name):
    data, options = STARTS[name]
    hertz = options.get("hertz", 60.0)
    net = grid(qt.DataCenter(**{"cooling": VFD, **data}), **options)
    run = qt.simulate(net, 1 / hertz / N, 10 / hertz, start="steady")
    s, (p, q) = run.signals, powers(run)
    for wave, share in ((run.i("DC.a"), 5e-3), (s["DC.cooling.v"], 2e-4), (s["DC.v"], 2e-3)):
        assert np.abs(cycle(wave, 0) - cycle(wave, -1)).max() < share * np.abs(cycle(wave, -1)).max()
    assert cycle(p, 0).mean() == pytest.approx(cycle(p, -1).mean(), abs=1e5)
    assert cycle(q, 0).mean() == pytest.approx(cycle(q, -1).mean(), abs=1e5)
    assert name == "half load" or cycle(p, 0).mean() == pytest.approx(100e6, rel=0.02)  # with losses by harmonics
    assert run.residual[1:].max() < 1e-10
    if "watch" in data:  # RMS values over one cycle
        assert np.ptp(s["DC.it.v"]) < 1e-3


def test_drives_without_a_load():
    """Nothing flows, and the capacitors have the highest voltage between two phases."""
    run = qt.simulate(grid(qt.DataCenter(cooling=VFD), cooling_load=0.0), DT, 5 / 60, start="steady")
    s, rated = run.signals, run.signals["DC.it.p"].mean()
    assert np.abs(s["DC.cooling.p"]).max() < 1e-4 * rated and np.ptp(s["DC.cooling.v"]) < 1e-4
    assert s["DC.cooling.v"][0] == pytest.approx(sqrt(2) * s["DC.v"][0] / 480 * pi / 3 / sqrt(2), rel=2e-3)


def test_start_from_zero_reaches_the_same_point():
    """The DC link is charged, and nothing stops while the voltages build up."""
    steady = qt.simulate(grid(qt.DataCenter(cooling=VFD)), DT, 2 / 60, start="steady").signals
    rest = qt.simulate(grid(qt.DataCenter(cooling=VFD)), DT, 30 / 60)
    s = rest.signals
    assert s["DC.cooling.on"].min() == s["DC.it.on"].min() == 1 and s["DC.cooling.v"].min() > 0.8
    for name in ("p", "v", "it.p", "cooling.p", "cooling.v"):
        assert cycle(s[f"DC.{name}"], -1).mean() == pytest.approx(cycle(steady[f"DC.{name}"], 0).mean(), rel=5e-4)


def with_motors():
    """Motors, a composite load and a solar plant at the same bus."""
    net, ohm = qt.Circuit("motors"), 4160 ** 2 / 40e6
    motor = dict(rated_v=4160, frequency_hz=60, poles=4, stator_r_pu=0.01, stator_x_pu=0.1, magnetizing_x_pu=3,
                 rotor_r_pu=0.01, rotor_x_pu=0.1, inertia_s=1, running=True)
    for k, x in enumerate(ABC):
        net.add_voltage_source(f"V{x}", f"s{x}", "0", qt.sine(4160 * sqrt(2 / 3), 60, -120 * k), r_series=0.005 * ohm)
        net.add_inductor(f"L{x}", f"s{x}", x, 0.05 * ohm / (2 * pi * 60))
    net.add_induction_motor("M", list(ABC), rated_va=3e6, load_pu=0.8, **motor)
    net.add_composite_load("Z", list(ABC), p_w=5e6, q_var=1e6, rated_v=4160, frequency_hz=60)
    net.add_grid_following_inverter("PV", list(ABC), rated_va=5e6, rated_v=4160, frequency_hz=60, p_w=3e6)
    return net.add_data_center("DC", list(ABC), p_w=10e6, rated_v=4160, frequency_hz=60,
                               model=qt.DataCenter(cooling=VFD))


def with_an_inverter():
    """A grid-forming inverter feeds the data center alone, so its droop decides on the frequency."""
    net = qt.Circuit("island")
    net.add_grid_forming_inverter("G", list(ABC), rated_va=200e6, rated_v=34.5e3, frequency_hz=60, p_w=90e6,
                                  p_droop_pu=0.02, q_droop_pu=0.05)
    return net.add_data_center("DC", list(ABC), p_w=100e6, rated_v=34.5e3, frequency_hz=60,
                               model=qt.DataCenter(cooling=VFD))


def with_a_generator():
    """A turbine with its governor and its exciter feeds two data centers."""
    net = qt.Circuit("turbine")
    net.add_synchronous_generator(
        "G", list(ABC), rated_va=555e6, rated_v=24e3, frequency_hz=60, poles=2, xd_pu=1.81, xq_pu=1.76, xd1_pu=0.30,
        xq1_pu=0.65, xd2_pu=0.23, xq2_pu=0.25, xl_pu=0.15, ra_pu=0.003, td10_s=8.0, tq10_s=1.0, td20_s=0.03,
        tq20_s=0.07, inertia_s=3.5, p_w=300e6, exciter=qt.SEXS(k=100), governor=qt.TGOV1())
    for name, model in (("DC", qt.DataCenter(cooling=VFD)), ("DC2", qt.DataCenter(cooling=qt.VFD(reactor_pu=0.05)))):
        net.add_data_center(name, list(ABC), p_w=150e6, rated_v=24e3, frequency_hz=60, model=model)
    return net


@pytest.mark.parametrize("build, name", [(with_motors, "M.p"), (with_an_inverter, "G.p"), (with_a_generator, "G.p")])
def test_other_devices_begin_in_step(build, name):
    """They take or give the harmonics of the bridge, and their powers stay as they are."""
    run = qt.simulate(build(), DT, 12 / 60, start="steady")
    for signal, share in ((name, 1e-3), ("DC.p", 1e-3), ("DC.cooling.v", 1e-3), ("DC.cooling.p", 3e-3)):
        first, last = (cycle(run.signals[signal], k).mean() for k in (0, -1))
        assert first == pytest.approx(last, rel=share), signal
    assert distortion(run.i("DC.a"))[1][5] > 0.02
    assert np.abs(cycle(run.signals["DC.cooling.v"], 0) - cycle(run.signals["DC.cooling.v"], 1)).max() < 1e-3


def test_data_centers_of_a_power_flow_case():
    """Both take the power of their load, up to what the harmonics change."""
    from qtransient import powerflow as pf

    pypower = pytest.importorskip("pypower.api")
    case = pf.from_ppc(pypower.case9(), "WSCC 9-bus")
    net = pf.to_circuit(case, frequency_hz=60, loads={5: qt.DataCenter(cooling=VFD), 9: qt.DataCenter()})
    run = qt.simulate(net, 50e-6, 0.05, start="steady")
    for bus, watts in ((5, 90e6), (9, 125e6)):
        assert run.signals[f"data center {bus}.p"][:333].mean() == pytest.approx(watts, rel=5e-3)


# -------------------------------------------------------------------------------- use
def test_set_points():
    net = grid(qt.DataCenter(cooling=VFD, fit=0.5, fcooling=0.5), cooling_load=lambda t: 1.0 if t < 0.1 else 0.6)

    def control(now):
        if now.t >= 0.25:
            now.set("DC.cooling", 0.2)
    run = qt.simulate(net, DT, 24 / 60, start="steady", control=control)
    s, drives = run.signals, net._controlled["DC"].drives
    for k, order in ((0, 1.0), (13, 0.6), (-1, 0.2)):  # the losses fall with the square of the current
        wanted = drives.motors * drives.va * order * (1 + 0.0102 * order)
        assert cycle(s["DC.cooling.p"], k).mean() == pytest.approx(wanted, rel=3e-3)
    assert s["DC.cooling.v"][-1] > s["DC.cooling.v"][0]  # less current, less voltage drop


def test_random_data_stay_within_bounds():
    """Random drives, grids and faults that end at current zeros."""
    rng = np.random.default_rng(3)

    def one_of(*values):
        return values[rng.integers(len(values))]

    for _ in range(12):
        low = rng.uniform(0.3, 0.85)
        cooling = qt.VFD(lfm=one_of(0.5, 0.8, 1.0), reactor_pu=one_of(0, 0.01, 0.05), resistance_pu=one_of(0.002, 0.03),
                         storage_s=one_of(0.005, 0.03, 0.1), ipmax_pu=2.0, vcease_pu=low, tcease_s=one_of(0, 0.01),
                         vrecon_pu=rng.uniform(low, 0.95), trecon_s=one_of(0, 0.03), tramp_s=one_of(0, 0.03),
                         fcease=one_of(1, 0.6), frecon=one_of(1, 0.5))
        fit = one_of(0.0, 0.4, 0.8)
        model = qt.DataCenter(cooling=cooling, fit=fit, fcooling=one_of(0.2, 1 - fit), xxf_pu=one_of(0, 0.05, 0.1),
                              watch=one_of("positive", "phases"), it=qt.PERC1(trecon_s=0.03, tramp_s=0.05),
                              capacitor_pu=one_of(0.02, 0.1), damping_pu=one_of(0, 0.5))
        phases, z = one_of("abc", "a", "bc"), complex(0.1, 1) * rng.uniform(0.02, 0.15)
        net = grid(model, z=z, fault_ohm=10 ** rng.uniform(-1, 2), uneven=one_of(0, 0.05))

        def clear(now, phases=phases):
            if now.t >= 0.1:
                for x in phases:
                    now.trip(f"fault {x}")

        run = qt.simulate(net, one_of(50e-6, 100e-6, 200e-6), 0.2, start=one_of("steady", "rest"), control=clear,
                          events=[qt.SwitchEvent(0.05, f"fault {x}", True) for x in phases])
        rated, nodes = (480, [f"DC.low.{x}" for x in ABC]) if model.xxf_pu else (RATED, ABC)
        assert max(np.abs(run.v(node)).max() for node in nodes) < 1.9 * sqrt(2 / 3) * rated, model
        assert all(np.isfinite(signal).all() for signal in run.signals.values()), model
        assert 0 <= run.signals["DC.cooling.v"].min() <= run.signals["DC.cooling.v"].max() < 1.8, model


def test_names_of_results():
    net = grid(qt.DataCenter(cooling=VFD))
    run = qt.simulate(net, 50e-6, 1e-3, start="steady", keep=["DC", "DC.cooling.*"])
    assert sorted(run.currents) == [*(f"DC.{x}" for x in ABC), *(f"DC.cooling.{x}" for x in ABC)]
    assert {name for name in run.signals if "cooling" in name} == {
        f"DC.cooling.{name}" for name in ("p", "q", "on", "v", "missing")}
    assert sum(run.i(f"DC.cooling.{x}") for x in ABC) == pytest.approx(0, abs=0.1)  # leakage, of 30 kA
    assert not run.events  # the diodes inside do not appear
    (line,) = [line for line in net.summary().splitlines() if "data center" in line]
    assert line.endswith("80 % IT, 20 % cooling with a diode bridge")
    assert repr(qt.DataCenter(cooling=qt.VFD(storage_s=0.05))) == "DataCenter(cooling=VFD(storage_s=0.05))"


def test_only_the_default_solver():
    """The diodes change the matrix of the network."""
    with pytest.raises(ValueError, match="need the default solver"):
        qt.simulate(grid(qt.DataCenter(cooling=VFD)), 50e-6, 0.01, solver=qt.LUSolver())


@pytest.mark.parametrize("given, message", [
    (dict(lfm=0), "VFD: lfm must be finite and positive"),
    (dict(storage_s=0), "VFD: storage_s must be finite and positive"),
    (dict(reactor_pu=-0.1), "VFD: reactor_pu must be finite and not negative"),
    (dict(trecon_s=float("inf")), "VFD: trecon_s must be finite"),
    (dict(fcease=1.2), "VFD: fcease must lie between 0 and 1"),
    (dict(vcease_pu=0.95), "VFD: vcease_pu must not be larger than vrecon_pu"),
])
def test_wrong_data(given, message):
    with pytest.raises(ValueError, match=message):
        qt.VFD(**given)


def test_errors(monkeypatch):
    for given in (dict(lfm="high"), dict(frecon=True)):
        with pytest.raises(TypeError, match="VFD: .* must be a number"):
            qt.VFD(**given)
    with pytest.raises(TypeError, match="DataCenter: it must be a PERC1 or a PERC2, not VFD()"):
        qt.DataCenter(it=VFD)
    with pytest.raises(TypeError, match="DataCenter: cooling must be a PERC1, a PERC2 or a VFD, not None"):
        qt.DataCenter(cooling=None)
    with pytest.raises(ValueError, match="DC: q_var needs IT equipment"):
        grid(qt.DataCenter(cooling=VFD, **ALL), q_var=10e6)
    with pytest.raises(ValueError, match="DC: at 1 per unit of voltage the drives need a DC current of 0.79.*ipmax_pu"):
        grid(qt.DataCenter(cooling=qt.VFD(ipmax_pu=0.7)))
    with pytest.raises(ValueError, match="no steady state: the drives 'DC.cooling' need a DC current of 1.18.*is 1.1"):
        qt.simulate(grid(qt.DataCenter(cooling=VFD), cooling_load=1.4), DT, 1e-3, start="steady")
    monkeypatch.setattr(_harmonics, "ROUNDS", 1)
    with pytest.raises(ValueError, match="found no steady state for the harmonics of the diode bridges of 'DC'"):
        qt.simulate(grid(qt.DataCenter(cooling=VFD)), DT, 1e-3, start="steady")
