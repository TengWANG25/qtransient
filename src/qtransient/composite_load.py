"""Composite load model of WECC: the motors, air conditioners, electronics and other loads of a feeder.

:meth:`qtransient.Circuit.add_composite_load` puts the transformer of a substation, a feeder and
its compensation into the circuit. All loads at the end of the feeder together are one model whose
equations the simulation solves with those of the network:

* Motors A, B and C are three-phase motors with two cages, as in :mod:`qtransient.motor`.
* Motors D are the single-phase motors of air conditioners, one group for each phase. A running
  group takes the active and reactive power that belong to the voltage of its phase. A stalled one
  is a resistance and a reactance in series.
* The electronic and the static load also take powers that belong to the voltage of each phase.

A narrow filter in every phase tells the fundamental of the voltage and its size. :class:`Loads`
calculates all composite loads of a circuit at once. After every sample it works the relays, the
contactors and the thermal protection, which decide how much of each load is connected.

docs/composite_load.md has the equations, the sources, the checks and the limits.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field, fields
from types import SimpleNamespace

import numpy as np

from . import transformer
from ._loads import SIGNALS, WIDTH, Air, Loads, Static
from ._operating import BACK, TURN, Device
from .models import Model, Placed, Running
from .motor import LEAK, Motor, MotorAtWork, windings

#: The feeder becomes shorter if the voltage at its end would be lower than this at the start.
LEAST = 0.95
#: Leakage reactance of a three-phase motor whose data have none, as a share of the subtransient reactance, or of the
#: transient one if the motor has a single cage. PSS/E does the same.
LEAKAGE, SINGLE = 0.8, 0.6
#: Magnetizing current of the transformer in per unit. The data have none, but coupled coils need a little.
MAGNETIZING = 1e-7
#: Voltage between phases on the feeder, if the bus has at least twice as much.
FEEDER_V = 12.47e3


@dataclass(frozen=True, repr=False)
class CMLDMotor:
    """Data of one of the three-phase motors A, B and C of a composite load, see :class:`CMLD`.

    The names are those of the WECC specification. Per-unit values refer to the rating of the motor, which is its
    power at the start over the load factor ``lf``.

    Parameters
    ----------
    lf : float
        Load factor: power at the start over the rating.
    rs_pu, ls_pu, lp_pu, lpp_pu : float
        Resistance of the stator, and the synchronous, transient and subtransient reactance.
    tpo_s, tppo_s : float
        Transient and subtransient time constant with an open stator. With ``tppo_s=0`` or
        ``lpp_pu=lp_pu`` the motor has a single cage.
    h_s, etrq : float
        Inertia constant, and the power of the speed with which the torque of the load grows.
    vtr1_pu, ttr1_s, ftr1, vrc1_pu, trc1_s : float
        If the voltage is below ``vtr1_pu`` for ``ttr1_s``, the share ``ftr1`` of the motors trips. It comes back
        when the voltage has been above ``vrc1_pu`` for ``trc1_s``.
    vtr2_pu, ttr2_s, ftr2, vrc2_pu, trc2_s : float
        The same for a second share.
    ll_pu : float, optional
        Leakage reactance of the stator. By default 0.8 times the subtransient reactance, or 0.6 times the
        transient one of a motor with a single cage, as in PSS/E.
    """

    lf: float = 0.75
    rs_pu: float = 0.04
    ls_pu: float = 1.8
    lp_pu: float = 0.12
    lpp_pu: float = 0.104
    tpo_s: float = 0.095
    tppo_s: float = 0.0021
    h_s: float = 0.1
    etrq: float = 0.0
    vtr1_pu: float = 0.65
    ttr1_s: float = 0.1
    ftr1: float = 0.2
    vrc1_pu: float = 0.1
    trc1_s: float = 9999.0
    vtr2_pu: float = 0.5
    ttr2_s: float = 0.02
    ftr2: float = 0.75
    vrc2_pu: float = 0.65
    trc2_s: float = 0.1
    ll_pu: float | None = None

    def __repr__(self):
        return _short(self)

    @property
    def _single(self):
        return self.tppo_s <= 0 or self.lpp_pu >= self.lp_pu

    @property
    def _leakage(self):
        if self.ll_pu is not None:
            return self.ll_pu
        return SINGLE * self.lp_pu if self._single else LEAKAGE * self.lpp_pu

    def _check(self, name):
        _numbers(self, name, zero="rs_pu lpp_pu tppo_s etrq vtr1_pu ttr1_s ftr1 vrc1_pu trc1_s vtr2_pu ttr2_s ftr2 "
                                  "vrc2_pu trc2_s ll_pu", either="")
        lowest = self.lp_pu if self._single else self.lpp_pu
        if not self._leakage < lowest < self.ls_pu or not self.lp_pu < self.ls_pu:
            raise ValueError(f"{name}: the reactances have to rise in the order ll_pu, lpp_pu, lp_pu, ls_pu")
        if self.ftr1 + self.ftr2 > 1 + 1e-9:
            raise ValueError(f"{name}: ftr1 and ftr2 must not add up to more than 1")

    def _windings(self, w0):
        """Resistances and reactances of the stator and of the cages, which lie side by side."""
        leak = self._leakage
        core, first = self.ls_pu - leak, self.lp_pu - leak
        cage = 1 / (1 / first - 1 / core)
        ohms, x = [self.rs_pu, (cage + core) / (w0 * self.tpo_s)], np.full((2, 2), core)
        x[0, 0], x[1, 1] = self.ls_pu, core + cage
        if not self._single:
            cage = 1 / (1 / (self.lpp_pu - leak) - 1 / first)
            ohms.append((cage + first) / (w0 * self.tppo_s))
            x = np.pad(x, (0, 1), constant_values=core)
            x[2, 2] = core + cage
        return ohms, x


@dataclass(frozen=True, repr=False)
class CMLD:
    """Data of a composite load, with the names of the WECC specification, for :meth:`Circuit.add_composite_load`.

    The model is CMPLDW in PSLF and CMLDBLU2, CMLDARU2 and so on in PSS/E. The default values are those that NERC
    recommends as a first choice, with its example for a hot summer day: 25 % motors A, 15 % B, 5 % C and 15 % D,
    10 % electronic and 30 % static load. ``qt.CMLD(fmd=0.4, tstall_s=0.05)`` changes some of them.

    Voltages are in per unit, and so are impedances: on the base ``mva`` for the feeder, on the rating of the motors
    for these.

    Parameters
    ----------
    mva : float
        Base power in MVA if it is positive. A negative value gives the load factor, so that the base is the power
        of the load over it. 0 stands for a load factor of 0.8.
    bss_pu, rfdr_pu, xfdr_pu, xxf_pu : float
        Susceptance of a capacitor at the substation, resistance and reactance of the feeder and reactance of the
        transformer. What is zero does not exist.
    tfixhs, tfixls : float
        Fixed taps of the transformer on the side of the bus and of the feeder.
    ltc : int
        If this is not 0, the start chooses the tap between ``tmin`` and ``tmax``, in steps of ``step``, whose
        voltage is closest to the middle of ``vmin_pu`` and ``vmax_pu``. ``rcmp_pu`` and ``xcmp_pu`` move the point
        with this voltage along the feeder. The tap stays there during a run.
    fma, fmb, fmc, fmd, fel : float
        Shares of the motors A, B, C and D and of the electronic load in the power at the end of the feeder. The
        rest is static load.
    pfel, vd1_pu, vd2_pu, frcel : float
        Electronic load: its power factor, the voltages at which the first and the last device switches off, and the
        share that comes back with the voltage.
    pfs, p1e, p1c, p2e, p2c, pfrq, q1e, q1c, q2e, q2c, qfrq : float
        Static load: its power factor and its characteristic P = P0 (p1c V^p1e + p2c V^p2e + 1 - p1c - p2c)
        (1 + pfrq df), and the same for Q. A negative power factor stands for a load that delivers reactive power.
    motor_a, motor_b, motor_c : CMLDMotor
        Data of the three-phase motors.
    lfmd, comppf : float
        Air conditioners: load factor and power factor.
    vstall_pu, tstall_s, rstall_pu, xstall_pu : float
        They stall when the voltage is below ``vstall_pu`` for ``tstall_s``, and then have this impedance. A
        negative time stands for the inverse-time characteristic of the specification.
    frst, vrst_pu, trst_s : float
        Share of them that restarts when the voltage has been above ``vrst_pu`` for ``trst_s``.
    fuvr, vtr1_pu, ttr1_s, vtr2_pu, ttr2_s : float
        Share with an undervoltage relay, and the voltages and times of its two levels. It stays off.
    vc1off_pu, vc2off_pu, vc1on_pu, vc2on_pu : float
        The contactors begin to open at ``vc1off_pu`` and are all open at ``vc2off_pu``. They begin to close at
        ``vc2on_pu`` and are all closed at ``vc1on_pu``.
    tth_s, th1t, th2t : float
        Time constant with which the motors heat up, and the temperatures at which the first and the last one trips.
        None trips if ``th2t`` is not above ``th1t``.
    tv_s, tf_s : float
        Time constants with which contactors and relays see the voltage, and with which loads see the frequency.
    lfadj, kp1, np1, kq1, nq1, kp2, np2, kq2, nq2, vbrk_pu, cmpkpf, cmpkqf : float
        How ``vstall_pu`` and ``vbrk_pu`` depend on the load factor, and the characteristic of the running motors
        above and below the voltage ``vbrk_pu``.
    """

    mva: float = -1.0
    bss_pu: float = 0.0
    rfdr_pu: float = 0.04
    xfdr_pu: float = 0.04
    xxf_pu: float = 0.08
    tfixhs: float = 1.0
    tfixls: float = 1.0
    ltc: int = 1
    tmin: float = 0.9
    tmax: float = 1.1
    step: float = 0.00625
    vmin_pu: float = 0.9875
    vmax_pu: float = 1.0125
    rcmp_pu: float = 0.0
    xcmp_pu: float = 0.0
    fma: float = 0.25
    fmb: float = 0.15
    fmc: float = 0.05
    fmd: float = 0.15
    fel: float = 0.1
    pfel: float = 1.0
    vd1_pu: float = 0.65
    vd2_pu: float = 0.5
    frcel: float = 0.8
    pfs: float = 1.0
    p1e: float = 2.0
    p1c: float = 0.3
    p2e: float = 1.0
    p2c: float = 0.7
    pfrq: float = 0.0
    q1e: float = 2.0
    q1c: float = -0.5
    q2e: float = 1.0
    q2c: float = 1.5
    qfrq: float = -1.0
    motor_a: CMLDMotor = CMLDMotor()
    motor_b: CMLDMotor = CMLDMotor(
        rs_pu=0.03, lp_pu=0.19, lpp_pu=0.14, tpo_s=0.2, tppo_s=0.0026, h_s=0.5, etrq=2.0, vtr1_pu=0.55, ttr1_s=0.02,
        ftr1=0.3, vrc1_pu=0.65, trc1_s=0.05, vtr2_pu=0.5, ttr2_s=0.025, ftr2=0.3, vrc2_pu=0.6, trc2_s=0.05)
    motor_c: CMLDMotor = CMLDMotor(
        rs_pu=0.03, lp_pu=0.19, lpp_pu=0.14, tpo_s=0.2, tppo_s=0.0026, h_s=0.1, etrq=2.0, vtr1_pu=0.58, ttr1_s=0.03,
        ftr1=0.2, vrc1_pu=0.68, trc1_s=0.05, vtr2_pu=0.53, ttr2_s=0.03, ftr2=0.3, vrc2_pu=0.62, trc2_s=0.05)
    lfmd: float = 1.0
    comppf: float = 0.98
    vstall_pu: float = 0.5
    rstall_pu: float = 0.1
    xstall_pu: float = 0.1
    tstall_s: float = 0.033
    frst: float = 0.2
    vrst_pu: float = 0.95
    trst_s: float = 0.3
    fuvr: float = 0.1
    vtr1_pu: float = 0.6
    ttr1_s: float = 0.02
    vtr2_pu: float = 0.1
    ttr2_s: float = 9999.0
    vc1off_pu: float = 0.6
    vc2off_pu: float = 0.4
    vc1on_pu: float = 0.65
    vc2on_pu: float = 0.5
    tth_s: float = 15.0
    th1t: float = 0.7
    th2t: float = 1.9
    tv_s: float = 0.025
    tf_s: float = 0.05
    lfadj: float = 1.0
    kp1: float = 0.0
    np1: float = 1.0
    kq1: float = 6.0
    nq1: float = 2.0
    kp2: float = 12.0
    np2: float = 3.2
    kq2: float = 11.0
    nq2: float = 2.5
    vbrk_pu: float = 0.86
    cmpkpf: float = 1.0
    cmpkqf: float = -3.3

    def __post_init__(self):
        for name in "abc":
            motor = getattr(self, f"motor_{name}")
            if not isinstance(motor, CMLDMotor):
                raise TypeError(f"CMLD: motor_{name} must be a CMLDMotor, not {motor!r}")
            motor._check(f"CMLD.motor_{name}")
        _numbers(self, "CMLD", zero="bss_pu rfdr_pu xfdr_pu xxf_pu fma fmb fmc fmd fel vd1_pu vd2_pu frcel rstall_pu "
                 "frst vrst_pu trst_s fuvr vtr1_pu ttr1_s vtr2_pu ttr2_s vc1off_pu vc2off_pu vc1on_pu vc2on_pu tth_s "
                 "th1t th2t tv_s tf_s vstall_pu",
                 either="mva ltc rcmp_pu xcmp_pu pfel pfs p1e p1c p2e p2c pfrq q1e q1c q2e q2c qfrq comppf tstall_s "
                 "lfadj kp1 np1 kq1 nq1 kp2 np2 kq2 nq2 cmpkpf cmpkqf")
        for name in ("pfel", "pfs", "comppf"):
            if not 0 < abs(getattr(self, name)) <= 1:
                raise ValueError(f"CMLD: {name} must lie between -1 and 1 and not be 0")
        for name in ("frcel", "frst", "fuvr"):
            if getattr(self, name) > 1:
                raise ValueError(f"CMLD: {name} must lie between 0 and 1")
        for low, high in (("vd2_pu", "vd1_pu"), ("vc2off_pu", "vc1off_pu"), ("vc2on_pu", "vc1on_pu"),
                          ("vc1off_pu", "vc1on_pu"), ("vc2off_pu", "vc2on_pu"), ("tmin", "tmax"),
                          ("vmin_pu", "vmax_pu")):
            if getattr(self, low) > getattr(self, high):
                raise ValueError(f"CMLD: {low} must not be larger than {high}")

    def __repr__(self):
        return _short(self)

    @property
    def _motors(self):
        return self.motor_a, self.motor_b, self.motor_c

    def _shares(self):
        """Shares of the motors A to D, the electronic and the static load. Too large ones shrink together."""
        given = [self.fma, self.fmb, self.fmc, self.fmd, self.fel]
        total = max(sum(given), 1.0)
        return [*(share / total for share in given), max(1.0 - sum(given), 0.0)]


def _short(data):
    """What tells these data from the default ones."""
    own = [f"{each.name}={getattr(data, each.name)!r}" for each in fields(data)
           if getattr(data, each.name) != each.default]
    return f"{type(data).__name__}({', '.join(own)})"


def _numbers(data, name, zero, either):
    """Raise an error if a value is no finite number, or not positive although it has to be."""
    zero, either = zero.split(), either.split()
    for each in fields(data):
        value = getattr(data, each.name)
        if value is None or isinstance(value, CMLDMotor):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name}: {each.name} must be a number, not {value!r}")
        kind = "" if each.name in either else " and not negative" if each.name in zero else " and positive"
        if not math.isfinite(value) or kind and (value < 0 or value == 0 and each.name not in zero):
            raise ValueError(f"{name}: {each.name} must be finite{kind}")


def _reactive(factor):
    """Reactive over active power. A negative power factor stands for a load that delivers reactive power."""
    return math.tan(math.acos(factor))


def _through_the_transformer(data, power, volts):
    """Ratio of the transformer in per unit, and voltage and current behind it. The voltage at the bus has phase 0."""
    amps = (power / volts).conjugate()
    if not data.xxf_pu:
        return 1.0, complex(volts), amps
    amps *= data.tfixhs
    behind, tap, beside = volts / data.tfixhs - 1j * data.xxf_pu * amps, 1.0, data.tfixls - 1
    if data.ltc and data.vmax_pu > data.vmin_pu + 2 * data.step:
        aim, z = (data.vmin_pu + data.vmax_pu) / 2, complex(data.rcmp_pu, data.xcmp_pu)
        low, high = math.ceil((data.tmin - 1) / data.step - 1e-6), math.floor((data.tmax - 1) / data.step + 1e-6)
        tap = min((1 + data.step * k for k in range(low, high + 1)),
                  key=lambda tap: abs(abs(behind * (tap + beside) - z * amps / (tap + beside)) - aim), default=1.0)
    tap += beside
    return tap, behind * tap, amps / tap


def _along_the_feeder(data, volts, amps):
    """The share of the feeder that is left, and the voltage at its end.

    It becomes shorter if the voltage at the end would be too low, as the specification asks for.
    """
    fall = complex(data.rfdr_pu, data.xfdr_pu) * amps
    if not fall or abs(volts) <= LEAST:
        return 0.0, volts
    if abs(volts - fall) >= LEAST:
        return 1.0, volts - fall
    along = (volts.conjugate() * fall).real
    part = (along - math.sqrt(max(along ** 2 - abs(fall) ** 2 * (abs(volts) ** 2 - LEAST ** 2), 0.0))) / abs(fall) ** 2
    return part, volts - part * fall


class LoadEnd(Model):
    """All loads at the end of a feeder. :class:`qtransient._loads.Loads` has the equations.

    ``volts``, ``amps`` and ``va`` are the base values. The other attributes are in per unit.
    """

    terminals = "a", "b", "c"
    states = {f"_{k}": 0.0 for k in range(WIDTH)}
    _alternating = tuple(states)

    def __init__(self, name, data, *, va, line_v, frequency_hz, power_pu, start_pu, hold_s):
        self.data, self.va, self.line_v, self.hold_s = data, va, line_v, hold_s
        self.power_pu, self.start_pu = power_pu, start_pu
        self._w0 = w0 = 2 * math.pi * frequency_hz
        self.volts, self.amps = math.sqrt(2 / 3) * line_v, math.sqrt(2 / 3) * va / line_v
        self.shares = data._shares()
        *of_motors, of_air, of_electronic, of_static = (share * power_pu for share in self.shares)
        self.motors, self.ratings, self.torques, self.powers, speeds, reactive = [], [], [], [], [], 0.0
        for letter, given, p in zip("ABC", data._motors, of_motors):
            ohms, x = given._windings(w0)
            motor = Motor(rated_va=max(p, 1e-9) / given.lf * va, rated_v=line_v, frequency_hz=frequency_hz, poles=2,
                          ohms=ohms, reactances=x, inertia_s=given.h_s, load_pu=0.0)
            speed, torque, q = self._working(f"{name}: motors {letter}", motor, given)
            exponent = given.etrq
            motor.load_pu = torque if not exponent else (
                lambda t, speed, torque=torque, exponent=exponent: torque * max(speed, 0.0) ** exponent)
            motor.turn_from_the_start(speed, hold_s, hurry=True)
            self.motors.append(motor)
            self.ratings.append(p / given.lf)
            self.torques.append(torque)
            self.powers.append(exponent)
            speeds.append(speed)
            reactive += p / given.lf * q
        less = 1 + data.lfadj * (data.lfmd - 1)
        self.stall_pu, self.knee_pu, self.air_rating = data.vstall_pu * less, data.vbrk_pu * less, of_air / data.lfmd
        self.electronic = of_electronic, of_electronic * _reactive(data.pfel)
        one = np.ones((1, 1))
        p, q = (y.item() * start_pu ** 2 for y in Static(one, one, *(
            np.array([[[getattr(data, name) for name in names.split()]]], dtype=float) for names in (
                "p1c p2c q1c q2c", "p1e p2e q1e q2e"))).admittance(start_pu * one))
        if of_static and not p > 0:
            raise ValueError(f"{name}: the static load takes no active power at the voltage of the start")
        p0 = of_static / p if of_static else 0.0
        self.static = p0, p0 * _reactive(data.pfs)
        self.compensation_pu = 0.0  # susceptance that belongs to the loads, see add()
        self.states = {**self.states, **{f"_{18 + k}": speed for k, speed in enumerate(speeds)}}
        reactive += self.electronic[1] + self.static[1] * q
        if of_air:
            air = Air(*(value * one for value in (data.lfmd, data.comppf, start_pu, self.knee_pu)), *(
                np.array([[[getattr(data, name) for name in names.split()]]], dtype=float) for names in (
                    "kp2 kq2 kp1 kq1", "np2 nq2 np1 nq1")), data.rstall_pu, data.xstall_pu)
            reactive += self.air_rating * air.power(np.maximum(start_pu * one, air.meet))[1].item()
        self.reactive_pu = reactive  # power that all loads take together at the start

    def _working(self, name, motor, given):
        """Speed, torque and reactive power with which a motor takes its power at the voltage of the start."""
        ohms, x, volts = motor._ohms, motor._x.tolist(), self.start_pu

        def taken(slip):
            (flux, *_), (amps, *_) = windings(ohms, x, volts, 1 - slip, 1.0)
            return volts * amps.conjugate(), (flux.conjugate() * amps).imag

        slips = np.geomspace(1e-6, 1.0, 400).tolist()
        powers = [taken(slip)[0].real for slip in slips]
        most = next((k for k in range(1, 400) if powers[k] < powers[k - 1]), 399) - 1
        first = next((k for k in range(most + 1) if powers[k] >= given.lf), None)
        if first is None:
            raise ValueError(f"{name} can take at most {max(powers):.3g} per unit at {volts:.3g} times their rated "
                             f"voltage, which is less than their load factor {given.lf:g}")
        low, high = slips[first - 1] if first else 0.0, slips[first]
        for _ in range(100):
            middle = (low + high) / 2
            low, high = (middle, high) if taken(middle)[0].real < given.lf else (low, middle)
        power, torque = taken(high)
        speed = 1 - high
        return speed, torque / speed ** given.etrq, power.imag


class LoadAtWork(Device):
    """A composite load in steady state. Its motors turn with the speeds that belong to the voltage and their loads."""

    def __init__(self, running):
        model = self.model = running.model
        data = running.data
        super().__init__(running, data.nodes, data.back, model.volts, model.amps, model._w0)
        self.family, self.row = running.family, running.row
        self.motors = [(rating, MotorAtWork(SimpleNamespace(model=motor, data=SimpleNamespace(
            name=f"{data.name}.{letter}", nodes=data.nodes, back=data.back))))
            for letter, rating, motor in zip("ABC", model.ratings, model.motors)]
        self.drawing = [(rating, motor) for rating, motor in self.motors if rating]
        self.level, self.seen, self.takes = model.start_pu, None, 0j

    def admittance(self, volts):
        """What air conditioners, electronic and static load take in every phase, over the voltage."""
        family = self.family
        values = family.admittances(np.repeat([[volts]], family.count, axis=0) * np.ones(3), family.share, family.on)
        return complex(*values[self.row, :2])

    def drawn(self, v, field):
        """Current that all loads draw together."""
        self.level, self.family.heard[self.row] = abs(v), field.w / self.w0 - 1
        total = self.part * self.admittance(self.level) * v
        for rating, motor in self.drawing:
            motor.part, motor.second = self.part, self.second
            motor.turn(v, field)
            total += rating * motor.drawn(v, field)
        self.trouble = next((motor.trouble for _, motor in self.drawing if motor.trouble), None)
        return total

    def others(self, field):
        y = self.admittance(self.level)
        return y + sum(rating * motor.others(field)[0] for rating, motor in self.drawing), y

    def misses(self, v, i, u, field, more):
        seen = v, field.w, self.part, self.second
        if seen != self.seen:
            self.seen, self.takes = seen, self.drawn(v, field)
        return i + self.takes, 0.0

    def guess(self, v):
        return -self.part * complex(self.model.power_pu, -self.model.reactive_pu) * v / abs(v) ** 2

    def begin(self, v, i, u, field, zero):
        self.drawn(v, field)
        if self.trouble:
            raise ValueError(self.trouble)
        states = np.zeros(WIDTH)
        for k, (rating, motor) in enumerate(self.motors):
            if not rating:  # its signals should not change either
                motor.second = self.second
                motor.turn(v, field)
            *flux, speed = motor.settled(v, field)
            states[6 * k:6 * k + 6], states[18 + k] = flux, speed
            motor.model._held = False
        phases = v * np.array([1, BACK, TURN]) + self.second * np.array([1, TURN, BACK]) + zero
        states[21:27] = phases.view(float)  # the filters follow the frequency, so they show the voltages as they are
        states[27:30] = (phases / complex(self.model.data.rstall_pu,
                                          self.model.data.xstall_pu * field.rate / self.w0)).real
        self.family.begin(self.row, phases, field.w)
        return states.tolist()


@dataclass(frozen=True)
class PlacedLoad(Placed):
    """The loads at the end of a feeder and their place in a circuit.

    ``inner`` has the voltages of the nodes between the bus and the loads at the start, over that of their phase at
    the bus.
    """

    inner: dict = field(default_factory=dict)

    kind = Loads
    per_unit = True

    def start(self, stepper):
        return RunningLoad(self, stepper)


class RunningLoad(Running):
    """One composite load during a run."""

    SIGNALS = SIGNALS
    together, shown = True, ()

    def __init__(self, data, stepper):
        self.data, self.coupling, self.model = data, stepper.coupling, data.model
        self.family = next(family for family in self.coupling.families if data in family.members)
        self.row = self.family.members.index(data)
        self.family.running[self.row] = self
        _, _, self.place, self.volts, _ = self.family.parts[self.row]
        if self.row == 0:
            self.family.tune(stepper.dt)

    def at_work(self):
        return LoadAtWork(self)

    @property
    def column(self):
        """The column of its first signal among those of all models."""
        return self.family.column + self.row * len(SIGNALS)

    @property
    def samples(self):
        """The last samples of its signals."""
        self.family.settle()
        return self.family.table()[:, self.row]

    def settings(self):
        return []


def add(circuit, name, nodes, *, p_w, q_var, rated_v, frequency_hz, model, v_pu, group, feeder_v, hold_s) -> None:
    """Add transformer, feeder, compensation and loads. See Circuit.add_composite_load."""
    from .circuit import Assembly, Element, is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    nodes = () if isinstance(nodes, str) else tuple(nodes)
    if len(nodes) != 3 or not all(isinstance(node, str) and node for node in nodes):
        raise ValueError(f"{name}: nodes needs three node names, for phases a, b and c")
    if len(set(nodes)) < 3 or any(map(is_ground, nodes)):
        raise ValueError(f"{name}: the three nodes must differ, and none of them can be ground")
    if not isinstance(model, CMLD):
        raise TypeError(f"{name}: model must be a qtransient.CMLD, not {model!r}")

    def number(label, value, kind="positive"):
        value = float(value)
        if not math.isfinite(value) or kind and (value < 0 or value == 0 and kind == "positive"):
            raise ValueError(f"{name}: {label} must be finite" + f" and {kind}" * bool(kind))
        return value

    power, var = number("p_w", p_w), number("q_var", q_var, "")
    volts, line_v = number("v_pu", v_pu), number("rated_v", rated_v)
    w, hold_s = 2 * math.pi * number("frequency_hz", frequency_hz), number("hold_s", hold_s, "not negative")
    low_v = line_v
    if model.xxf_pu:
        low_v = min(FEEDER_V, line_v / 2) if feeder_v is None else number("feeder_v", feeder_v)
    transformer.connections(group)
    va = model.mva * 1e6 if model.mva > 0 else power / (-model.mva or 0.8)

    # The operating point from the bus to the loads
    tap, low, amps = _through_the_transformer(model, complex(power, var) / va, volts)
    b = model.bss_pu
    for _ in range(100):
        part, end = _along_the_feeder(model, low, amps - 1j * b * low)
        given = end * (amps - 1j * b * low).conjugate()
        if not given.real > 0:
            raise ValueError(f"{name}: transformer and feeder take more than {power:g} W. Check the reactive power and "
                             "the impedances")
        loads = LoadEnd(name, model, va=va, line_v=low_v, frequency_hz=w / (2 * math.pi), power_pu=given.real,
                        start_pu=abs(end), hold_s=hold_s)
        missing = loads.reactive_pu - given.imag
        if missing >= -1e-12 or not b:
            break
        b = max(b + missing / abs(low) ** 2, 0.0)  # a capacitor at the substation makes room for the loads
    loads.compensation_pu = own = missing / abs(end) ** 2

    labels = tuple(f"{name}:{phase}" for phase in "abc")
    currents = {f"{name}.{phase}": [] for phase in "abc"}
    taken = {each for each in circuit._names if each.startswith(f"{name}:")} | circuit._names & {name, *currents}
    if taken:
        raise ValueError(f"duplicate element name {min(taken)!r}")
    ohm, parts, at, inner = low_v ** 2 / va, set(labels), nodes, {}

    def between(kind, first, second, value):
        """Three equal elements. Return their names."""
        out = [f"{name}:{kind} {phase}" for phase in "abc"]
        for each, one, other in zip(out, first, second):
            circuit._add(Element(each, kind[0], one, other, value=value))
        parts.update(out)
        return out

    def shunt(label, susceptance):
        if susceptance > 0:
            return between(f"C{label}", at, "000", susceptance / ohm / w)
        return between(f"L{label}", at, "000", -ohm / susceptance / w) if susceptance else ()

    def expect(value):
        inner.update((node, value / volts * turn) for node in at)

    drawn, turn = [], 1.0  # elements that carry the current from the bus, and how the transformer changes voltages
    if model.xxf_pu:
        leaks = between("R bus", nodes, "000", LEAK * line_v ** 2 / va)  # a path to ground behind an open breaker
        at, inside = tuple(f"{name}.low.{phase}" for phase in "abc"), f"{name}:T"
        transformer.add(circuit, inside, nodes, at, group, rated_va=va, hv_v=line_v * model.tfixhs, lv_v=low_v * tap,
                        frequency_hz=w / (2 * math.pi), reactance_pu=model.xxf_pu, resistance_pu=0.0,
                        magnetizing_pu=MAGNETIZING, core_loss_pu=0.0, hv_neutral=None, lv_neutral=None)
        built = circuit._models.pop(inside)
        parts |= built.parts
        currents = {f"{name}.{phase}": [*built.currents[f"{inside}.hv.{phase}"], (leak, 1)]
                    for phase, leak in zip("abc", leaks)}
        turn = low_v / line_v * cmath.exp(-1j * math.radians(30 * int(group.lstrip("DYNdyn"))))
        expect(low)
    drawn.append(shunt("1", b))
    if part:
        begin, at = at, tuple(f"{name}.end.{phase}" for phase in "abc")
        ohms, henry = part * model.rfdr_pu * ohm, part * model.xfdr_pu * ohm / w
        middle = tuple(f"{name}:{phase}" for phase in "abc") if ohms and henry else at
        first = between("R", begin, middle, ohms) if ohms else ()
        second = between("L", middle if ohms else begin, at, henry) if henry else ()
        drawn.append(first or second)
        expect(end)
        if ohms and henry:
            inner.update((node, (low - part * model.rfdr_pu * (amps - 1j * b * low)) / volts * turn) for node in middle)
    leaks = between("R leak", at, "000", LEAK * ohm)
    beside = shunt("2", own)
    if not part:
        drawn += [leaks, beside, labels]
    if not model.xxf_pu:
        for each in drawn:
            for phase, element in zip("abc", each):
                currents[f"{name}.{phase}"].append((element, 1))

    circuit._names |= {name, *currents, *labels}
    kinds = ", ".join(f"{100 * share:.3g} % {kind}" for kind, share in zip("ABCDES", loads.shares) if share)
    circuit._models[name] = Assembly(
        f"Z {name:<8} {','.join(nodes)}  composite load, {power / 1e6:g} MW and {var / 1e6:g} Mvar at "
        f"{volts * line_v / 1e3:g} kV, {kinds}", frozenset(parts - set(labels)), frozenset(parts), currents)
    circuit._controlled[name] = PlacedLoad(name, loads, at, ("0",) * 3, False, labels, inner)
