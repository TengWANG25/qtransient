"""Exciters, governors and stabilizers of synchronous generators.

Each class holds the data of one control and knows its equations. The names are those of the
models in PSS/E, whose data files :func:`qtransient.powerflow.load_psse_dyr` reads. A
generator solves these equations together with its own and those of the network, see
:mod:`qtransient.generator`, so no control acts late.

The states of a control are in per unit. A drive moves each of them: the state x of a lag
with the time constant T and the input u has the drive u - x and the slope (u - x) / T. A
state with limits rests there as long as its drive points outwards.

The equations take numbers as well as arrays with one value for each of many machines. For
these :func:`together` makes one control out of many.

docs/generator_controls.md has the block diagrams as equations, the checks and the limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Union, get_args

import numpy as np

#: Below this opening of a gate, in per unit, the head of the water no longer depends on it.
SHUT = 1e-4
#: The slope of a state that must not fall below a limit fades out over this distance, in per unit, and does not jump.
FADE = 1e-3
#: At the start a load may lie outside a limit by this much, in per unit. Then the limit moves there.
BESIDE = 1e-3
#: A voltage that is as good as zero but can be divided by, in per unit.
NOTHING = 1e-30


def _lead_lag(x, state, share):
    """Output of (1 + s lead) / (1 + s lag), and the drive of its state. ``share`` is lead / lag.

    It is None without a lag. Then the block passes its input.
    """
    if share is None:
        return x, 0.0
    drive = x - state
    return state + share * drive, drive


def _share(lead, lag):
    return lead / lag if lag else None


def _between(low, value, high):
    return np.minimum(np.maximum(value, low), high)


def _above(low, value, slope):
    """The slope of a value that rests when it reaches its lower limit."""
    return np.maximum(slope, 0.0) + np.minimum(slope, 0.0) * _between(0.0, 1 + (value - low) / FADE, 1.0)


def curve(e1, s1, e2, s2):
    """Coefficients A and B of the saturation factor S(E) = B (E - A)^2 / E that is s1 at e1 and s2 at e2.

    It is zero below A. As in PSS/E a factor of zero at one of the points stands for no saturation.
    """
    if min(e1, s1, e2, s2) <= 0:
        return math.inf, 0.0
    root1, root2 = math.sqrt(s1 * e1), math.sqrt(s2 * e2)
    if (root2 - root1) * (e2 - e1) <= 0:
        raise ValueError("the saturation must grow with the voltage")
    return (e1 * root2 - e2 * root1) / (root2 - root1), ((root2 - root1) / (e2 - e1)) ** 2


def together(controls):
    """One control that calculates many of the same :meth:`_Control._shape` at once. Its data are arrays."""
    def stack(values):
        first = values[0]
        if isinstance(first, (tuple, list)):
            return [stack(each) for each in zip(*values)]
        if first is None or isinstance(first, (bool, str)):
            return first
        return first if all(value == first for value in values) else np.array(values, dtype=float)

    many = object.__new__(type(controls[0]))
    for name in vars(controls[0]):
        object.__setattr__(many, name, stack([getattr(control, name) for control in controls]))
    return many


class _Control:
    """What all controls have in common.

    ``_states`` and ``_seconds`` have the names and time constants of the states. The data
    named in ``_ends`` are the limits of the state number ``_limited``, or of an output if
    this is None. ``_what`` says for messages what lies between them.
    """

    _states = ()
    _limited = None
    _ends = ()
    _what = ""
    _moves = False  # whether the limits of the state change with the voltage

    def _check(self, positive=(), zero=(), empty=()):
        """Turn the data into finite numbers and check their signs. Those in ``empty`` can be None."""
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(field.default, (bool, str)):
                continue
            if value is None and field.name in empty:
                continue
            value = float(value)
            strict, loose = field.name in positive, field.name in zero
            if not math.isfinite(value) or (strict and value <= 0) or (loose and value < 0):
                need = "finite" + " and positive" * strict + " and not negative" * loose
                raise ValueError(f"{type(self).__name__}: {field.name} must be {need}")
            object.__setattr__(self, field.name, value)
        low, high = (getattr(self, end) for end in self._ends)
        if low >= high:
            raise ValueError(f"{type(self).__name__}: {self._ends[0]} must be smaller than {self._ends[1]}")
        self._keep(_limits=(low, high))

    def _keep(self, **values):
        """Keep values that follow from the data. ``_rates`` are the inverse time constants, 0 for a missing block."""
        if "_seconds" in values:
            values["_rates"] = [1 / seconds if seconds else 0.0 for seconds in values["_seconds"]]
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def _shape(self):
        """What decides on the form of the equations: options, and which time constants are zero.

        Controls of the same shape can be calculated together.
        """
        def part(name, value):
            if value is None or isinstance(value, (bool, str)):
                return value
            return value > 0 if name.endswith("_s") else True

        return type(self), *(part(field.name, getattr(self, field.name)) for field in fields(self))

    @property
    def _range(self):
        """Limits in steady state, where more than one datum can limit the same thing."""
        return self._limits

    def _clip(self, value):
        return _between(self._limits[0], value, self._limits[1])

    def _slopes(self, drives):
        """Derivatives of the states while none of them rests at a limit."""
        return [drive * rate for drive, rate in zip(drives, self._rates)]

    def _beyond(self, *load):
        """Whether the load lies beyond the upper limit instead of the lower one, and where. None if it lies between."""
        value, (low, high) = self._load(*load), self._range
        return None if low <= value <= high else (bool(value > high), float(value))

    def _with_end(self, upper, value):
        """The same control with another upper or lower limit."""
        return replace(self, **{self._ends[upper]: value})


# -------------------------------------------------------------------------------- exciters
class _Exciter(_Control):
    """Gives the field voltage. 1 per unit gives rated voltage without a load."""

    def _limits_at(self, volts):
        """Limits of the limited state at this voltage of the terminals."""
        return self._limits

    def _drives(self, reference, volts, current, states):
        """What drives the states.

        ``reference`` is the set-point of the voltage with the signal of the stabilizer, and ``current`` the field
        current.
        """
        raise NotImplementedError

    def _field(self, volts, current, states):
        """Field voltage."""
        raise NotImplementedError

    def _work(self, reference, volts, current, states):
        """Field voltage and drives."""
        return self._field(volts, current, states), self._drives(reference, volts, current, states)

    def _at_rest(self, volts, efd):
        """Reference and states that give this field voltage in steady state."""
        raise NotImplementedError

    def _load(self, volts, efd):
        """What has to lie between the limits if the field voltage is this one in steady state."""
        return efd

    def _completed(self, efd):
        """The same exciter with data that follow from the field voltage at the start."""
        return self

    def _saturates(self):
        try:
            return curve(self.e1_pu, self.se1, self.e2_pu, self.se2)
        except ValueError as problem:
            raise ValueError(f"{type(self).__name__}: {problem}, so se2 at e2_pu must fit se1 at e1_pu") from None


@dataclass(frozen=True)
class SEXS(_Exciter):
    """Simplified excitation system, known as SEXS.

    The voltage error passes a lead-lag block (1 + s ``ta_tb`` ``tb_s``) / (1 + s ``tb_s``) and
    then the block ``k`` / (1 + s ``te_s``). Its output is the field voltage, which stays
    between ``emin_pu`` and ``emax_pu``. 1 per unit gives rated voltage at no load. ``tr_s``
    is the time constant of the voltage measurement. With ``bus_fed`` the output is multiplied
    by the voltage of the terminals, as in the model SCRX.
    """

    k: float = 100.0
    ta_tb: float = 0.1
    tb_s: float = 10.0
    te_s: float = 0.05
    emin_pu: float = -5.0
    emax_pu: float = 5.0
    tr_s: float = 0.0
    bus_fed: bool = False

    _states = "_measured", "_lead", "_efd"
    _limited, _ends, _what = 2, ("emin_pu", "emax_pu"), "field voltage"

    def __post_init__(self):
        self._check(positive=("k", "te_s"), zero=("ta_tb", "tb_s", "tr_s"))
        self._keep(_seconds=(self.tr_s, self.tb_s, self.te_s), _filters=self.tr_s > 0,
                   _share=self.ta_tb if self.tb_s else None)

    def _drives(self, reference, volts, current, states):
        measured, lead, efd = states
        y, to_lead = _lead_lag(reference - (measured if self._filters else volts), lead, self._share)
        return volts - measured, to_lead, self.k * y - efd

    def _field(self, volts, current, states):
        efd = self._clip(states[2])
        return efd * volts if self.bus_fed else efd

    def _load(self, volts, efd):
        return efd / volts if self.bus_fed else efd

    def _at_rest(self, volts, efd):
        efd = self._load(volts, efd)
        return volts + efd / self.k, [volts, efd / self.k, efd]


@dataclass(frozen=True)
class EXST1(_Exciter):
    """Static exciter behind a controlled rectifier at the terminals, known as EXST1 (IEEE type ST1).

    The voltage error, less the feedback s ``kf`` / (1 + s ``tf_s``) of the amplifier, stays between
    ``vimin_pu`` and ``vimax_pu``. It passes (1 + s ``tc_s``) / (1 + s ``tb_s``) and the amplifier
    ``ka`` / (1 + s ``ta_s``). The field voltage lies between ``vrmin_pu`` and ``vrmax_pu`` times
    the voltage of the terminals, less ``kc`` times the field current.
    """

    ka: float = 190.0
    ta_s: float = 0.02
    tb_s: float = 10.0
    tc_s: float = 1.0
    vrmin_pu: float = -6.7
    vrmax_pu: float = 7.8
    kc: float = 0.05
    kf: float = 0.0
    tf_s: float = 1.0
    vimin_pu: float = -999.0
    vimax_pu: float = 999.0
    tr_s: float = 0.0

    _states = "_measured", "_lead", "_amplifier", "_feedback"
    _ends, _what = ("vrmin_pu", "vrmax_pu"), "regulator output"

    def __post_init__(self):
        self._check(positive=("ka", "ta_s", "tf_s"), zero=("tb_s", "tc_s", "tr_s", "kc", "kf"))
        if self.vimin_pu >= self.vimax_pu:
            raise ValueError("EXST1: vimin_pu must be smaller than vimax_pu")
        self._keep(_seconds=(self.tr_s, self.tb_s, self.ta_s, self.tf_s), _filters=self.tr_s > 0,
                   _share=_share(self.tc_s, self.tb_s), _back=self.kf / self.tf_s)

    def _drives(self, reference, volts, current, states):
        measured, lead, amplifier, feedback = states
        change = amplifier - feedback
        error = reference - (measured if self._filters else volts) - self._back * change
        y, to_lead = _lead_lag(_between(self.vimin_pu, error, self.vimax_pu), lead, self._share)
        return volts - measured, to_lead, self.ka * y - amplifier, change

    def _field(self, volts, current, states):
        less = self.kc * current
        return _between(self.vrmin_pu * volts - less, states[2], self.vrmax_pu * volts - less)

    def _load(self, volts, efd):
        return (1 + self.kc) * efd / volts  # in steady state the field current equals the field voltage

    def _at_rest(self, volts, efd):
        error = efd / self.ka
        if not self.vimin_pu <= error <= self.vimax_pu:
            raise ValueError(f"EXST1: a field voltage of {efd:.3g} per unit needs a voltage error of {error:.3g}, but "
                             f"vimin_pu and vimax_pu keep it between {self.vimin_pu:g} and {self.vimax_pu:g}")
        return volts + error, [volts, error, efd, efd]


@dataclass(frozen=True)
class ESDC1A(_Exciter):
    """DC generator as an exciter with its regulator, known as ESDC1A (IEEE type DC1A).

    The voltage error, less the feedback s ``kf`` / (1 + s ``tf_s``) of the field voltage, passes
    (1 + s ``tc_s``) / (1 + s ``tb_s``) and the regulator ``ka`` / (1 + s ``ta_s``), whose output
    stays between ``vrmin_pu`` and ``vrmax_pu``. It drives the exciter,

        te_s dE/dt = regulator - (ke + S(E)) E,

    whose saturation factor S is ``se1`` at the field voltage ``e1_pu`` and ``se2`` at ``e2_pu``.
    The field voltage E does not fall below ``emin_pu``. IEEET1 and IEEEX1 are the same model
    without this limit, so ``emin_pu`` is None. Without ``ke`` the regulator gives a tenth of its
    largest output at the start, which determines ``ke``.
    """

    ka: float = 46.0
    ta_s: float = 0.06
    vrmin_pu: float = -0.9
    vrmax_pu: float = 1.0
    ke: float | None = None
    te_s: float = 0.46
    kf: float = 0.1
    tf_s: float = 1.0
    e1_pu: float = 2.3
    se1: float = 0.1
    e2_pu: float = 3.1
    se2: float = 0.33
    tb_s: float = 0.0
    tc_s: float = 0.0
    tr_s: float = 0.0
    emin_pu: float | None = 0.0

    _states = "_measured", "_lead", "_regulator", "_efd", "_feedback"
    _limited, _ends, _what = 2, ("vrmin_pu", "vrmax_pu"), "regulator output"

    def __post_init__(self):
        self._check(positive=("ka", "ta_s", "te_s", "tf_s"), zero=("kf", "tb_s", "tc_s", "tr_s", "se1", "se2"),
                    empty=("ke", "emin_pu"))
        self._keep(_seconds=(self.tr_s, self.tb_s, self.ta_s, self.te_s, self.tf_s), _filters=self.tr_s > 0,
                   _share=_share(self.tc_s, self.tb_s), _back=self.kf / self.tf_s, _curve=self._saturates())

    def _holds(self, efd):
        """Output of the regulator that keeps this field voltage."""
        start, steep = self._curve
        return self.ke * efd + steep * np.maximum(efd - start, 0.0) ** 2

    def _drives(self, reference, volts, current, states):
        measured, lead, regulator, efd, feedback = states
        change = efd - feedback
        error = reference - (measured if self._filters else volts) - self._back * change
        y, to_lead = _lead_lag(error, lead, self._share)
        low, high = self._limits_at(volts)
        grows = _between(low, regulator, high) - self._holds(efd)
        if self.emin_pu is not None:
            grows = _above(self.emin_pu, efd, grows)
        return volts - measured, to_lead, self.ka * y - regulator, grows, change

    def _field(self, volts, current, states):
        return states[3] if self.emin_pu is None else np.maximum(states[3], self.emin_pu)

    def _load(self, volts, efd):
        return self._holds(efd)

    def _completed(self, efd):
        if self.ke is not None:
            return self
        start, steep = self._curve
        more = steep * (efd - start) ** 2 / efd if efd > start else 0.0
        return replace(self, ke=self.vrmax_pu / (10 * efd) - more if efd > 0 else 1.0)

    def _at_rest(self, volts, efd):
        regulator = self._holds(efd)
        return volts + regulator / self.ka, [volts, regulator / self.ka, regulator, efd, efd]


@dataclass(frozen=True)
class ESDC2A(ESDC1A):
    """DC generator whose regulator takes its power from the terminals, known as ESDC2A (IEEE type DC2A).

    It is like :class:`ESDC1A`, but the limits of the regulator are multiplied by the voltage of the
    terminals. EXDC2 is the same model without a lower limit of the field voltage.
    """

    ka: float = 300.0
    ta_s: float = 0.01
    vrmin_pu: float = -4.9
    vrmax_pu: float = 4.95
    ke: float | None = 1.0
    te_s: float = 1.33
    kf: float = 0.1
    tf_s: float = 0.675
    e1_pu: float = 2.29
    se1: float = 0.117
    e2_pu: float = 3.05
    se2: float = 0.279

    _moves = True

    def _limits_at(self, volts):
        return self.vrmin_pu * volts, self.vrmax_pu * volts

    def _load(self, volts, efd):
        return self._holds(efd) / volts


def _rectified(load):
    """Share of its voltage without load that a diode rectifier gives, see IEEE Std 421.5."""
    light, heavy = 1 - 0.577 * np.maximum(load, 0.0), np.maximum(1.732 * (1 - load), 0.0)
    return np.where(load <= 0.433, light, np.where(load < 0.75, np.sqrt(np.maximum(0.75 - load ** 2, 0.0)), heavy))


@dataclass(frozen=True)
class ESAC1A(_Exciter):
    """Alternator with a diode rectifier as an exciter, known as ESAC1A (IEEE type AC1A).

    The voltage error, less the feedback s ``kf`` / (1 + s ``tf_s``) of the load F, passes
    (1 + s ``tc_s``) / (1 + s ``tb_s``) and the regulator ``ka`` / (1 + s ``ta_s``), which stays between
    ``vamin_pu`` and ``vamax_pu``. Its output, between ``vrmin_pu`` and ``vrmax_pu``, drives the alternator:

        te_s dV/dt = regulator - F,    F = (ke + S(V)) V + kd (field current).

    V does not become negative. Its saturation factor S is ``se1`` at ``e1_pu`` and ``se2`` at ``e2_pu``. The
    rectifier gives the field voltage V times a share that falls with ``kc`` (field current) / V.
    """

    ka: float = 400.0
    ta_s: float = 0.02
    vamin_pu: float = -14.5
    vamax_pu: float = 14.5
    te_s: float = 0.8
    kf: float = 0.03
    tf_s: float = 1.0
    kc: float = 0.2
    kd: float = 0.38
    ke: float = 1.0
    e1_pu: float = 3.14
    se1: float = 0.03
    e2_pu: float = 4.18
    se2: float = 0.1
    vrmin_pu: float = -5.43
    vrmax_pu: float = 6.03
    tb_s: float = 0.0
    tc_s: float = 0.0
    tr_s: float = 0.0

    _states = "_measured", "_lead", "_regulator", "_alternator", "_feedback"
    _limited, _ends, _what = 2, ("vamin_pu", "vamax_pu"), "regulator output"

    def __post_init__(self):
        self._check(positive=("ka", "ta_s", "te_s", "tf_s"),
                    zero=("kf", "kc", "kd", "tb_s", "tc_s", "tr_s", "se1", "se2"))
        if self.vrmin_pu >= self.vrmax_pu:
            raise ValueError("ESAC1A: vrmin_pu must be smaller than vrmax_pu")
        self._keep(_seconds=(self.tr_s, self.tb_s, self.ta_s, self.te_s, self.tf_s), _filters=self.tr_s > 0,
                   _share=_share(self.tc_s, self.tb_s), _back=self.kf / self.tf_s, _curve=self._saturates())

    @property
    def _range(self):
        return max(self.vamin_pu, self.vrmin_pu), min(self.vamax_pu, self.vrmax_pu)

    def _with_end(self, upper, value):
        ends, pick = ("vamax_pu", "vrmax_pu") if upper else ("vamin_pu", "vrmin_pu"), max if upper else min
        return replace(self, **{end: pick(getattr(self, end), value) for end in ends})

    def _holds(self, volts, current):
        """Output of the regulator that keeps this voltage of the alternator."""
        start, steep = self._curve
        return self.ke * volts + steep * np.maximum(volts - start, 0.0) ** 2 + self.kd * current

    def _drives(self, reference, volts, current, states):
        measured, lead, regulator, alternator, feedback = states
        load = self._holds(alternator, current)
        change = load - feedback
        error = reference - (measured if self._filters else volts) - self._back * change
        y, to_lead = _lead_lag(error, lead, self._share)
        grows = _between(self.vrmin_pu, self._clip(regulator), self.vrmax_pu) - load
        return volts - measured, to_lead, self.ka * y - regulator, _above(0.0, alternator, grows), change

    def _field(self, volts, current, states):
        volts = np.maximum(states[3], NOTHING)  # a dead alternator gives no field voltage
        return volts * _rectified(self.kc * current / volts)

    def _alternator(self, efd):
        """Its voltage in steady state, where the field current equals the field voltage."""
        drop = self.kc * efd
        if efd <= 0 or drop <= 0.433 * (efd + 0.577 * drop):
            return efd + max(0.577 * drop, 0.0)
        volts = math.sqrt((efd ** 2 + drop ** 2) / 0.75)
        return volts if drop < 0.75 * volts else efd / 1.732 + drop

    def _load(self, volts, efd):
        return self._holds(self._alternator(efd), efd)

    def _at_rest(self, volts, efd):
        alternator = self._alternator(efd)
        load = self._holds(alternator, efd)
        return volts + load / self.ka, [volts, load / self.ka, load, alternator, load]


# ------------------------------------------------------------------------------- governors
class _Governor(_Control):
    """Gives the power of the turbine. ``faster`` is the deviation of the speed from its rated value."""

    @property
    def _droop(self):
        """Deviation of the speed for one per unit of power."""
        return self.r_pu

    def _load(self, faster, power):
        """What has to lie between the limits if the turbine gives this power in steady state."""
        return self._at_rest(faster, power)[1][0]

    def _drives(self, reference, faster, states):
        """What drives the states. ``reference`` is the power wanted at rated speed."""
        raise NotImplementedError

    def _power(self, faster, states):
        raise NotImplementedError

    def _work(self, reference, faster, states):
        """Power of the turbine and drives."""
        return self._power(faster, states), self._drives(reference, faster, states)

    def _at_rest(self, faster, power):
        """Reference and states that give this power in steady state, at this deviation of the speed."""
        raise NotImplementedError


@dataclass(frozen=True)
class TGOV1(_Governor):
    """Steam turbine with its governor, known as TGOV1.

    The load reference minus the deviation of the speed over the droop ``r_pu`` moves the valve,
    with the time constant ``t1_s`` and between ``vmin_pu`` and ``vmax_pu``. The turbine follows
    with (1 + s ``t2_s``) / (1 + s ``t3_s``), and ``dt_pu`` is its damping. If ``t2_s`` and
    ``t3_s`` are zero, it follows at once.
    """

    r_pu: float = 0.05
    t1_s: float = 0.5
    vmax_pu: float = 1.0
    vmin_pu: float = 0.0
    t2_s: float = 3.0
    t3_s: float = 10.0
    dt_pu: float = 0.0

    _states = "_valve", "_turbine"
    _limited, _ends, _what = 0, ("vmin_pu", "vmax_pu"), "turbine power"

    def __post_init__(self):
        self._check(positive=("r_pu", "t1_s"), zero=("t2_s", "t3_s", "dt_pu"))
        if self.t2_s and not self.t3_s:
            raise ValueError("TGOV1: t3_s must be positive if t2_s is")
        self._keep(_seconds=(self.t1_s, self.t3_s), _share=self.t2_s / self.t3_s if self.t3_s else 1.0)

    def _drives(self, reference, faster, states):
        valve, turbine = states
        return reference - faster / self.r_pu - valve, self._clip(valve) - turbine

    def _power(self, faster, states):
        valve, turbine = self._clip(states[0]), states[1]
        return turbine + self._share * (valve - turbine) - self.dt_pu * faster

    def _at_rest(self, faster, power):
        valve = power + self.dt_pu * faster
        return valve + faster / self.r_pu, [valve, valve]


@dataclass(frozen=True)
class GAST(_Governor):
    """Gas turbine with its governor, known as GAST.

    The load reference minus the deviation of the speed over the droop ``r_pu`` moves the fuel valve,
    with the time constant ``t1_s`` and between ``vmin_pu`` and ``vmax_pu``. The turbine follows with
    the time constant ``t2_s`` and the temperature of its exhaust with ``t3_s``. The valve does not
    get more than ``at_pu`` + ``kt`` (``at_pu`` - temperature). ``dt_pu`` is the damping of the turbine.
    """

    r_pu: float = 0.04
    t1_s: float = 0.5
    t2_s: float = 0.5
    t3_s: float = 3.0
    at_pu: float = 1.0
    kt: float = 3.0
    vmax_pu: float = 1.0
    vmin_pu: float = 0.0
    dt_pu: float = 0.18

    _states = "_valve", "_turbine", "_exhaust"
    _limited, _ends, _what = 0, ("vmin_pu", "vmax_pu"), "turbine power"

    def __post_init__(self):
        self._check(positive=("r_pu", "t1_s", "t2_s", "t3_s"), zero=("kt", "dt_pu"))
        self._keep(_seconds=(self.t1_s, self.t2_s, self.t3_s))

    def _drives(self, reference, faster, states):
        valve, turbine, exhaust = states
        wanted = np.minimum(reference - faster / self.r_pu, self.at_pu + self.kt * (self.at_pu - exhaust))
        return wanted - valve, self._clip(valve) - turbine, turbine - exhaust

    def _power(self, faster, states):
        return states[1] - self.dt_pu * faster

    def _at_rest(self, faster, power):
        valve = power + self.dt_pu * faster
        return valve + faster / self.r_pu, [valve] * 3

    @property
    def _range(self):
        return self.vmin_pu, min(self.vmax_pu, self.at_pu)  # a hotter turbine would close its valve

    def _with_end(self, upper, value):
        changed = dict(vmax_pu=max(self.vmax_pu, value), at_pu=max(self.at_pu, value)) if upper else dict(vmin_pu=value)
        return replace(self, **changed)


@dataclass(frozen=True)
class HYGOV(_Governor):
    """Hydro turbine with its governor, known as HYGOV.

    The error of the speed, with the droop ``r_pu`` of the gate, passes a filter with the time constant
    ``tf_s``. A regulator (1 + s ``tr_s``) / (s ``r_temp_pu`` ``tr_s``) moves the desired gate by at most
    ``velm_pu`` per second and between ``gmin_pu`` and ``gmax_pu``. The gate g follows with ``tg_s``. The
    flow q through the penstock and the power are

        tw_s dq/dt = 1 - h,    P = at h (q - qnl_pu) - dt_pu g (speed deviation),    h = (q / g)^2.
    """

    r_pu: float = 0.04
    r_temp_pu: float = 0.3
    tr_s: float = 5.0
    tf_s: float = 0.05
    tg_s: float = 0.5
    velm_pu: float = 0.2
    gmax_pu: float = 1.0
    gmin_pu: float = 0.0
    tw_s: float = 1.0
    at: float = 1.2
    dt_pu: float = 0.5
    qnl_pu: float = 0.08

    _states = "_error", "_wanted", "_gate", "_flow"
    _limited, _ends, _what = 1, ("gmin_pu", "gmax_pu"), "gate opening"

    def __post_init__(self):
        self._check(positive=("r_pu", "r_temp_pu", "tr_s", "tf_s", "tg_s", "velm_pu", "tw_s", "at"),
                    zero=("gmin_pu", "dt_pu", "qnl_pu"))
        self._keep(_seconds=(self.tf_s, 1.0, self.tg_s, self.tw_s))

    @property
    def _droop(self):
        return self.r_pu / self.at

    def _drives(self, reference, faster, states):
        error, wanted, gate, flow = states
        wanted = self._clip(wanted)
        missing = self.r_pu * (reference / self.at + self.qnl_pu - wanted) - faster - error
        speed = (error + self.tr_s / self.tf_s * missing) / (self.r_temp_pu * self.tr_s)
        return (missing, _between(-self.velm_pu, speed, self.velm_pu), wanted - gate,
                1 - (flow / np.maximum(gate, SHUT)) ** 2)

    def _power(self, faster, states):
        _, _, gate, flow = states
        head = (flow / np.maximum(gate, SHUT)) ** 2
        return self.at * head * (flow - self.qnl_pu) - self.dt_pu * gate * faster

    def _at_rest(self, faster, power):
        gate = (power + self.at * self.qnl_pu) / (self.at - self.dt_pu * faster)
        return self.at * (gate + faster / self.r_pu - self.qnl_pu), [0.0, gate, gate, max(gate, SHUT)]

    def _load(self, faster, power):
        return self._at_rest(faster, power)[1][1]


@dataclass(frozen=True)
class IEEEG1(_Governor):
    """Steam turbine with up to four stages and its governor, known as IEEEG1.

    The deviation of the speed passes ``k`` (1 + s ``t2_s``) / (1 + s ``t1_s``). The valve moves with the
    time constant ``t3_s``, by at most ``uo_pu`` per second when it opens and ``uc_pu`` (negative) when it
    closes, and stays between ``pmin_pu`` and ``pmax_pu``. The steam passes four lags one after the other,
    ``t4_s`` to ``t7_s``, and ``k1``, ``k3``, ``k5`` and ``k7`` are the shares of the power behind each.
    """

    k: float = 25.0
    t1_s: float = 0.0
    t2_s: float = 0.0
    t3_s: float = 0.1
    uo_pu: float = 1.0
    uc_pu: float = -10.0
    pmax_pu: float = 1.0
    pmin_pu: float = 0.0
    t4_s: float = 0.3
    k1: float = 0.2
    t5_s: float = 5.0
    k3: float = 0.3
    t6_s: float = 0.5
    k5: float = 0.5
    t7_s: float = 0.0
    k7: float = 0.0

    _limited, _ends, _what = 0, ("pmin_pu", "pmax_pu"), "valve opening"

    def __post_init__(self):
        self._check(positive=("k", "t3_s", "uo_pu"), zero=("t1_s", "t2_s", "t4_s", "t5_s", "t6_s", "t7_s"))
        if self.uc_pu >= 0:
            raise ValueError("IEEEG1: uc_pu must be negative")
        stages = [(self.t4_s, self.k1), (self.t5_s, self.k3), (self.t6_s, self.k5), (self.t7_s, self.k7)]
        whole = sum(share for _, share in stages)
        if not whole > 0:
            raise ValueError("IEEEG1: the shares k1, k3, k5 and k7 must have a positive sum")
        lags = [seconds for seconds, _ in stages if seconds]  # the others pass the steam at once
        self._keep(_seconds=(1.0, self.t1_s, *lags), _share=_share(self.t2_s, self.t1_s), _whole=whole,
                   _stages=[(seconds > 0, share) for seconds, share in stages],
                   _states=("_valve", "_lead", *(f"_stage{k}" for k in range(1, len(lags) + 1))))

    @property
    def _droop(self):
        return 1 / (self.k * self._whole)

    def _drives(self, reference, faster, states):
        valve, lead, *lags = states
        y, to_lead = _lead_lag(faster, lead, self._share)
        moves = (reference / self._whole - self.k * y - valve) / self.t3_s
        flow, drives = self._clip(valve), []
        for state in lags:
            drives.append(flow - state)
            flow = state
        return _between(self.uc_pu, moves, self.uo_pu), to_lead, *drives

    def _power(self, faster, states):
        flow, lags, power = self._clip(states[0]), iter(states[2:]), 0.0
        for late, share in self._stages:
            if late:
                flow = next(lags)
            power = power + share * flow
        return power

    def _at_rest(self, faster, power):
        valve = power / self._whole
        return power + self._whole * self.k * faster, [valve, faster, *[valve] * (len(self._states) - 2)]


# ------------------------------------------------------------------------------ stabilizers
class _Stabilizer(_Control):
    """Adds a signal to the voltage error of the exciter. ``x`` is its input."""

    def _work(self, x, volts, states):
        """What it adds, and what drives its states. ``volts`` is the voltage of the terminals."""
        raise NotImplementedError

    def _signal(self, x, volts, states):
        return self._work(x, volts, states)[0]

    def _drives(self, x, states):
        return self._work(x, 1.0, states)[1]

    def _at_rest(self, x):
        """States in steady state with the input x."""
        raise NotImplementedError


@dataclass(frozen=True)
class IEEEST(_Stabilizer):
    """Power system stabilizer with one input, known as IEEEST.

    ``signal`` names the input: the ``"speed"`` deviation of the rotor, the electrical ``"power"``, the
    ``"accelerating power"`` or the ``"voltage"``. It passes the filter

        (1 + a5 s + a6 s^2) / ((1 + a1 s + a2 s^2) (1 + a3 s + a4 s^2)),

    then (1 + s ``t1_s``) / (1 + s ``t2_s``), (1 + s ``t3_s``) / (1 + s ``t4_s``) and the washout
    ``ks`` s ``t5_s`` / (1 + s ``t6_s``). The output stays between ``lsmin_pu`` and ``lsmax_pu``. It is zero
    while the voltage is above ``vcu_pu`` or below ``vcl_pu``. A zero turns either of these off.
    """

    signal: str = "speed"
    a1: float = 0.061
    a2: float = 0.0017
    a3: float = 0.0
    a4: float = 0.0
    a5: float = 0.0
    a6: float = 0.0
    t1_s: float = 0.3
    t2_s: float = 0.03
    t3_s: float = 0.3
    t4_s: float = 0.03
    t5_s: float = 10.0
    t6_s: float = 10.0
    ks: float = 5.0
    lsmax_pu: float = 0.05
    lsmin_pu: float = -0.05
    vcu_pu: float = 0.0
    vcl_pu: float = 0.0

    _ends = "lsmin_pu", "lsmax_pu"

    def __post_init__(self):
        self._check(positive=("t5_s", "t6_s"), zero=("a1", "a2", "a3", "a4", "a5", "a6", "t1_s", "t2_s", "t3_s",
                                                     "t4_s", "vcu_pu", "vcl_pu"))
        if self.signal not in SIGNALS:
            raise ValueError(f"IEEEST: signal must be one of {', '.join(map(repr, SIGNALS))}")
        a1, a2, a3, a4 = self.a1, self.a2, self.a3, self.a4
        below = [1.0, a1 + a3, a2 + a4 + a1 * a3, a1 * a4 + a2 * a3, a2 * a4]  # coefficients of 1, s, s^2, s^3, s^4
        while len(below) > 1 and not below[-1]:
            below.pop()
        above = [1.0, self.a5, self.a6]
        while not above[-1]:
            above.pop()
        order = len(below) - 1
        if len(above) - 1 > order:
            raise ValueError("IEEEST: the numerator of the filter must not have a higher order than its denominator")
        scale = below[-1] ** (1 / order) if order else 1.0  # a time constant that brings all states to one size
        names = [f"_filter{k + 1}" for k in range(order)]
        seconds = [scale] * order
        for name, lag in (("_first", self.t2_s), ("_second", self.t4_s)):
            if lag:
                names.append(name)
                seconds.append(lag)
        self._keep(_order=order, _below=[c / scale ** k for k, c in enumerate(below[:-1])],
                   _above=[c / scale ** k for k, c in enumerate(above)], _states=(*names, "_washout"),
                   _seconds=(*seconds, self.t6_s), _gain=self.ks * self.t5_s / self.t6_s,
                   _shares=[_share(self.t1_s, self.t2_s), _share(self.t3_s, self.t4_s)],
                   _window=(self.vcl_pu, self.vcu_pu or math.inf) if self.vcl_pu or self.vcu_pu else None)

    def _passed(self, x, states):
        """Input of the washout, and the drives of all states before it."""
        states, drives = iter(states), []
        if self._order:  # the state k is the k-th derivative of the filtered signal, times the k-th power of a time
            chain = [next(states) for _ in range(self._order)]
            chain.append(x - sum(c * z for c, z in zip(self._below, chain)))
            drives += chain[1:]
            x = sum(c * z for c, z in zip(self._above, chain))
        for share in self._shares:
            if share is not None:
                x, drive = _lead_lag(x, next(states), share)
                drives.append(drive)
        return x, drives

    def _work(self, x, volts, states):
        x, drives = self._passed(x, states)
        left = x - states[-1]  # by the washout
        signal = self._clip(self._gain * left)
        if self._window is not None:
            signal = signal * ((volts >= self._window[0]) & (volts <= self._window[1]))
        return signal, (*drives, left)

    def _shape(self):
        return *super()._shape(), self._order, len(self._above), self._window is None

    def _at_rest(self, x):
        return [x if k == 0 or k >= self._order else 0.0 for k in range(len(self._states))]


#: Inputs of a stabilizer.
SIGNALS = "speed", "power", "accelerating power", "voltage"
Exciter = Union[SEXS, EXST1, ESDC1A, ESDC2A, ESAC1A]
Governor = Union[TGOV1, GAST, HYGOV, IEEEG1]
Stabilizer = IEEEST
#: The classes that each of the arguments of a generator takes.
KINDS = dict(exciter=get_args(Exciter), governor=get_args(Governor), stabilizer=(IEEEST,))
