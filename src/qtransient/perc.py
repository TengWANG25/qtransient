"""Power electronic loads that cease and reconnect: the standard models PERC1 and PERC2.

Data centers, chargers and drives draw their power through rectifiers. When the voltage falls too low,
they stop doing so within milliseconds, and come back some time after the voltage has. PERC1 describes
this for programs that calculate with phasors, and PERC2 adds more limits. Here are their data, the
logic that decides how much of a load is connected, and the current that it draws.
:mod:`qtransient.data_center` gives this current to a network with waveforms.

Everything is in per unit of the rating of the load, which is its power over the load factor. A current
is Ip - j Iq in a frame that turns with the voltage.

docs/data_center.md has the equations, the sources, the checks and the limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from numbers import Real

#: No power is divided by a voltage below this value.
LOWEST = 0.01
#: The load hears the frequency only above this voltage.
HEARS = 0.7
#: A time counts as over when this much of it is still missing (s), because of rounding errors.
EARLY = 1e-9
#: A set-point that jumps at a sample is read this share of a step before or after it.
ASIDE = 1e-6


@dataclass(frozen=True, repr=False)
class PERC1:
    """Data of a power electronic load that ceases and reconnects, with the names of the standard model PERC1.

    The model represents many devices together, so a share of it can cease. ``qt.PERC1(vcease_pu=0.7)`` changes one
    of the default values. These are the ones of PowerWorld, but the power factor is 1 and no power depends on the
    voltage.

    Parameters
    ----------
    lfm : float
        Load factor, the power at the start over the rating. All per-unit values refer to the rating.
    qpratio : float
        Reactive over active power at the start.
    dbfl_pu, dbfh_pu, kdroop : float
        The active power changes by ``kdroop`` times the deviation of the frequency below ``dbfl_pu``, which is not
        positive, or above ``dbfh_pu``.
    kvp, tvp_s, kvq, tvq_s : float
        Gains and time constants with which changes of the voltage add to both powers.
    tap_s, tbp_s, taq_s, tbq_s : float
        Lead and lag time constants for the active and the reactive power. Without a lag there is no lead either.
    np, nq : float
        Exponents of the voltage: 0 is constant power, 1 constant current and 2 constant impedance.
    ipmax_pu, ipmin_pu, iqmax_pu, iqmin_pu : float
        Limits of the active and the reactive current. With a load factor of 0.8 and a limit of 1 the power stays
        constant down to 0.8 per unit of voltage.
    fcease, vcease_pu, tcease_s, tdelay_s : float
        When the voltage has been below ``vcease_pu`` for ``tcease_s``, the share ``fcease`` of the load ceases
        ``tdelay_s`` later.
    vrecon_pu, trecon_s, tramp_s, frecon : float
        When the voltage has been above ``vrecon_pu`` for ``trecon_s``, the share ``frecon`` of this returns along a
        ramp that takes ``tramp_s``.
    tt_s, tv_s, tf_s : float
        Time constants of the converter and of the measurement of voltage and frequency.
    """

    lfm: float = 0.8
    qpratio: float = 0.0
    dbfl_pu: float = 0.0
    dbfh_pu: float = 0.0
    kdroop: float = 0.0
    kvp: float = 0.0
    tvp_s: float = 0.1
    kvq: float = 0.0
    tvq_s: float = 0.1
    tap_s: float = 0.0
    tbp_s: float = 0.0
    taq_s: float = 0.0
    tbq_s: float = 0.0
    np: float = 0.0
    nq: float = 0.0
    ipmax_pu: float = 1.0
    ipmin_pu: float = 0.0
    iqmax_pu: float = 0.66
    iqmin_pu: float = -0.66
    fcease: float = 1.0
    vcease_pu: float = 0.5
    tcease_s: float = 0.01
    tdelay_s: float = 0.0
    vrecon_pu: float = 0.6
    trecon_s: float = 0.05
    tramp_s: float = 1.0
    frecon: float = 1.0
    tt_s: float = 0.02
    tv_s: float = 0.02
    tf_s: float = 0.02

    #: Values that can have any sign.
    _either = frozenset("qpratio dbfl_pu kdroop kvp kvq np nq iqmin_pu".split())

    def __post_init__(self):
        kind = type(self).__name__
        for each in fields(self):
            value = getattr(self, each.name)
            if isinstance(each.default, tuple) or value is None and each.default is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{kind}: {each.name} must be a number, not {value!r}")
            if not math.isfinite(value) or value < 0 and each.name not in self._either:
                raise ValueError(f"{kind}: {each.name} must be finite"
                                 + " and not negative" * (each.name not in self._either))
        if not 0 < self.lfm:
            raise ValueError(f"{kind}: lfm must be positive")
        if self.fcease > 1:
            raise ValueError(f"{kind}: fcease must lie between 0 and 1")
        if self.dbfl_pu > 0:
            raise ValueError(f"{kind}: dbfl_pu must not be positive")
        for low, high in (("ipmin_pu", "ipmax_pu"), ("iqmin_pu", "iqmax_pu"), ("vcease_pu", "vrecon_pu")):
            if getattr(self, low) > getattr(self, high):
                raise ValueError(f"{kind}: {low} must not be larger than {high}")
        for gain, seconds in (("kvp", "tvp_s"), ("kvq", "tvq_s")):
            if getattr(self, gain) and not getattr(self, seconds):
                raise ValueError(f"{kind}: with {gain} the time constant {seconds} must be positive")

    def __repr__(self):
        own = [f"{each.name}={getattr(self, each.name)!r}" for each in fields(self)
               if getattr(self, each.name) != each.default]
        return f"{type(self).__name__}({', '.join(own)})"

    def _checks(self):
        """What makes the load cease: tuples of what is measured, whether below, the limit, the time and the way back.

        The way back has a rank and two times. A load that has ceased looks only for reasons with a higher rank.
        """
        return [("v", True, self.vcease_pu, self.tcease_s, (0, self.trecon_s, self.tramp_s))]

    def _window(self):
        """Voltages between which the load returns."""
        return self.vrecon_pu, math.inf

    def _room(self, ip):
        """Limits of the reactive current next to the active current ip."""
        return self.iqmin_pu, self.iqmax_pu


@dataclass(frozen=True, repr=False)
class PERC2(PERC1):
    """Data of the standard model PERC2: those of :class:`PERC1`, and more limits.

    ``vcease_pu`` and ``vrecon_pu`` are VLcease and VLrecon of the model.

    Parameters
    ----------
    imax_pu : float, optional
        Limit of the whole current. The active current comes first.
    vhcease_pu, vhrecon_pu : float, optional
        The load also ceases when the voltage has been above ``vhcease_pu`` for ``tcease_s``, and it returns only
        below ``vhrecon_pu``.
    low, high : pairs of numbers
        Curves for longer times, such as ``low=[(0.9, 2.0), (0.8, 0.5)]``: the load ceases when the voltage has been
        below 0.9 per unit for 2 s or below 0.8 for 0.5 s. ``high`` does this for voltages above a limit.
    trecon_low_s, tramp_low_s, trecon_high_s, tramp_high_s : float, optional
        Times for the way back after ``low`` and after ``high``. By default ``trecon_s`` and ``tramp_s``.
    slow, fast : a pair of numbers, optional
        A frequency in hertz and a time. When the frequency has been below ``slow``, or above ``fast``, for this time,
        the load ceases and does not return.
    """

    imax_pu: float = None
    vhcease_pu: float = None
    vhrecon_pu: float = 1.1
    low: tuple = ()
    high: tuple = ()
    trecon_low_s: float = None
    tramp_low_s: float = None
    trecon_high_s: float = None
    tramp_high_s: float = None
    slow: tuple = ()
    fast: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        for name in ("low", "high", "slow", "fast"):
            given = getattr(self, name) or ()
            pairs = [given] if name in ("slow", "fast") and given else given
            try:
                pairs = tuple((float(limit), float(seconds)) for limit, seconds in pairs)
            except (TypeError, ValueError):
                raise ValueError(f"PERC2: {name} needs a limit and a time in seconds"
                                 + " for every point" * (name in ("low", "high"))) from None
            if not all(math.isfinite(limit) and math.isfinite(seconds) and limit > 0 and seconds >= 0
                       for limit, seconds in pairs):
                raise ValueError(f"PERC2: {name} needs positive limits and times that are not negative")
            object.__setattr__(self, name, pairs[0] if name in ("slow", "fast") and pairs else pairs)
        if self.imax_pu is not None and not self.imax_pu:
            raise ValueError("PERC2: imax_pu must be positive")
        least, most = self._window()
        if least >= most:
            raise ValueError("PERC2: vhrecon_pu and vhcease_pu must be larger than vrecon_pu")

    def _checks(self):
        soon = 0, self.trecon_s, self.tramp_s
        checks = [("v", True, self.vcease_pu, self.tcease_s, soon)]
        if self.vhcease_pu is not None:
            checks.append(("v", False, self.vhcease_pu, self.tcease_s, soon))
        for below, points, wait, ramp in ((True, self.low, self.trecon_low_s, self.tramp_low_s),
                                          (False, self.high, self.trecon_high_s, self.tramp_high_s)):
            back = 1, self.trecon_s if wait is None else wait, self.tramp_s if ramp is None else ramp
            checks += [("v", below, limit, seconds, back) for limit, seconds in points]
        for below, point in ((True, self.slow), (False, self.fast)):
            if point:
                checks.append(("f", below, *point, (2, math.inf, 0.0)))
        return checks

    def _window(self):
        return self.vrecon_pu, min(self.vhrecon_pu, math.inf if self.vhcease_pu is None else self.vhcease_pu)

    def _room(self, ip):
        if self.imax_pu is None:
            return self.iqmin_pu, self.iqmax_pu
        room = math.sqrt(max(self.imax_pu ** 2 - ip ** 2, 0.0))
        return max(self.iqmin_pu, -room), min(self.iqmax_pu, room)


class Connection:
    """The logic of PERC1 and PERC2. ``share`` is the part of the load that is connected.

    ``times`` has the disturbances of the last ``window_s`` seconds. One begins when the voltage has been below
    ``vcease_pu`` for ``tcease_s``, and the next one can only begin after it has reached ``vrecon_pu`` again. With
    ``most`` disturbances in this time what has ceased does not return any more, as in some data centers. If ``most``
    is 0, it always returns.
    """

    ON, CEASED, RAMP = range(3)

    def __init__(self, data, most=0, window_s=60.0):
        self.data, self.most, self.window_s = data, most, window_s
        self.checks = data._checks() if data.fcease else []
        self.least, self.largest = data._window()
        self.since = [None] * len(self.checks)  # when the reason of each check began
        self.mode, self.share, self.rank = self.ON, 1.0, -1
        self.delayed, self.back = None, None  # when the load decided to cease, and its way back
        self.fine = self.begun = None  # since when the voltage is good enough, and when the ramp began
        self.low, self.counted, self.times, self.locked = None, False, [], False

    def follow(self, t, volts, highest, hertz):
        """Carry the logic to the time t.

        The load sees this frequency and these voltages then. ``highest`` counts for limits above the rated voltage,
        and ``volts`` for all others.
        """
        data = self.data
        if self.mode == self.RAMP and self.delayed is None:
            self.share = self.ramped(t)
            if t - self.begun >= self.back[2] - EARLY:
                self.mode = self.ON
        self.count(t, volts)
        for k, (kind, below, limit, seconds, back) in enumerate(self.checks):
            if self.mode == self.CEASED and back[0] <= self.rank:
                continue
            value = hertz if kind == "f" else volts if below else highest
            if not (value < limit if below else value > limit):
                self.since[k] = None
                continue
            if self.since[k] is None:
                self.since[k] = t
            if t - self.since[k] >= seconds - EARLY and (self.delayed is None or back[0] > self.back[0]):
                self.delayed, self.back = t, back
        if self.delayed is not None:  # nothing stops this any more, and the share stays as it is
            if t - self.delayed >= data.tdelay_s - EARLY:
                self.mode, self.share, self.rank = self.CEASED, 1 - data.fcease, self.back[0]
                self.delayed = self.fine = None
        elif self.mode == self.CEASED:
            if self.locked or volts < self.least or highest >= self.largest:
                self.fine = None
                return
            if self.fine is None:
                self.fine = t
            if t - self.fine >= self.back[1] - EARLY:
                self.mode, self.begun, self.rank = self.RAMP if self.back[2] else self.ON, t, -1
                self.share, self.since = self.ramped(t), [None] * len(self.checks)

    def ramped(self, t):
        """The share that is back at the time t."""
        ramp = self.back[2]
        over = 1.0 if t - self.begun >= ramp - EARLY else (t - self.begun) / ramp
        return 1 - self.data.fcease + self.data.frecon * self.data.fcease * over

    def ahead(self, t):
        """The share a little later, at the time t."""
        return self.ramped(t) if self.mode == self.RAMP and self.delayed is None else self.share

    def count(self, t, volts):
        """Count the disturbances."""
        while self.times and t - self.times[0] > self.window_s:
            self.times.pop(0)
        if volts >= self.data.vcease_pu:
            self.low = None
            self.counted = self.counted and volts < self.least
            return
        if self.low is None:
            self.low = t
        if not self.counted and t - self.low >= self.data.tcease_s - EARLY:
            self.counted = True
            self.times.append(t)
            self.locked = self.locked or 0 < self.most <= len(self.times)


class Lag:
    """A first-order lag. The result is exact if the input moves in a straight line. Without a time it does nothing."""

    __slots__ = "kept", "first", "last", "value"

    def __init__(self, dt, seconds, value=0.0):
        self.kept, self.first, self.last, self.value = 0.0, 0.0, 1.0, value
        if seconds:
            self.kept, mean = math.exp(-dt / seconds), -math.expm1(-dt / seconds) * seconds / dt
            self.first, self.last = mean - self.kept, 1 - mean

    def ahead(self, first, last):
        """The output after a step in which the input goes from ``first`` to ``last``."""
        return self.kept * self.value + self.first * first + self.last * last

    def step(self, first, last):
        self.value = self.ahead(first, last)
        return self.value


class Electronics:
    """A power electronic load during a run: from the voltage at its terminals to the current ``i`` that it draws.

    ``order`` is a function of time, the active power that it wants over that at the start. ``loop_s`` is the time
    constant of its current controllers, and ``logic`` decides which share is connected. After every sample
    :meth:`measure` takes the voltage. Then :meth:`plan` finds the current at the next sample. It depends only on
    quantities that change slowly, so the voltage there does not matter much and is extrapolated.
    """

    def __init__(self, data, dt, order, *, loop_s=0.0, most=0, window_s=60.0):
        self.data, self.dt, self.order, self.logic = data, dt, order, Connection(data, most, window_s)
        self.wave, self.slip = Lag(dt, data.tv_s, 0j), Lag(dt, data.tf_s)  # measured voltage and frequency
        self.sent, self.current = Lag(dt, data.tt_s, 0j), Lag(dt, loop_s, 0j)
        self.washes = Lag(dt, data.tvp_s), Lag(dt, data.tvq_s)
        self.leads = [(lead / lag, Lag(dt, lag)) if lag else None for lead, lag in (
            (data.tap_s, data.tbp_s), (data.taq_s, data.tbq_s))]
        self.plain = not (data.kdroop or data.kvp or data.kvq or any(self.leads))
        self.most = min(data.ipmax_pu, getattr(data, "imax_pu", None) or math.inf)
        self.extra = 0.0  # reactive current that belongs to the load beyond its power factor
        self.v0 = 1.0  # voltage at the start
        self.v, self.df, self.size = 0j, 0.0, 0.0  # voltage, deviation of the frequency and size of the voltage
        self.level, self.before = 0.0, None  # size of the measured voltage at this sample and the one before
        self.added = 0.0, 0.0  # what frequency and changes of the voltage add to both powers
        self.wants, self.wanted, self.next = (0.0, 0.0), 0j, 0j  # powers and current right after the last sample

    @property
    def i(self):
        return self.current.value

    def settle(self, v0, df):
        """Be in steady state at this size of the voltage and deviation of the frequency."""
        data = self.data
        self.v0 = self.level = self.size = v0
        self.v = self.wave.value = complex(v0)
        self.df = self.slip.value = df if v0 >= HEARS else 0.0
        for wash in self.washes:
            wash.value = v0
        self.added = data.kdroop * self.beyond(self.df), 0.0
        self.wants = self.power(0.0)
        for lead, power in zip(self.leads, self.wants):
            if lead:
                lead[1].value = power
        self.sent.value = self.current.value = self.next = self.wanted = self.target(self.wants, v0, 1.0)

    def sway(self, harmonics):
        """Add harmonics to the voltage of :meth:`settle`: for each one its rate (rad/s), voltage and frequency."""
        data, more = self.data, lambda rate, part, seconds: part / (1 + 1j * rate * seconds)
        for rate, part, slip in harmonics:
            self.v, self.df = self.v + part, self.df + slip.real
            self.wave.value += more(rate, part, data.tv_s)
            self.slip.value += more(rate, slip, data.tf_s).real
            for wash, seconds in zip(self.washes, (data.tvp_s, data.tvq_s)):
                wash.value += more(rate, part, seconds).real
        self.level, self.size = self.wave.value.real, abs(self.v)

    def draws(self, level, df=0.0, part=1.0):
        """Current in steady state at this voltage, which is that of the start, and deviation of the frequency.

        ``part`` is a share of the power.
        """
        self.added = self.data.kdroop * self.beyond(df), 0.0
        p, q = self.power(0.0)
        self.v0 = max(level, LOWEST)
        return self.target((part * p, part * q), level, 1.0) + 1j * (1 - part) * self.extra

    def beyond(self, df):
        """How far the frequency is outside of the dead band."""
        return df - min(max(df, self.data.dbfl_pu), self.data.dbfh_pu)

    def power(self, t):
        """Powers that the load wants at the time t, before the lead-lag blocks."""
        p, (more, beside) = self.data.lfm * self.order(t), self.added
        return p + more, p * self.data.qpratio + beside

    def led(self, wants):
        """The powers behind the lead-lag blocks now."""
        return tuple(want if lead is None else lead[0] * want + (1 - lead[0]) * lead[1].value
                     for lead, want in zip(self.leads, wants))

    def ahead(self, wants, later):
        """The powers behind the lead-lag blocks after a step."""
        return tuple(want if lead is None else lead[0] * want + (1 - lead[0]) * lead[1].ahead(first, want)
                     for lead, first, want in zip(self.leads, wants, later))

    def target(self, powers, level, share):
        """The current for these powers at this voltage, with its limits."""
        data, volts, (p, q) = self.data, max(level, LOWEST), powers
        if data.np:
            p *= (volts / self.v0) ** data.np
        if data.nq:
            q *= (volts / self.v0) ** data.nq
        p = min(max(p / volts, data.ipmin_pu), self.most)
        low, high = data._room(p)
        return share * complex(p, -min(max(q / volts, low), high) - self.extra)

    def measure(self, t, v, df, hertz, seen=None):
        """Carry the load to the sample at t. ``df`` is the deviation of the frequency and ``hertz`` its rated value.

        ``seen`` has the smallest and the largest voltage for the logic if these are not the measured one.
        """
        data, last, size = self.data, self.power(t - ASIDE * self.dt), abs(v)
        self.wave.step(self.v, v)
        self.before, self.level = self.level, max(self.wave.value.real, 0.0)
        powers = last
        if not self.plain:
            df = df if size >= HEARS else 0.0
            washed = [gain / wash_s * (size - wash.step(self.size, size)) if gain else 0.0 for gain, wash_s, wash in (
                (data.kvp, data.tvp_s, self.washes[0]), (data.kvq, data.tvq_s, self.washes[1]))]
            p, q = last[0] - self.added[0], last[1] - self.added[1]
            self.added = data.kdroop * self.beyond(self.slip.step(self.df, df)) + washed[0], washed[1]
            last = p + self.added[0], q + self.added[1]
            powers = self.ahead(self.wants, last)
            for lead, first, want in zip(self.leads, self.wants, last):
                if lead:
                    lead[1].step(first, want)
        elif self.logic.checks and self.logic.checks[-1][0] == "f":
            df = df if size >= HEARS else 0.0
            self.slip.step(self.df, df)
        self.sent.step(self.wanted, self.target(powers, self.level, self.logic.ahead(t)))
        self.current.value, self.v, self.df, self.size = self.next, v, df, size
        self.logic.follow(t, *(seen or (self.level, self.level)), hertz * (1 + self.slip.value))

    def plan(self, t, first=1.0, last=1.0):
        """Find the current at the next sample, after the logic and the controls have acted at t.

        The converter lets the shares ``first`` and ``last`` of the current through, now and at the next sample.
        """
        dt, level = self.dt, self.level
        self.wants, there = self.power(t + ASIDE * dt), self.power(t + (1 - ASIDE) * dt)
        self.wanted = self.target(self.wants if self.plain else self.led(self.wants), level, self.logic.share)
        if self.before is not None:
            level = max(2 * level - self.before, 0.0)
        if not self.plain:
            there = self.ahead(self.wants, there)
        ahead = self.target(there, level, self.logic.ahead(t + dt))
        self.next = self.current.ahead(first * self.sent.value, last * self.sent.ahead(self.wanted, ahead))
