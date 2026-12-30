"""Controls that read voltages and currents during a run and act on the circuit.

A control is any function of one argument, usually called ``now``. After every
sample :func:`qtransient.simulate` calls it with a :class:`Now`, which gives the
voltages and currents of that sample and takes the changes that follow it.

>>> import qtransient as qt
>>> net = qt.Circuit("overcurrent protection")
>>> _ = net.add_voltage_source("V", "source", "0", 100.0, r_series=0.1)
>>> _ = net.add_switch("breaker", "source", "line")
>>> _ = net.add_inductor("L", "line", "load", 1e-3)
>>> _ = net.add_resistor("load", "load", "0", 1.0)
>>> def protection(now):
...     if now.i("breaker") > 50:
...         now.switch("breaker", False)
>>> run = qt.simulate(net, 1e-5, 5e-3, control=protection)
>>> [event.closed for event in run.events]
[False]
"""

from __future__ import annotations

import functools
import math
from typing import Callable

import numpy as np

from .circuit import is_ground
from .sources import _coincident, constant
from .switching import ResistanceEvent, SwitchEvent

__all__ = ["Now", "PI", "every"]


class Now:
    """The circuit at one sample and the changes to make right after it.

    ``t`` is the time in seconds, ``step`` the number of the sample and ``dt``
    the time step. Sources keep the value that a control gave them, switches
    their state, until something changes them again.
    """

    def __init__(self, stepper, models=(), samples=0):
        self._m = stepper
        self._models = {model.data.name: model for model in models}
        self._node = {name: i for i, name in enumerate(stepper.net.nodes)}
        self._slot = {}
        for i, node in enumerate(stepper.net.unknown):
            self._slot[int(node)] = (True, i)
        for i, node in enumerate(stepper.net.known):
            self._slot[int(node)] = (False, i)
        self.dt = stepper.dt
        self.t, self.step = 0.0, 0
        self._samples = samples  # how many the run has
        self._records: dict[str, list] = {}  # the values of record(), and the last sample that has one
        self._point = self._row = None  # the network, and the row of this sample among the last ones

    def _move(self, step, t, point, row):
        self.step, self.t, self._point, self._row = step, t, point, row

    def _recorded(self):
        """The values of :meth:`record` at all samples. Each one stays until the next."""
        for values, last in self._records.values():
            values[last:] = values[last]
        return {name: values for name, (values, _) in self._records.items()}

    # ---------------------------------------------------------------- reading
    def v(self, node: str) -> float:
        """Voltage of ``node`` to ground, in volts."""
        if is_ground(node):
            return 0.0
        try:
            unknown, i = self._slot[self._node[node]]
        except KeyError:
            raise KeyError(f"no node named {node!r}; nodes are {self._m.net.nodes}") from None
        return float((self._point.vu if unknown else self._point.vk)[i])

    def vdiff(self, n1: str, n2: str) -> float:
        """Voltage ``v(n1) - v(n2)``, in volts."""
        return self.v(n1) - self.v(n2)

    def i(self, element: str) -> float:
        """Current of an element, with the direction of ``SimulationResult.i``, in amperes."""
        return self._m.current(element, self._point)

    def closed(self, name: str) -> bool:
        """Whether a switch is closed or a diode conducts."""
        if name in self._m.closed:
            return self._m.closed[name]
        if name in self._m.diode_names:
            return bool(self._m.on[self._m.diode_names.index(name)])
        raise KeyError(f"no switch or diode named {name!r}")

    def signal(self, name: str) -> float:
        """Present value of a signal of an inverter, a battery or a model, such as ``"PV.hz"``.

        The name of a value that :meth:`record` saved gives the last one.
        """
        model, _, signal = name.rpartition(".")
        if model in self._models and signal in self._models[model].SIGNALS:
            return float(self._models[model].samples[self._row, self._models[model].SIGNALS.index(signal)])
        if name in self._records:
            values, last = self._records[name]
            return float(values[last])
        raise KeyError(f"no signal named {name!r}")

    # ----------------------------------------------------------------- acting
    def _act(self, event, at):
        if at is None or _coincident(at, self.t):
            self._m.check(event)
            self._m.change(event)
        elif at < self.t:
            raise ValueError(f"{at!r} s is before the present sample at {self.t!r} s")
        else:
            self._m.schedule(event)

    def switch(self, name: str, closed: bool, at: float | None = None) -> None:
        """Close or open a switch, right after this sample or at the later time ``at``.

        ``at`` need not be on the time grid. An opening is immediate even if
        current flows. Use :meth:`trip` for a breaker that waits for a current zero.
        """
        if isinstance(closed, np.bool_):
            closed = bool(closed)
        self._act(SwitchEvent(self.t if at is None else float(at), name, closed), at)

    def trip(self, name: str) -> None:
        """Open a switch at its next current zero, like an AC breaker."""
        self._m.trip(name)

    def cancel(self, name: str) -> None:
        """Forget every change of a switch or resistor that is still ahead.

        This includes a trip that waits for a current zero. Use it for example
        to block a converter whose next pulse is already set.
        """
        self._m.cancel(name)

    def resistance(self, name: str, ohms: float, at: float | None = None) -> None:
        """Change a resistor, right after this sample or at the later time ``at``."""
        self._act(ResistanceEvent(self.t if at is None else float(at), name, ohms), at)

    def source(self, name: str, value: float) -> None:
        """Set a voltage or current source. It reaches ``value`` at the next sample.

        Between the two samples the source moves in a straight line. It keeps
        the value until the control sets another.
        """
        self._m.hold(name, float(value), self.t)

    def set(self, name: str, value: float) -> None:
        """Change a set-point of an inverter or a generator, the load of a motor or an attribute of a model.

        The name is that of the element and of the value, such as ``"PV.p"`` or ``"G1.v_pu"``.

        It keeps the value until it is set again, or until the end of the run.
        """
        value, (owner, _, attribute) = float(value), name.rpartition(".")
        own = {key: model for key, model in self._models.items() if hasattr(model, "settings")}
        if name not in self._m.orders and not (owner in own and attribute in own[owner].settings()):
            known = [*self._m.orders, *(f"{key}.{each}" for key, model in own.items() for each in model.settings())]
            raise KeyError(f"no set-point named {name!r}. Set-points of this circuit: {', '.join(known) or 'none'}")
        if not math.isfinite(value):
            raise ValueError(f"{name}: a set-point needs a finite value")
        if name in self._m.orders:
            self._m.orders[name] = constant(value)
        else:
            own[owner].set(attribute, value)

    def record(self, name: str, value: float) -> None:
        """Save a value. ``run.signals[name]`` keeps it until the next one."""
        model, _, signal = name.rpartition(".")
        if model in self._models and signal in self._models[model].SIGNALS:
            raise ValueError(f"{name!r} is a signal of {model!r} already")
        value, step = float(value), self.step
        if name not in self._records:
            self._records[name] = [np.full(self._samples, np.nan), step]
        values, last = self._records[name]
        if last < step - 1:
            values[last:step] = values[last]
        values[step], self._records[name][1] = value, step


class PI:
    """Proportional-integral controller with output limits, for a fixed sampling period.

    The integral part is ``ki`` times the sum of ``error * period`` with the
    present error included (backward Euler). At a limit the integral stops
    growing in the direction of that limit, so it does not wind up.
    """

    def __init__(self, kp: float, ki: float, low: float = -math.inf, high: float = math.inf,
                 start: float = 0.0):
        for label, value in (("kp", kp), ("ki", ki), ("start", start)):
            if not math.isfinite(value):
                raise ValueError(f"{label} must be finite")
        if not low < high:
            raise ValueError("low must be smaller than high")
        self.kp, self.ki, self.low, self.high = float(kp), float(ki), float(low), float(high)
        self.integral = float(start)

    def __call__(self, error: float, period: float) -> float:
        """Return the output for this error. Call it once per period."""
        integral = self.integral + self.ki * error * period
        output = self.kp * error + integral
        if output > self.high:
            integral, output = min(integral, max(self.integral, self.high - self.kp * error)), self.high
        elif output < self.low:
            integral, output = max(integral, min(self.integral, self.low - self.kp * error)), self.low
        self.integral = integral
        return output


def every(period: float) -> Callable:
    """Run a control once per ``period`` instead of after every sample.

    Use it for a digital controller. The period must be a multiple of the time
    step, and the first call comes at t = 0.

    >>> @every(100e-6)
    ... def control(now):
    ...     pass
    """
    period = float(period)
    if not math.isfinite(period) or period <= 0:
        raise ValueError("the period must be positive and finite")

    def wrap(control):
        @functools.wraps(control)
        def sampled(now):
            ratio = period / now.dt
            steps = round(ratio)
            if steps < 1 or abs(ratio - steps) > 1e-6 * ratio:
                raise ValueError(f"the period {period:g} s is not a multiple of the time step {now.dt:g} s")
            if now.step % steps == 0:
                control(now)
        return sampled
    return wrap
