"""Models that users write themselves.

A model says which currents flow into its terminals and how fast its states change,
for the present time, voltages and states. :meth:`qtransient.Circuit.add_model`
connects it to a circuit, and :func:`qtransient.simulate` solves its equations
together with those of the network, see :mod:`qtransient._coupling`.

>>> import qtransient as qt
>>> class Coil(qt.Model):
...     '''Inductor with a resistance. Its current is the only state.'''
...     states = {"amps": 0.0}
...
...     def __init__(self, ohm, henry):
...         self.ohm, self.henry = ohm, henry
...
...     def currents(self, t, v, x):
...         return x[0]
...
...     def derivatives(self, t, v, x):
...         return (v - self.ohm * x[0]) / self.henry
>>> net = qt.Circuit("coil on a battery")
>>> _ = net.add_voltage_source("V", "plus", "0", 12.0, r_series=0.1)
>>> _ = net.add_model("coil", "plus", Coil(ohm=1.1, henry=1e-3))
>>> run = qt.simulate(net, 1e-5, 20e-3)
>>> round(float(run.i("coil")[-1]), 6)
10.0

docs/models.md explains the interface, the method and its checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._coupling import Family
from .sources import constant


class Model:
    """Base class of user-defined models. Connect them with :meth:`qtransient.Circuit.add_model`.

    Write a subclass with :meth:`currents` and, if the model has states, with
    :meth:`derivatives`. Both get the time ``t`` in seconds, the voltages ``v`` at
    the terminals and the values ``x`` of the states. ``v`` is one number if the model
    was added at a single node, otherwise an array with one voltage per terminal.
    ``x`` is an array in the order of :attr:`states`.

    The simulation calls these functions several times per step and in any order, so
    they must not change anything. :meth:`update` can. It runs once after every sample.
    """

    #: Names of the states with their values at the start, for example ``{"speed": 0.0}``.
    #: The results leave out a state whose name begins with an underscore.
    states: dict = {}
    #: Names of the terminals for the results, for example ``("a", "b", "c")``.
    terminals: tuple = ()

    def currents(self, t, v, x):
        """Current from the node into each terminal, in amperes. 0 stands for no current at all."""
        raise NotImplementedError(f"{type(self).__name__} needs a method currents(self, t, v, x)")

    def derivatives(self, t, v, x):
        """Time derivative of each state."""
        raise NotImplementedError(f"{type(self).__name__} has states, so it needs a method derivatives(self, t, v, x)")

    def update(self, t, v, x):
        """Called once after every sample. Change attributes here, for example to trip.

        The next step follows the change without oscillation. After a run every
        attribute has its value from before, so all runs start alike.
        """

    def outputs(self, t, v, x):
        """Further values to record, as a dictionary such as ``{"torque": 12.0}``."""
        return {}


class _Function(Model):
    """A model without states, from a function f(t, v)."""

    def __init__(self, function):
        self._function = function

    def currents(self, t, v, x):
        return self._function(t, v)


@dataclass(frozen=True)
class Placed:
    """A model and its place in a circuit. Its currents flow from ``nodes`` to ``back``."""

    name: str
    model: Model
    nodes: tuple
    back: tuple
    single: bool  # whether the model gets its voltage as one number
    labels: tuple  # names of the reported currents

    kind = Family  # what calculates models of this kind
    per_unit = False  # whether it is a machine of this package, whose states are around 1

    @property
    def updates(self) -> bool:
        return type(self.model).update is not Model.update

    @property
    def family(self) -> tuple:
        """What calculates this model together with others, and its numbers of states and terminals."""
        return self.kind, len(self.model.states), len(self.nodes)

    def start(self, stepper, steps: int) -> "Running":
        """What records this model during one run."""
        return Running(self, stepper.coupling, steps)

    def summary(self) -> str:
        """One line for Circuit.summary."""
        kind = self.model._function if isinstance(self.model, _Function) else type(self.model)
        count = len(self.model.states)
        return (f"X {self.name:<8} {','.join(self.nodes)} -> {','.join(dict.fromkeys(self.back))}  model "
                f"{getattr(kind, '__name__', type(kind).__name__)}"
                + (f" with {count} state{'s' if count > 1 else ''}" if count else ""))


class Running:
    """One model during a run. It records the states and outputs and calls :meth:`Model.update`."""

    def __init__(self, data, coupling, steps):
        self.data, self.coupling = data, coupling
        _, self.model, self.place, self.volts, self.at = next(part for part in coupling.parts if part[0] is data)
        self.names = tuple(self.outputs(0.0, *self.own(coupling.here)))
        self.shown = [k for k, state in enumerate(data.model.states) if not state.startswith("_")]
        self.SIGNALS = (*(state for state in data.model.states if not state.startswith("_")), *self.names)
        if len(set(self.SIGNALS)) < len(self.SIGNALS):
            raise ValueError(f"{data.name}: a state and an output have the same name")
        self.samples = np.full((steps + 1, len(self.SIGNALS)), np.nan)

    def own(self, u):
        """The voltages and states of this model among those of all models."""
        return u[self.at], u[self.place]

    def at_work(self):
        """What finds the steady state of this model, or None. Then it starts without current at t = 0."""
        return None

    def outputs(self, t, v, x):
        with np.errstate(all="ignore"):
            given = self.model.outputs(t, v, x)
        if not isinstance(given, dict):
            raise TypeError(f"{self.data.name}: outputs() must return a dictionary")
        return given

    def signals(self):
        """Names and values of the states and outputs, one value per sample."""
        return [(f"{self.data.name}.{name}", self.samples[:, k].copy()) for k, name in enumerate(self.SIGNALS)]

    def measure(self, now):
        """Record the sample, then let the model change itself."""
        v, x = self.own(self.coupling.here)
        given = self.outputs(now.t, v, x)
        if given.keys() != set(self.names):
            raise ValueError(f"{self.data.name}: outputs() must return the same names at every sample")
        self.samples[now.step] = [*x[self.shown], *(np.asarray(given[name]).item() for name in self.names)]
        if self.data.updates:
            self.model.update(now.t, v, x)

    def act(self, now):
        """Nothing to do. The simulation finds out by itself whether something changed the model."""

    def settings(self):
        """Attributes that a control can set: numbers, and functions of time that belong to the object."""
        own = type(self.model).__mro__[:-2]  # without Model and object
        numbers = {name for part in own for name, value in vars(part).items() if isinstance(value, Real)}
        numbers.update(name for name, value in vars(self.model).items() if isinstance(value, Real) or callable(value))
        return sorted(name for name in numbers if not name.startswith("_"))

    def set(self, name, value):
        """Give an attribute a new value for the rest of the run."""
        setattr(self.model, name, constant(value) if callable(getattr(self.model, name)) else value)


def add(circuit, name, nodes, model, reference) -> None:
    """Connect a model to a circuit. See Circuit.add_model."""
    from .circuit import is_ground

    if not isinstance(name, str) or not name:
        raise ValueError("element name must be a non-empty string")
    if isinstance(model, type):
        raise TypeError(f"{name}: give an object of the class, for example {model.__name__}(...)")
    if not isinstance(model, Model):
        if not callable(model):
            raise TypeError(f"{name}: a model must be an object of a subclass of qtransient.Model or a function f(t, v)")
        model = _Function(model)
    if any(data.model is model for data in circuit._controlled.values() if isinstance(data, Placed)):
        raise ValueError(f"{name}: this model is in the circuit already. Make a new object for each device")

    single = isinstance(nodes, str)
    nodes = (nodes,) if single else tuple(nodes)
    back = (reference,) * len(nodes) if isinstance(reference, str) else tuple(reference)
    if not nodes or len(back) != len(nodes):
        raise ValueError(f"{name}: give at least one node, and one reference for all nodes or one for each")
    if not all(isinstance(node, str) and node for node in nodes + back):
        raise ValueError(f"{name}: node names must be non-empty strings")
    if any(a == b or (is_ground(a) and is_ground(b)) for a, b in zip(nodes, back)):
        raise ValueError(f"{name}: a node and its reference must differ")

    states, terminals = model.states, tuple(model.terminals)
    if not isinstance(states, dict):
        raise TypeError(f"{name}: states must be a dictionary of names and values at the start")
    for key in states:
        if not isinstance(key, str) or not key or "." in key:
            raise ValueError(f"{name}: {key!r} cannot be the name of a state")
    if not all(math.isfinite(value) for value in states.values()):
        raise ValueError(f"{name}: every state needs a finite value at the start")
    if terminals and len(terminals) != len(nodes):
        raise ValueError(f"{name}: {type(model).__name__} has {len(terminals)} terminals "
                         f"({', '.join(map(str, terminals))}), but got {len(nodes)} nodes")
    if not terminals:
        terminals = ("a", "b", "c") if len(nodes) == 3 else range(1, len(nodes) + 1)
    labels = (name,) if len(nodes) == 1 else tuple(f"{name}.{terminal}" for terminal in terminals)
    taken = circuit._names & {name, *labels}
    if taken or len(set(labels)) < len(labels):
        raise ValueError(f"duplicate element name {min(taken or labels)!r}")
    circuit._names |= {name, *labels}
    circuit._controlled[name] = Placed(name, model, nodes, back, single, labels)
