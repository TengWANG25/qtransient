"""Harmonics of diode bridges when a run begins in steady state.

In steady state a diode bridge draws the same current in every cycle, but this current is no sine. Its fundamental is
part of the power flow in :mod:`qtransient._operating`. Its harmonics cause voltages in the network, and with these the
bridge draws a slightly different current. So two calculations alternate until they agree:

* Every bridge finds its currents for the voltage at its terminals, see :class:`qtransient.vfd.Bridge`.
* The network finds the voltages for the currents of all bridges. To harmonics it is linear, and motors, generators
  and inverters are admittances.

A bridge alone would take the harmonics of the voltage as given, although they change with its current. So it has a
reactance with a resistance beside it in front. The reactance is that of the network for low harmonics, and the
resistance that for the highest ones. Only what both do not explain, like a resonance, is left to the search. Anderson's
method (1965) makes it quick.

Parts of a space vector have an order, which is how many times they turn in a cycle of the fundamental. The negative
sequence of a harmonic has a negative order, because it turns backwards. All values are in per unit of the devices.
"""

from __future__ import annotations

import math

import numpy as np

from ._operating import Field
from ._sparse import on_diagonal
from ._steady import Phasors

#: The highest harmonic, and the largest angle (rad) by which it may turn in a time step.
HIGHEST, TURNS = 50, 1.0
#: Currents below this value are left out, and conductances beside the reactance in front of a bridge.
FAINT, SMALL = 1e-7, 1e-3
#: The search ends when nothing misses by more than this, or after the most rounds. It learns from the last ones.
ENOUGH, ROUNDS, LAST = 2e-5, 40, 20
#: More may not be missing after the last round.
ROUGH = 1e-3
#: The bridges settle up to this share of what still misses.
SHARE = 0.01


class _Tied:
    """The bridges among devices whose voltages turn alike, and the network at their harmonics.

    A guess has a row for each bridge: the power that it takes from the fundamental and its current of the negative
    sequence, then for every order the voltage behind the impedance and the current that the controls beside it add.
    """

    def __init__(self, search, group):
        self.search, self.group, self.networks = search, group, {}
        self.w = group.seen.w
        self.ends = [k for k, device in enumerate(group.devices) if device.bridge]
        self.devices = [group.devices[k] for k in self.ends]
        highest = max(min(HIGHEST, int(TURNS / (self.w * search.dt))), 1)
        self.orders = np.r_[2:highest + 1, -np.arange(2, highest + 1)]
        self.nodes, self.volts = {}, None  # voltages of all nodes by harmonic, and those of the bridges by order
        last = max((order for order in range(2, highest + 1) if order % 6 in (1, 5)), default=0)  # of balanced bridges
        for k, device in enumerate(self.devices):
            x, r = 0.0, math.inf
            if last:
                low, high = (np.mean([volts[k, k] for volts in self.network(order)[2:]]) for order in (2, last))
                x, conducts = max(low.imag / 2, 0.0), (1 / high).real
                r = 1 / conducts if conducts > SMALL else math.inf
            device.bridge.prepare(self.w / (2 * math.pi), x, r)
        self.first = np.zeros((len(self.devices), 2 + 2 * self.orders.size), dtype=complex)
        self.first[:, 0] = [device.bridge.power for device in self.devices]
        self.behind, self.added = slice(2, 2 + self.orders.size), slice(2 + self.orders.size, None)

    def network(self, order):
        """The network for this harmonic and the voltages for one per unit of each current into it.

        The voltages are those of all nodes, with columns for the positive and then for the negative sequence of the
        bridges, and those of the bridges in either sequence for currents in the same one.
        """
        if order not in self.networks:
            search, group, seen = self.search, self.group, self.group.seen
            field = Field(order * self.w, search.dt)
            admittances = np.array([device.harmonic(field, order) for device in group.devices], dtype=complex).T
            shunt = sum(gives @ on_diagonal(y) @ sees for sees, gives, y in zip(
                (seen.first, seen.second, seen.zero), (seen.gives, seen.back, seen.down), admittances))
            network = Phasors(search.net, field.w * search.dt, search.y_r, search.waves, shunt)
            nodes = network.volts(0.0, np.hstack([gives.toarray()[:, self.ends] for gives in (seen.gives, seen.back)]))
            one, two = np.hsplit(nodes, 2)
            self.networks[order] = network, nodes, (seen.first @ one)[self.ends], (seen.second @ two)[self.ends]
        return self.networks[order]

    def take(self, guess):
        """Let the bridges draw these powers and currents of the negative sequence."""
        for device, (power, second) in zip(self.devices, guess[:, :2]):
            device.bridge.power, device.bridge.second = complex(power), complex(second)

    def answer(self, x, guess, miss):
        """What the bridges and the network make of a guess, if ``miss`` was missing before."""
        seen, out, size = self.group.seen, np.zeros_like(guess), self.orders.size
        first = (seen.v0 + seen.z @ self.search._parts(x)[0][self.group.place])[self.ends]
        amps = np.array([device.bridge.meet(v, device.second, self.orders, row, SHARE * miss) for device, v, row in zip(
            self.devices, first, guess[:, self.behind])]).reshape(len(guess), size)
        total = amps + guess[:, self.added]
        self.nodes, self.volts = {}, np.zeros_like(total)
        half = size // 2
        for k, order in enumerate(self.orders[:half].tolist()):
            into = -np.r_[total[:, k], total[:, half + k].conj()]  # as phasors of both sequences
            if np.abs(into).max() > FAINT:
                self.nodes[order] = nodes = self.network(order)[1] @ into
                self.volts[:, k] = (seen.first @ nodes)[self.ends]
                self.volts[:, half + k] = (seen.second @ nodes)[self.ends].conj()
        for k, device in enumerate(self.devices):
            out[k, :2] = device.bridge.power, device.bridge.second
            out[k, self.behind] = self.volts[k] + device.bridge.impedance(self.orders) * amps[k]
            out[k, self.added] = device.added(complex(first[k]), self.w, self.orders, self.volts[k])
        return out

    def finish(self):
        """Tell all devices the harmonics. Return the network and the voltages of the nodes for each of them."""
        seen, w, dt = self.group.seen, self.w, self.search.dt
        parts = [(order, Field(order * w, dt), seen.first @ nodes, seen.second @ nodes)
                 for order, nodes in self.nodes.items()]
        for k, device in enumerate(self.group.devices):
            device.harmonics = [(order, field, complex(one[k]), complex(two[k])) for order, field, one, two in parts]
        return [(None, self.networks[order][0], nodes) for order, nodes in self.nodes.items()]


def join(search, x):
    """Let all bridges and the network agree. Return the unknowns of the search and the harmonics of the network."""
    groups = [_Tied(search, group) for group in search.groups if any(device.bridge for device in group.devices)]
    ends = np.cumsum([group.first.size for group in groups])[:-1]
    guess, guesses, answers = np.concatenate([group.first.ravel() for group in groups]), [], []
    miss = 0.01
    for _ in range(ROUNDS):
        rows = [part.reshape(group.first.shape) for group, part in zip(groups, np.split(guess, ends))]
        for group, part in zip(groups, rows):
            group.take(part)
        x = search.run(x)
        answer = np.concatenate([group.answer(x, part, miss).ravel() for group, part in zip(groups, rows)])
        miss = np.abs(answer - guess).max()
        if miss <= ENOUGH:
            break
        guesses, answers = [*guesses[-LAST:], guess.view(float)], [*answers[-LAST:], answer.view(float)]
        misses = np.array(answers) - guesses
        if len(guesses) == 1:
            guess = answer
            continue
        # The mixture of the last answers that misses least if everything were linear
        change = misses[:-1] - misses[-1]
        shares = np.linalg.lstsq(change.T, -misses[-1], rcond=1e-10)[0]
        guess = (answers[-1] + shares @ (np.array(answers[:-1]) - answers[-1])).view(complex)
    if not miss <= ROUGH:
        names = ", ".join(repr(device.name) for group in groups for device in group.devices)
        raise ValueError(f"found no steady state for the harmonics of the diode bridges of {names}. Perhaps the "
                         "network cannot carry their power. A run from rest shows what happens")
    return x, [part for group in groups for part in group.finish()]
