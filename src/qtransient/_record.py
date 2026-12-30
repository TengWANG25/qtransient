"""What a run keeps of its samples.

The time loops write every sample into a row of two small tables, one for the network and one for the signals of
the models. When they are full, their results move to arrays for the whole run. These have a column for each
voltage, current and signal that the user wants, so a run needs little more memory than its results.
"""

from __future__ import annotations

import difflib
import itertools
import re
from collections.abc import Iterable

import numpy as np
import scipy.sparse as sp

from .circuit import is_ground

#: The tables have about this many numbers, so that they fit into the cache of a processor.
NUMBERS = 2 ** 18
#: The most rows. Their number is a multiple of BATCH, for which generators calculate their results at once.
MOST = 1024
BATCH = 64


def places(*sizes):
    """Slices for parts of these sizes, one after the other."""
    ends = [0, *itertools.accumulate(sizes)]
    return [slice(first, last) for first, last in zip(ends, ends[1:])]


def reported(circuit, own):
    """Columns and signs of the parts of every current that the results have.

    ``own`` has the column and the sign of the current of each single element.
    """
    return {name: [(own[part][0], sign * own[part][1]) for part, sign in parts]
            for name, parts in circuit._parts(own).items()}


def wanted(keep, names, note=""):
    """The names that the entries of ``keep`` stand for, see qtransient.simulate. ``note`` ends an error message."""
    under = {}  # what every name, and every part of a name before a dot, stands for
    for name in dict.fromkeys(names):
        parts = name.split(".")
        for k in range(1, len(parts) + 1):
            under.setdefault(".".join(parts[:k]), []).append(name)
    found = set()
    for entry in keep:
        own, open_ended = under.get(entry), "*" in entry or "?" in entry
        if own is None and open_ended:
            fits = re.compile(re.escape(entry).replace(r"\*", ".*").replace(r"\?", "."), re.DOTALL).fullmatch
            own = [name for label, inside in under.items() if fits(label) for name in inside]
        if not own and not is_ground(entry):  # the voltage of ground is known
            close = " or ".join(map(repr, difflib.get_close_matches(entry, under, cutoff=0.5)))
            raise ValueError(f"keep: no node, element or signal {'fits' if open_ended else 'is named'} {entry!r}"
                             + (f". Did you mean {close}?" if close else "") + note)
        found.update(own or ())
    return found


class Record:
    """The results of one run.

    ``nodes`` gives the column in the table of the network for each name, and ``currents`` the columns and signs of
    the parts that add up to each current. ``signals`` gives the column in the other table.
    """

    def __init__(self, keep, steps, nodes, currents, width, signals=None, others=0, note=""):
        groups, self.keep = [nodes, currents, signals or {}], None
        if keep is not None:
            self.keep = tuple(keep) if isinstance(keep, Iterable) and not isinstance(keep, str) else (keep,)
            if not all(isinstance(entry, str) for entry in self.keep):
                raise TypeError("keep must be a name or a sequence of names")
            found = wanted(self.keep, itertools.chain(*groups), note)
            groups = [{name: place for name, place in group.items() if name in found} for group in groups]
        self.names = [list(group) for group in groups]
        self.size = min(max(BATCH, min(MOST, NUMBERS // (width + others)) // BATCH * BATCH), steps + 1)
        self.network, self.models = np.zeros((self.size, width)), np.zeros((self.size, others))
        self.samples, self.first = steps + 1, 0
        count = sum(map(len, self.names))
        try:
            self.voltages, self.currents, self.signals = (
                np.zeros((steps + 1, len(names)), order="F") for names in self.names)
        except MemoryError:
            raise MemoryError(f"the {count} voltages, currents and signals of this run need "
                              f"{8e-9 * count * (steps + 1):.3g} GB. Choose fewer of them with keep") from None
        of_voltages, parts, of_signals = (list(group.values()) for group in groups)
        # The columns of the network that the results need, and the matrix that adds up the parts of every current
        columns, signs = np.array([part for each in parts for part in each]).reshape(-1, 2).T
        self.needed, at = np.unique(np.r_[of_voltages, columns].astype(int), return_inverse=True)
        self.of_voltages, self.of_signals = at[:len(of_voltages)], np.array(of_signals, dtype=int)
        self.sums = sp.csr_array((signs.astype(float), at[len(of_voltages):], np.cumsum([0, *map(len, parts)])),
                                 shape=(len(parts), len(self.needed)))

    def row(self, step):
        """The row for this sample. The samples come one after the other."""
        if step - self.first == self.size:
            self.move()
        return step - self.first

    def complete(self, rows, at):
        """Fill in what follows from the rest of these rows. The samples have the places ``at`` in the results."""

    def move(self):
        """Move the samples in the tables to the results."""
        count = min(self.size, self.samples - self.first)
        rows, at = slice(count), slice(self.first, self.first + count)
        self.complete(rows, at)
        network = np.ascontiguousarray(self.network[rows].T[self.needed])
        self.voltages[at] = network[self.of_voltages].T
        self.currents[at] = (self.sums @ network).T
        self.signals[at] = self.models[rows].take(self.of_signals, axis=1)
        self.models[rows] = 0.0
        self.first += count

    def results(self):
        """The arrays of the whole run, for SimulationResult."""
        self.move()
        nodes, currents, signals = self.names
        return dict(nodes=nodes, voltages=self.voltages,
                    currents={name: self.currents[:, k] for k, name in enumerate(currents)},
                    signals={name: self.signals[:, k] for k, name in enumerate(signals)}, keep=self.keep)
