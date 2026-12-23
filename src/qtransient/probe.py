"""Extract one fixed-network EMT solve for a voltage readout experiment."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.sparse import csr_matrix

from .accuracy import _output_index
from .circuit import Circuit
from .emt import _compile, _time_grid, simulate
from .linsolve import LUSolver


@dataclass(frozen=True)
class VoltageProbe:
    """One nodal system and the sparse LU voltage at the selected node.

    The rows of ``matrix`` (siemens) and ``rhs`` (amperes) follow
    ``unknown_nodes``. Ground and nodes driven by ideal voltage sources
    have been eliminated. The zero-based ``component`` selects ``node``
    in this reduced system.
    """

    node: str
    step: int
    time_s: float
    unknown_nodes: tuple[str, ...]
    component: int
    matrix: csr_matrix
    rhs: np.ndarray
    reference_v: float


class _ProbeLU(LUSolver):
    """Retain only the latest right-hand side supplied by the integrator."""

    rhs: np.ndarray

    def solve(self, b):
        self.rhs = b.copy()
        return super().solve(b)


def voltage_probe(circuit: Circuit, dt: float, step: int, node: str) -> VoltageProbe:
    """Run sparse LU through ``step`` and extract that step's linear system.

    The fixed network starts de-energized. Step 1 is the first solve, at
    time ``dt`` seconds. Each call runs a fresh simulation, evaluating
    sources once per step and using the LU history for all dynamic branches.
    An isolated solve on the returned data cannot affect later samples.

    A zero right-hand side is a valid snapshot with zero voltage. Skip
    quantum state preparation for such a sample.
    """
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 1:
        raise ValueError("step must be a positive integer")
    if isinstance(dt, bool) or not isinstance(dt, Real):
        raise ValueError("dt must be positive and finite")
    step = int(step)
    end = float(dt) * step
    dt, _ = _time_grid(dt, end)
    net = _compile(circuit, dt, lines=True)
    component = _output_index(net, node)
    solver = _ProbeLU()
    run = simulate(circuit, dt, end, solver=solver)
    return VoltageProbe(
        node=node,
        step=step,
        time_s=float(run.t[-1]),
        unknown_nodes=tuple(net.nodes[i] for i in net.unknown),
        component=component,
        matrix=net.g_uu,
        rhs=solver.rhs,
        reference_v=float(run.v(node)[-1]),
    )
