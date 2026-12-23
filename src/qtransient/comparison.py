"""Controlled EMT replay to separate isolated solves from history feedback."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .accuracy import _output_index
from .circuit import Circuit
from .emt import _compile, _time_grid, simulate
from .linsolve import LinearSolver, LUSolver, get_solver
from .linsolve.base import _solve_real
from .result import SimulationResult


@dataclass
class HistoryComparison:
    """Three time-aligned traces at one unknown node.

    reference uses LU throughout. isolated_v uses the candidate solver on
    the LU right-hand sides. feedback uses that solver's own RLC history.
    The reference wall time includes the isolated solves.
    """

    node: str
    reference: SimulationResult
    isolated_v: np.ndarray
    feedback: SimulationResult
    isolated_solver: dict

    @property
    def max_isolated_error_v(self) -> float:
        return float(np.max(np.abs(self.isolated_v - self.reference.v(self.node))))

    @property
    def max_feedback_error_v(self) -> float:
        return self.feedback.max_error(self.reference, [self.node])


class _ReplayLU(LUSolver):
    def __init__(self, candidate, index):
        super().__init__()
        self.candidate = candidate
        self.index = index
        self.trace = [0.0]

    def prepare(self, A):
        super().prepare(A)
        self.candidate.prepare(A.copy())

    def solve(self, b):
        self.trace.append(_solve_real(self.candidate, b, "nodal voltages")[self.index])
        return super().solve(b)


def _shared_sources(circuit: Circuit) -> Circuit:
    """Memoize each waveform by sample time for one controlled comparison."""
    sampled = copy.copy(circuit)
    sampled.elements = [
        replace(el, waveform=lru_cache(maxsize=None)(el.waveform)) if el.waveform is not None else el
        for el in circuit.elements
    ]
    return sampled


def compare_histories(
    circuit: Circuit, dt: float, t_end: float, solver: str | LinearSolver, node: str
) -> HistoryComparison:
    """Measure solver error with LU history and again with normal feedback.

    Both runs use the same sampled sources. The solver is prepared afresh
    before each run. Set a seed for stochastic solvers. Any solver state,
    including VQLS warm starts, evolves independently within each run.
    Check isolated_solver and feedback.solver for inner convergence.
    """
    dt, _ = _time_grid(dt, t_end)
    index = _output_index(_compile(circuit, dt, lines=True), node)
    candidate = get_solver(solver)
    replay = _ReplayLU(candidate, index)
    sampled = _shared_sources(circuit)
    reference = simulate(sampled, dt, t_end, solver=replay)
    isolated_solver = candidate.info().copy()
    feedback = simulate(sampled, dt, t_end, solver=candidate)
    return HistoryComparison(node, reference, np.asarray(replay.trace), feedback, isolated_solver)
