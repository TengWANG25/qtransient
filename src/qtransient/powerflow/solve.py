"""DC and fast decoupled AC power flow with pluggable linear solvers."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from numbers import Integral
from typing import Optional

import numpy as np

from ..linsolve import (
    DiagonalScaling, DilationSolver, LinearSolver, LUSolver, SchurSolver, get_solver,
)
from ..linsolve.base import _solve_real
from .case import BUS_I, BUS_TYPE, GEN_BUS, GEN_STATUS, GS, PV, REF, VA, VG, VM, Case
from .network import _classify_buses, make_b_xb, make_bdc, make_sbus, make_ybus


@dataclass
class PowerFlowResult:
    """Power flow solution.

    ``vm`` in per unit and ``va`` in degrees, ordered like ``bus``
    (external bus numbers). For DC, ``mismatch`` contains one value, the
    largest absolute active power mismatch at non-reference buses in per
    unit. For fast decoupled AC it records the maximum absolute P or Q
    mismatch divided by the local voltage magnitude, initially and after
    each half iteration. Newton uses unscaled P and Q mismatches in per
    unit, initially and after each accepted step.
    """

    case: str
    method: str
    bus: np.ndarray
    vm: np.ndarray
    va: np.ndarray
    converged: bool
    iterations: int
    solver: dict
    mismatch: np.ndarray = field(default_factory=lambda: np.zeros(0))
    losses_mw: Optional[float] = None
    wall_time: float = 0.0

    def __repr__(self) -> str:
        return (
            f"PowerFlowResult({self.case!r}, method={self.method!r}, converged={self.converged}, "
            f"iterations={self.iterations}, solver={self.solver.get('name', '?')!r})"
        )


def _ac_start(case: Case, flat_start: bool):
    """Initialize the same active variables for both AC methods."""
    ref, pv, pq, anchor = _classify_buses(case)
    free = np.r_[pv, pq]
    idx = {int(b): i for i, b in enumerate(case.bus[:, BUS_I])}
    vm = case.bus[:, VM].copy()
    for g in case.gen:
        i = idx[g[GEN_BUS]]
        if g[GEN_STATUS] > 0 and case.bus[i, BUS_TYPE] in (REF, PV):
            vm[i] = g[VG]
    va = np.deg2rad(case.bus[:, VA])
    if flat_start:
        vm[pq] = 1.
        va[free] = va[anchor[free]]
    if not (np.all(vm[np.r_[ref, free]] > 0) and np.isfinite(vm).all() and np.isfinite(va).all()):
        raise ValueError("expected positive finite magnitudes and finite angles")
    return free, pq, vm, va


def _validate_tol(tol: float) -> None:
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")


def dc_power_flow(case: Case, solver="lu", tol: float = 1e-8) -> PowerFlowResult:
    """DC power flow: solve ``B theta = P`` for the non-reference bus angles.

    ``solver`` is a name (``"lu"``, ``"hhl"``, ``"signed_hhl"``, ``"qsvt"``, ``"vqls"``) or a
    solver instance. Angles are relative to the first reference bus in each island,
    preserving any differences between prescribed reference angles.
    ``converged`` is true if the maximum absolute non-reference active power
    mismatch is below ``tol`` (per unit). The tolerance checks the result of
    a single solve and does not trigger extra refinement.
    """
    _validate_tol(tol)
    t0 = time.perf_counter()
    ref, pv, pq, anchor = _classify_buses(case)
    pvpq = np.r_[pv, pq]
    Bbus, p_shift = make_bdc(case)
    p = make_sbus(case).real - p_shift - case.bus[:, GS] / case.base_mva
    # A common angle offset has no physical effect. Removing it before
    # encoding the RHS keeps approximate solvers independent of that choice.
    origin = case.bus[anchor, VA]
    va = case.bus[:, VA].copy()
    theta = np.deg2rad(va - origin)
    lin = get_solver(solver)
    if pvpq.size:
        rhs = p[pvpq] - Bbus[pvpq][:, ref] @ theta[ref]
        lin.prepare(Bbus[pvpq][:, pvpq])
        theta[pvpq] = _solve_real(lin, rhs, "DC voltage angles")
        va[pvpq] = np.rad2deg(theta[pvpq]) + origin[pvpq]
    residual = (Bbus @ theta - p)[pvpq]
    mismatch = np.max(np.abs(residual), initial=0.0)
    return PowerFlowResult(
        case=case.name,
        method="dc",
        bus=case.bus[:, BUS_I].astype(np.int64),
        vm=np.ones(case.n_bus),
        va=va,
        converged=bool(mismatch < tol),
        iterations=1 if pvpq.size else 0,
        solver=lin.info() if pvpq.size else {"name": lin.name, "solves": 0},
        mismatch=np.array([mismatch]),
        wall_time=time.perf_counter() - t0,
    )


def _independent_solver(solver):
    """Clone the configuration for B-double-prime without copying SuperLU."""
    if isinstance(solver, LUSolver):
        # A subclass can carry user settings. Leave out only the previous factor,
        # which cannot be copied. prepare() replaces it for B-double-prime.
        clone = copy.copy(solver)
        clone._lu = None
        return copy.deepcopy(clone)
    if type(solver) in (DiagonalScaling, SchurSolver, DilationSolver):
        # prepare() replaces the wrapper's matrix-dependent state.
        clone = copy.copy(solver)
        clone.solver = _independent_solver(solver.solver)
        return clone
    return copy.deepcopy(solver)


def ac_power_flow(
    case: Case,
    solver="lu",
    solver_q=None,
    tol: float = 1e-8,
    max_iter: int = 100,
    flat_start: bool = False,
) -> PowerFlowResult:
    """AC power flow by the fast decoupled XB method.

    Each iteration solves ``B' dVa = -dP/|V|`` and ``B'' dVm = -dQ/|V|``.
    B' and B'' are constant, so each solver is prepared once and reused,
    which is the property that makes the method a natural host for quantum
    linear solvers (Feng, Zhou and Zhang, IEEE TPWRS 2021). The outer
    iteration checks the nonlinear power balance after each update.
    Approximate linear solves can change the convergence path.

    Parameters
    ----------
    solver : str or LinearSolver
        Used for B' (and, by default, a deep copy of it for B'').
    solver_q : str or LinearSolver, optional
        A different solver for B'' (the Q-V half iteration).
    tol : float
        Convergence when the largest absolute voltage-scaled mismatch
        (P or Q divided by the local voltage magnitude) is below ``tol``.
    max_iter : int
        Maximum number of P-Q iteration pairs.
    flat_start : bool
        Start PQ magnitudes at 1 pu and free angles at their island's
        reference angle. Keep generator targets at reference and PV buses.

    Generator reactive limits are not enforced. A nonpositive magnitude
    proposal stops the iteration at the last valid state without convergence.
    """
    if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    _validate_tol(tol)
    t0 = time.perf_counter()
    pvpq, pq, vm, va = _ac_start(case, flat_start)
    Ybus = make_ybus(case)
    Sbus = make_sbus(case)
    Bp, Bpp = make_b_xb(case)

    lin_p = get_solver(solver)
    second = solver if solver_q is None else solver_q
    if isinstance(second, LinearSolver) and second is solver:
        lin_q = _independent_solver(second)
    else:
        lin_q = get_solver(second)
    if pvpq.size:
        lin_p.prepare(Bp[pvpq][:, pvpq])
    if pq.size:
        lin_q.prepare(Bpp[pq][:, pq])

    def mismatch(vm, va):
        V = vm * np.exp(1j * va)
        mis = V * np.conj(Ybus @ V) - Sbus
        dP, dQ = mis.real[pvpq] / vm[pvpq], mis.imag[pq] / vm[pq]
        if not (np.isfinite(mis).all() and np.isfinite(dP).all() and np.isfinite(dQ).all()):
            raise ArithmeticError("nonfinite AC power mismatch")
        return dP, dQ

    dP, dQ = mismatch(vm, va)
    history = [max(np.max(np.abs(dP), initial=0), np.max(np.abs(dQ), initial=0))]
    converged = history[-1] < tol
    it = 0
    while not converged and it < max_iter:
        it += 1
        va[pvpq] -= _solve_real(lin_p, dP, "AC angle correction")
        dP, dQ = mismatch(vm, va)
        history.append(max(np.max(np.abs(dP), initial=0), np.max(np.abs(dQ), initial=0)))
        if history[-1] < tol:
            converged = True
            break
        if pq.size:
            proposed = vm[pq] - _solve_real(lin_q, dQ, "AC magnitude correction")
            if np.any(proposed <= 0) or not np.isfinite(proposed).all():
                break
            vm[pq] = proposed
            dP, dQ = mismatch(vm, va)
            history.append(max(np.max(np.abs(dP), initial=0), np.max(np.abs(dQ), initial=0)))
            converged = history[-1] < tol

    V = vm * np.exp(1j * va)
    losses = float(np.sum((V * np.conj(Ybus @ V)).real) * case.base_mva)
    return PowerFlowResult(
        case=case.name,
        method="fast decoupled (XB)",
        bus=case.bus[:, BUS_I].astype(np.int64),
        vm=vm,
        va=np.rad2deg(va),
        converged=bool(converged),
        iterations=it,
        solver={
            "name": lin_p.name if lin_p.name == lin_q.name else f"{lin_p.name} (B'), {lin_q.name} (B'')",
            "P": lin_p.info() if pvpq.size else {"name": lin_p.name, "solves": 0},
            "Q": lin_q.info() if pq.size else {"name": lin_q.name, "solves": 0},
        },
        mismatch=np.array(history),
        losses_mw=losses,
        wall_time=time.perf_counter() - t0,
    )
