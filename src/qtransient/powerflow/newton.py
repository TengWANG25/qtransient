"""Classical sparse Newton reference for constant-power AC networks."""
from __future__ import annotations

from numbers import Integral
from time import perf_counter

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import splu

from .case import BUS_I, VA, Case
from .network import bus_types, make_sbus, make_ybus
from .solve import PowerFlowResult, _gen_voltage_start, _validate_tol


def _jacobian(Y, v, free, pq):
    """Polar derivatives of S = V * conj(Y V), restricted to unknowns."""
    V = diags(v)
    I = diags(Y @ v)
    unit = diags(np.divide(v, np.abs(v), where=v != 0, out=np.zeros_like(v)))
    angle = 1j * V @ (I - Y @ V).conjugate()
    magnitude = unit @ I.conjugate() + V @ (Y @ unit).conjugate()
    aa = angle[free][:, free].real
    if pq.size == 0:
        return aa.tocsc()
    return bmat([[aa, magnitude[free][:, pq].real],
                 [angle[pq][:, free].imag, magnitude[pq][:, pq].imag]], format="csc")


def newton_power_flow(case: Case, *, tol: float = 1e-8, max_iter: int = 20,
                      flat_start: bool = False) -> PowerFlowResult:
    """Solve AC power balance with a sparse polar Newton step and backtracking.

    Mismatch is max absolute active (PV and PQ) or reactive (PQ) imbalance
    in per unit, before voltage scaling. The Jacobian is generally nonsymmetric.
    This reference uses classical LU and does not enforce generator Q limits.
    Check converged before interpreting the voltages. A failed line search
    returns the last accepted iterate. A singular Jacobian raises an error.
    """
    _validate_tol(tol)
    if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    start = perf_counter()
    ref, pv, pq = bus_types(case)
    free = np.r_[pv, pq]
    Y, S = make_ybus(case), make_sbus(case)
    vm, va = _gen_voltage_start(case), np.deg2rad(case.bus[:, VA])
    if flat_start:
        vm[pq] = 1.
        va[free] = 0.
    if not (np.all(vm[np.r_[ref, free]] > 0) and np.isfinite(vm).all() and np.isfinite(va).all()):
        raise ValueError("expected positive finite magnitudes and finite angles")

    def evaluate(mag, phase):
        v = mag * np.exp(1j * phase)
        error = v * (Y @ v).conj() - S
        if not np.isfinite(error).all():
            raise ArithmeticError("nonfinite AC power mismatch")
        f = np.r_[error.real[free], error.imag[pq]]
        return v, f, float(np.max(np.abs(f), initial=0.))

    v, f, norm = evaluate(vm, va)
    history = [norm]
    count = 0
    reason = "iteration limit"
    while norm >= tol and count < max_iter:
        step = splu(_jacobian(Y, v, free, pq)).solve(-f)
        count += 1
        if not np.isfinite(step).all():
            raise ArithmeticError("nonfinite Newton correction")
        for k in range(13):
            alpha = 2.0 ** -k
            next_vm, next_va = vm.copy(), va.copy()
            next_va[free] += alpha * step[:free.size]
            next_vm[pq] += alpha * step[free.size:]
            if np.any(next_vm[pq] <= 0):
                continue
            new_v, new_f, trial = evaluate(next_vm, next_va)
            if trial < norm:
                vm, va, v, f, norm = next_vm, next_va, new_v, new_f, trial
                history.append(norm)
                break
        else:
            reason = "no decreasing step"
            break
    return PowerFlowResult(
        case=case.name, method="Newton (polar)", bus=case.bus[:, BUS_I].astype(int),
        vm=vm, va=np.rad2deg(va), converged=bool(norm < tol), iterations=len(history)-1,
        solver={"name": "lu", "factorizations": count,
                "stop": "converged" if norm < tol else reason},
        mismatch=np.asarray(history),
        losses_mw=float(np.sum((v * (Y @ v).conj()).real) * case.base_mva),
        wall_time=perf_counter()-start,
    )
