"""Cross-check hybrid DC and AC voltages and both branch ends against PYPOWER."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from pypower import api as pp
from pypower.idx_brch import (
    BR_B, BR_R, BR_STATUS, BR_X, F_BUS, PF, PT, QF, QT, SHIFT, TAP, T_BUS,
)
from pypower.idx_bus import BS, BUS_I, BUS_TYPE, GS, PD, PQ, PV, QD, VA, VM
from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG
from pypower_dc import rundcpf

import qtransient as qt
from qtransient import powerflow as pf

SEED = 20261220
TOL = 1e-8
LIMITS = dict(mismatch_pu=TOL, balance_pu=TOL, angle_error_deg=1e-6, vm_error_pu=1e-8,
              branch_p_error_mw=1e-5, branch_q_error_mvar=1e-5)


def networks(seed=SEED):
    """Generate fresh inputs for both codes, drawing each perturbation only once."""
    rng = np.random.default_rng(seed)
    for rows, columns in ((9, 12), (16, 13), (23, 17)):
        for trial in range(1, 4):
            case = pf.grid_case(rows, columns)
            pq = case.bus[:, BUS_TYPE] == PQ
            case.bus[pq, PD:QD + 1] *= rng.uniform(.90, 1.10, (pq.sum(), 1))
            case.branch[:, BR_R:BR_X + 1] *= rng.uniform(.85, 1.15, (len(case.branch), 1))
            yield case.name, trial, dict(version="2", baseMVA=case.base_mva, bus=case.bus,
                                         gen=case.gen, branch=case.branch)
    for n in (14, 57, 118, 300):
        name = f"case{n}"
        yield name, None, getattr(pp, name)()


def direct_flows(ppc, vm, va, ac):
    """Compute terminal injections and nodal imbalance without network matrices."""
    base, bus, branch = ppc["baseMVA"], ppc["bus"], ppc["branch"]
    index = {num: k for k, num in enumerate(bus[:, BUS_I])}
    on = branch[:, BR_STATUS] > 0
    line = branch[on]
    f = [index[num] for num in line[:, F_BUS]]
    t = [index[num] for num in line[:, T_BUS]]
    tau = np.where(line[:, TAP] == 0, 1., line[:, TAP])
    power = np.zeros((len(branch), 2), complex)
    if ac:
        v = vm * np.exp(1j * np.deg2rad(va))
        # At the line side of the ideal transformer the complex power is unchanged.
        u = v[f] / (tau * np.exp(1j * np.deg2rad(line[:, SHIFT])))
        current = (u - v[t]) / (line[:, BR_R] + 1j * line[:, BR_X])
        charging = .5j * line[:, BR_B]
        power[on, 0] = base * u * np.conj(current + charging * u)
        power[on, 1] = base * v[t] * np.conj(-current + charging * v[t])
    else:
        angle = np.deg2rad(va[f] - va[t] - line[:, SHIFT])
        power[on, 0] = base * angle / (tau * line[:, BR_X])
        power[on, 1] = -power[on, 0]

    # These cases have a generator at each PV and reference bus and no isolated buses.
    residual = bus[:, PD] + 1j * bus[:, QD]
    residual += (bus[:, GS] - 1j * bus[:, BS]) * vm**2 if ac else bus[:, GS]
    for g in ppc["gen"]:
        if g[GEN_STATUS] > 0:
            residual[index[g[GEN_BUS]]] -= g[PG] + 1j * g[QG]
    np.add.at(residual, f, power[on, 0])
    np.add.at(residual, t, power[on, 1])
    pq = bus[:, BUS_TYPE] == PQ
    imbalance = residual.real[pq | (bus[:, BUS_TYPE] == PV)]
    if ac:
        imbalance = np.r_[imbalance, residual.imag[pq]]
    return power, float(np.max(np.abs(imbalance)) / base)


def compare(name, ppc, ac):
    """Solve the same inputs independently, then check the original equations."""
    case = pf.from_ppc(ppc, name)
    hhl = qt.SignedHHLSolver(12, refine_iters=4)
    solver = qt.SchurSolver(qt.DilationSolver(hhl) if ac else hhl, size=8)
    if ac:
        run = pf.newton_power_flow(case, solver=solver, tol=TOL, max_iter=10)
    else:
        run = pf.dc_power_flow(case, solver=solver, tol=TOL)
    options = pp.ppoption(VERBOSE=0, OUT_ALL=0, PF_ALG=1, PF_TOL=1e-10, ENFORCE_Q_LIMS=False)
    ref, ok = (pp.runpf if ac else rundcpf)(ppc, options)
    if not (ok and run.converged):
        raise ArithmeticError(f"{name} {run.method} convergence failure, PYPOWER={ok}, "
                              f"qtransient={run.converged}")
    bus, branch = ref["bus"], ref["branch"]
    if (not np.array_equal(run.bus, bus[:, BUS_I])
            or not np.array_equal(run.bus, ppc["bus"][:, BUS_I])
            or not np.array_equal(branch[:, :PF], ppc["branch"][:, :PF])):
        raise ArithmeticError(f"{name} bus or branch order changed")

    power, balance = direct_flows(ppc, run.vm, run.va, ac)
    delta = run.va - bus[:, VA]
    angle = np.where(abs(delta) > 180., (delta + 180.) % 360. - 180., delta)
    errors = dict(
        mismatch_pu=float(run.mismatch[-1]), balance_pu=balance,
        angle_error_deg=float(np.max(abs(angle))),
        vm_error_pu=float(np.max(abs(run.vm - bus[:, VM]))) if ac else None,
        branch_p_error_mw=float(np.max(abs(power.real - branch[:, [PF, PT]]))),
        branch_q_error_mvar=float(np.max(abs(power.imag - branch[:, [QF, QT]]))) if ac else None,
    )
    for key, value in errors.items():
        if value is not None and not 0 <= value < LIMITS[key]:
            raise ArithmeticError(f"{name} {run.method} failed {key}={value}, limit {LIMITS[key]}")
    return dict(buses=case.n_bus, branches=len(branch), flow="ac" if ac else "dc",
                iterations=run.iterations, retained_size=run.solver["retained_size"],
                clock_qubits=run.solver["clock_qubits"], quantum_calls=run.solver["quantum_calls"],
                **errors)


def study(seed=SEED):
    for name, trial, ppc in networks(seed):
        for ac in (False, True):
            label = f"{name} trial {trial}" if trial else name
            yield dict(case=name, trial=trial, seed=seed if trial else None,
                       **compare(label, ppc, ac))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    rows = list(study(args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "mesh_validation.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})
    print(f"Validated {len(rows)} power flows against PYPOWER. Saved {path}")


if __name__ == "__main__":
    main()
