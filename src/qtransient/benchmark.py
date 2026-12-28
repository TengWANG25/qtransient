"""Comparable, unit-labelled EMT results against a common same-grid LU run."""
from __future__ import annotations

import csv
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Mapping

import numpy as np

from ._sparse import on_diagonal
from .accuracy import VoltageTolerance, _output_index
from .circuit import Circuit
from .comparison import _shared_sources
from .emt import _compile, _time_grid, simulate
from .linsolve import DiagonalScaling, DilationSolver, LinearSolver, LUSolver, SchurSolver, get_solver


@dataclass
class BenchmarkReport:
    """One reference row and one row per candidate, in input order."""

    rows: list[dict]
    metadata: dict

    def to_csv(self, path: str | Path) -> None:
        """Write a rectangular table. Empty fields mean unavailable or inapplicable."""
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)

    def to_json(self, path: str | Path) -> None:
        """Write results with a schema version, numerical environment and policy."""
        Path(path).write_text(json.dumps(asdict(self), allow_nan=False, indent=2,
                                         default=_numpy_scalar) + "\n", encoding="utf-8")


def _numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _installed(name: str) -> str | None:
    """Version of a dependency, or None if it is missing. Qiskit and NWQLib are optional."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def benchmark(
    circuit: Circuit, dt: float, t_end: float, node: str,
    solvers: Mapping[str, str | LinearSolver], *, current: str | None = None,
    accuracy: VoltageTolerance | None = None, count_gates: bool = False,
) -> BenchmarkReport:
    """Compare solvers on the same circuit and sampled inputs.

    Keys are unique display labels. The reserved label 'reference' is the
    unrefined sparse LU run. An optional voltage policy applies to candidates
    only. A solver is re-prepared for each run. Set seeds on stochastic solvers.
    Reported times include simulation setup and exclude report generation.
    With count_gates, transpile one representative dense input per HHL or QSVT solver.
    """
    from . import __version__

    if not isinstance(solvers, Mapping) or not solvers:
        raise ValueError("provide a nonempty mapping of labels to solvers")
    if any(not isinstance(k, str) or not k.strip() or k == "reference" for k in solvers):
        raise ValueError("use nonempty solver labels other than 'reference'")
    if accuracy is not None:
        if not isinstance(accuracy, VoltageTolerance):
            raise TypeError("accuracy must be a VoltageTolerance")
        if accuracy.node != node:
            raise ValueError("the voltage target must refer to the benchmark node")
    dt, steps = _time_grid(dt, t_end)
    net = _compile(circuit, dt, events=accuracy is None, lines=accuracy is None)
    _output_index(net, node)
    matrix = net.g_uu
    # Bound diagnostic memory even for large classical sparse cases.
    kappa = float(np.linalg.cond(matrix.toarray())) if matrix.shape[0] <= 256 else None
    sampled = _shared_sources(circuit)
    # Populate the cache before timing any method, including LU.
    for t in dt * np.arange(1, steps + 1):
        for el in sampled.elements:
            if el.waveform is not None:
                el.waveform(t)
    ref = simulate(sampled, dt, t_end, LUSolver())  # an object, so that every run takes the same steps
    if current is not None:
        ref.i(current)  # fail before running expensive candidates
    rows = []
    for label, spec in [("reference", "lu"), *solvers.items()]:
        lin = get_solver(spec)
        run = ref if label == "reference" else simulate(sampled, dt, t_end, lin, accuracy=accuracy)
        report = run.accuracy
        info = run.solver
        scaled = isinstance(lin, DiagonalScaling)
        label_solver = lin.solver if scaled else lin
        inner = label_solver
        reduced = False
        while isinstance(inner, (DiagonalScaling, DilationSolver, SchurSolver)):
            reduced |= isinstance(inner, SchurSolver)
            inner = inner.solver
        counts = inner.resource_counts() if count_gates and hasattr(inner, "resource_counts") else {}
        condition = info.get("kappa")
        if condition is None and kappa is not None and not reduced:
            if scaled:
                D = on_diagonal(1 / np.sqrt(matrix.diagonal()))
                condition = float(np.linalg.cond((D @ matrix @ D).toarray()))
            else:
                condition = kappa
        delta = run.v(node) - ref.v(node)
        rows.append(dict(
            case=circuit.name, label=label, solver=label_solver.name,
            scaling=info.get("preconditioner", "none"), mode=info.get("mode"),
            dt_s=dt, end_s=float(ref.t[-1]), steps=steps, node=node, current=current,
            size=matrix.shape[0], nnz=matrix.nnz, original_kappa=kappa, solver_kappa=condition,
            max_error_v=float(np.max(np.abs(delta))), rms_error_v=float(np.sqrt(np.mean(delta[1:]**2))),
            max_error_a=float(np.max(np.abs(run.i(current) - ref.i(current)))) if current is not None else None,
            max_residual_a=float(np.max(run.residual_inf_a)),
            target_v=report.target.atol_v if report else None,
            bound_v=report.error_bound_v if report else None,
            target_met=report.met if report else None,
            missed_steps=report.unmet_steps.size if report else None,
            corrections=int(report.refinements.sum()) if report else None,
            refine_iters=info.get("refine_iters"), clock_qubits=info.get("clock_qubits"),
            system_qubits=info.get("system_qubits"), modeled_qubits=info.get("total_qubits"),
            logical_calls=info.get("quantum_calls"), expected_attempts=info.get("expected_postselection_attempts"),
            representative_depth=counts.get("depth"), representative_cx=counts.get("cx"),
            seed=info.get("seed"), optimizer_evaluations=info.get("evaluations_total"),
            unconverged_solves=info.get("not_converged"),
            prepare_s=info["prepare_time_s"], gain_s=info["gain_time_s"],
            solve_s=info["solve_time_s"], wall_s=run.wall_time,
        ))
    meta = {"schema": 1, "qtransient": __version__, "python": platform.python_version(),
            "platform": platform.system(), "dependencies": {k: _installed(k) for k in ("numpy", "scipy", "qiskit", "nwqlib")},
            "accuracy": asdict(accuracy) if accuracy else None, "count_gates": bool(count_gates),
            "reference": "sparse LU on the same grid", "readout": "ideal for built-in quantum solvers"}
    return BenchmarkReport(rows, meta)
