"""Linear systems from power system simulation, and a score for any solver on them.

:func:`linear_systems` returns systems ``A x = b`` from EMT and power flow runs. Each
comes with the largest imbalance of current or power that its solution may leave at a
node, so the accuracy has a meaning in the network. :func:`score` runs a solver on
them. The systems are JSON files in ``qtransient/data``. docs/linear_systems.md
explains where they come from.
"""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from importlib.resources import files
from textwrap import shorten
from typing import Callable

import numpy as np
import scipy.sparse as sp

from .benchmark import BenchmarkReport, _installed
from .linsolve import LinearSolver, get_solver

#: The largest value of these costs counts. All others are added up over the calls.
LARGEST = ("qubits", "depth")


@dataclass(frozen=True, eq=False)
class LinearSystem:
    """One system ``A x = b``. It is solved if ``max |b - A x| <= limit``.

    ``unit`` is the unit of ``b`` and ``limit``. ``solves`` counts how many systems
    of this kind the whole simulation solves. ``gmres`` is the number of products
    with ``A`` that the classical solver GMRES needs to get within the limit.
    """

    name: str
    title: str
    A: np.ndarray
    b: np.ndarray
    limit: float
    unit: str = ""
    solves: int = 1
    gmres: int | None = None

    def __post_init__(self):
        A, b = np.array(self.A, dtype=float), np.array(self.b, dtype=float)
        if b.ndim != 1 or A.shape != (b.size, b.size) or not b.any():
            raise ValueError("a linear system needs a square matrix and a nonzero vector of the same size")
        if not (np.isfinite(A).all() and np.isfinite(b).all() and np.isfinite(self.limit) and self.limit > 0):
            raise ValueError("the entries must be finite and the limit positive")
        for name, value in (("A", A), ("b", b)):
            value.flags.writeable = False  # solvers get these arrays
            object.__setattr__(self, name, value)

    @property
    def unknowns(self) -> int:
        return self.b.size

    @property
    def kappa(self) -> float:
        """Condition number of ``A`` in the 2-norm."""
        return float(np.linalg.cond(self.A))

    @property
    def accuracy(self) -> float:
        """A relative residual ``||b - A x|| / ||b||`` that is always enough."""
        return float(self.limit / np.linalg.norm(self.b))

    def imbalance(self, x) -> float:
        """Largest entry of ``|b - A x|``."""
        return float(np.abs(self.b - self.A @ np.asarray(x)).max())


def linear_systems(*names: str, max_unknowns: int | None = None) -> list[LinearSystem]:
    """Return the systems with these names, or all of them from small to large."""
    known = {file.name.removesuffix(".json"): file for file in (files(__package__) / "data").iterdir()
             if file.name.endswith(".json")}
    for name in names:
        if name not in known:
            raise ValueError(f"unknown linear system {name!r}, choose from {', '.join(sorted(known))}")
    systems = []
    for name in names or known:
        data = json.loads(known[name].read_text(encoding="utf-8"))
        A = np.zeros((len(data["b"]), len(data["b"])))
        A[data["rows"], data["columns"]] = data["values"]
        systems.append(LinearSystem(name, data["title"], A, data["b"], data["limit"], data["unit"], data["solves"],
                                    data["gmres"]))
    if not names:
        systems.sort(key=lambda system: (system.unknowns, system.name))
    return [system for system in systems if max_unknowns is None or system.unknowns <= max_unknowns]


class Score(BenchmarkReport):
    """One row per system. Print it, or save it with ``to_csv`` or ``to_json``."""

    @property
    def solved(self) -> int:
        """Number of systems that were solved within their limit."""
        return sum(row["solved"] for row in self.rows)

    @property
    def useful(self) -> int:
        """Number of systems that were solved with fewer calls than GMRES needs products."""
        return sum(row["solved"] and row["gmres"] is not None and row["calls"] < row["gmres"] for row in self.rows)

    def __str__(self) -> str:
        costs = [key for key in self.rows[0] if key not in _FIXED]
        lines = [["system", "unknowns", "solved", "calls", "GMRES", "imbalance", "limit", *costs]]
        for row in self.rows:
            unit = f" {row['unit']}".rstrip()
            lines.append([row["system"], str(row["unknowns"]), "yes" if row["solved"] else "no", str(row["calls"]),
                          _number(row["gmres"]), f"{row['imbalance']:.2g}{unit}", f"{row['limit']:.2g}{unit}",
                          *(_number(row[key]) for key in costs)])
        widths = [max(map(len, column)) for column in zip(*lines)]
        text = ["  ".join([line[0].ljust(widths[0]), *(cell.rjust(w) for cell, w in zip(line[1:], widths[1:]))])
                for line in lines]
        text.append(f"{self.solved} of {len(self.rows)} systems solved, "
                    f"{self.useful} with fewer calls than GMRES needs products")
        return "\n".join(text + [shorten(f"{row['system']}: {row['note']}", 160) for row in self.rows if row["note"]])


_FIXED = ("system", "unknowns", "solved", "calls", "gmres", "imbalance", "limit", "unit", "note")


def _number(value) -> str:
    if value is None:
        return "-"
    return f"{value:.3g}" if value < 100 or value >= 1e7 else f"{value:,.0f}"


def score(solver: Callable | LinearSolver | str, systems: list[LinearSystem] | None = None, *,
          max_calls: int = 1000) -> Score:
    """Solve linear systems with any solver and add up what it costs.

    ``solver`` is a function ``solve(A, b)`` that returns x, or x and a dictionary of
    costs such as ``{"qubits": 7, "runs": 1200, "uses": 87600}``. It can also be a
    solver of this package or the name of one. Of ``qubits`` and ``depth`` the largest
    value counts. All other costs are added up.

    The solver may be inaccurate. It is called again for the part of ``b`` that is
    left, until the largest imbalance is within the limit of the system or
    ``max_calls`` is reached. The score always takes the combination of all answers
    that leaves the smallest residual, as flexible GMRES does (Saad, 1993). So the
    length, the sign and a global phase of an answer do not matter.

    Each call takes one product with the matrix on the classical computer. GMRES
    solves a system without a quantum computer and needs ``system.gmres`` products.
    So a solver that is called more often than that saves nothing.

    Solvers of this package report ``runs``, the expected number of circuit runs, and
    ``uses``, how often these runs use the gate that holds the matrix. They read x out
    without error. A :class:`FeedbackSolver` around them includes the measurements.
    """
    from . import __version__

    systems = linear_systems() if systems is None else list(systems)
    if not systems:
        raise ValueError("there is no system to solve")
    own = get_solver(solver) if isinstance(solver, (str, LinearSolver)) else None
    rows, costs, errors = [], [], []
    for system in systems:
        x, left, calls, cost, note = np.zeros(system.unknowns), system.b, 0, {}, ""
        answers = images = np.zeros((0, system.unknowns))  # the images A x of the answers are orthogonal
        try:
            if own is not None:
                own.prepare(sp.csc_matrix(system.A))
            while np.abs(left).max() > system.limit and calls < max_calls:
                result = own.solve(left.copy()) if own is not None else solver(system.A, left.copy())
                direction, spent = result if isinstance(result, tuple) else (result, {})
                direction = _checked(direction, system.unknowns)
                image = system.A @ direction
                size = np.linalg.norm(image)
                for _ in range(2):  # Gram-Schmidt, twice
                    known = images.conj() @ image
                    direction, image = direction - known @ answers, image - known @ images
                new = np.linalg.norm(image)
                if new > 1e-12 * size:  # else the answer is a combination of the last ones
                    answers, images = np.vstack([answers, direction / new]), np.vstack([images, image / new])
                    x = x + (np.vdot(images[-1], left) * answers[-1]).real
                    left = system.b - system.A @ x
                calls += 1
                for key, value in spent.items():
                    cost[key] = max(cost.get(key, 0), value) if key in LARGEST else cost.get(key, 0) + value
            if own is not None:
                cost = _own_cost(own.info())
        except Exception as exc:  # for example a system that is too large for the solver
            note = f"{type(exc).__name__}: {exc}"
            errors.append(exc)
        imbalance = float(np.abs(left).max())
        rows.append(dict(system=system.name, unknowns=system.unknowns, solved=imbalance <= system.limit, calls=calls,
                         gmres=system.gmres, imbalance=imbalance, limit=system.limit, unit=system.unit, note=note))
        costs.append(cost)
    if len(errors) == len(systems):
        raise errors[0]
    for key in dict.fromkeys(key for cost in costs for key in cost):
        for row, cost in zip(rows, costs):
            row[key] = cost.get(key)
    return Score(rows, {"schema": 1, "qtransient": __version__, "python": platform.python_version(),
                        "dependencies": {k: _installed(k) for k in ("numpy", "scipy", "qiskit", "nwqlib")},
                        "max_calls": max_calls})


def _checked(x, n):
    x = np.asarray(x).ravel()
    if x.size != n or x.dtype.kind not in "fiuc" or not np.isfinite(x).all() or not x.any():
        raise ValueError(f"the solver has to return a finite, nonzero vector with {n} entries")
    return x


def _own_cost(info: dict) -> dict:
    """What a solver of this package reports about its solves since ``prepare``."""
    inner = info.get("base", info)  # FeedbackSolver keeps the report of the solver that it wraps
    runs = info.get("hhl_runs", info.get("expected_postselection_attempts"))
    cost = dict(qubits=inner.get("total_qubits"), runs=runs)
    if runs is not None and "matrix_uses" in inner:
        cost["uses"] = runs * inner["matrix_uses"]
    return {key: value for key, value in cost.items() if value is not None}
