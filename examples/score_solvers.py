"""Score GMRES, HHL and QSVT on the linear systems, with and without the measurements of the solution.

Run python examples/score_solvers.py --out benchmark-run from the checkout. It needs
Python 3.12 or later, the extra nwqlib and Matplotlib, and takes about ten minutes.
The quantum solvers are simulated. For each system the script looks for the setting
and the number of copies that use the matrix least, and then repeats this one with new
random numbers. docs/linear_systems.md explains the results.
"""
from __future__ import annotations

import argparse
import csv
import math
import warnings
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.linsolve.feedback import solver_state

SEARCH, CHECK = range(5), range(5, 25)  # seeds of the measurements
FIELDS = ("system", "unknowns", "kappa", "scaled_kappa", "accuracy", "solver", "readout", "setting", "copies",
          "qubits", "calls", "runs", "uses")


def scaling(A):
    """The diagonal of D in the scaled matrix D A D."""
    return 1 / np.sqrt(np.abs(np.diag(A)))


class Dearer(Exception):
    """This run already costs more than it may."""


class Simulated:
    """A simulated quantum solver, prepared for the scaled matrix of one system."""

    def __init__(self, solver, A):
        self.d, self.n = scaling(A), len(A)
        S = self.d[:, None] * A * self.d
        self.symmetric = np.array_equal(A, A.T)
        if not self.symmetric:  # twice the size, with x in the second half
            S = np.block([[np.zeros_like(S), S], [S.T, np.zeros_like(S)]])
        solver.prepare((S + S.T) / 2)
        self.state, self.size = solver_state(solver), solver.encoding.dim
        info = solver.info()
        self.qubits, self.uses = info["total_qubits"], info["matrix_uses"]

    def solution(self, b):
        """The solution state for a right-hand side, and how many runs it takes on average to get one copy."""
        padded = np.zeros(self.size)
        padded[:self.n] = self.d * b
        state, p = self.state(padded / np.linalg.norm(padded))
        return state, 1 / p

    def reading(self, copies=None, seed=0, budget=math.inf):
        """A function for qt.score. It estimates x from this many copies of the solution state.

        With copies = None it takes the exact state and counts the runs for one copy.
        The function gives up when it has used the matrix more often than the budget allows.
        """
        rng, first, spent = np.random.default_rng(seed), 0 if self.symmetric else self.n, 0.0

        def solve(A, b):
            nonlocal spent
            state, runs = self.solution(b)
            runs *= copies or 1
            spent += runs * self.uses
            if spent > budget:
                raise Dearer
            if copies:
                state = qt.tomography(state, copies, rng)
            return self.d * state[first:first + self.n], {"qubits": self.qubits, "runs": runs, "uses": runs * self.uses}

        return solve

    def mean_cost(self, system, copies=None, seeds=(0,), budget=math.inf):
        """What it takes to solve the system, as the mean of the seeds. None if one fails or exceeds the budget."""
        rows = []
        for seed in seeds:
            try:
                rows += qt.score(self.reading(copies, seed, budget), [system]).rows
            except Dearer:
                return None
            if not rows[-1]["solved"]:
                return None
        return {key: float(np.mean([row[key] for row in rows])) for key in ("calls", "runs", "uses")}


def settings(name, kappa, positive):
    """The settings to try, as text and as a function that makes the solver."""
    if name == "QSVT":  # the polynomial covers every eigenvalue, or leaves out the smallest ones
        ranges = [None, *(kappa / 2**k for k in range(1, 20) if kappa / 2**k > 1.5)]
        return [(f"tolerance {tol}" + (f" kappa {covered:.4g}" if covered else ""),
                 lambda tol=tol, covered=covered: qt.QSVTSolver(tol, max_qubits=10, kappa=covered))
                for covered in ranges for tol in (0.9, 0.7, 0.5, 0.3, 0.1, 0.01)]
    kinds = [("signed clock", qt.SignedHHLSolver)] + ([("clock", qt.HHLSolver)] if positive else [])
    return [(f"{label} with {m} qubits", lambda kind=kind, m=m: kind(m, max_qubits=10))
            for label, kind in kinds for m in range(2, min(math.ceil(math.log2(kappa)) + 4, 16) + 1)]


def fewest_uses(system, name, kappa, positive):
    """The cheapest setting with the exact state, and the cheapest one with measurements."""
    exact = []
    for setting, make in settings(name, kappa, positive):
        solver = Simulated(make(), system.A)
        cost = solver.mean_cost(system)
        if cost:
            exact.append((dict(readout="exact", setting=setting, qubits=solver.qubits, **cost), make))
    exact.sort(key=lambda found: found[0]["uses"])
    solved, fewest = [], math.inf
    for row, make in exact:  # a setting that fails with the exact state is not tried with measurements
        solver = Simulated(make(), system.A)
        one_copy = solver.solution(system.b)[1] * solver.uses
        for copies in (2**k for k in range(1, 60)):
            if copies * one_copy > fewest:  # the first call alone costs more
                break
            cost = solver.mean_cost(system, copies, SEARCH, 2 * fewest)
            if cost:
                solved.append((cost["uses"], row["setting"], make, copies))
                fewest = min(fewest, cost["uses"])
    for _, setting, make, copies in sorted(solved, key=lambda found: found[0]):
        solver = Simulated(make(), system.A)
        cost = solver.mean_cost(system, copies, CHECK)
        if cost:  # the new runs solve the system too
            break
    measured = dict(readout="measured", setting=setting, copies=copies, qubits=solver.qubits, **cost)
    return [dict(solver=name, **row) for row in (exact[0][0], measured)]


def gmres_products(A, b, limit):
    """Products with A that GMRES needs until no entry of the residual is above the limit."""
    V, H = [b / np.linalg.norm(b)], np.zeros((len(b) + 1, len(b)))
    for k in range(len(b)):
        w = A @ V[k]
        for _ in range(2):  # Gram-Schmidt, twice
            for i, v in enumerate(V):
                h = v @ w
                H[i, k] += h
                w = w - h * v
        H[k + 1, k] = np.linalg.norm(w)
        start = np.zeros(k + 2)
        start[0] = np.linalg.norm(b)
        y = np.linalg.lstsq(H[:k + 2, :k + 1], start, rcond=None)[0]
        if np.abs(b - A @ (np.array(V).T @ y)).max() <= limit:
            return k + 1
        V.append(w / H[k + 1, k])
    raise RuntimeError("GMRES did not converge")


def draw(rows, path):
    """One line per system with GMRES and the cheapest quantum solver, exact and measured."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    names = list(dict.fromkeys(row["system"] for row in rows))
    kinds = (("GMRES", "GMRES", "o", "#222222", 62),
             ("exact", "Best quantum solver, exact state", "D", "#0072B2", 28),
             ("measured", "Best quantum solver, with measurements", "s", "#D55E00", 34))
    uses = np.array([[min(float(row["uses"]) for row in rows if row["system"] == name
                          and kind == (row.get("readout") or row["solver"])) for kind, *_ in kinds] for name in names])
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    y = np.arange(len(names))
    ax.hlines(y, uses.min(axis=1), uses.max(axis=1), color="#C8C8C8", lw=1.2, zorder=1)
    for k, (_, label, marker, color, area) in enumerate(kinds):  # both are 1 for the first system, so GMRES is larger
        ax.scatter(uses[:, k], y, marker=marker, color=color, s=area, label=label, zorder=2 + k)
    size = {row["system"]: row["unknowns"] for row in rows}
    ax.set_yticks(y, [f"{name}  ({size[name]})" for name in names])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set(xscale="log", xlim=(0.4, 3e16), xlabel="Uses of the matrix until the system is solved",
           ylabel="Linear system (unknowns)")
    ax.set_xticks([10.0**k for k in range(0, 17, 2)])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(axis="x", color="#E6E6E6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncols=3, frameon=False, handletextpad=0.2, columnspacing=1.4)
    fig.savefig(path, dpi=200)
    return fig


def main(out: Path) -> list:
    rows = []
    for system in qt.linear_systems():
        A, d = system.A, scaling(system.A)
        symmetric = np.array_equal(A, A.T)
        scaled = d[:, None] * A * d
        kappa = np.linalg.cond(scaled)
        positive = symmetric and np.linalg.eigvalsh(scaled)[0] > 0
        about = dict(system=system.name, unknowns=system.unknowns, kappa=system.kappa, scaled_kappa=kappa,
                     accuracy=system.accuracy)
        products = min(gmres_products(A, system.b, system.limit), gmres_products(A * d**2, system.b, system.limit))
        rows.append(about | dict(solver="GMRES", calls=1, uses=products))
        for name in ("QSVT", "HHL"):
            rows += [about | row for row in fewest_uses(system, name, kappa, positive)]
        print(f"{system.name:10s} {system.unknowns:4d} unknowns, uses of the matrix: "
              + ", ".join(f"{row['solver']} {row.get('readout', '')} {row['uses']:.2g}" for row in rows[-5:]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "linear_systems.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    draw(rows, out / "linear_systems.png")
    print(f"Saved {len(rows)} rows in {out / 'linear_systems.csv'} and a figure beside it")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a small clock does not resolve the smallest eigenvalue
        main(parser.parse_args().out)
