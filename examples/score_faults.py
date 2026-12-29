"""Compare fixed HHL and QSVT settings at three stages of a line fault.

Run python examples/score_faults.py --out benchmark-run with the nwqlib extra.
The optional --hhl-only path needs just NumPy and SciPy. No hardware is used.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

import qtransient as qt
from score_solvers import Simulated, most_calls, scaling

RESISTANCES = (1, 10)
BUDGETS = (("half-gmres", None), ("half-gmres", 4096), ("half-gmres", 262144), ("six-calls", 262144))
SEEDS = range(30, 60)


def trials(system, hhl_only):
    """Keep unsuccessful trials, including their final imbalance and cost."""
    methods = [("HHL", "clock 14", qt.HHLSolver(14))]
    if not hhl_only:
        methods.append(("QSVT", "tolerance 0.01", qt.QSVTSolver(0.01)))
    for name, setting, method in methods:
        simulated = Simulated(method, system.A)
        for policy, copies in BUDGETS:
            cap = most_calls(system) if policy == "half-gmres" else 6
            rows = []
            for seed in SEEDS if copies else [None]:
                solve = simulated.reading(copies, seed=seed if copies else 0)
                result = qt.score(solve, [system], max_calls=cap).rows[0]
                rows.append(dict(system=system.name, policy=policy, solver=name, setting=setting, copies=copies, seed=seed,
                                 **{k: result[k] for k in ("solved", "calls", "imbalance", "runs", "uses", "qubits")}))
            yield rows


def summary(system, rows):
    """One row per setting. Cost means include the trials that miss the current limit."""
    row = rows[0]
    d = scaling(system.A)
    return dict(system=system.name, resistance_ohm=system.fault_ohm, phase=system.phase, time_s=system.time_s,
                unknowns=system.unknowns, kappa=system.kappa, scaled_kappa=float(np.linalg.cond(d[:, None] * system.A * d)),
                limit_a=system.limit, gmres=system.gmres, policy=row["policy"],
                max_calls=most_calls(system) if row["policy"] == "half-gmres" else 6,
                solver=row["solver"], setting=row["setting"], qubits=row["qubits"], copies=row["copies"],
                trials=len(rows), solved=sum(t["solved"] for t in rows),
                median_imbalance_a=median(t["imbalance"] for t in rows),
                worst_imbalance_a=max(t["imbalance"] for t in rows),
                mean_calls=mean(t["calls"] for t in rows), mean_runs=mean(t["runs"] for t in rows),
                mean_uses=mean(t["uses"] for t in rows))


def save(path, rows, *, digits=10):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.{digits}g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def main(out: Path, hhl_only=False):
    systems = [s for r in RESISTANCES for s in qt.fault_systems(fault_ohm=r)]
    lu = qt.score("lu", systems, max_calls=1)
    if lu.solved != len(systems):
        raise RuntimeError("LU did not solve every reference system")
    rows, details = [], []
    for system in systems:
        for group in trials(system, hhl_only):
            details.extend(group)
            row = summary(system, group)
            rows.append(row)
            print(f"{system.name:24} {row['solver']:4} {row['policy']:10} {str(row['copies'] or 'ideal'):>6} "
                  f"{row['solved']:2}/{row['trials']} within {system.limit:.3g} A")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "fault_solvers.csv", rows)
    # A trial at the threshold must survive a CSV round-trip without changing its pass flag.
    save(out / "fault_trials.csv", details, digits=17)
    environment = dict(lu.metadata)
    environment["lu_max_calls"] = environment.pop("max_calls")
    payload = dict(environment=environment, measurement_seeds=list(SEEDS), systems=[asdict(s) for s in systems])
    (out / "fault_systems.json").write_text(
        json.dumps(payload, default=np.ndarray.tolist, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--hhl-only", action="store_true", help="omit the optional QSVT simulation")
    main(**vars(parser.parse_args()))
