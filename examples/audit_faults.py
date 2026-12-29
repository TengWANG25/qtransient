"""Check a score_faults.py archive with NumPy and the Python standard library.

Rebuild the six matrices and current limits and check the recorded steps.
Recompute statistics from all trials. This does not replay the full transient
or verify quantum circuits or the simulator's claimed resource costs.
"""
import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path

import numpy as np

PHASES = {"pre-fault": (4000, 4000), "fault-on": (4001, 3850), "post-fault": (7851, 4150)}
POLICIES = [("half-gmres", n) for n in ("", "4096", "262144")] + [("six-calls", "262144")]
METHODS = {"HHL": ("clock 14", "19"), "QSVT": ("tolerance 0.01", "7")}
DT = 1e-5


def check(condition, message):
    if not condition:
        raise ValueError(message)


def stamp(nodes, phase, resistance):
    """Dense backward Euler stamping with separate dynamic conductances."""
    def branch(v):
        return np.outer(v, v)

    e = dict(zip(nodes, np.eye(13), strict=True))
    static = branch(e["grid"]) / 3.8 + branch(e["load"]) * 150 / 230**2
    dynamic = branch(e["grid"] - e["send"]) * DT / 0.1
    for line in ("A", "B"):
        mid = e[f"{line} mid"]
        for bus in ("send", "load"):
            end, inner = e[f"{line} {bus}"], e[f"rl {line} {bus}"]
            if line != "A" or phase != "post-fault":
                static += branch(e[bus] - end) / 1.25
            static += branch(end - inner) / 1.25
            dynamic += (branch(end) + branch(mid)) * 222.5e-9 / DT + branch(inner - mid) * DT / 0.064725
    if phase == "fault-on":
        static += branch(e["A mid"]) / resistance
    return static + dynamic, dynamic


def systems(path):
    archive = json.loads(path.read_text(encoding="utf-8"))
    check(archive["measurement_seeds"] == list(range(30, 60)), "measurement seeds")
    data = archive["systems"]
    by_name = {s["name"]: s for s in data}
    check(len(data) == len(by_name) == 6, "expected six distinct systems")
    for resistance in (1, 10):
        carried = peak = 0.
        for phase, (step, count) in PHASES.items():
            name = f"emt-{resistance}ohm-{phase}"
            s = by_name[name]
            check((s["phase"], s["fault_ohm"], s["unit"], s["solves"], s["dt_s"]) ==
                  (phase, resistance, "A", count, DT) and isclose(s["time_s"], step * DT), f"{name} metadata")
            check(s["nodes"] == data[0]["nodes"] and type(s["gmres"]) is int and 1 <= s["gmres"] <= 13,
                  f"{name} nodes or GMRES count")
            A, dynamic = stamp(s["nodes"], phase, resistance)
            matrix = np.asarray(s["A"])
            check(matrix.shape == A.shape and np.allclose(matrix, A, rtol=1e-13, atol=1e-15), f"{name} matrix")
            vectors = [np.asarray(s[k]) for k in ("b", "previous_v", "reference_v", "rhs_a")]
            check(all(v.shape == (13,) and np.isfinite(v).all() for v in vectors), f"{name} vectors")
            b, previous, reference, rhs = vectors
            check(np.allclose(rhs - A @ previous, b, atol=1e-8, rtol=0), f"{name} correction RHS")
            check(np.allclose(A @ reference, rhs, atol=1e-8, rtol=0), f"{name} original RHS")
            check(np.allclose(previous + np.linalg.solve(A, b), reference, atol=1e-7, rtol=0), f"{name} voltage")
            if phase == "fault-on":
                check(np.array_equal(previous, by_name[f"emt-{resistance}ohm-pre-fault"]["reference_v"]),
                      f"{name} history")
            # docs/switched_accuracy.md. Each phase peaks at its last step.
            inverse = np.linalg.inv(A)
            increment = sqrt(DT * np.abs(inverse).sum())
            history = np.sqrt(np.diag(inverse @ dynamic @ inverse.T) / DT)
            gain = np.abs(inverse).sum(axis=1) + history * (carried + (count - 1) * increment)
            peak = max(peak, gain.max())
            carried += count * increment
        for phase in PHASES:
            s = by_name[f"emt-{resistance}ohm-{phase}"]
            check(isclose(s["limit"] * peak, 230 * sqrt(2 / 3)), f"{s['name']} current limit")
    return by_name


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["system"], row["solver"], (row["policy"], row["copies"])


def audit(folder, hhl_only=False):
    cases = systems(folder / "fault_systems.json")
    summary = read_csv(folder / "fault_solvers.csv")
    trials = read_csv(folder / "fault_trials.csv")
    groups = defaultdict(list)
    for t in trials:
        groups[key(t)].append(t)
    expected = set(product(cases, ["HHL"] if hhl_only else METHODS, POLICIES))
    check(len(summary) == len(expected) and set(map(key, summary)) == set(groups) == expected,
          "missing, duplicate or unexpected trial or summary groups")
    solved = 0
    for row in summary:
        name, solver, (policy, copies) = group = key(row)
        s, rows = cases[name], groups[group]
        cap = 6 if policy == "six-calls" else max(1, s["gmres"] // 2)
        seeds = {str(i) for i in range(30, 60)} if copies else {""}
        check(len(rows) == len(seeds) and {t["seed"] for t in rows} == seeds, f"{group} seeds")
        check(all((t["setting"], t["qubits"]) == METHODS[solver] for t in [row, *rows]), f"{group} method")
        columns = ("calls", "imbalance", "runs", "uses")
        calls, errors, runs, uses = [np.array([float(t[k]) for t in rows]) for k in columns]
        ok = errors <= s["limit"]
        check(all(np.isfinite(v).all() for v in (calls, errors, runs, uses)) and np.all(errors >= 0)
              and np.all(runs >= calls * int(copies or 1)) and np.all(uses >= runs), f"{group} trial values")
        check(np.all((calls >= 1) & (calls <= cap) & (calls == np.floor(calls)) & (ok | (calls == cap))),
              f"{group} call budget")
        check([t["solved"] for t in rows] == [str(x) for x in ok], f"{group} solved flags")
        solved += int(ok.sum())
        A = np.asarray(s["A"])
        d = np.diag(A)
        stats = dict(resistance_ohm=s["fault_ohm"], time_s=s["time_s"], unknowns=13, gmres=s["gmres"],
                     kappa=np.linalg.cond(A), scaled_kappa=np.linalg.cond(A / np.sqrt(np.outer(d, d))),
                     limit_a=s["limit"], max_calls=cap, trials=len(rows), solved=ok.sum(),
                     median_imbalance_a=np.median(errors), worst_imbalance_a=max(errors),
                     mean_calls=calls.mean(), mean_runs=runs.mean(), mean_uses=uses.mean())
        check(row["phase"] == s["phase"], f"{group} phase")
        for field, value in stats.items():
            # Summary columns are rounded to ten significant digits.
            check(isfinite(value) and isclose(float(row[field]), value, rel_tol=1.1e-9), f"{group} {field}")
    return dict(systems=len(cases), groups=len(groups), trials=len(trials), solved=solved, failed=len(trials) - solved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hhl-only", action="store_true", help="expect results generated with --hhl-only")
    try:
        print(json.dumps(audit(**vars(parser.parse_args()))))
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
