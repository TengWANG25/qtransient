# Contributing to qtransient

A small circuit that exposes a numerical error is as useful as a new solver. You can also improve a tutorial, check a derivation or contribute a benchmark with a reference solution. The [roadmap](ROADMAP.md) lists proposed studies.

## Reproduce a study

The [replication guide](docs/replication.md) describes three experiments and their pass criteria. From a checkout with the test dependencies, run `python examples/replicate.py --out benchmark-run/replication`. The script keeps results on your machine. To share a repeat or an independent calculation, review the JSON for private details and select **Research replication** under **Issues**. Include the commit, changes to inputs, errors with units and any skipped checks. Share only data you have permission to publish.

## Report an issue

Use the repository's **Issues** tab. For a numerical discrepancy, include a runnable case, the reference you used, the observed difference and its units. Give the time step, end time, solver settings and seed where applicable. For power flow, include the case source, initialization, tolerance and solver for each subproblem.

Use synthetic or publicly redistributable data. Remove credentials, machine-specific paths and confidential network information before posting code or logs. If you cannot share the input, try to reproduce the result on a small circuit or a named public case.

## Set up a working copy

Fork the repository on GitHub and clone your fork. From the folder containing `pyproject.toml`, create a virtual environment with Python 3.10 or later.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in a POSIX shell. Install the development dependencies and run the tests.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

For tutorial changes, follow the [notebook instructions](notebooks/README.md). For changes to EMT, solvers or error bounds, compare results with [the reference data](benchmarks/emt_accuracy.csv) in a separate output directory.

```bash
python examples/emt_accuracy.py --check-circuits --out benchmark-run
```

## Make a focused change

- **Circuit models.** Specify terminal directions, units and initial conditions. Add a small analytical or independently validated example. Compare numerical methods on the same time grid before studying the effect of step size.
- **Solver backends.** Implement `prepare(A)`, `solve(b)` and `info()` using the [solver interface](src/qtransient/linsolve/base.py). Test repeated right-hand sides, a zero input, reinitialization and failure handling. State the matrix assumptions.
- **Dependencies.** Simulation runs with NumPy and SciPy alone. Import Qiskit inside the function that builds a circuit, and mark its tests with `needs_qiskit`. Use SciPy's sparse arrays, such as `csr_array`, because SciPy 2.0 deprecates its sparse matrices. The checks run with SciPy 1.11, the oldest supported version, and with the newest pre-release.
- **Accuracy claims.** Distinguish the measured error from a bound. Identify the monitored node and reference. A missed residual target leaves the corresponding voltage bound unconfirmed.
- **Performance claims.** Identify analytic simulation, circuit simulation or device execution. Report setup and loop costs, readout assumptions, seeds and failure cases. Give the software versions needed to rerun the comparison.

Open a pull request from your branch. Explain the change and include the commands you ran. Link to the original publication or data source for adapted models, with a section, equation or table where possible. Submit code you have permission to share under the [MIT license](LICENSE).
