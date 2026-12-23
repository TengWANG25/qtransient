# qtransient

[![tests](https://github.com/TengWANG25/qtransient/actions/workflows/tests.yml/badge.svg)](https://github.com/TengWANG25/qtransient/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Study guide](docs/benchmarking.md) · [Jupyter tutorials](notebooks/README.md) · [Validation](docs/validation.md) · [Official 0.3.0 release](https://github.com/TengWANG25/qtransient/releases/tag/v0.3.0)

qtransient is a Python research package for electromagnetic transients (EMT) and power flow. Run the same circuit with sparse LU, simulated HHL or a variational quantum linear solver (VQLS), then measure what changes in volts, amperes or power mismatch.

**1.0.0rc2 is a release candidate.** The six development milestones through [0.9](https://github.com/TengWANG25/qtransient/pull/6) are now in `main`. This revision fixes solver error bounds, event timing, AC initialization and quantum solver scaling. It includes a [compatibility guide](docs/api_compatibility.md), a [replication protocol](docs/replication.md) and a [local rehearsal](docs/hardware.md) for a future physical experiment. The official release remains 0.3.0.

| Research question | Start here |
| --- | --- |
| How far does simulated device noise shift a voltage? | [Experiment guide](docs/hardware.md), [tutorial 9](notebooks/09_hardware.ipynb) and [12 local simulations](benchmarks/hardware.csv) |
| Which voltage should the circuit recover? | [RC ramp and time-step refinement](docs/readout_spice.md) |
| Do both ends of each line agree with PYPOWER? | [26 AC and DC checks](docs/mesh_validation.md) on networks up to 391 buses |
| How much of a 16,384-bus network reaches HHL? | [Scaling study](docs/large_networks.md), [tutorial 8](notebooks/08_scaling.ipynb) and [72 results](benchmarks/large_networks.csv) |
| Can HHL handle an indefinite DC matrix or a nonsymmetric AC Jacobian? | [Signed phases and symmetric dilation](docs/signed_hhl.md) |
| Can more shots remove voltage bias? | [Measurement guide](docs/readout.md), [tutorial 7](notebooks/07_readout.ipynb) and [36 simulations](benchmarks/readout.csv) |
| How do PWM and winding connections affect a three-phase load? | [Inverter guide](docs/inverter.md) and [worked notebook](notebooks/06_inverter.ipynb) |
| How close are the three winding currents to ngspice? | [Independent inverter validation](docs/inverter_spice.md) and [benchmark data](benchmarks/inverter_spice.csv) |
| How much error comes from the solver during a fault? | [Fault-clearing notebook](notebooks/05_fault_clearing.ipynb) and [switched bound](docs/switched_accuracy.md) |
| Does the waveform agree with another simulator? | [Nine ngspice comparisons](docs/spice.md) |
| Can a smaller condition number increase HHL calls? | [72-run comparison](docs/benchmarking.md) and [worked notebook](notebooks/04_solver_study.ipynb) |
| How close is a waveform to the continuous solution? | [Reference equations and six validation cases](docs/validation.md) |
| How does a sparse Newton reference perform on 14 to 300 buses? | [AC and DC comparisons](docs/power_flow.md) |
| What happens when a fault clears or a converter switches? | [Experimental switched circuits](docs/switching.md) |
| How uncertain is a finite-shot estimate? | [Experimental HHL measurement](docs/measurement.md) |
| How many HHL runs does a whole solution vector cost, and how should each refinement step spend them? | [Shot budgets for iterative refinement](docs/feedback.md) and [archived runs](benchmarks/feedback) |
| Can HHL take over part of a classical solver's work? | [HHL inside a classical solver](docs/hhl_krylov.md) and [archived runs](benchmarks/krylov) |
| Do larger networks need more copies of the solution state? | [44 PGLib networks](docs/hhl_krylov.md#transmission-networks) from 1354 to 78,484 buses |
| Does a quantum solver win if only one line flow is wanted? | [Query counts against sparse LU](docs/one_line_flow.md) on the same 44 networks and [archived counts](benchmarks/one_line_flow) |
| Does the EMT engine reproduce PSCAD/EMTDC? | [Nine PSCAD 5.0.2 comparisons](docs/pscad.md) and `simulate(..., start="pscad")` |
| What is the 2% switching overvoltage, and what would amplitude estimation need? | [Statistical switching, QAE and a reversible oracle estimate](docs/statistical_switching.md) |
| Can PSS/E solve the same case? | [RAW export and comparison scripts](docs/psse.md) |

The included studies run on classical computers. The main EMT and power flow solvers use ideal readout. Circuit widths and expected post-selection attempts are model estimates. These simulations establish no quantum speedup.

## Install

Use Python 3.10 or later in a virtual environment. From this checkout or the unpacked candidate ZIP, enter the directory containing `pyproject.toml` and run

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

For library use alone, run `python -m pip install .`. NumPy, SciPy and Qiskit are required. The `dev` extra adds pytest, PYPOWER and Matplotlib. The `test` extra omits plotting.

## Replicate three experiments

From the source directory after installing `.[test]` or `.[dev]`, run

```bash
python examples/replicate.py --out benchmark-run/replication
```

The [protocol](docs/replication.md) recomputes a line transient, two signed HHL voltage estimates and AC and DC power flow on the 118-bus test case. It compares nodal voltages with a separately implemented state-space model. The optional sixth check compares RC endpoints with ngspice. Add `--require-ngspice` to fail when this check is unavailable.

Review `benchmark-run/replication/report.json` for dependency versions, measured errors, thresholds and skips. No result leaves your machine. [Contributions](CONTRIBUTING.md#reproduce-a-study) can include a discrepancy or a separate implementation.

## Simulate the device experiment

Use Python 3.11 or later for the optional `hardware` extra. This example runs locally without an account.

```bash
python -m pip install -e ".[hardware]"
python examples/hardware_study.py --out benchmark-run
python examples/rehearse_hardware.py --out benchmark-run/rehearsal
python examples/rehearse_hardware.py --out benchmark-run/rehearsal --replay
```

The rehearsal saves the compiled circuits, a local receipt and simulated bit strings in a new directory. Use `--replay` to recover estimates from disk.

The five-qubit circuit estimates a voltage at the end of a 100 µs ramp. In the [archived runs](benchmarks/hardware.csv), every estimate had the correct sign. All 12 individual 95% intervals contained the simulated noise-model mean and missed the ideal circuit mean. The [experiment guide](docs/hardware.md) separates integration error, circuit bias and sampling error. It also describes how to prepare a separate physical experiment. Only the explicit `hardware_job.py submit` command in that workflow can submit a billable job.

## Interactive tutorials

To explore the examples in JupyterLab, run these commands from the source directory in the same virtual environment.

```bash
python -m pip install -e ".[tutorial]"
python -m jupyterlab notebooks
```

Start with [line energization](notebooks/01_line.ipynb), then try [adaptive refinement](notebooks/02_accuracy.ipynb) and [power flow](notebooks/03_power_flow.ipynb). See the [notebook guide](notebooks/README.md) for details.

The [documentation site](website/README.md) can also be built locally. For development, see the [contribution guide](CONTRIBUTING.md), [roadmap](ROADMAP.md) and [release guide](docs/maintainers.md).

## Run a hybrid power flow

Build a [synthetic mesh](docs/synthetic.md), retain eight variables from
each Newton correction and solve the remaining equations by sparse LU.
The small nonsymmetric system becomes a 16-dimensional symmetric matrix
through dilation. The signed clock represents both signs of eigenvalue.

```python
import qtransient as qt

case = qt.powerflow.grid_case(32, 32)
hhl = qt.SignedHHLSolver(clock_qubits=12, refine_iters=4)
solver = qt.SchurSolver(qt.DilationSolver(hhl), size=8)
result = qt.powerflow.newton_power_flow(case, solver=solver)
print(result.converged, result.mismatch[-1])
print(result.solver["eliminated_size"], result.solver["retained_size"])
print(result.solver["quantum_calls"], result.solver["factor_bytes"])
```

The [72-run study](docs/large_networks.md) includes a 16,384-bus synthetic
AC case. Of 24,575 unknowns, classical LU handled 24,567 per Newton
correction. The remaining eight went to an ideal, simulated signed HHL
solver after dilation. The hybrid run needed four accepted Newton steps,
with a final mismatch of 1.58 × 10⁻¹⁰ pu. Its median time was **0.542 s**
versus **0.417 s** for full sparse LU over three local runs per method.

The same study solves the indefinite 300-bus DC case directly with
signed HHL. At 18 clock qubits the maximum mismatch fell from
8.49 × 10⁻⁸ pu with four corrections to 1.97 × 10⁻¹² pu with eight.
Both the clock and the correction budget matter. Nine of the 72 runs
missed the target and remain in the [CSV](benchmarks/large_networks.csv).

## Run an EMT study

```python
import qtransient as qt

ckt = qt.Circuit("series RLC")
ckt.add_voltage_source("Vs", "src", "0", qt.step(1.0))
ckt.add_resistor("R1", "src", "n1", 1.0)
ckt.add_inductor("L1", "n1", "n2", 1e-3)
ckt.add_capacitor("C1", "n2", "0", 100e-6)

dt, end = 10e-6, 5e-3
ref = qt.simulate(ckt, dt, end)
target = qt.VoltageTolerance("n2", atol_v=1e-3, max_refinements=6, on_failure="raise")
run = qt.simulate(ckt, dt, end, solver=qt.HHLSolver(clock_qubits=6), accuracy=target)

print(run.accuracy.met, run.accuracy.error_bound_v)
print(run.max_error(ref, ["n2"]), run.solver["quantum_calls"])
print(run.v("n2").max(), run.i("L1").max())

study = qt.compare_histories(ckt, dt, end, qt.HHLSolver(6), "n2")
print(study.max_isolated_error_v, study.max_feedback_error_v)
```

In the included 500-step RLC benchmark the adaptive simulation differs from LU by at most **0.115 mV** at the capacitor. The residual bound is **0.935 mV**. This bound covers the effect of inexact linear solves on the chosen time grid. A separate convergence study is needed for time-discretization error.

Without `accuracy=` the original interface is unchanged. For example, pass `solver=qt.HHLSolver(clock_qubits=8, refine_iters=2)` for up to two corrections per solve, or `solver=qt.VQLSSolver(seed=1)` for a reproducible initial parameter sequence. Set the solver's `refine_iters` to zero when using `VoltageTolerance`.

## Measure one signed voltage

A 1 A current leaves node b in this two-node RC network. The first 100 µs
step gives −2/3 V at b. The probe captures the matrix, the right-hand side
and the sparse LU result at the chosen step.

```python
import qtransient as qt
from qtransient.probe import voltage_probe
from qtransient.measurement import prepare_hhl_readout

c = qt.Circuit("RC pair")
c.add_resistor("link", "a", "b", 1)
for node in ("a", "b"):
    c.add_resistor("R" + node, node, "0", 2)
    c.add_capacitor("C" + node, node, "0", 25e-6)
c.add_current_source("I", "b", "0", 1.0)
p = voltage_probe(c, 100e-6, step=1, node="b")
plan = prepare_hhl_readout(p.matrix, p.rhs, p.component, clock_qubits=2)
r = plan.run(shots=4096, seed=7)
print(p.reference_v, r.ideal_value, r.value, r.ci95)
```

The signed measurement uses every shot. Its interval describes sampling
uncertainty for one observed signal. The [readout study](docs/readout.md)
separates that uncertainty from finite-clock and noise bias. The probe
uses classical history, so these estimates never feed back into the network.

## Run a coupled three-phase inverter

This 48 V bridge drives three RL windings in a delta. The example uses
a 50 Hz reference, a 1 kHz carrier and two fundamental cycles. Each
winding has 2 mH self inductance and +0.4 mH mutual inductance with each
neighbor. Pass the gate schedule so each leg has one conducting device.

```python
import qtransient as qt
from qtransient.inverter import three_phase_inverter, cycle_metrics
from qtransient.switching import simulate_switched

c, gates = three_phase_inverter()
args = dict(dt=20e-6, t_end=.04, events=gates, align_events=True)
lu = simulate_switched(c, **args)
hhl = simulate_switched(c, **args, solver=qt.DiagonalScaling(qt.HHLSolver(6)),
                        accuracy=qt.VoltageTolerance("a", 1e-3, 8, "raise"))
print(cycle_metrics(lu.t, lu.i("Lab")))
print(hhl.accuracy.met, hhl.max_error(lu, "a"))
```

The last cycle gives **3.847 A RMS** in AB with LU. All four scaled
[HHL runs](benchmarks/inverter.csv) met the 1 mV pole-A solver bound.
At eight clock qubits the unscaled bound missed the target despite a
small measured error. At nine the unscaled error itself reached 15.7 mV.

A [separate check](docs/inverter_spice.md) compares all three winding
currents against ngspice and a closed-form solution. For the LU run the
maximum current difference from ngspice fell from 104.3 mA to 27.1 mA
when the nominal step decreased from 20 to 5 µs. See [the inverter
guide](docs/inverter.md) for floating-wye loads and custom duty tables.

## Apply and clear a fault

A 48 V feeder supplies a 12 Ω load and 200 µF capacitor through 1 Ω and 1 mH.
A 0.6 Ω shunt closes at 8.01 ms and opens at 12.01 ms. Both changes fall
between nominal 20 µs samples. This example inserts the two boundaries
and retains the original samples.

```python
import qtransient as qt
from qtransient.switching import SwitchEvent, simulate_switched

c = qt.Circuit("48 V feeder")
c.add_voltage_source("Vs", "send", "0", 48, r_series=1)
c.add_inductor("L", "send", "out", 1e-3)
c.add_capacitor("C", "out", "0", 200e-6)
c.add_resistor("load", "out", "0", 12)
c.add_resistor("fault", "out", "0", 0.6)
events = [SwitchEvent(0, "fault", False), SwitchEvent(8.01e-3, "fault", True),
          SwitchEvent(12.01e-3, "fault", False)]
ref = simulate_switched(c, 20e-6, .02, events, align_events=True)
run = simulate_switched(c, 20e-6, .02, events, solver=qt.HHLSolver(6),
                        align_events=True,
                        accuracy=qt.VoltageTolerance("out", 1e-3, 8, "raise"))
print(len(run.t) - 1, run.accuracy.met, run.max_error(ref, "out"))
```

The [five-run study](benchmarks/fault_clearing.csv) recorded a 77.724 V sampled
peak after clearing with backward Euler and LU. For the six-clock unscaled
case above the largest HHL–LU difference was 1.30 µV. The maximum difference
between LU and ngspice was **1.560 V**. Reducing the nominal step to 5 µs
reduced that difference to **0.407 V**. A solver tolerance alone cannot
establish waveform accuracy. See the [comparison protocol](docs/spice.md)
for the ngspice switch model, source conventions and numerical settings.

## Reproduce the benchmarks

Run the studies in a separate output directory.

```bash
python examples/benchmark_solvers.py --check --out benchmark-run
python examples/validate_emt.py --out benchmark-run
python examples/power_flow_study.py --out benchmark-run
python examples/large_networks.py --repeats 3 --out benchmark-run
python examples/validate_mesh.py --out benchmark-run
python examples/switched_circuits.py
python examples/fault_clearing.py --check-circuits --out benchmark-run
python examples/inverter_study.py --check-circuits --out benchmark-run
python examples/measure_hhl.py
python examples/readout_study.py --out benchmark-run
python examples/readout_backend.py
```

Install `python -m pip install -e ".[noise]"` and run
`python examples/readout_study.py --aer --out benchmark-run` to reproduce
all 36 rows, including the synthetic gate errors. The backend example
uses a local six-qubit test target. Neither command submits hardware jobs.

With the optional ngspice console executable on your path, run
`python examples/validate_spice.py --out benchmark-run` for the three
independent circuit decks and all nine comparisons. Run
`python examples/validate_inverter.py --out benchmark-run` for a fourth
deck and the inverter comparison on three grids. For the two current ramps,
run `python examples/validate_readout.py --out benchmark-run`.

The shot-budget, HHL and Krylov, one-line-flow, statistical switching, oracle and PSCAD studies run the same way. The archived results are in
[benchmarks/feedback](benchmarks/feedback), [benchmarks/krylov](benchmarks/krylov), [benchmarks/one_line_flow](benchmarks/one_line_flow), [benchmarks/statistical_switching](benchmarks/statistical_switching),
[benchmarks/oracle](benchmarks/oracle) and [examples/pscad](examples/pscad).

```bash
python examples/feedback_refinement.py --out benchmark-run/feedback
python examples/feedback_time.py --out benchmark-run/feedback
python examples/feedback_deadline.py --out benchmark-run/feedback
python examples/feedback_unseen.py --out benchmark-run/feedback
python examples/hhl_krylov.py --out benchmark-run/krylov
python examples/hhl_krylov_pglib.py PGLIB_DIR --out benchmark-run/krylov  # needs a copy of PGLib-OPF
python examples/one_line_flow.py PGLIB_DIR --out benchmark-run/one_line_flow
python examples/flow_state.py PGLIB_DIR --out benchmark-run/one_line_flow
python examples/statistical_switching.py --out benchmark-run/statistical_switching
python examples/qae_oracle_cost.py --out benchmark-run/oracle
python examples/pscad/compare_with_pscad.py --quantum --out benchmark-run/pscad
```

In [12 adaptive pairs](benchmarks/scaling.csv), diagonal scaling reduced logical calls in seven and estimated post-selection attempts in all 12. Both methods satisfied the 1 mV solver bound in every pair. The [continuous reference](benchmarks/validation.csv) exposes separate time-grid and source initialization errors. For the 20 µs line with six HHL clock qubits, unscaled adaptive HHL differed from LU by 0.0338 mV, while LU differed from the continuous-time solution by 22.253 mV.

The original studies remain available.

```bash
python examples/emt_accuracy.py --check-circuits
python examples/line_energization.py
python examples/ieee118_power_flow.py --vqls
```

The first script writes a CSV and figure in `benchmarks/`. Use `--out DIR` to keep another run, or `--no-plot` for CSV only. The other scripts update their plots in `examples/`. Omit `--vqls` on the IEEE case for a faster LU and HHL comparison.

### How much voltage error carries into later steps?

A 1 V peak, 60 Hz source energizes a line at the voltage peak. Two lumped sections each have a 5 mH inductor and a 20 µF capacitor. Series resistances of 1 Ω and 2 Ω feed a 50 Ω load. The load voltage is `n4`. The benchmark below uses 20 µs steps for 20 ms.

![Voltage error and logical HHL calls by clock size](benchmarks/emt_accuracy.png)

| Clock qubits | Isolated error with LU history | Unrefined error with HHL history | Adaptive error | Adaptive calls |
|---:|---:|---:|---:|---:|
| 5 | 1.45 mV | 184 mV | 0.0290 mV | 2,985 |
| 6 | 12.1 mV | 218 mV | 0.0338 mV | 2,957 |
| 7 | 0.494 mV | 103 mV | 0.0595 mV | 2,908 |
| 8 | 1.15 mV | 20.7 mV | 0.112 mV | 2,571 |

All errors are maximum absolute differences at the load relative to same-grid LU. Each isolated solve uses the right-hand side from LU. In the normal run each approximate solution changes the next step's history. With five clock qubits these maxima differ by a factor of about 126. This ratio is specific to the input and solver.

For this time grid, the finite-horizon gain at `n4` is 158.974 Ω. The 1 mV target gives a uniform 6.290 µA limit on the largest nodal imbalance at each step. The adaptive run allows up to six corrections per step. Its classical gain calculation uses sparse LU and costs up to one transpose solve per step before the EMT loop.

The [full sweep](benchmarks/emt_accuracy.csv) has 36 rows covering the line at two time steps and the series RLC above, four clock sizes and three correction strategies. All 12 adaptive runs met the 1 mV target. With eight clock qubits at 20 µs the adaptive run used 2,571 logical calls versus 3,000 for two fixed corrections. At 10 µs with five clock qubits, adaptive refinement required 9,489 calls versus 6,000. The corresponding errors were 0.143 mV and 4.77 mV. Fewer calls are not guaranteed.

The CSV uses volts, amperes, ohms and seconds. `isolated_error_v` is populated for the unrefined strategy only. `target_v` and `residual_limit_a` show the common benchmark goal for comparison. Only the adaptive runs enforce it. `bound_v` uses each run's measured maximum residual. All runs used analytic HHL. The optional circuit check compares the 20 µs unrefined line runs with ideal Qiskit circuit simulations.

### Compare HHL and VQLS

![Load voltage and error relative to sparse LU](examples/line_energization.png)

The [line example](examples/line_energization.py) also compares VQLS and fixed refinement. The table uses the maximum over **all nodes**. The plot shows only the load.

| Solver | Modeled qubits | Maximum error | Work over 1,000 steps |
|---|---:|---:|---|
| Sparse LU | — | Reference | One factorization |
| HHL, 5 clock qubits | 8 | 0.184 V | 1,000 logical calls |
| HHL, 5 clock qubits, two corrections | 8 | 35.0 µV | 3,000 logical calls |
| VQLS, seed 7 | 2 | 8.54 µV | 10.076 optimizer evaluations per step on average |

With Qiskit 2.6.3 and the `{cx, u}` basis, one representative HHL circuit including dense state preparation had depth 2,263 and 1,593 CX gates. The VQLS ansatz alone had depth 7 and 3 CX gates. Optimization, observable measurements and readout would add work. The gate counts are for different portions of the two algorithms.

## Power flow

```python
import qtransient as qt
from qtransient import powerflow as pf
from pypower.api import case118

case = pf.from_ppc(case118(), "case118")
lu = pf.ac_power_flow(case)
hhl = qt.HHLSolver(clock_qubits=12, max_qubits=7)
ac = pf.ac_power_flow(case, solver=hhl)
dc = pf.dc_power_flow(case, solver=qt.HHLSolver(clock_qubits=12, max_qubits=7, refine_iters=4))
print(ac.converged, ac.iterations, abs(ac.vm - lu.vm).max(), ac.losses_mw)
print(dc.converged, dc.mismatch[-1])
```

Use `pf.load_matpower("case118.m")` for literal MATPOWER version 2 data. The parser never executes MATLAB. It rejects indexed writes and repeated assignments to the required fields. For scripts that calculate or convert values, use `pf.from_ppc` with evaluated data. Case files are not bundled.

![IEEE 118-bus AC mismatch and DC angle error](examples/ieee118_power_flow.png)

The AC method uses fast decoupled XB [12, 13], starting from the supplied voltages by default. The active and reactive subproblems have 117 and 64 unknowns, with condition numbers about 2,917 and 98.6 in this case. The classical outer iteration recalculates voltage-scaled mismatches after each update. Convergence indicates that those mismatches meet tolerance. Individual linear solves may be less accurate. Pass `solver_q=` to change the reactive solver, or `flat_start=True` to change initialization.

With a tolerance of 1e-8, LU, 12-clock HHL and HHL with VQLS on the reactive subproblem all converged in eight iterations. Each reported 132.863 MW of losses. Maximum voltage magnitude differences from LU were 9.0e-12 pu for HHL and 8.9e-12 pu for the hybrid run. The example uses VQLS only on the better-conditioned reactive subproblem. The v0.2 experiments reported poor accuracy for VQLS on the 117-unknown active subproblem.

DC solves once in angles relative to the first reference bus and restores that angle on output. `dc.mismatch[0]` holds the largest absolute active power imbalance at the non-reference buses in per unit. `dc.converged` requires this value to be strictly below `tol`. The tolerance alone does not trigger extra solves.

| IEEE 118 DC solver | Max angle error vs LU | Max mismatch (pu) | Below 1e-8 |
|---|---:|---:|---|
| Sparse LU | 0° | 7.99e-15 | Yes |
| HHL, 12 clock qubits | 0.168° | 7.46e-3 | No |
| HHL, 3 corrections | 6.07e-7° | 1.46e-8 | No |
| HHL, 4 corrections | 1.38e-8° | 2.75e-10 | Yes |

## Numerical methods and resource accounting

- **EMT.** Dommel's trapezoidal companion models [1] replace inductors and capacitors by conductances and history currents. Ideal source voltages are prescribed. The remaining nodal equation is `G_uu v_u = i_u − G_uk v_k`. The system starts de-energized, with sources sampled from the first step. A step at zero enters as a ramp over the first interval. The analytical tests account for the resulting half-step shift.
- **Sparse LU.** SciPy factors the constant matrix once with `splu` [6]. The solver interface separates `prepare(A)` from `solve(b)`. A custom `LinearSolver` can use the same interface.
- **Quantum simulations.** The original `HHLSolver` and `VQLSSolver` require a real symmetric positive definite matrix. `SignedHHLSolver` accepts real symmetric nonsingular systems including indefinite ones. The code pads to a power of two using the spectral radius, normalizes the input and recovers the solution scale by least squares. The default system-register limit is five qubits, or 32 unknowns. Larger cases require explicit `max_qubits`. Dense spectral preprocessing limits practical size.
- **HHL.** The default `mode="analytic"` computes the post-selected map from the eigensystem and finite-clock phase-estimation probabilities. For padded dimension N and m clock qubits the profile calculation costs O(N 2^m), in addition to the dense eigensystem. `mode="circuit"` builds a Qiskit circuit and simulates each basis input once, up to 14 total qubits. Both modes cache the map. The 20-qubit IEEE example uses the analytic model. Clock resolution relative to conditioning matters, and errors can vary nonmonotonically with clock size.
- **VQLS.** The real-amplitude ansatz uses a normalized global cost [3], BFGS and warm starts by default. The exact-state cost threshold is `(tol / kappa)^2`. An optional `estimator=` can drive optimization from Qiskit EstimatorV2 expectation values. The final state and convergence check still use the ideal simulated ansatz. An invalid denominator or nonfinite estimate raises an error.

`result.wall_time` includes setup. EMT reports `prepare_time_s`, `gain_time_s` and `solve_time_s` in `result.solver`. The remaining wall time includes assembly, history updates, residual checks and result handling. `quantum_calls` counts nonzero logical solver applications, including corrections. `statevector_simulations` counts basis evolutions used to construct an HHL map. `expected_postselection_attempts` sums the reciprocal of each success probability for one accepted sample per call under independent trials. It excludes reconstruction of the full solution vector. See [5, 9] for context on the cost of quantum linear solves.

## Validation and limits

The tests cover signed-clock circuits, Schur reduction, nonsymmetric Newton steps, synthetic nodal balances and analytical RC, RL and RLC responses, phasors, convergence order, KCL, gain bounds, history replay, circuit equivalence, VQLS gradients, noisy estimator failure cases, DC angle invariance and PYPOWER reference solutions on IEEE 14 and 118. The original EMT benchmark used Python 3.11, NumPy 2.4.6, SciPy 1.17.1, Qiskit 2.6.3 and PYPOWER 5.1.21. Small numerical differences across environments are expected.

EMT supports linear lumped RLC circuits, current sources, grounded ideal voltage sources and voltage sources with positive series resistance. The trapezoidal solver requires fixed topology and time step. The separate backward Euler simulator supports scheduled opening, reclosing and resistance changes, with an energy-based voltage bound. Only existing resistors can switch. The [inverter](docs/inverter.md) supports delta and floating-wye loads with linear [mutual inductance](docs/mutual.md). Its PWM is open loop with idealized complementary switches. There are no nonlinear devices, distributed lines or power-flow initialization. AC power flow does not enforce reactive limits. Each in-service island needs a reference or online PV bus; the first PV bus is promoted when an island has no reference. Quantum backends reject unsupported matrices.

## Related work and next steps

Zhou, Feng and Zhang used HHL with residual correction in [QEMTP, Eq. (11) and Fig. 8](https://par.nsf.gov/servlets/purl/10267290#page=2). Their [NISQ-QEMTP paper, Section III and Table III](https://par.nsf.gov/servlets/purl/10347664) describes a VQLS formulation and hardware experiments. Quantum power flow [15] and [Feng et al., Section 4.3](https://www.sciopen.com/article/10.23919/IEN.2023.0008) provide related power-flow studies. QuGrid [8] covers other quantum grid applications. ANDES [7] is a reference for classical dynamic simulation.

See the [roadmap](ROADMAP.md) for proposed studies on network partitions, closed-loop controls, quantum measurements and hardware evaluation. The [accuracy notes](docs/accuracy.md) describe what would need to change for variable topology.

## Citing

See [CITATION.cff](CITATION.cff) and cite the relevant algorithms.

## References

1. H. W. Dommel, "Digital Computer Solution of Electromagnetic Transients in Single- and Multiphase Networks," *IEEE Trans. Power Apparatus and Systems*, vol. PAS-88, no. 4, pp. 388-399, Apr. 1969.
2. A. W. Harrow, A. Hassidim and S. Lloyd, "Quantum Algorithm for Linear Systems of Equations," *Phys. Rev. Lett.* 103, 150502 (2009). https://doi.org/10.1103/PhysRevLett.103.150502
3. C. Bravo-Prieto, R. LaRose, M. Cerezo, Y. Subasi, L. Cincio and P. J. Coles, "Variational Quantum Linear Solver," *Quantum* 7, 1188 (2023). https://doi.org/10.22331/q-2023-11-22-1188
4. Y. Zhou, F. Feng and P. Zhang, "Quantum Electromagnetic Transients Program," *IEEE Trans. Power Systems*, vol. 36, no. 4, pp. 3813-3816, Jul. 2021.
5. S. Aaronson, "Read the fine print," *Nature Physics* 11, 291-293 (2015). https://doi.org/10.1038/nphys3272
6. SciPy, `scipy.sparse.linalg.splu`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html
7. H. Cui, F. Li and K. Tomsovic, "Hybrid Symbolic-Numeric Framework for Power System Modeling and Analysis," *IEEE Trans. Power Systems*, vol. 36, no. 2, pp. 1373-1384, Mar. 2021. https://doi.org/10.1109/TPWRS.2020.3017019
8. QuGrid. https://pypi.org/project/qugrid/
9. P. Pareek, A. Jayakumar, C. Coffrin and S. Misra, "Demystifying Quantum Power Flow: Unveiling the Limits of Practical Quantum Advantage," arXiv:2402.08617 (2024).
10. Qiskit 0.40 API reference, `qiskit.algorithms.linear_solvers`. https://docs.quantum.ibm.com/api/qiskit/0.40/qiskit.algorithms.linear_solvers
11. R. D. Zimmerman, C. E. Murillo-Sanchez and R. J. Thomas, "MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education," *IEEE Trans. Power Systems*, vol. 26, no. 1, pp. 12-19, Feb. 2011. https://doi.org/10.1109/TPWRS.2010.2051168
12. B. Stott and O. Alsac, "Fast Decoupled Load Flow," *IEEE Trans. Power Apparatus and Systems*, vol. PAS-93, no. 3, pp. 859-869, May 1974. https://doi.org/10.1109/TPAS.1974.293985
13. R. A. M. van Amerongen, "A general-purpose version of the fast decoupled load flow," *IEEE Trans. Power Systems*, vol. 4, no. 2, pp. 760-770, May 1989.
14. PYPOWER, a Python port of MATPOWER. https://github.com/rwl/PYPOWER
15. F. Feng, Y. Zhou and P. Zhang, "Quantum Power Flow," *IEEE Trans. Power Systems*, vol. 36, no. 4, pp. 3810-3812, Jul. 2021.

## License

[MIT](LICENSE).
