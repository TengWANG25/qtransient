# Migration to version 1.0

A script using the public 0.3.0 API can keep its existing imports and call
patterns. The [0.3.0 source](https://github.com/TengWANG25/qtransient/tree/v0.3.0)
and [0.9 preview](https://github.com/TengWANG25/qtransient/tree/4ebe155)
have the same parameter names, order and defaults for the original public
functions and methods. Some input checks and numerical results have changed.
Review the migration notes below before comparing old studies with new ones.

## A small compatibility check

Run this example with either version. A 6 V source feeds a 2 Ω series
resistor and a 2 Ω load. A separate 1 A source injects current at the load.
The node equation is $(6-v)/2+1=v/2$, so the load voltage is 4 V once the
sources act. The initial sample is zero.

```python
import numpy as np
import qtransient as qt

c = qt.Circuit("divider")
c.add_voltage_source("V", "s", "0", qt.step(6))
c.add_resistor("series", "s", "n", 2)
c.add_resistor("load", "n", "gnd", 2)
c.add_current_source("I", "ground", "n", qt.constant(1))

ref = qt.simulate(c, dt=.001, t_end=.003)
np.testing.assert_allclose(ref.v("n"), [0, 4, 4, 4])
np.testing.assert_allclose(ref.i("load"), [0, 2, 2, 2])

target = qt.VoltageTolerance("n", atol_v=.001, on_failure="raise")
run = qt.simulate(c, .001, .003, qt.HHLSolver(clock_qubits=6), accuracy=target)
assert run.accuracy.met
assert run.max_error(ref, "n") <= target.atol_v
```

This is a check of units, sign conventions and result access on a one-unknown
network. The [voltage bound](accuracy.md) compares two solves on the same
discrete grid. Test the physical time step separately, as in the
[RC ramp study](readout_spice.md).

## Proposed compatibility policy for 1.x

The [API tests](../tests/test_public_api.py) specify the supported imports,
argument names, positional order, keyword-only arguments, defaults and
result constructors. They run against an installed package without a Git
checkout. Under the proposed policy, compatible additions include new
exports, new optional parameters and additional diagnostic keys. Keep
existing calls working through 1.x. Announce a planned breaking change in
the changelog with a migration example, issue a `DeprecationWarning` for
deprecated calls during a minor release and defer removal to a later
major version. Corrections to invalid inputs and numerical defects can
change results within a major version.

| Public interface | What callers can rely on |
| --- | --- |
| `qtransient` | Circuit construction, waveform helpers, fixed-grid simulation, voltage targets, history comparison, benchmarking and the exported solver classes. |
| `qtransient.linsolve` | The solver classes, `get_solver` and the public operations `prepare(A)`, `solve(b)` and `info()`. Use `LinearSolver` as the extension point for a custom backend. |
| `qtransient.powerflow` | Case construction and import, matrix builders, DC, fast decoupled AC and Newton power flow, and `PowerFlowResult`. |
| `BenchmarkReport` | Schema 1, an LU reference first, then one row per candidate in input order. CSV retains the header. JSON includes rows and metadata. Read fields by name and check `metadata["schema"]`. |

The import `qt.inverter` remains available. Its contents and the switching,
probe, measurement, noise, hardware and validation modules remain
experimental. So do the additions in 1.0.0rc3: `FeedbackSolver`, the
shot controllers, `TimeModel`, `refine`, `simulate_refinement` and `tomography`
([guide](feedback.md)), the `statistical`, `qae` and `resources` modules
([guide](statistical_switching.md)), `powerflow.write_psse_raw`
([guide](psse.md#write-a-psse-file)), `simulate(..., start="pscad")` ([guide](pscad.md)),
`simulate(..., control=..., events=...)` with `add_switch`, `add_diode`,
`SwitchEvent`, `ResistanceEvent` and `qtransient.control`
([guide](control.md)), `add_transformer` ([guide](transformer.md)),
`add_line` ([guide](line.md)), `add_rectifier`
([guide](rectifier.md)), `add_grid_following_inverter`
([guide](grid_following.md)), `add_battery` ([guide](battery.md)),
`QSVTSolver` ([guide](qsvt.md)), and `linear_systems`, `LinearSystem` and
`score` ([guide](linear_systems.md)). The same holds for `Model` and
`add_model` ([guide](models.md)), which came with 1.0.0rc4, and for
`add_induction_motor` ([guide](induction_motor.md)) and
`add_synchronous_generator` with `SEXS` and `TGOV1`
([guide](synchronous_generator.md)), which came with 1.0.0rc5, and for
`add_grid_forming_inverter` ([guide](grid_forming.md)) and
`add_single_phase_motor` with `compressor_load`
([guide](single_phase_motor.md)), which came with 1.0.0rc6, and for
`simulate(..., start="steady")` with the attribute `before_start` of a source
([guide](steady_start.md)), which came with 1.0.0rc7, including the operating
points of machines and inverters at the start, and for
`powerflow.to_circuit` ([guide](case_to_circuit.md)) and
`powerflow.load_psse_raw` ([guide](psse.md)), which came with 1.0.0rc8, and for
`powerflow.load_psse_dyr` with the option `dynamics` of `to_circuit`
([guide](psse.md#read-dynamic-data)), `EXST1`, `ESDC1A`, `ESDC2A`, `ESAC1A`,
`GAST`, `HYGOV`, `IEEEG1`, `IEEEST` and the saturation of generators
([guide](generator_controls.md)), which came with 1.0.0rc9. It also holds for
the argument `keep` of `simulate` ([guide](case_to_circuit.md#large-networks)),
which came with 1.0.0rc11, and for `add_composite_load` with `CMLD` and
`CMLDMotor`, the option `loads` of `to_circuit`, and `powerflow.Load`
([guide](composite_load.md)), which came with 1.0.0rc12, and for
`add_data_center` with `DataCenter`, `PERC1` and `PERC2`, and
`powerflow.Case.with_load` ([guide](data_center.md)), which came with
1.0.0rc13, and for `VFD`
([guide](data_center.md#drives-with-a-diode-bridge)), which came with
1.0.0rc14, and for the option `at_current_zero` of `SwitchEvent`
([guide](control.md#plan-a-breaker-operation)), which needs 1.0.0rc16 or later.
Pin an exact version for experiments that depend on those
interfaces. Private helpers, internal encodings, exact diagnostic text,
timings, compiler output and seeded samples across dependency versions
are outside the contract. Record the package and dependency versions,
solver configuration, inputs and seeds alongside the results.

## Migration notes

- **Qiskit is optional.** The package installs with NumPy and SciPy alone.
  Install the `quantum` extra with
  `python -m pip install "qtransient[quantum]"` for scripts that
  build a circuit, use `mode="circuit"`, count gates, pass an `estimator` to
  `VQLSSolver`, or import `qtransient.measurement`, `qtransient.noise` or
  `qtransient.hardware`. Without Qiskit they raise an `ImportError` that says
  how to install it. The extras for tests, tutorials, noise and devices
  include it. A benchmark report records `None` as the version of a missing
  Qiskit.
- **Circuit conventions.** Times are in seconds. `simulate` returns the
  initial sample and `round(t_end / dt)` steps. Voltage columns follow
  first appearance of non-ground nodes. Passive current flows from `n1`
  to `n2`. Voltage-source current is delivered from its positive terminal.
  A positive current source injects into its second terminal. Use `v`,
  `vdiff` and `i` for waveforms. `residual` is relative and
  `residual_inf_a` is the largest absolute current imbalance in amperes.
  The built-in step treats a sample within eight floating-point spacings
  of its onset as coincident. A switch at that time changes the circuit
  after the sample. Nonfinite injections and branch currents raise an error.
- **Solver reuse.** Prepare once per matrix and solve for each right-hand
  side. After a failed `prepare`, built-in solvers require a successful
  preparation before another solve. This prevents reuse of stale factors
  or encodings. A custom EMT solver should accept sparse arrays and
  return a finite real vector with the same shape as its input. The EMT
  integrators retain independent copies for checking residuals. A backend
  may scale its input matrix in place or reuse an output buffer.
- **Sparse arrays.** SciPy 2.0 deprecates its sparse matrices, such as
  `csr_matrix`. From 1.0.0rc7 on the package uses SciPy's sparse arrays instead.
  `make_ybus`, `make_b_xb`, `make_bdc` and `VoltageProbe.matrix` give a
  `csr_array`, and `prepare` of a custom solver receives a sparse array.
  Write a product as `A @ x`. That works with matrices and arrays, while
  `A * x` multiplies entry by entry if `A` is an array. `issparse(A)` is
  true for both. For older code `scipy.sparse.csr_matrix(A)` gives a matrix
  again. The solvers still accept sparse matrices. See SciPy's
  [migration guide](https://docs.scipy.org/doc/scipy/reference/sparse.migration_to_sparray.html).
- **Direct LU.** `LUSolver` uses double precision for dense and sparse
  matrices, including single-precision inputs. A right-hand side can be
  a vector or an array with one column per vector. Complex components are
  preserved in direct LU calls. The EMT equations continue to use real
  signals. See [solver tests](../tests/test_solver_lifecycle.py).
- **Simulated quantum solves.** `HHLSolver` and `VQLSSolver` require real
  symmetric positive definite matrices. Supply one finite real vector
  per solve. Row and column vectors are accepted. Multiple right-hand
  sides, nonfinite entries and complex data raise `ValueError`.
  Use a positive integer for the HHL clock width. Analytic simulation
  allocates arrays proportional to two raised to that width.
  Use the separate
  [signed solver](signed_hhl.md) for a nonsingular real symmetric matrix
  with both signs of eigenvalue. The wrappers and additional solver names
  leave `"lu"` as the default.
- **Voltage diagnostics.** Fixed-grid `simulate` still returns `accuracy=None`
  unless requested. A fixed-grid `VoltageReport.gain` is a `VoltageGain`.
  A switched run can return a different gain type. Both expose `peak_ohm`
  and `residual_limit_a(atol_v)`. The lag sequence belongs to the fixed
  grid. Keep adaptive correction and a solver's fixed `refine_iters`
  separate.
- **Power flow.** Results follow external bus order. `vm` is per unit,
  `va` is in degrees and AC `losses_mw` is in MW. DC leaves losses unset.
  Type-4 buses keep their slots while their injections, shunts and
  incident branches are excluded. Check `converged` before using results.
  DC reports one non-reference active power mismatch. Fast decoupled AC
  scales by local voltage magnitude. Newton reports unscaled active and
  reactive mismatches. See [power-flow conventions](power_flow.md).

## Check an installation

From an extracted source ZIP or checkout with the test dependencies
installed, select the environment to test and run

```bash
python -m pytest -q tests/test_public_api.py tests/test_solver_lifecycle.py
```

The contract tests exercise the divider, a custom linear solver, a
benchmark report and a lossless two-bus example with nonsequential bus
numbers. Run the full test suite for numerical accuracy and the optional
backend integrations.
