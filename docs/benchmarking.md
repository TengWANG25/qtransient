# Benchmark a solver at a specified node

A smaller condition number did not consistently predict fewer HHL calls in the
[72-run study](../benchmarks/scaling.csv). Across 12 paired adaptive comparisons,
diagonal scaling lowered the condition number and estimated post-selection
attempts in all 12, lowered logical calls in seven and reduced the measured
voltage error in four. All 24 adaptive runs satisfied the 1 mV solver bound.

## Reproduce the study

From the source checkout, run the following in a virtual environment.

```bash
python -m pip install -e ".[test]"
python examples/benchmark_solvers.py --check --out benchmark-run
python examples/validate_emt.py --out benchmark-run
```

The [driver](../examples/benchmark_solvers.py) compares the two-section line at
20 and 10 µs over 20 ms, and a series RLC circuit at 10 µs over 5 ms. The
monitored variables are the load voltage at n4 and current through L1 for the
line and the capacitor voltage at n2 and current through L for the RLC circuit.
The clock register ranges from five to eight qubits. Each configuration runs
analytic HHL with and without scaling, using no corrections, up to two fixed
corrections, or adaptive correction with a limit of six per step. These runs
use ideal readout. The driver checks the [36 original cases](../benchmarks/emt_accuracy.csv)
as well as the paired study. Regenerate to a fresh directory to preserve the
comparison files.

The CSV excludes machine-dependent timings. The JSON includes them along
with the Python, package and numerical library versions. The sweep omits
the repeated LU reference rows. The single-case API below keeps the LU
row first. Both formats use SI units unless indicated.

| Line at 10 µs | Scaling | Condition number | Maximum error (mV) | Logical calls | Estimated attempts |
| --- | --- | ---: | ---: | ---: | ---: |
| 5 clock qubits | None | 10.382 | 0.1432 | 9,489 | 626,484 |
| 5 clock qubits | Diagonal | 1.998 | 0.0723 | 6,020 | 10,245 |
| 7 clock qubits | None | 10.382 | 0.0808 | 5,078 | 120,870 |
| 7 clock qubits | Diagonal | 1.998 | 0.0827 | 5,823 | 9,434 |

The table uses adaptive correction. Post-selection estimates sum the reciprocal
success probabilities over all logical calls. They model one accepted sample
per call. They exclude the cost of reconstructing the solution vector, noise
and device execution. Neither a reduction in expected attempts nor in
logical calls establishes a speedup.

## Try another circuit or solver

```python
import qtransient as qt

c = qt.Circuit("Series RLC")
c.add_voltage_source("V", "src", "0", qt.step(1))
c.add_resistor("R", "src", "a", 1)
c.add_inductor("L", "a", "out", 1e-3)
c.add_capacitor("C", "out", "0", 100e-6)

report = qt.benchmark(
    c, 1e-5, 5e-3, "out",
    {"original": qt.HHLSolver(6), "scaled": qt.DiagonalScaling(qt.HHLSolver(6))},
    current="L",
    accuracy=qt.VoltageTolerance("out", 1e-3, max_refinements=6),
)
for row in report.rows:
    print(row["label"], row["max_error_v"], row["logical_calls"])
report.to_csv("comparison.csv")
report.to_json("comparison.json")
```

Use a separate configured instance per entry. A custom solver derives from
`qt.LinearSolver`, prepares one matrix in `prepare(A)` and returns a real
one-dimensional vector from `solve(b)`. The optional `info()` method reports
statistics since preparation. Missing metrics are blank in CSV and null in
JSON. Use a fixed seed for randomized solvers. Set `count_gates=True` only
for small HHL circuits. Depth and CX counts describe one transpiled circuit
with representative dense input, including state preparation, in the
`cx,u` basis. These counts exclude repetitions and readout.

All solvers receive the same sampled inputs, cached once per source and time.
Their own histories determine subsequent right-hand sides. Timings cover a
single run and exclude source sampling, report diagnostics and transpilation
for optional gate counts. The reference excludes the adaptive gain setup.
Report setup and solve costs separately. A single elapsed time cannot
establish a performance ranking.

## What scaling changes

For a real matrix with strictly positive diagonal define
$D_{ii}=1/\sqrt{A_{ii}}$. Substituting $x=Dy$ in $Ax=b$ and multiplying
both sides by $D$ gives $(DAD)y=Db$. The wrapper recovers $x=Dy$ after
each solve. For a positive definite matrix this preserves positive
definiteness, since $z^T DADz=(Dz)^T A(Dz)>0$ for every nonzero $z$.
It need not reduce the condition number. Smaller condition numbers can
also coincide with less favorable finite-clock errors.

Fixed inner refinement works in scaled coordinates. Adaptive outer
refinement checks the original current residual and uses the original
[voltage gain](accuracy.md). The reported residual is the maximum absolute
current imbalance over unknown nodes and samples. RMS voltage error
excludes the shared sample at zero. Peak differences are maximum absolute
pointwise errors on the same grid. The diagnostic condition number uses
the matrix 2-norm. Above 256 unknowns the report skips dense condition
estimation unless the solver already returned the value. The benchmark
must be paired with [independent time-grid checks](validation.md) to
assess the physical waveform.
