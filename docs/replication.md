# Replication protocol

The [replication driver](../examples/replicate.py) recomputes the results
from circuit parameters and a PYPOWER test case. It reads no archived
results. You can use the same protocol to document a successful repeat
or a discrepancy on another machine.

## Run on a clean installation

Use a new Python 3.10 or later virtual environment and the source checkout
or unpacked ZIP. From the directory containing `pyproject.toml` run

```sh
python -m pip install ".[test]"
python examples/replicate.py --out benchmark-run/replication
```

For a wheel installation, install the wheel with its `[test]` extra and
use `examples/replicate.py` from the matching source revision. The five
core checks also work with that script alone. The program runs locally
without a quantum account, Aer, plotting tools or network access.

The sixth check uses [the RC validation driver](../examples/validate_readout.py)
next to `replicate.py` and the ngspice console on your path (`ngspice_con`
on Windows, `ngspice` elsewhere). If either is missing, the default run
records a skip. To require all six checks, run

```sh
python examples/replicate.py --require-ngspice --out benchmark-run/full
```

Each command writes `report.json` inside the selected directory. Use a
new directory to preserve a prior report. The report includes dependency
versions, simulation parameters, measured errors and acceptance limits.

| Overall status | Exit code | Interpretation |
| --- | ---: | --- |
| `pass` | 0 | All six checks passed. |
| `pass_with_skips` | 0 | All five core checks passed. See the reason for the missing ngspice check. |
| `fail` | 1 | One or more checks failed. Review each check's `failed` metrics or `reason`. |

An installation, argument or file-system error can stop the program
before it creates a report. Verify the exit code and the output file
from the current run. A report omits exception text and external logs.
To investigate a failure, rerun the corresponding study below.

## What to compare

**1. Feedback in a two-section line.** Use seven clock qubits without
refinement for 1,000 trapezoidal steps of 20 µs. Compare the voltage at
`n4` against sparse LU with the same input samples. With LU history,
the largest absolute difference should be near 0.000493830609 V. With
the simulated HHL solver's own history it should be near 0.103102905836 V.
The driver requires each maximum to agree within 1e-8 V of the rounded
target from [the line benchmark](../benchmarks/emt_accuracy.csv), row
`line, n4, 2e-05, 0.02, 1000, 7, unrefined`. The two maxima need not
occur at the same instant. See [the full experiment](../examples/emt_accuracy.py).

The following state equations are derived for this check. They give
a second implementation of the same discrete line model using the two
inductor currents and the two capacitor voltages. In SI units,

$$
\begin{aligned}
0.005\thinspace\dot i_1 &= u-i_1-v_1, &
0.00002\thinspace\dot v_1 &= i_1-i_2, \\
0.005\thinspace\dot i_2 &= v_1-2i_2-v_2, &
0.00002\thinspace\dot v_2 &= i_2-v_2/50.
\end{aligned}
$$

For an independent implementation, set all states and the source to
zero at sample 0. At subsequent samples set $u_k=\cos(2\pi\thinspace60\thinspace kh)$
with $h=20$ µs. Write the equations as $D\dot x=Fx+eu$ in the order
$(i_1,v_1,i_2,v_2)$ with $e=(1,0,0,0)^T$. Solve

$$
(D-hF/2)x_k=(D+hF/2)x_{k-1}+(h/2)e(u_{k-1}+u_k).
$$

The largest absolute difference between $v_2$ and the LU voltage at `n4`
must be below 1e-10 V. This comparison tests the discrete equations.
For physical time-step accuracy see [the continuous references](validation.md).

**2. Signed voltage and shot uncertainty.** The matrix and right-hand
side in the [two-node ramp derivation](readout_spice.md) give a discrete
target of ±2/3 V after a 100 µs step. The driver checks both signs with
five-qubit ideal circuits, including two clock qubits. It compares the
statevector mean on the measured wire with that target, then samples
8,192 shots per sign using seeds 43 and 41 respectively. The statevector
error and the discrepancy between the reported estimate and
$(n_0-n_1)/8192$ V must each be below 1e-10 V.

Each [95% interval](readout.md) describes sampling uncertainty for a
single polarity. Whether the target falls inside it is separate from
the regression threshold. For independent outcomes valued at ±1 V, applying
[Hoeffding (1963), Theorem 2, Eq. 2.6, p. 16](https://doi.org/10.1080/01621459.1963.10500830)
to both tails gives a bound $2\exp(-N t^2/2)$ for an absolute error of
at least $t$ volts. The driver uses $t=\sqrt{2\log(2\times10^9)/N}$
for a tail bound of 1e-9 per polarity. Compare estimates to that limit
because random draws can differ across releases.

The optional ngspice check runs two decks, one per polarity. It compares
each continuous endpoint with an analytical solution to within 1e-7 V
and checks 16 combinations of polarity, step size and clock width.
The [RC validation study](readout_spice.md) explains why the continuous
and one-step voltages differ.

**3. AC and DC power flow.** Solve fresh copies of PYPOWER `case118` using
the same [hybrid method](mesh_validation.md) with eight retained variables,
a 12-qubit signed clock and up to four corrections per solve. Use symmetric
dilation for the AC Newton steps. Both solvers must converge with matching
bus order. The maximum qtransient mismatch must be below 1e-8 pu and the
maximum wrapped angle difference from PYPOWER below 1e-6 degrees. For
AC, voltage magnitudes must agree within 1e-8 pu. PYPOWER uses an AC
tolerance of 1e-10 pu. For branch-end checks and other networks run
[the mesh study](../examples/validate_mesh.py).

## Reproduce the fault study

The [fault protocol](fault_systems.md#reproduce-the-study) adds six recorded steps and a standalone NumPy audit. It includes the RAW/DYR import check, the expected output sizes and a list of discrepancies to report. You can run it separately from the checks above.

## Share a result voluntarily

1. Save the unchanged JSON and identify the installed version and source
   commit. Keep any modified experiment in a separate report.
2. Inspect the report before sharing it. It excludes system paths, host
   names, account details and local package build labels. Avoid sharing
   credentials, private logs or proprietary network data.
3. Open a [new project issue](https://github.com/TengWANG25/qtransient/issues/new/choose)
   manually. Include the command, revision, report and any discrepancy.
   Explain which calculations you ran independently and list any changes
   you made to the model or tolerances.

The driver never uploads results. Passing these checks establishes
agreement for the specified simulations. Independent research use,
physical hardware performance and quantum speedup each require separate
evidence.
