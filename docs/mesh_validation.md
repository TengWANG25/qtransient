# Hybrid power flow compared with PYPOWER

The voltages from the hybrid solver are used to compute the power at **both
ends of each line**, which is compared with the result of PYPOWER. In the
[recorded run](../benchmarks/mesh_validation.csv), all 13 DC and 13 AC
solutions passed. Each formulation covered 9,338 branch ends, counting
each input once. The largest differences from PYPOWER were 3.89e-7 MW
and 3.70e-7 MVAr.

## Reproduce the checks

From a checkout, install the test dependencies and run the
[validation script](../examples/validate_mesh.py).

```bash
python -m pip install -e ".[test]"
python examples/validate_mesh.py --seed 20261220 --out benchmark-run
python -m pytest -q tests/test_mesh_validation.py
```

The script writes `benchmark-run/mesh_validation.csv` only after every
check succeeds. A failed solve, changed row order, nonfinite error or
missed threshold raises an exception. Changing the seed changes the mesh
draws only. The archived run used Python 3.12.10 on Windows, NumPy 2.5.5,
SciPy 1.18.1, Qiskit 2.6.3 and PYPOWER 5.1.21, with `OMP_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` set to 1. Expect some roundoff variation.

## Cases and solver settings

- For each [rectangular mesh](synthetic.md) of size 9 by 12, 16 by 13
  and 23 by 17, generate three trials from fresh copies of the original
  grid. In that order, use a single `numpy.random.default_rng(20261220)`.
  In each trial draw one uniform multiplier in [0.90, 1.10) per PQ bus
  for both active and reactive demand. Then draw one uniform multiplier
  in [0.85, 1.15) per branch for both resistance and reactance. This
  preserves load power factors and line impedance angles. The original
  constructed DC solution no longer serves as a reference.
- Add PYPOWER's unmodified `case14`, `case57`, `case118` and `case300`.
  They introduce line charging and nonunity transformer taps. Bus numbers
  in `case300` extend to 9533. The driver maps external bus numbers to
  rows before reconstructing flows. Seed and trial are blank for these cases.
- For each input, qtransient runs [the hybrid solver](large_networks.md).
  Sparse LU eliminates all but eight variables. Signed HHL uses a
  12-qubit clock, ideal analytic readout and up to four residual
  corrections per linear solve. AC Newton uses symmetric dilation of the
  reduced Jacobian and allows ten steps. `quantum_calls` counts applications
  of the simulated inverse map, including corrections.
- PYPOWER solves the same inputs with `rundcpf` for DC and `runpf` with
  Newton's method for AC. In SciPy 2.0 the `rundcpf` of PYPOWER 5.1.21 stops
  with an error, because one vector has another shape there. A
  [short function](../examples/pypower_dc.py) corrects the shape. Both AC codes use case voltages with generator
  setpoints and disable reactive limit enforcement. PYPOWER's AC stopping
  tolerance is 1e-10 pu, tighter than qtransient's 1e-8 pu. The reference
  flows come from PYPOWER's [DC calculation](https://github.com/rwl/PYPOWER/blob/master/pypower/runpf.py)
  and [AC solution update](https://github.com/rwl/PYPOWER/blob/master/pypower/pfsoln.py),
  in columns `PF`, `PT`, `QF` and `QT`.

## Results and acceptance criteria

Each entry is the largest absolute value across the corresponding 13
runs. Every applicable metric must fall strictly below its limit. A dash
indicates a quantity omitted from the DC model. The matching CSV fields
are empty.

| Metric | DC | AC | Limit |
| --- | ---: | ---: | ---: |
| Solver mismatch, pu | 7.91e-13 | 9.48e-9 | 1e-8 |
| Reconstructed bus imbalance, pu | 7.91e-13 | 9.48e-9 | 1e-8 |
| Wrapped angle error, degrees | 1.89e-11 | 6.16e-8 | 1e-6 |
| Voltage magnitude error, pu | — | 3.50e-10 | 1e-8 |
| Branch active power error, MW | 1.57e-10 | 3.89e-7 | 1e-5 |
| Branch reactive power error, MVAr | — | 3.70e-7 | 1e-5 |

The second 108-bus trial produced the largest AC imbalance after two
Newton steps. Trial three on that grid produced the largest reactive
flow difference. In DC, `case14` produced all the maxima. These test
thresholds measure numerical agreement for this study.

## Independent reconstruction

The driver evaluates each branch directly from qtransient's voltages
and the original input arrays. It uses neither solver's network matrices.
The following equations express the
[MATPOWER branch model, Section 3.2, Figure 3-1 and Eq. 3.2](https://matpower.app/manual/matpower/Branches.html)
on the line side of the ideal transformer. Let $\tau$ and $\phi$ be the
tap magnitude and shift in radians. A zero tap entry denotes a unit ratio.
With endpoints $f,t$, series impedance $r+jx$, total charging susceptance
$b$ and base power $S_B$, compute

$$
u=\frac{v_f}{\tau e^{j\phi}}, \qquad i=\frac{u-v_t}{r+jx},
$$

$$
S_f=S_B u \overline{(i+jbu/2)},\qquad
S_t=S_B v_t \overline{(-i+jbv_t/2)}.
$$

These are powers injected into the branch, so a lossy line can have
$P_f+P_t>0$. For DC the driver uses
$P_f=S_B(\theta_f-\theta_t-\phi)/(\tau x)$ and $P_t=-P_f$ with angles
in radians. See [Section 3.7, Eqs. 3.24–3.29](https://matpower.app/manual/matpower/DCModeling.html).

The driver sums terminal injections at each bus, adds load and shunt
consumption, subtracts online generation and divides by $S_B$. It checks
active balance at PV and PQ buses and, for AC, reactive balance at PQ
buses. See the [AC balance equations, Eq. 4.4](https://matpower.app/manual/matpower/ACPowerFlow.html)
and [DC balance equations, Eq. 3.32](https://matpower.app/manual/matpower/DCModeling.html).
The [tests](../tests/test_mesh_validation.py) include a separate two-bus
calculation with a phase shift, charging and a disconnected branch.

## Scope

PYPOWER supplies an independent implementation of the same power-flow
model. The cases share input data and conventions. The meshes still have
a regular topology and nearby generation and demand. These results cover
up to 391 buses and do not extend independent checks to every network
in the [16,384-bus study](large_networks.md). All runs used classical
computers. This comparison measures neither device fidelity nor speedup.
