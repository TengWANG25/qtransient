# Quantum singular value transformation (QSVT)

`qt.QSVTSolver` puts the quantum linear solver of [NWQLib](https://github.com/pnnl/NWQLib) into EMT and power flow simulations. NWQLib is a library of quantum algorithms from Pacific Northwest National Laboratory. HHL first writes the eigenvalues into a register of clock qubits. QSVT needs no such register. It applies a polynomial close to 1/x to the matrix ([Gilyén et al., 2019](https://arxiv.org/abs/1806.01838)).

**At the same accuracy, HHL has to use the matrix at least 2.7 to 7.3 times as often as QSVT**, in the [four cases below](#against-hhl). QSVT never needed more qubits. Neither solver is faster than sparse LU. Every run here is simulated without noise.

## Install

NWQLib needs Python 3.12 or later. The `nwqlib` extra installs it together with Qiskit.

```bash
python -m pip install "qtransient[nwqlib] @ https://github.com/TengWANG25/qtransient/archive/refs/heads/main.zip"
```

## Energize a line

```python
import qtransient as qt

line = qt.Circuit("two-section line")
line.add_voltage_source("grid", "s", "0", qt.sine(1.0, 60, phase_deg=90))
line.add_resistor("Rs", "s", "a", 1)
line.add_inductor("L1", "a", "b", 5e-3)
line.add_capacitor("C1", "b", "0", 20e-6)
line.add_resistor("R2", "b", "c", 2)
line.add_inductor("L2", "c", "end", 5e-3)
line.add_capacitor("C2", "end", "0", 20e-6)
line.add_resistor("load", "end", "0", 50)

exact = qt.simulate(line, 10e-6, 20e-3)
goal = qt.VoltageTolerance("end", 1e-3, max_refinements=30)
run = qt.simulate(line, 10e-6, 20e-3, qt.QSVTSolver(tolerance=0.1), accuracy=goal)

print(f"peak at the load     {exact.v('end').max():.3f} V")
print(f"error of the solver  {1e3 * run.max_error(exact, 'end'):.3f} mV")
print(f"qubits               {run.solver['total_qubits']}")
print(f"uses of the matrix   {run.solver['matrix_uses']} per circuit")
```

```text
peak at the load     1.447 V
error of the solver  0.088 mV
qubits               5
uses of the matrix   31 per circuit
```

`tolerance` is the largest relative error of the inverse in every eigenvector. A smaller one makes the circuit longer. Here it is 10 %, and the [voltage tolerance](accuracy.md) of 1 mV asks for corrections until the error is small enough.

## Solve a power flow

```python
import qtransient as qt
from qtransient import powerflow as pf

case = pf.grid_case(4, 4)
flow = pf.ac_power_flow(case, qt.QSVTSolver(0.1), qt.QSVTSolver(0.1))
print(flow.converged, flow.iterations, "iterations")

newton = pf.newton_power_flow(case, solver=qt.DilationSolver(qt.QSVTSolver(0.01, max_qubits=6)))
print(newton.converged, newton.iterations, "iterations")
```

```text
True 6 iterations
True 4 iterations
```

The matrix has to be symmetric. Its eigenvalues can have either sign. `DilationSolver` makes the nonsymmetric matrix of Newton's method symmetric at twice the size.

## Against HHL

Each solver had to keep the error of the line above below 1 mV over 20 ms, or to solve the IEEE 14-bus power flow to 1e-8 per unit. "Scaled" means with [diagonal scaling](benchmarking.md), which lowers the condition number κ. The table has the setting of each solver that uses the matrix least, out of 14 for HHL and 8 for QSVT ([all 88 runs](../benchmarks/qsvt.csv)).

| Case | κ | Solver | Qubits | Uses per run | Runs | Uses in all |
| --- | --- | --- | --- | --- | --- | --- |
| Line | 10 | HHL, 3 clock qubits | 6 | 39 | 102,054 | 3,980,095 |
| | | QSVT, tolerance 0.5 | 5 | 13 | 89,656 | 1,165,528 |
| Line, scaled | 2 | HHL, 2 clock qubits | 5 | 15 | 35,956 | 539,333 |
| | | QSVT, tolerance 0.5 | 5 | 3 | 24,588 | 73,763 |
| 14-bus power flow | 121, 25 | HHL, 6 clock qubits | 11 | 390 | 1,836 | 716,088 |
| | | QSVT, tolerance 0.7 | 7 | 109 | 2,766 | 261,976 |
| 14-bus power flow, scaled | 55, 11 | [Signed HHL](signed_hhl.md), 6 clock qubits | 11 | 192 | 1,163 | 223,340 |
| | | QSVT, tolerance 0.5 | 7 | 73 | 1,123 | 76,590 |

- **Uses.** Both circuits take the matrix from a gate that contains it as a block. In a large network this gate is the expensive part, so we count how often a circuit uses it. The power flow solves with two matrices. "Uses per run" is the number for the larger κ.
- **HHL's numbers are lower bounds.** HHL lets the qubits evolve under the matrix. In units of 1/‖A‖ an evolution for the time t takes about t uses or more, if it has to be right for every eigenvalue. The order is proven in [Low and Chuang (2019)](https://doi.org/10.22331/q-2019-07-12-163), and a [test](../tests/test_qsvt.py) computes the factor. We count t uses. We also halve them, because a circuit can switch between forwards and backwards instead of on and off. The extra qubits of the gate are left out.
- **Runs.** A run can fail, which a measurement tells. This is the expected number until every solve has succeeded once. Reading out the solution takes many more runs with either solver ([shot budgets](feedback.md)).
- **Coarse polynomials cost least.** With a tolerance of 0.5 or 0.7 a solve needs more corrections, but each circuit is short.
- **Gates.** On the line, the smallest case, both circuits take about the same number of CX gates in all: 26 million for QSVT and 27 million for HHL. Here qtransient builds each evolution of HHL directly from the 4 × 4 matrix, so its duration does not matter. That needs a number of gates which grows with the square of the matrix size ([Shende et al., 2006](https://arxiv.org/abs/quant-ph/0406176)), so it only works for small matrices.
- **Other systems.** On [14 more systems](linear_systems.md#first-results) with up to 299 unknowns, HHL needed 2.2 to 310 times as many uses as QSVT.
- **Sparse LU.** It solves the line with [37 operations and IEEE 14 with 246](hhl_krylov.md#thirteen-networks). Both quantum solvers are far from that.

## How it works

| Question | Answer |
| --- | --- |
| How does the matrix get into the circuit? | As the block A/‖A‖ of a larger unitary gate. ‖A‖ is the largest absolute eigenvalue. |
| What does the circuit do with it? | It uses the gate d times, with one rotation in between. This applies a polynomial of degree d to the eigenvalues. |
| Which polynomial? | The shortest one P with \|κ z P(z) − 1\| ≤ `tolerance` for all z from 1/κ to 1. NWQLib computes it. |
| How long is the circuit? | d grows with κ: for a tolerance of 0.5 it is 3 at κ = 2, 13 at 10, 73 at 55 and 159 at 121. |
| Can it be shorter? | Yes, with `kappa`. The polynomial then covers only the eigenvalues down to ‖A‖/`kappa`. Smaller ones get too small an inverse, so a solve needs more corrections. Often this still [saves uses in all](linear_systems.md#first-results). |
| When does a run fail? | When one of the extra qubits is not measured as 0. |
| How does the length of the solution come back? | From the network equations by least squares, as for HHL. |

`mode="analytic"` evaluates the polynomial at the eigenvalues. `mode="circuit"` simulates the circuit of NWQLib with Qiskit Aer, up to 14 qubits. Both give the same solutions up to a tenth of `tolerance`, which NWQLib allows for its rotation angles ([tests](../tests/test_qsvt.py)). `build_circuit(b)` returns the circuit and `resource_counts(b)` its gates. NWQLib builds no circuit that leaves eigenvalues out, so `kappa` needs the analytic mode.

## Limits

- **Simulated on a classical computer, without noise.** To run a circuit on a quantum computer, take it from `build_circuit` or use NWQLib itself.
- **Small networks.** The limit is 32 unknowns, or more with `max_qubits`. `SchurSolver` can eliminate the rest first.
- **A young library.** A minor release of NWQLib [may rename public names](https://github.com/pnnl/NWQLib/blob/main/docs/FRAMEWORK.md), so the extra stays below version 1.1.

## Reproduce

```bash
python -m pip install -e ".[test,nwqlib]"
python examples/qsvt_study.py --out benchmark-run   # about a minute
```

The archive was made with Python 3.13, NWQLib 1.0.6.post1, Qiskit 2.6.3, NumPy 2.5.5, SciPy 1.18.1 and PYPOWER 5.1.21.

## References

- G. H. Low and I. L. Chuang, "Hamiltonian simulation by qubitization," *Quantum* 3, 163 (2019). https://doi.org/10.22331/q-2019-07-12-163
- V. V. Shende, S. S. Bullock and I. L. Markov, "Synthesis of quantum-logic circuits," *IEEE Trans. Computer-Aided Design of Integrated Circuits and Systems*, vol. 25, no. 6, pp. 1000-1010, Jun. 2006. https://doi.org/10.1109/TCAD.2005.855930
- M. Zheng et al., "NWQLib," version 1.0.6.post1, Pacific Northwest National Laboratory, 2026. https://doi.org/10.5281/zenodo.23074265
- A. Gilyén, Y. Su, G. H. Low and N. Wiebe, "Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics," *Proc. 51st ACM Symposium on Theory of Computing (STOC)*, pp. 193-204, 2019. https://doi.org/10.1145/3313276.3316366
