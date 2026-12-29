# Linear systems to test quantum solvers

Every time step of an EMT run and every iteration of a power flow solves a linear system A x = b. Here are 14 of these systems, with 2 to 299 unknowns. Each comes with the accuracy that the simulation needs. `qt.score` runs any solver on them, quantum or classical.

**No quantum solver here comes close to a classical one yet.** For the DC power flow of the IEEE 14-bus network, the classical solver GMRES needs 11 products with the matrix. With at most five calls, the best quantum solver uses the matrix 715 times, or 21 million times with the measurements of the solution ([first results](#first-results)). Can you do better?

For matrices on both sides of a switching event, try the [230 kV fault benchmark](fault_systems.md). It records the current vectors and voltages needed to replay each step.

## Score your solver

```python
import numpy as np
import qtransient as qt

def my_solver(A, b):
    return b / np.diag(A)  # put your solver here

print(qt.score(my_solver))
```

```text
system      unknowns  solved  calls  GMRES  imbalance      limit
emt-rlc            2     yes      1      1  2.6e-05 A  6.3e-05 A
emt-line           4     yes      3      3  4.5e-10 A  4.7e-06 A
emt-9bus          12     yes     12     11  1.3e-13 A   0.0077 A
dc-14bus          13     yes     11     11    0.08 MW     0.1 MW
ac-14bus          22     yes     15     14   0.095 MW     0.1 MW
emt-230kv         22     yes     12     11  8.3e-06 A  9.9e-05 A
dc-30bus          29     yes     19     19   0.074 MW     0.1 MW
ac-30bus          53     yes     20     19   0.079 MW     0.1 MW
dc-57bus          56     yes     33     33   0.081 MW     0.1 MW
emt-39bus         71     yes     55     55  0.00031 A  0.00076 A
dc-118bus        117     yes     52     52   0.069 MW     0.1 MW
ac-118bus        181     yes      3      3   0.068 MW     0.1 MW
emt-118bus       188     yes     78     78   0.0011 A   0.0012 A
dc-300bus        299     yes    123    123   0.097 MW     0.1 MW
14 of 14 systems solved, 0 with fewer calls than GMRES needs products
```

This division is no quantum solver. The score turns it into GMRES with diagonal scaling, so it shows what a classical computer does alone.

Your function gets a matrix and a vector and returns x. It can also return what this cost, as in the [next example](#a-solver-from-another-library).

| Question | Answer |
| --- | --- |
| When is a system solved? | When no entry of \|b − A x\| is above the limit. This is the imbalance of current or power at a node. |
| What if my solver is not accurate? | It is called again for the part of b that is left. The score combines all answers so that the smallest residual is left, as [flexible GMRES](https://doi.org/10.1137/0914028) does. |
| When can my solver help? | `Score.useful` compares calls alone against the GMRES product count. Each call multiplies the proposed direction by A. Each accepted update also multiplies the new solution by A to verify the residual. Fewer calls alone do not establish a saving. |
| Does the length of x matter? | No. A quantum state has length 1. The sign and a global phase do not matter either. |
| Which costs should I report? | `qubits`, `runs` and `uses`. `runs` counts all runs of a circuit, also those that fail. `uses` counts how often these runs use the gate that holds the matrix. |
| How are costs added? | `qubits` and `depth` count with their largest value. Everything else is added up over the calls. |
| May I change the matrix first? | Yes, for example scale it. Say what you compute on a classical computer. |

Use nonempty string cost names and finite, nonnegative real numbers. The fields `system`, `unknowns`, `solved`, `calls`, `gmres`, `imbalance`, `limit`, `unit` and `note` belong to the scorer. It rejects these names even with different capitalization or surrounding spaces. A solver error leaves the row unsolved and records the reason. If every system raises an error, the scorer raises the first one. `max_calls` must be a positive integer.

The solvers of this package work too, for example `qt.score(qt.QSVTSolver(0.5))`. They read x out without error. A [FeedbackSolver](feedback.md) around them includes the measurements. The three `ac` systems are not symmetric, so there `HHLSolver`, `SignedHHLSolver` and `QSVTSolver` need `qt.DilationSolver` around them.

## A solver from another library

This one comes straight from [NWQLib](https://github.com/pnnl/NWQLib), which simulates its circuits with Qiskit Aer. It needs the [`nwqlib` extra](qsvt.md#install).

```python
import qtransient as qt
from nwqlib import LinearSystem, plan, solve
from nwqlib.algorithms.qls import QLS

def nwqlib_solver(A, b):
    made = plan(LinearSystem(A=A, b=b), method=QLS(epsilon_inv=0.1), seed=1)
    result = solve(made)
    runs = 1 / result.algorithm_success_mass
    cost = {"qubits": made.reconstruction.width, "runs": runs, "uses": runs * made.reconstruction.degree}
    return result.x, cost

print(qt.score(nwqlib_solver, qt.linear_systems(max_unknowns=13)))
```

```text
system    unknowns  solved  calls  GMRES  imbalance      limit  qubits  runs    uses
emt-rlc          2     yes      1      1  1.2e-08 A  6.3e-05 A       4   391  23,092
emt-line         4     yes      2      3  6.6e-08 A  4.7e-06 A       5  78.3   2,427
emt-9bus        12     yes      4     11   0.0009 A   0.0077 A       7  13.3   1,160
dc-14bus        13     yes      3     11  0.0068 MW     0.1 MW       7  18.8   6,725
4 of 4 systems solved, 3 with fewer calls than GMRES needs products
```

Scaling the matrix by its diagonal first helps. On `emt-rlc` one use is then enough ([first results](#first-results)).

## The systems

| System | What it is | Unknowns | κ | Accuracy | Solves |
| --- | --- | ---: | ---: | ---: | ---: |
| `emt-rlc` | Series RLC circuit, 10 µs step | 2 | 20 | 6.1e-4 | 500 |
| `emt-line` | Line in two sections, 10 µs step | 4 | 10 | 2.8e-4 | 2,000 |
| `emt-9bus` | 9-bus network, 50 µs step | 12 | 29 | 3.8e-5 | 2,000 |
| `dc-14bus` | IEEE 14-bus network, DC power flow | 13 | 120 | 8.7e-4 | 1 |
| `ac-14bus` | IEEE 14-bus network, last Newton step | 22 | 120 | 6.2e-3 | 2 |
| `emt-230kv` | 230 kV line in ten sections, 10 µs step | 22 | 860 | 4.9e-7 | 5,000 |
| `dc-30bus` | 30-bus network, DC power flow | 29 | 490 | 1.2e-3 | 1 |
| `ac-30bus` | 30-bus network, last Newton step | 53 | 500 | 3.3e-2 | 2 |
| `dc-57bus` | IEEE 57-bus network, DC power flow | 56 | 800 | 2.8e-4 | 1 |
| `emt-39bus` | New England 39-bus network, 50 µs step | 71 | 61,000 | 7.6e-7 | 2,000 |
| `dc-118bus` | IEEE 118-bus network, DC power flow | 117 | 2,900 | 8.3e-5 | 1 |
| `ac-118bus` | IEEE 118-bus network, last Newton step | 181 | 3,200 | 6.0e-2 | 3 |
| `emt-118bus` | IEEE 118-bus network, 50 µs step | 188 | 8,200 | 8.9e-8 | 2,000 |
| `dc-300bus` | IEEE 300-bus network, DC power flow | 299 | 110,000 | 2.0e-5 | 1 |

κ is the condition number. "Accuracy" is a relative residual ‖b − A x‖ / ‖b‖ that is always enough. "Solves" counts the systems of this kind in the whole simulation. The networks are [MATPOWER](https://doi.org/10.1109/TPWRS.2010.2051168) cases from PYPOWER, whose files name the original sources.

`qt.linear_systems()` returns all systems, `qt.linear_systems("dc-14bus")` this one and `qt.linear_systems(max_unknowns=32)` the small ones. Each has `A`, `b`, `limit`, `unit` and `gmres`, the number of products that GMRES needs. Without Python, take the [JSON files](../src/qtransient/data). They hold the same data, with the entries of A by row and column, counted from 0.

## Where the accuracy comes from

| Simulation | Limit | Why |
| --- | --- | --- |
| EMT | Every voltage stays within 0.1 % of the peak voltage of the sources, in every time step | The errors of one step carry over to the next ones. The limit holds even if all of them add up ([derivation](accuracy.md)). Random imbalances of this size gave errors at least 8 times smaller ([test](../tests/test_linear_systems.py)). |
| DC power flow | 0.1 MW at every bus | [PowerWorld](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Power_Flow_Solution_Common_Options.htm) suggests a tolerance around 0.1 MVA |
| AC power flow | 0.1 MW or Mvar at every bus | The same, for the last step of Newton's method |

The large EMT networks need the most accurate solver. Newton's method needs the least accurate one, because it corrects its own errors.

In the EMT systems x is the change of the voltages since the last time step. A solver can always start from there. The time step is the one whose b has the median size. The EMT models of the networks have one phase, constant impedances as loads and transformer taps at 1. Their generators hold the voltages of the power flow, and in steady state the model gives the voltages of the power flow at all other buses to 1e-12 per unit ([test](../tests/test_linear_systems.py)).

## First results

The table compares products with A for [GMRES](https://doi.org/10.1137/0907058) and uses of the gate that holds A for the quantum solvers. The quantum solver may make at most half as many calls as GMRES needs products, rounded down with a minimum of one call.

![Products with the matrix in GMRES and uses of the matrix by the best quantum solver on 14 linear systems](../benchmarks/linear_systems.png)

| System | GMRES | QSVT, exact | HHL, exact | QSVT, measured | HHL, measured |
| --- | ---: | ---: | ---: | ---: | ---: |
| `emt-rlc` | 1 | 1 | 5 | 1.9e6 | 5.2e6 |
| `emt-line` | 3 | 40 | 6,200 | 2.7e9 | 8.3e11 |
| `emt-9bus` | 11 | 620 | 1,400 | 6.8e7 | 3.7e8 |
| `dc-14bus` | 11 | 720 | 3,500 | 2.1e7 | 4.1e8 |
| `ac-14bus` | 14 | 650 | 6,900 | 6.6e6 | 6.1e7 |
| `emt-230kv` | 11 | 200,000 | 1.5e6 | 1.3e14 | 4.4e14 |
| `dc-30bus` | 19 | 1,100 | 24,000 | 7.7e7 | 2.5e9 |
| `ac-30bus` | 19 | 2,800 | 38,000 | 6.7e7 | 1.3e9 |
| `dc-57bus` | 33 | 3,500 | 47,000 | 3.3e8 | 4.5e9 |
| `emt-39bus` | 55 | 650,000 | 4.8e7 | 2.2e13 | 1.8e15 |
| `dc-118bus` | 52 | 8,400 | 120,000 | 3.5e9 | 1.6e11 |
| `ac-118bus` | 3 | 52 | 330 | 3.7e7 | 8.7e7 |
| `emt-118bus` | 78 | 57,000 | 1.1e6 | 1.5e11 | 2.7e12 |
| `dc-300bus` | 123 | 14,000 | 110,000 | 7.7e11 | 2.2e13 |

GMRES needs only one product for `emt-rlc`, so nothing can be saved there. One call was allowed.

- **Exact or measured.** "Exact" reads the solution state without error and counts the runs until one succeeds. "Measured" estimates the state from a finite number of copies ([tomography](feedback.md#readout-and-the-refinement-loop)). The number is the mean of 30 random runs, which all had to solve the system.
- **Reading out the solution costs most.** With measurements QSVT needs 10,000 to 640 million times as many uses.
- **QSVT beats HHL in every system.** HHL needs 2.2 to 150 times as many uses with the exact state and 2.4 to 310 times as many with measurements. HHL's numbers are [low estimates](qsvt.md#against-hhl).
- **Short circuits win.** The best polynomial of QSVT [leaves out the smallest eigenvalues](qsvt.md#how-it-works) in 12 of the 14 systems with the exact state and in 11 with measurements. More calls make up for it.
- **Settings.** The script tried up to 104 settings of QSVT and 30 of HHL per system, each with 2, 4, 8 and more copies. The quantum solvers got the matrix scaled by its diagonal. The [results](../benchmarks/linear_systems.csv) list the best settings with their qubits, calls and runs.
- **Sparse LU.** The default solver of qtransient solves every system in one call.

## Share your result

Paste your score into a [benchmark result](https://github.com/TengWANG25/qtransient/issues/new?template=benchmark.yml). It does not have to beat these numbers.

## Limits

- **Simulated without noise.** None of these results comes from a quantum computer.
- **Uses of the matrix only.** They leave out the time and the gates that load b, which is new in every call.
- **Whole solution.** The next time step or iteration needs all voltages, so x has to be read out in full. If one number is enough, see [one line flow](one_line_flow.md).
- **One system per simulation.** Another time step can be easier or harder.

## Reproduce

```bash
python -m pip install -e ".[dev,nwqlib]"
python examples/make_linear_systems.py --out benchmark-run/systems   # half a minute
python examples/score_solvers.py --out benchmark-run                 # about five minutes
```

The archive was made with Python 3.13, NumPy 2.5.5, SciPy 1.18.1, NWQLib 1.0.6.post1 and PYPOWER 5.1.21.

## Related work

These collections also test quantum linear solvers. We found none that takes its systems from power system simulation, with the accuracy that it needs.

- [Lefterovici et al. (2025)](https://arxiv.org/abs/2503.21420) count the queries of HHL, QSVT and two other solvers on random matrices, linear programs and the Poisson equation. QSVT is the best there too.
- [Klug and Moll (2026)](https://doi.org/10.1088/2058-9565/ae9b3d) test HHL with random 8 × 8 matrices on simulators and on a quantum computer.
- [Zheng et al. (2024)](https://arxiv.org/abs/2404.19067) solve a four-bus AC power flow with HHL.
- For EMT programs CIGRE has [test networks](https://www.e-cigre.org/publications/detail/736-power-system-test-cases-for-emt-type-simulation-studies.html), among them versions of the 39-bus and 118-bus networks.
