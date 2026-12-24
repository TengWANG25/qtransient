# Linear systems to test quantum solvers

Every time step of an EMT run and every iteration of a power flow solves a linear system A x = b. Here are 14 of these systems, with 2 to 299 unknowns. Each comes with the accuracy that the simulation needs. `qt.score` runs any solver on them, quantum or classical.

**No quantum solver here comes close to a classical one yet.** For the DC power flow of the IEEE 14-bus network, GMRES uses the matrix 11 times. The best quantum solver needs 2,000 uses, or 5 million with the measurements of the solution ([first results](#first-results)). Can you do better?

## Score your solver

```python
import numpy as np
import qtransient as qt

def my_solver(A, b):
    return b / np.diag(A)  # put your solver here

print(qt.score(my_solver))
```

```text
system      unknowns  solved  calls  imbalance      limit
emt-rlc            2     yes      1  2.6e-05 A  6.3e-05 A
emt-line           4     yes      7  1.8e-06 A  4.7e-06 A
emt-9bus          12     yes     29   0.0055 A   0.0077 A
dc-14bus          13     yes     35   0.086 MW     0.1 MW
ac-14bus          22     yes     33   0.097 MW     0.1 MW
emt-230kv         22     yes    283  9.2e-05 A  9.9e-05 A
dc-30bus          29     yes     68   0.099 MW     0.1 MW
ac-30bus          53     yes     91   0.099 MW     0.1 MW
dc-57bus          56     yes     83     0.1 MW     0.1 MW
emt-39bus         71      no   1000     0.93 A  0.00076 A
dc-118bus        117     yes    132   0.096 MW     0.1 MW
ac-118bus        181     yes      3   0.082 MW     0.1 MW
emt-118bus       188      no   1000    0.041 A   0.0012 A
dc-300bus        299      no   1000     2.4 MW     0.1 MW
11 of 14 systems solved
```

Your function gets a matrix and a vector and returns x. It can also return what this cost, as in the [next example](#a-solver-from-another-library).

| Question | Answer |
| --- | --- |
| When is a system solved? | When no entry of \|b − A x\| is above the limit. This is the imbalance of current or power at a node. |
| What if my solver is not accurate? | It is called again for the part of b that is left, up to 1000 times. |
| How many calls are fine? | Fewer than GMRES needs products with A, which is [1 to 125](#first-results). Each call also takes one product on the classical computer, to find out what is left. |
| Does the length of x matter? | No. A quantum state has length 1, so each step takes the length that leaves the smallest residual. The sign and a global phase do not matter either. |
| Which costs should I report? | `qubits`, `runs` and `uses`. `runs` counts all runs of a circuit, also those that fail. `uses` counts how often these runs use the gate that holds the matrix. |
| How are costs added? | `qubits` and `depth` count with their largest value. Everything else is added up over the calls. |
| May I change the matrix first? | Yes, for example scale it. Say what you compute on a classical computer. |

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
system    unknowns  solved  calls  imbalance      limit  qubits  runs    uses
emt-rlc          2     yes      1  1.2e-08 A  6.3e-05 A       4   391  23,092
emt-line         4     yes      4  7.9e-07 A  4.7e-06 A       5   156   4,850
emt-9bus        12     yes      4   0.0063 A   0.0077 A       7  15.9   1,380
dc-14bus        13     yes      3   0.031 MW     0.1 MW       7  15.3   5,478
4 of 4 systems solved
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

`qt.linear_systems()` returns all systems, `qt.linear_systems("dc-14bus")` this one and `qt.linear_systems(max_unknowns=32)` the small ones. Each has `A`, `b`, `limit` and `unit`. Without Python, take the [JSON files](../src/qtransient/data). They hold the entries of A by row and column, counted from 0, with b and the limit.

## Where the accuracy comes from

| Simulation | Limit | Why |
| --- | --- | --- |
| EMT | Every voltage stays within 0.1 % of the peak voltage of the sources, in every time step | The errors of one step carry over to the next ones. The limit holds even if all of them add up ([derivation](accuracy.md)). Random imbalances of this size gave errors at least 8 times smaller ([test](../tests/test_linear_systems.py)). |
| DC power flow | 0.1 MW at every bus | [PowerWorld](https://www.powerworld.com/WebHelp/Content/MainDocumentation_HTML/Power_Flow_Solution_Common_Options.htm) suggests a tolerance around 0.1 MVA |
| AC power flow | 0.1 MW or Mvar at every bus | The same, for the last step of Newton's method |

The large EMT networks need the most accurate solver. Newton's method needs the least accurate one, because it corrects its own errors.

In the EMT systems x is the change of the voltages since the last time step. A solver can always start from there. The time step is the one whose b has the median size. The EMT models of the networks have one phase, constant impedances as loads and transformer taps at 1. Their generators hold the voltages of the power flow, and in steady state the model gives the voltages of the power flow at all other buses to 1e-12 per unit ([test](../tests/test_linear_systems.py)).

## First results

![Uses of the matrix by GMRES and by the best quantum solver on 14 linear systems](../benchmarks/linear_systems.png)

The numbers are uses of the matrix until the system is solved. For [GMRES](https://doi.org/10.1137/0907058) these are products with A.

| System | GMRES | QSVT, exact | HHL, exact | QSVT, measured | HHL, measured | Calls of QSVT, measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `emt-rlc` | 1 | 1 | 5 | 4 | 20 | 2 |
| `emt-line` | 3 | 25 | 170 | 350 | 3,300 | 19 |
| `emt-9bus` | 11 | 1,200 | 3,000 | 58,000 | 370,000 | 240 |
| `dc-14bus` | 11 | 2,000 | 6,500 | 5.1e6 | 1.9e7 | 80 |
| `ac-14bus` | 14 | 1,100 | 6,900 | 1.5e6 | 1.6e7 | 130 |
| `emt-230kv` | 11 | 160,000 | 420,000 | 2.3e7 | 1.4e9 | 380 |
| `dc-30bus` | 19 | 23,000 | 260,000 | 2.4e8 | 1.5e9 | 180 |
| `ac-30bus` | 19 | 5,400 | 38,000 | 9.3e7 | 1.2e9 | 39 |
| `dc-57bus` | 33 | 44,000 | 120,000 | 1.6e9 | 8.1e9 | 120 |
| `emt-39bus` | 55 | 1.1e7 | 2.6e8 | 6.0e14 | 3.6e15 | 810 |
| `dc-118bus` | 52 | 140,000 | 1.5e6 | 5.8e10 | 4.1e11 | 420 |
| `ac-118bus` | 3 | 19 | 330 | 5,700 | 58,000 | 200 |
| `emt-118bus` | 78 | 510,000 | 7.0e6 | 2.8e11 | 5.2e12 | 780 |
| `dc-300bus` | 125 | 5.4e7 | 2.7e8 | 2.6e14 | 2.7e15 | 530 |

- **Exact or measured.** "Exact" reads the solution state without error and counts the runs until one succeeds. "Measured" estimates the state from a finite number of copies ([tomography](feedback.md#readout-and-the-refinement-loop)). It is the mean of 20 random runs.
- **QSVT beats HHL in every system.** HHL needs 2.6 to 23 times as many uses with the exact state and 3.8 to 62 times as many with measurements. HHL's numbers are [low estimates](qsvt.md#against-hhl).
- **Short circuits win.** The best polynomial of QSVT [leaves out the smallest eigenvalues](qsvt.md#how-it-works) in 10 of the 14 systems with the exact state and in 12 with measurements. A solution is then less accurate, but its circuit is much shorter.
- **With measurements QSVT is called too often.** In all 14 systems it needs more calls than GMRES needs products. So these settings do not even save products on the classical computer.
- **Settings.** The script tried up to 78 settings of QSVT and 30 of HHL per system, each with 2, 4, 8 and more copies. The quantum solvers got the matrix scaled by its diagonal. GMRES ran with and without this scaling, and the better one counts. The [results](../benchmarks/linear_systems.csv) list the best settings with their qubits, calls and runs.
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
python examples/score_solvers.py --out benchmark-run                 # about ten minutes
```

The archive was made with Python 3.13, NumPy 2.5.5, SciPy 1.18.1, NWQLib 1.0.6.post1 and PYPOWER 5.1.21.

## Related work

These collections also test quantum linear solvers. We found none that takes its systems from power system simulation, with the accuracy that it needs.

- [Lefterovici et al. (2025)](https://arxiv.org/abs/2503.21420) count the queries of HHL, QSVT and two other solvers on random matrices, linear programs and the Poisson equation. QSVT is the best there too.
- [Klug and Moll (2026)](https://doi.org/10.1088/2058-9565/ae9b3d) test HHL with random 8 × 8 matrices on simulators and on a quantum computer.
- [Zheng et al. (2024)](https://arxiv.org/abs/2404.19067) solve a four-bus AC power flow with HHL.
- For EMT programs CIGRE has [test networks](https://www.e-cigre.org/publications/detail/736-power-system-test-cases-for-emt-type-simulation-studies.html), among them versions of the 39-bus and 118-bus networks.
