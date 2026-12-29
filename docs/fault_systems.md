# Replay a 230 kV line fault

What changes for a solver when a line faults and its breakers open? `qt.fault_systems()` records the systems a sparse LU solver actually received at three instants. The [14 fixed systems](linear_systems.md) remain available separately. Use the development checkout for this example.

```python
import qtransient as qt

steps = qt.fault_systems(fault_ohm=1.0)
print(qt.score("lu", steps, max_calls=1))
during = steps[1]
print(during.nodes, during.imbalance(during.reference_v - during.previous_v))
```

## What the snapshots mean

The [model](../src/qtransient/fault_systems.py) represents one phase of two parallel 100 km lines. A 60 Hz source, 230 kV line-to-line RMS, feeds a resistive load rated 150 MW three-phase. The source has 3.8 Ω resistance and 100 mH inductance. Each 50 km section has 64.725 mH series inductance, 222.5 nF to ground at either end and two 1.25 Ω series resistors on opposite sides of its terminal shunt. The outer resistor acts as the closed switch. The two half-line shunts add at the midpoint.

Start from zero stored energy. Use backward Euler for 120 ms with a 10 µs step. Immediately **after** the 40 ms sample, ground line A at its midpoint through 1 Ω or 10 Ω. Immediately after 78.5 ms, disconnect the fault and open both ends of line A. Line B stays connected. These are prescribed switching times. There is no protection logic or arc model.

| Sample | Time | Steps in phase | Network |
| --- | ---: | ---: | --- |
| Last pre-fault | 40.00 ms | 4,000 | Both lines connected |
| First fault-on | 40.01 ms | 3,850 | Shunt on line A |
| First post-fault | 78.51 ms | 4,150 | Line A isolated |

In node order, `A @ reference_v = rhs_a` is the original step. The benchmark asks for a voltage correction relative to the previous LU voltage. Its right-hand side is `b = rhs_a - A @ previous_v`. Add your solution to `previous_v` to get the next voltage. Keep the previous vector from the simulation even when the topology changes.

The maximum absolute current imbalance must be at most 69.30 µA for 1 Ω or 69.23 µA for 10 Ω (rounded). Each limit is 0.1% of phase peak voltage divided by the largest [switched voltage gain](switched_accuracy.md) across nodes and the full schedule. The guarantee requires this limit at **every** step. Scoring three corrections with LU history cannot certify a full quantum trajectory. The two pre-fault systems share both matrix and right-hand side. Only the full-horizon bound depends on the later fault.

## Fixed settings and observed results

The [study](../examples/score_faults.py) uses the diagonal scaling and measurement code from [score_solvers.py](../examples/score_solvers.py). It holds the HHL clock at 14 qubits (19 total) and the QSVT tolerance at 0.01 (7 total). Both use simulated solution states. For each 13-variable system, GMRES takes the lower converged count for plain and diagonally scaled directions. The first policy caps solver calls at half this count, rounded down. A sensitivity check gives every snapshot six calls. The cap concerns proposals only. The scorer also verifies residuals on a classical computer.

| Fault | Sample | GMRES | First cap | HHL | QSVT | HHL, six calls | QSVT, six calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 Ω | Pre-fault | 7 | 3 | 0 | 0 | 30 | 30 |
| 1 Ω | Fault-on | 10 | 5 | 27 | 30 | 30 | 30 |
| 1 Ω | Post-fault | 10 | 5 | 0 | 14 | 25 | 30 |
| 10 Ω | Pre-fault | 7 | 3 | 0 | 0 | 30 | 30 |
| 10 Ω | Fault-on | 10 | 5 | 30 | 30 | 30 | 30 |
| 10 Ω | Post-fault | 12 | 6 | 17 | 28 | 17 | 28 |

The last four columns count successes in 30 simulated trials with **262,144 successful state copies per call**. Half go to magnitudes and half to signs under the [tomography model](../src/qtransient/linsolve/readout.py). Seeds 30 through 59 repeat across settings. Counts describe these trials, with common inputs and seeds. They are not independent samples of grid events.

- Under the first cap, ideal state access solved all six systems for each method. At 4,096 copies per call neither method solved any of its 180 trials. At 262,144 copies HHL solved 74/180 and QSVT 102/180.
- The six-call check at 262,144 copies raised the counts to 162/180 and 178/180. Both methods then solved every pre-fault trial. A comparison with different caps can make that phase look intrinsically harder.
- Cost includes unsuccessful trials. At 1 Ω during the fault with six calls allowed, both methods solved 30/30. Mean modeled matrix uses were about 2.05 × 10¹⁵ for HHL and 5.95 × 10¹³ for QSVT. Expected circuit attempts include postselection. Classical matrix products and quantum matrix uses have different costs. These figures exclude state preparation, circuit compilation and execution time.

See the [48 groups](../benchmarks/fault_solvers.csv), including current imbalance and cost. Blank copies denotes ideal state access, charged one successful copy per call. The study uses a noiseless analytic map and multinomial sampling. It measures neither gate noise nor processor performance. Settings are illustrative, with no claim of optimality.

## Reproduce the study

Use a fresh Python 3.12 environment in the source checkout. The reference used Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1 and NWQLib 1.0.6.post1. No account or service is needed.

```sh
python -m pip install ".[nwqlib]" pytest
python -m pytest -q tests/test_fault_systems.py tests/test_psse_report.py
python examples/psse/import_report.py examples/two_area.raw examples/two_area.dyr --check-start --out benchmark-run/import.json
python examples/score_faults.py --out benchmark-run
python examples/audit_faults.py benchmark-run
```

To run HHL alone, install `.` and `pytest`, then append `--hhl-only` to **both** fault commands. No NWQLib or Qiskit is needed for that path. The [two-area import](psse.md#check-an-import-before-a-disturbance) is a separate check. Its files do not supply the corridor model.

1. The [dense reference test](../tests/test_fault_systems.py) assembles the network independently, advances the capacitor voltages and inductor currents from rest and checks the recorded samples to 1 µV and 0.1 µA. The import should return `review` with four time constant adjustments. Record the voltage drift.
2. Keep `fault_systems.json`, `fault_trials.csv` and `fault_solvers.csv` together. The [NumPy audit](../examples/audit_faults.py) checks the equations, voltage corrections, limits, seeds, outcomes and aggregation. Expect 6 systems, 48 groups and 1,092 trial rows including 12 ideal rows, or 24 groups and 546 rows for HHL alone. The audit does not independently establish resource costs or require matching a particular random success count.
3. Compare the full summary with the archived CSV. Preserve differences in success counts, residuals and costs, including failures. Random streams and floating-point behavior can vary with dependencies. Report the source commit, versions, commands, discrepancies and any changes to the setup. If using a separate simulator, document the event convention, initial state and integration rule. [Sharing results](replication.md#share-a-result-voluntarily) is optional.
