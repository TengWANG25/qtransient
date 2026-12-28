# Is calibration worth half the shots?

For the two-node RC circuit in the [pilot](hardware.md), spending half the
shots on calibration reduced the mean absolute voltage error by **26.8%**
in the full device simulations. It helped in 228 of 240 comparisons and
increased error in 12. The largest remaining mean error was 112.8 mV
for the negative current on Lima. Both current directions matter.

All results here come from local simulation of two historical snapshots.
The reference is the one-step discrete voltage at node b after 100 µs,
±2/3 V. The continuous solution has a different [integration error](readout_spice.md).
This study tests one signed readout. It does not propagate noisy measurements
through later steps.

The [gate folding follow-up](zne.md) compares this correction with two-point zero-noise extrapolation at the same shot budget.

## Results

The [protocol](mitigation_protocol.md) fixes the shot allocation and
comparison. Each row below pools three routing seeds and 20 repetitions
for each included snapshot and polarity. Full noise includes the snapshot
gate and relaxation errors. The control keeps only the assignment channel.
Errors are mean absolute differences from the signed target in millivolts.

| Simulated noise | Raw | Corrected | Improved | Worse | Target in corrected interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 115.44 | 84.50 | 228 | 12 | 98/240 |
| Assignment only | 37.63 | 16.51 | 205 | 35 | 240/240 |

| Snapshot and current | Full raw | Full corrected | Assignment raw | Assignment corrected |
| --- | ---: | ---: | ---: | ---: |
| Lima +1 A | 106.03 | 67.35 | 46.86 | 18.70 |
| Lima −1 A | 145.26 | 112.82 | 47.50 | 16.04 |
| Manila +1 A | 97.80 | 72.34 | 26.49 | 16.12 |
| Manila −1 A | 112.65 | 85.50 | 29.67 | 15.17 |

All 480 [signed observations](../benchmarks/mitigation.csv) had resolved
calibrations and nonempty intervals. Neither model produced ties in absolute
error. Before correction, the shared 2,048 signal shots alone gave 116.99 mV
under full noise and 37.11 mV under assignment noise alone.

The raw strategy uses 4,096 signal shots. The corrected strategy uses 2,048
of those same shots and 1,024 shots on each of two reference states.
A comparison therefore consumes 6,144 distinct shots per sign. Across both
models the study consumed 2,949,120 simulated shots. The estimates within
each pair are correlated. Equal shot counts do not imply equal run time.

## Calculation and uncertainty

The [one-bit estimator](../src/qtransient/mitigation.py) uses the assignment
matrix approach described by [Bravyi et al., pp. 1–2](https://arxiv.org/pdf/2006.14044#page=1).
The following equations specialize that idea to this voltage measurement.
Let `a` and `b` denote the probabilities of recording zero after preparing
zero and one respectively. If `p` is the signal probability of zero before
measurement, the observed zero probability is `q = b + (a − b)p`.
Replace each of `a`, `b` and `q` by its observed fraction and solve for `p`.
The voltage estimate is `scale × (2p − 1)`. It never uses the target voltage.

For example, the first archived row has 818 and 816 shared signal zeros,
1,004 zeros after preparing zero and 36 after preparing one.

```python
from qtransient.mitigation import mitigate_readout

result = mitigate_readout(818 + 816, 2048, zero_given_zero=1004,
                          zero_given_one=36, calibration_shots=1024, scale=1.0)
print(result.value, result.ci95)
```

The estimate is +0.61364 V with interval [+0.54458, +0.68504] V. The
4,096-shot raw estimate was +0.58838 V. Only NumPy and SciPy are needed
for the estimator.

For one estimate, form three two-sided [Clopper–Pearson intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html)
using tail probability 0.05/6 at each end. The [Bonferroni inequality,
NIST section 7.4.7.3](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm)
bounds the chance that any of the three intervals misses its parameter by
5% under the binomial model. With L and U indicating lower and upper
limits, a positive contrast is resolved when `a_L > b_U`. For a physical
probability `p`, the assignment model can then reproduce the observed
interval if and only if

```text
max(0, (q_L − b_U)/(a_U − b_U)) ≤ p ≤ min(1, (q_U − b_L)/(a_L − b_L)).
```

An unresolved contrast gives no corrected point or interval. An empty
intersection gives no interval. A resolved point estimate is left
unclipped, even outside the physical range. Count unresolved cases as
uninformative when interpreting the confidence guarantee. It does not
apply after selecting only resolved cases.

These individual intervals assume a stable channel, independent identical
shots within each circuit and accurate reference preparations. They include
calibration sampling uncertainty. They cannot account for gate errors,
an imperfect X reference, drift or time discretization. In particular,
98/240 is a comparison with the ideal target. It cannot establish interval
coverage under full noise. The assignment matrices in these two Aer
models were symmetric. Unit tests also cover asymmetric examples.
Repeating compiler seeds can yield the same route, and the snapshots do
not constitute a sample of current processors.

## Replication

To audit the archived points with Python 3.10 or newer, run this command
from the source root. It needs no installed packages or network connection.

```bash
python -I -S examples/audit_mitigation.py benchmarks/mitigation.csv
```

The [checker](../examples/audit_mitigation.py) reconstructs the estimates
from integer counts using rational arithmetic. It checks pair completeness,
fixed measured wires, sample seed reuse, interval consistency and shot
totals. It checks the shape of the intervals only. The [tests](../tests/test_mitigation_study.py)
recompute all interval endpoints.

To repeat the simulations in a new Python 3.12 environment, use the
[driver](../examples/mitigation_study.py) from the same revision.

```bash
python -m pip install ".[test,hardware]"
python examples/mitigation_study.py --out benchmark-run/repeat
python -I -S examples/audit_mitigation.py benchmark-run/repeat/mitigation.csv
python -m pytest -q tests/test_mitigation.py tests/test_calibration.py tests/test_mitigation_study.py tests/test_audit_mitigation.py
```

The archive used Python 3.12.10, Qiskit 2.6.3, Aer 0.18.4 and IBM Runtime
0.53.0 on Windows. See [IBM's snapshot description](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider).
New versions can change routing, noise and sampled counts. Retain the
revision, operating system, package versions, both CSVs, reports, any
failures and differences in measured wire or route depth. Report results
for both models, including regressions. A repeat on the original machine
is a consistency check. Independent external reproduction is still open.

## Rehearsing a future device comparison

Use a trusted pilot archive from your own [local rehearsal](hardware.md#rehearse-a-physical-trial-locally).
Start with two new directories. If the first already exists, use only the
second command with your existing pilot path.

```bash
python examples/rehearse_hardware.py --out benchmark-run/pilot
python examples/plan_mitigation.py benchmark-run/pilot --out benchmark-run/paired --rehearse
```

The [planner](../examples/plan_mitigation.py) reads only the pilot plan
and QPY circuits. It writes a separate 12-circuit archive, metadata and a
digest. The optional rehearsal reloads that archive and uses a single local
Aer batch with 1,024 shots per block. It never reuses pilot outcomes.
`simulated.json` contains fresh block counts and estimates.

For an existing trusted provider plan, omit `--rehearse`. The resulting
files are an unverified proposal. This tool has no submission command.
The old two-circuit submission workflow cannot run the new archive.
Check native X and measurement support on each selected qubit, keep the
calibration wires fixed and review account access, provider options, time,
cost and authorization separately. A comparison needs **12,288 shots per
pair**, exceeding the original 8,192-shot pilot. No authorization carries
over. Retain the actual layout, run order, timestamps, counts, calibration
and failures for any later approved trial. Keep private files out of Git.
