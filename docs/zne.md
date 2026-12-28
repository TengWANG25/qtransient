# Does CX folding improve a calibrated voltage?

For this five-qubit RC experiment, adding zero-noise extrapolation (ZNE)
to readout correction reduced the mean absolute voltage error from
**80.72 to 35.92 mV** under full snapshot noise. It required **50% more
CX executions**. Under assignment noise alone, the error increased
from 15.46 to 27.53 mV. Folding is an experiment you can opt into.
It does not change any solver default.

The [protocol](zne_protocol.md) fixed the comparison before the new
samples were drawn. The target is the one-step voltage at node b after
100 µs, +2/3 V or −2/3 V. Each estimate uses 4,096 shots. The
[earlier readout study](mitigation.md) used other seeds and blocks.
Its 84.50 mV result comes from a different sample. This comparison
uses the same new routes and paired observations for all four methods.

## Accuracy and cost

Errors are mean absolute deviations from the signed discrete target,
in mV. Each column covers 240 observations from historical Lima and
Manila simulations. The CX column counts executions across 240 estimates
for either noise model, including every shot of each signal circuit.
The calibration circuits contain no CX gates.

| Method | Full noise | Assignment only | CX executions | Median ms per pair |
| --- | ---: | ---: | ---: | ---: |
| Raw signal | 115.89 | 37.87 | 14,417,920 | 46.67 |
| Readout correction | 80.72 | 15.46 | 7,208,960 | 39.05 |
| ZNE alone | 58.14 | 38.64 | 21,626,880 | 51.29 |
| Both corrections | 35.92 | 27.53 | 10,813,440 | 40.35 |

For full noise, adding ZNE to readout correction improved **223 of 240**
observations and worsened 17. Under assignment noise alone it improved
62, worsened 175 and tied in 3. All calibrations resolved.
[Integer counts and route data](../benchmarks/zne.csv) let you check
these comparisons without a simulator.

| Snapshot and input | Full noise, readout (mV) | Full noise, both (mV) |
| --- | ---: | ---: |
| Lima +1 A | 64.50 | 36.82 |
| Lima −1 A | 98.46 | 37.31 |
| Manila +1 A | 69.84 | 33.30 |
| Manila −1 A | 90.07 | 36.26 |

Within each snapshot, sign and compiler seed, compute the sample
standard deviation of the voltage over 20 repetitions. Averaging those
12 standard deviations gives 21.28 mV for readout correction and
41.09 mV for both under full noise. The combined estimator reduces
mean error here while increasing shot variability. With assignment
noise alone these spreads are 19.35 and 33.63 mV. There is then no
CX noise to cancel and the extrapolation amplifies fluctuations.
These spreads describe fixed routes. They are not confidence intervals
for a physical device.

## How to read one observation

The [folding helper](../src/qtransient/folding.py) applies local unitary
folding after routing, following [Giurgica-Tiron et al., section II-A](https://arxiv.org/pdf/2005.10921#page=2).
Each native CX becomes three identical CX gates on the same wires.
A pair of consecutive CX gates implements the identity ideally.
The driver checks the ideal state, keeps the same measurement wire
and performs no optimization after folding. The original circuits
have 13–17 CX gates and depths 36–50. Folded circuits have 39–51 CX
gates and depths 58–84.

We use two-point Richardson extrapolation as described by
[Temme, Bravyi and Gambetta, p. 2](https://arxiv.org/pdf/1612.02058#page=2).
For this study, a line through the voltage estimates at CX count factors
1 and 3 has intercept `(3 V1 − V3)/2`. If the leading bias is linear
in CX exposure, that term cancels. Tripling the CX count does not
triple all device noise. Single-qubit gates and readout stay unchanged.
Higher-order noise can remain even with unlimited shots.

For the first full-noise Lima row, the two reference preparations gave
993 and 29 zeros out of 1,024 each. At the lower and higher CX counts
there were 1,224 zeros in 1,536 shots and 390 in 512. In each case use
the same calibration fractions. In volts this gives

```text
V1 = (2 × 1024 × 1224/1536 − 993 − 29) / (993 − 29)
V3 = (2 × 1024 × 390/512   − 993 − 29) / (993 − 29)
(3 V1 − V3)/2 = 0.67012448
```

The corrected point estimates stay unclipped. If the calibration
contrast is unresolved the two corrected results are missing. Using the
same samples makes these comparisons paired. The readout intervals
cannot be reused for a weighted difference with a shared calibration.

## Reproduce or audit

To check the archived points, per-method CX cost and paired comparisons,
run the [standard-library checker](../examples/audit_zne.py) from the source root.

```sh
python -I -S examples/audit_zne.py benchmarks/zne.csv
```

For fresh simulations use a new Python 3.12 environment.

```sh
python -m pip install ".[test,hardware]"
python examples/zne_study.py --out benchmark-run/folding --timing
python -I -S examples/audit_zne.py benchmark-run/folding/zne.csv
python -m pytest -q tests/test_folding.py tests/test_audit_zne.py tests/test_zne_study.py
```

The [driver](../examples/zne_study.py) uses both historical snapshots,
compiler seeds 17, 42 and 97, and 20 seeded repetitions for each of the two
noise models. The signal counts in `base3`, `base4`, `base6` and `base8`
are cumulative prefixes of eight 512-shot blocks. The folded counts
`fold1` and `fold2` use two more blocks. Each reference uses two blocks.
The comparison uses 7,168 unique shots per signed observation, or
3,440,640 total.

The [separate timing sample](../benchmarks/zne_timing.csv) used Windows,
Python 3.12.10, Qiskit 2.6.3, Aer 0.18.4 and IBM Runtime 0.53.0 with
one Aer thread. Each full-noise batch runs both polarities (8,192 shots).
After a warm-up for each method, the order rotates for eight rounds on
each of the six route pairs. The table gives medians of 48 batches per
method. It includes circuit copies, sampler setup, local execution and
count checks. It excludes routing, folding and fitting. Background load
varied. These timings are descriptive and do not measure device costs.
No physical processor, external account or live job is involved.
