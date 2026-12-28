# Paired gate folding protocol

## Question

Does adding two-point zero-noise extrapolation (ZNE) to the existing
[readout correction](mitigation.md) reduce mean absolute voltage error
under full snapshot noise at 4,096 shots per estimate? The readout
results are known. This plan precedes sampling the new comparisons.
No live device, adaptive tuning or selection of successful routes.

Use both polarities of the first 100 µs step at node b of the RC ramp.
Reference voltages are ±2/3 V. Keep the five-qubit circuit, two historical
snapshots (Lima and Manila), routing seeds 17, 42 and 97, 20 repetitions,
and full versus assignment-only noise. Draw fresh samples for every
method in this comparison using paired blocks. Keep the original CSV.
Use disjoint batch seeds starting at 30001.

## Methods

Use the same physical wires. After routing, replace each CX by three
copies, without optimizing again. Verify that both ideal circuits agree
and that the native CX count triples. Treat the factors 1 and 3 as
scales of CX count only. Keep the one-qubit gates, preparation and
measurement fixed. The extrapolated intercept is (3 V1 − V3)/2.
Split signal shots 3 to 1 in proportion to the absolute weights. Retain
out-of-range point estimates, unresolved calibrations and regressions.

| Method | Signal at 1× | Signal at 3× | Prepare 0 | Prepare 1 | CX executions / original CX |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 4,096 | 0 | 0 | 0 | 4,096 |
| Readout | 2,048 | 0 | 1,024 | 1,024 | 2,048 |
| ZNE | 3,072 | 1,024 | 0 | 0 | 6,144 |
| Combined | 1,536 | 512 | 1,024 | 1,024 | 3,072 |

Share prefixes of independent 512-shot blocks at each scale. Both
corrected strategies share the same calibration. Each observation uses
14 distinct blocks (7,168 shots). Apply the same calibration at both
scales before extrapolating. Never use the reference to infer voltage.

## Report

The primary endpoint is the change in mean absolute error in mV from
readout to combined under full noise, on matched resolved pairs. Report
both snapshots and polarities, assignment-only control, counts improved,
worse, tied and unresolved, and the standard deviation across repetitions
on each fixed route. The individual readout intervals do not transfer to
ZNE. Report circuit depths and shot-weighted CX executions. Measure
local Aer elapsed time separately with equally sized batches, rotated
strategy order and warm-up, excluding routing. Keep timings separate
from deterministic data. These costs cannot establish physical run time,
billing or quantum advantage.
