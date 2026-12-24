# Fixed-budget RC readout protocol

This is the design for a local follow-up to the [signed RC pilot](hardware.md).
It specifies the comparison before sampling the new runs. The earlier
snapshot results were already known. This is an internal study plan.

## Question and endpoint

Does a two-state calibration reduce the mean absolute voltage error at the
same shot budget? Use the first trapezoidal step of the 100 µs RC ramp,
node b, at +1 A and −1 A. The discrete targets are +2/3 V and −2/3 V.
Neither target is an input to the correction. The primary comparison uses
the full snapshot noise model. Repeat it with assignment errors alone as a
control. Keep the earlier benchmark and the original pilot files unchanged.

## Design

- Use local Aer density-matrix simulation on the bundled Lima and Manila
  snapshots. Route the five-qubit signal for each sign at optimization
  level 2, seeds 17, 42 and 97. Keep the same routes for both noise models.
- Use 20 repetitions per snapshot, noise model and compiler seed. Use
  distinct sampler seeds for each pair of polarities. For each sign, run
  six 1,024-shot blocks in the order below. Take both calibrations on the
  physical qubit measured by that signal. A physical X prepares the second
  reference, so preparation errors may affect the calibration.
- Each strategy uses 4,096 shots per sign. The paired comparison uses
  6,144 distinct shots per sign, 12,288 per pair. No physical jobs.

| Block | Input | Raw | Corrected |
| --- | --- | --- | --- |
| cal0 | Prepare 0 | | yes |
| shared_a | Signal | yes | yes |
| raw_a | Signal | yes | |
| raw_b | Signal | yes | |
| shared_b | Signal | yes | yes |
| cal1 | Prepare 1 | | yes |

## Analysis

Use the full 4,096 signal shots for the raw estimate. Also record the
uncorrected 2,048 shared shots. Fit the probability of measuring zero as a
linear function of the input probability of zero using the two calibration
fractions. Invert it on the shared observations. Keep out-of-range point
estimates. Report unresolved positive contrasts and empty physical
intervals explicitly. Use three exact binomial intervals with Bonferroni
allocation for each corrected interval. Treat these as individual intervals
for a stationary assignment model, without a claim of coverage of the
ideal voltage under gate noise.

Report mean absolute error over the equally weighted signed rows per model,
the split by snapshot and polarity, and how often the correction helps or
hurts. Report any inconclusive rows before comparing strategies and use
paired rows for error comparisons. Repetitions on a fixed snapshot measure
shot variability. The three compiler seeds can give identical routes.
This design cannot establish performance on a current device.
