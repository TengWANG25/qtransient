# Comparison with PSCAD/EMTDC

The same circuits were built in PSCAD/EMTDC 5.0.2 by script and in
qtransient, and their node voltages were compared sample by sample. After
t = 0 both programs take the same trapezoidal step
([Dommel, 1969](https://doi.org/10.1109/TPAS.1969.292459)). They differ
only in how the sample at t = 0 is formed. `simulate(..., start="pscad")`
forms it the way PSCAD did, and then reproduces PSCAD to under 1e-12 V on
every sample of all nine runs. Eight more runs check the three-phase
transformer and six the transmission line, see the guides to
[transformers](transformer.md#against-pscad) and
[lines](line.md#against-pscad). For [diode
rectifiers](rectifier.md#against-pscad), for a [grid-following
inverter](grid_following.md#against-pscad), for a [battery
storage](battery.md#against-pscad), for [induction
motors](induction_motor.md#against-pscad), for [synchronous
generators](synchronous_generator.md#against-pscad) and for a [grid-forming
inverter](grid_forming.md#against-pscad) both programs are compared with the
exact solution. For [data centers](data_center.md#against-pscad) PSCAD ran a
detailed model of other authors.

## Reproduce the study

The PSCAD results are included, so the comparison runs anywhere:

```bash
python examples/pscad/compare_with_pscad.py --quantum --out benchmark-run/pscad
```

Without `--out` it replaces the archived
[pscad_benchmark_summary.csv](../examples/pscad/pscad_benchmark_summary.csv)
and, with `--quantum`, [pscad_benchmark.png](../examples/pscad/pscad_benchmark.png).
It takes about 10 s.
To run PSCAD again, use a Windows PC with PSCAD 5 and its Python automation
library (`mhi.pscad`) and run `examples\pscad\run_pscad_benchmark.bat`. Close
all PSCAD windows first, because an open one can hold the license.
[run_pscad_benchmark.py](../examples/pscad/run_pscad_benchmark.py) builds the
circuits, runs EMTDC and saves each run as CSV in `examples/pscad/results`.
The archived files came from PSCAD 5.0.2 with mhi.pscad 2.9.7 and GFortran 8.1.
Each source is 1 V (peak, for AC) behind 1 Ω, and each run covers 20 ms.

## Results

Largest node-voltage difference to PSCAD with sparse LU:

| Case | Circuit | dt | `start="rest"` (default), after t = 0 (V) | `start="pscad"`, every sample (V) |
| --- | --- | --- | --- | --- |
| `line_ph0` | two-section line (5 mH, 20 µF per section, 50 Ω load), 60 Hz source closing at 0° | 20 µs | < 1e-12 | < 1e-12 |
| `line_ph30` | same, closing at 30° | 20 µs | 2.2e-02 | < 1e-12 |
| `line_ph60` | same, closing at 60° | 20 µs | 3.8e-02 | < 1e-12 |
| `line_ph90` | same, closing at its peak (90°) | 20 µs | 4.4e-02 | < 1e-12 |
| `line_ph135` | same, closing at 135° | 20 µs | 3.1e-02 | < 1e-12 |
| `line_ph225` | same, closing at 225° | 20 µs | 3.1e-02 | < 1e-12 |
| `line_ph90_dt50` | same, closing at 90° | 50 µs | 1.1e-01 | < 1e-12 |
| `line_dc` | the same line with a 1 V DC source | 20 µs | 5.5e-02 | < 1e-12 |
| `rlc_step` | 1 V DC source, 1 mH and 100 µF in series | 10 µs | 3.2e-02 | < 1e-12 |

On `line_ph0`, HHL with 5 clock qubits and 2 refinements (8 qubits) stays
within 9.5e-06 V of PSCAD, and VQLS (2 qubits) within 9.1e-06 V.

![qtransient against PSCAD: waveforms and error per 0.5 ms window](../examples/pscad/pscad_benchmark.png)

## How PSCAD forms the first sample

- With `start="rest"` (the default) every voltage and current is zero at
  t = 0, so a source that is on at t = 0 acts as if it switched on half a step
  later. The gap is largest right after switch-on and decays with the
  transient, for example to 2.6e-04 V in the last 5 ms of `line_ph90`.
- PSCAD's sample at t = 0 is the mean of two backward Euler half steps from
  rest. The first half step uses the source's value at t = 0. The second uses
  half of that value for the AC source and the full value for the DC source,
  as if the AC source were zero just before t = 0 and the DC source were
  already on. This held in all nine runs, at every phase angle and both time
  steps.
- `start="pscad"` forms the sample at t = 0 the same way. In qtransient,
  `sine` and a `step` that switches on at t ≥ 0 count as zero before t = 0, and
  `constant` counts as already on. A custom waveform can set a
  `value_before_start` attribute. With h = dt/2 the backward Euler
  conductances (h/L, C/h) equal the trapezoidal ones, so the two half steps
  reuse the prepared matrix and solver. A quantum solver runs two extra solves.
  Coupled windings use the same (dt/2) L⁻¹ block in both rules.

[test_emt_start.py](../tests/test_emt_start.py) checks this start against hand
calculations of the backward Euler steps, for an RC circuit and for a coupled
pair, and against all nine PSCAD runs.

PSCAD's start is not closer to the exact answer, so use it to compare with
PSCAD, not for accuracy. Its sample at t = 0 averages the states half a step
and a full step after switch-on, so its waveform runs roughly three quarters
of a step early, while the default start runs half a step late. The
[voltage error bound](accuracy.md) assumes a start at rest or in
[steady state](steady_start.md), so `simulate` rejects `accuracy` together with
`start="pscad"`.

Two backward Euler half steps at a discontinuity is the critical damping
adjustment of [Martí and Lin (1989)](https://doi.org/10.1109/59.193849). The
PSCAD manual says that EMTDC
[interpolates to place switching events](https://www.pscad.com/webhelp/EMTDC/Advanced_Features/interpolation_and_switching.htm)
between time steps and then returns to its time grid, and that it
[detects and removes the chatter](https://www.pscad.com/webhelp/EMTDC/Advanced_Features/chatter_detection_and_removal.htm)
of the trapezoidal rule. We did not find EMTDC's start-up rule in the manual,
so the rule above is what PSCAD 5.0.2 produced in these runs.
