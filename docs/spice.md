# Check the waveforms against ngspice

In the 48 V fault study at a 20 µs nominal step, adaptive HHL and sparse LU
differed by at most **1.30 µV** at the load. The LU waveform differed from
ngspice by as much as **1.560 V**. Reducing the step to 5 µs brought that
difference down to **0.407 V**. The solver tolerance controls only the error
introduced by the linear solves on a given grid. For the waveform itself,
check the time step as well.

## Reproduce the nine comparisons

Install qtransient from the source checkout and obtain the optional
[ngspice console executable](https://ngspice.sourceforge.io/download.html).
The [driver](../examples/validate_spice.py) looks for `ngspice` on Unix and
`ngspice_con` on Windows. You can also pass `--ngspice PATH`.

```sh
python -m pip install -e ".[test]"
python examples/validate_spice.py --out benchmark-run
python -m pytest tests/test_spice.py -q
```

The driver writes `line.cir`, `rlc.cir`, `fault.cir` and `spice.csv` to the
chosen directory. It runs each deck once in a fresh temporary folder. To
inspect a raw trace, change into the output directory and run
`ngspice -n -b fault.cir` with the appropriate executable. The columns of
`trace.txt` are time (s), load voltage (V) and inductor current (A). Each
deck uses the same output filename, so save a copy before running another.

The [tests](../tests/test_spice.py) check the stored results and reject
malformed, incomplete or undersampled traces. The live test needs the console
executable on `PATH`. It skips when the executable is unavailable.

## What the comparison measures

The [recorded study](../benchmarks/spice.csv) used ngspice 47 on 64-bit
Windows, Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1 and Qiskit 2.6.3.
Each column below reports the maximum absolute voltage difference in **mV**
over all samples, including event times and endpoints. The CSV also gives
current differences and the HHL voltage bound in SI units.

| Circuit | Step (µs) | LU vs ngspice | HHL vs ngspice | HHL vs LU |
| --- | ---: | ---: | ---: | ---: |
| Line | 20 | 22.2533 | 22.2420 | 0.03384 |
| Line | 10 | 10.9720 | 10.9855 | 0.10988 |
| Line | 5 | 5.4469 | 5.4802 | 0.13813 |
| Series RLC | 20 | 25.5973 | 25.6622 | 0.06501 |
| Series RLC | 10 | 12.7060 | 12.7729 | 0.11539 |
| Series RLC | 5 | 6.3295 | 6.3319 | 0.01076 |
| Fault | 20 | 1559.5543 | 1559.5537 | 0.00130 |
| Fault | 10 | 802.5789 | 802.5799 | 0.00228 |
| Fault | 5 | 406.6490 | 406.6488 | 0.00051 |

The HHL runs use the analytic map, six clock qubits, ideal readout, no
scaling and a 1 mV solver target. They allow up to six corrections per step
on the fixed networks and eight on the switched feeder. All nine met the
target. The experiments use classical simulation throughout.

## Independent circuits and numerical settings

The ngspice decks specify their own components and sources. They share no
qtransient nodal matrices, source samples or history updates. The observed
capacitor voltages and inductor currents start at zero. Current is positive
towards the load.

- **Line.** The two-section network runs for 20 ms from the peak of a 1 V,
  60 Hz sinusoid. Observe `n4` and `L1`.
- **Series RLC.** A 1 V step drives 1 Ω, 1 mH and 100 µF in series for 5 ms.
  Observe `n2` and `L`. Both fixed networks use qtransient's trapezoidal
  method with the [unshifted startup convention](validation.md).
- **Fault.** The [feeder](../examples/fault_clearing.py) has 1 Ω and 1 mH
  in series, with a 12 Ω load and 200 µF capacitor in parallel. Observe
  `out` and `L` for 20 ms. The [switched integrator](switching.md) uses
  backward Euler. It closes a 0.6 Ω shunt at 8.01 ms and disconnects it
  at 12.01 ms. Both changes take effect after the sample at the boundary.
  On the 20 µs grid this inserts two extra samples. In ngspice a 0–1 V
  control ramps over 2 ns at each edge, crossing 0.5 V at the scheduled
  time. Its switch uses 0.6 Ω on and 1 GΩ off. This leaves a small leakage
  current. Compare the continuous capacitor voltage and inductor current
  across these events, since the shunt current jumps.

The decks request trapezoidal integration, `reltol=1e-8`, `abstol=1e-12`,
`vntol=1e-10` and `uic` with zero initial energy. The fault deck also sets
`trtol=1` and `chgtol=1e-16`. The ngspice step is adaptive with a 0.25 µs
maximum. The driver supplies the known zero state if the output starts
after zero and linearly interpolates the two traces at the qtransient
times. It applies no time shift.

For deck syntax see the [ngspice 47 manual](https://ngspice.sourceforge.io/docs/ngspice-47-manual.pdf),
§§3.3.15–16 (switches), 4.1.2 and 4.1.4 (sources), 11.3.10 (transient
analysis and initial conditions) and 13.5.107 (table output).

## How the reference is checked

The driver checks the interpolated ngspice samples against the
[fixed-network state equations](validation.md) and the
[piecewise feeder solution](../examples/fault_clearing.py). The acceptance
limits are 1 µV and 0.1 µA for the fixed networks, and 1 mV and 0.1 mA
for the switched feeder to allow for switch timing and leakage. These are
regression limits for the three specified models. Across the three grids,
the largest discrepancies were 0.166 µV and 0.039 µA or less for the fixed
networks and 23.07 µV and 2.62 µA or less for the feeder.

The driver also checks that both solvers' voltage and current differences
from ngspice decrease when the step is halved. Agreement here concerns
these ideal lumped circuits. Physical measurements and device-level
switching behavior remain outside the comparison.
