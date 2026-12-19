# qtransient

How much can a small error in a linear solve change a voltage waveform? qtransient lets you compare sparse LU, simulated Harrow–Hassidim–Lloyd (HHL) and variational quantum linear solvers (VQLS) on the same circuit. It also provides DC and fast-decoupled AC power flow.

## Install

```bash
python -m pip install qtransient==0.3.0
```

Python 3.10 or later is required. The simulations run locally with NumPy, SciPy and Qiskit. Install `"qtransient[tutorial]==0.3.0"` for JupyterLab, interactive controls, Matplotlib and PYPOWER. Download the [example notebooks](https://github.com/TengWANG25/qtransient/tree/v0.3.0/notebooks) separately.

## Test a 1 mV voltage tolerance

```python
import qtransient as qt

c = qt.Circuit("Series RLC")
c.add_voltage_source("Vs", "src", "0", qt.step(1.0))
c.add_resistor("R", "src", "a", 1.0)
c.add_inductor("L", "a", "out", 1e-3)
c.add_capacitor("C", "out", "0", 100e-6)

ref = qt.simulate(c, 1e-5, 5e-3)
target = qt.VoltageTolerance("out", 1e-3, on_failure="raise")
run = qt.simulate(c, 1e-5, 5e-3, qt.HHLSolver(clock_qubits=6), accuracy=target)
print(run.accuracy.met)
print(round(1000 * run.max_error(ref, ["out"]), 3))
```

For this 500-step example the measured maximum capacitor-voltage difference from sparse LU is 0.115 mV. The [error bound](https://github.com/TengWANG25/qtransient/blob/v0.3.0/docs/accuracy.md) applies to one selected node on the same fixed time grid. It assumes exact arithmetic and excludes model and discretization errors.

## Research scope

The transient model uses fixed-topology, lumped linear circuits. The quantum solvers assume ideal readout. Adaptive correction uses classical work to compute a voltage gain. Logical call counts do not establish a runtime advantage. See the [benchmark data](https://github.com/TengWANG25/qtransient/blob/v0.3.0/benchmarks/emt_accuracy.csv), [examples and references](https://github.com/TengWANG25/qtransient/tree/v0.3.0#readme) and [citation metadata](https://github.com/TengWANG25/qtransient/blob/v0.3.0/CITATION.cff).
