# Read and write PSS/E files

`powerflow.load_psse_raw` reads a PSS/E RAW file as a power flow case, and `powerflow.write_psse_raw` writes a case as one. A case from a file can also become a [circuit with three phases](case_to_circuit.md) for an EMT run.

## Read a PSS/E file

```python
import qtransient as qt
from qtransient import powerflow as pf

case = pf.load_psse_raw("grid.raw")
flow = pf.newton_power_flow(case)
print(case, flow.converged)

net = pf.to_circuit(case, flow=flow)
run = qt.simulate(net, dt=50e-6, t_end=0.1, start="steady")
```

Version 1.0.0rc7 on PyPI does not have the reader yet, so install the [development version](case_to_circuit.md).

The reader knows the revisions 30 and 32 to 35. Save a file of another revision as revision 33 in PSS/E. Buses keep their numbers. The voltages in the file become those of the case, so a power flow starts from the solution of PSS/E. The case also gets the rated frequency and the impedances ZSORCE of the generators, which `to_circuit` uses.

| In the file | In the case |
| --- | --- |
| Load | Constant power. A part with constant current counts with its power at the voltage in the file, and a part with constant admittance as a shunt. Generation on the feeder of the load is subtracted |
| Fixed shunt, switched shunt | Shunt. A switched shunt has its initial susceptance BINIT |
| Generator | Holds its set-point VS. If it is at a reactive limit or regulates another bus, it holds the voltage in the file |
| Line | Branch. The shunts at its ends belong to the buses |
| Transformer with two windings | Branch with the ratio t₁/t₂ and the impedance t₂² z, for all codes CW, CZ and CM. An impedance correction table changes z |
| Transformer with three windings | Three branches that meet at a new bus, whose number is above all others |
| Magnetizing admittance | Shunt at the bus of winding 1 |
| Switching device | Branch with its reactance, or 1e-4 per unit if it has none |

A case has no place for DC lines, FACTS devices, GNE devices and induction machines. If some are in service, the reader stops with an error that names them. `leave_out=["two-terminal DC lines"]` reads the file without them, and the error message shows the list for your file. Then add their power to the loads of the case. Correction tables of transformers with three windings are not applied either.

### Checks

PSS/E stores its solution in the file. So the voltages in the file and a new solution of the case have to agree. The last column compares the first sample of a run with this solution, at a 50 µs step.

| File | Revision | Buses | Solution against the file | Start of the run |
| --- | --- | --- | --- | --- |
| [IEEE 118-bus](https://github.com/powsybl/powsybl-core/tree/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/psse/psse-converter/src/test/resources) | 33 | 118 | 6e-6 per unit, 0.008 degrees | 6e-5 per unit, 0.003 degrees |
| [NPCC](https://github.com/CURENT/andes/tree/84700fe666d6dc085abfc028bd607d17d9b18c27/andes/cases/npcc) | 32 | 140 | 7e-6 per unit, 0.0008 degrees | 6e-5 per unit, 0.004 degrees |
| [WECC](https://github.com/CURENT/andes/tree/84700fe666d6dc085abfc028bd607d17d9b18c27/andes/cases/wecc) | 32 | 179 | 7e-6 per unit, 0.0009 degrees | 9e-5 per unit, 0.012 degrees |
| [WECC, reduced to 240 buses](https://github.com/NatLabRockies/ParaEMT_public/tree/d79d735a4a587d56c5b88187d1a499195b6b2b84/models/240bus_psse) | 34 | 243 | 8e-6 per unit, 0.0003 degrees | 3e-4 per unit, 0.010 degrees |
| [Synthetic grid of South Carolina](https://github.com/powsybl/powsybl-core/tree/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/psse/psse-model-test/src/main/resources/illinois/synthetic) | 33 | 500 | 2e-6 per unit, 0.0003 degrees | 1e-4 per unit, 0.003 degrees |
| [Synthetic grid of Texas](https://github.com/powsybl/powsybl-core/tree/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/psse/psse-model-test/src/main/resources/illinois/synthetic) | 32 | 2,007 | 4e-5 per unit, 0.009 degrees | 2e-4 per unit, 0.007 degrees |

The [whole table](../benchmarks/psse_files.csv) covers 145 different files from the repositories of [ANDES](https://github.com/CURENT/andes), [ParaEMT](https://github.com/NatLabRockies/ParaEMT_public), [PowerSimulationsDynamics.jl](https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl), [MATPOWER](https://github.com/MATPOWER/matpower) and [PowSyBl](https://github.com/powsybl/powsybl-core). In 75 of them the solution agrees with the file to within 1e-4 per unit. The others do not hold a solved case or lose DC lines. From 118 files a run starts. The remaining 27 say why not, for example that a part of the grid has no source without its DC line, or that a test file has an error on purpose.

The [script](../examples/psse/check_raw_files.py) does the same for your files:

```sh
python examples/psse/check_raw_files.py grid.raw
```

The [tests](../tests/test_psse_raw.py) read a small file in every revision and compare each device with a calculation by hand.

## Write a PSS/E file

`powerflow.write_psse_raw` writes format revision 33. PSS/E 34 to 36 still read that revision with `psspy.readrawversion(0, '33', path)`, and other tools such as ANDES read it too. Use it to solve the same case in PSS/E and compare bus voltages with qtransient.

```python
from pypower.api import case118
from qtransient import powerflow as pf

case = pf.from_ppc(case118(), "case118")
pf.write_psse_raw(case, "case118.raw", q_limits=False)
```

`q_limits=False` writes generator reactive limits of ±9999 Mvar, so PSS/E solves the same equations as qtransient, which does not enforce reactive limits, whatever its var-limit option.

### How the MATPOWER model maps to RAW records

- Bus types 1, 2, 3 and 4 become IDE 1, 2, 3 and 4. Each bus gets at most one
  load and one fixed shunt, in MW and Mvar at 1 pu, with the MATPOWER sign
  conventions of Pd, Qd, Gs and Bs.
- A branch with tap ratio 0 or 1 and no phase shift becomes a non-transformer
  branch (pi model with its total charging B), which is electrically the same.
- Any other branch becomes a two-winding transformer with CW = CZ = CM = 1:
  ratio in pu of the bus base voltage at winding 1 and impedance in pu on the
  system base. PSS/E puts the ratio on the winding 1 side of the impedance,
  as MATPOWER puts the tap at the from end. Such a branch must have zero
  charging, because a two-winding transformer cannot hold pi-model charging,
  so the writer raises an error for one that has it.

[test_psse_raw.py](../tests/test_psse_raw.py) checks the record counts and
fields for the IEEE 118-bus case. When ANDES is installed, it also reads the
file with ANDES, solves the power flow there and checks the voltages against
qtransient's AC power flow, within 1e-6 pu in magnitude and 1e-4 degrees in
angle.

### Compare with PSS/E

Run from the repository root:

```bash
python examples/psse/compare_with_psse.py prepare   # writes examples/psse/case118.raw
#   then run examples/psse/run_psse_case118.py inside PSS/E
python examples/psse/compare_with_psse.py compare   # reads PSS/E's bus voltages and compares
```

[run_psse_case118.py](../examples/psse/run_psse_case118.py) solves with full
Newton-Raphson, starting from the voltages in the RAW file, with tap, area
interchange, phase shift, dc tap and switched shunt adjustment off. It tightens
the Newton tolerance as far as PSS/E accepts and writes the tolerance it used
into its output. [compare_with_psse.py](../examples/psse/compare_with_psse.py)
also puts PSS/E's voltages into qtransient's network equations and reports the
leftover mismatch, so a difference can be traced to the tolerance or to the
model. No PSS/E solution is included in the repository, so the compare step
runs only after a PSS/E run.
