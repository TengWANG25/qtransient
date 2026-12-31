# Read and write PSS/E files

`powerflow.load_psse_raw` reads a PSS/E RAW file as a power flow case, and `powerflow.load_psse_dyr` reads the dynamic data of its generators and loads from a DYR file. Together they become a [circuit with three phases](case_to_circuit.md) for an EMT run. `powerflow.write_psse_raw` writes a case as a RAW file.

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

The reader needs version 1.0.0rc8 or later. It knows the revisions 30 and 32 to 35. Save a file of another revision as revision 33 in PSS/E. Buses keep their numbers. The voltages in the file become those of the case, so a power flow starts from the solution of PSS/E. The case also gets the rated frequency and the impedances ZSORCE of the generators, which `to_circuit` uses.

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

## Read dynamic data

A DYR file has the data of the machines, exciters, governors and stabilizers, and often those of the loads. With them the generators in a run are those of your grid, and the run begins at the operating point of its power flow. So a fault can come right away.

```python
import qtransient as qt
from qtransient import powerflow as pf

case = pf.load_psse_raw("grid.raw")
data = pf.load_psse_dyr("grid.dyr")
print(data)

net = pf.to_circuit(case, dynamics=data, breakers=["line 16-17"])
run = qt.simulate(net, dt=50e-6, t_end=2, start="steady")
print(run.signals["generator 30.efd"])
```

This reader needs version 1.0.0rc9 or later, and for loads 1.0.0rc12.

`print(data)` counts the models in the file. The generators find their data by the number of their bus and their ID. If one that is in service has none, `to_circuit` names it. Then give its data with [`machines`, or name its bus in `inverters`](case_to_circuit.md#generators).

| In the file | In the circuit |
| --- | --- |
| GENROU, GENROE, GENSAL, GENSAE | [Synchronous generator](synchronous_generator.md) with the [saturation](generator_controls.md#saturation) of this model. The resistance of its stator is ZR in the RAW file |
| GENCLS | Voltage source behind the impedance ZSORCE of the RAW file if H is zero. Otherwise a generator whose voltage behind this reactance stays constant |
| SEXS, SCRX, EXST1, IEEET1, IEEEX1, ESDC1A, EXDC2, ESDC2A, ESAC1A | [Exciter](generator_controls.md#exciters) |
| TGOV1, GAST, HYGOV, IEEEG1 | [Governor](generator_controls.md#governors) with its turbine |
| IEEEST with the input 1, 3, 4 or 5 | [Stabilizer](generator_controls.md#stabilizer) |
| REGCA1 with REECA1 or REECB1, and REPCA1 | [Grid-following inverter](grid_following.md) that keeps its active and reactive power. From the file it takes the current limit IMAX and the priority PQFLAG, but not the control of voltage and frequency |
| CMLDBLU2, CMLDOWU2, CMLDZNU2, CMLDARU2, CMLDALU2 | [Composite load](composite_load.md), see [below](#composite-loads) |
| CMLDBLU1, CMLDOWU1, CMLDZNU1, CMLDARU1, CMLDALU1 | The same with the older record |

`data.machines` and `data.inverters` hold the arguments of `add_synchronous_generator` and `add_grid_following_inverter`, by bus and ID. You can change them before you build the circuit, for example with `data.machines[30, "1"]["inertia_s"] = 4.2`.

### Composite loads

PSS/E has the [composite load model](composite_load.md) as a user-written model. A record holds for the loads of one bus, or for all loads of an owner, a zone, an area or the whole grid. This one, with 133 constants, is for all loads of area 4:

```text
4 'USRLOD' * 'CMLDARU2' 12 4 2 133 27 146 48 0 0  -1 0 0.04 0.04 1 0.08 1 1 1 ... 0.8 /
```

The last letters but two of the name tell which loads: BL for a bus, OW for an owner, ZN for a zone, AR for an area and AL for all. If several records fit a load, the narrowest counts, in this order. One with the ID of the load comes before one with a star. PSS/E [has the same order](https://psspy.org/psse-help-forum/question/3415/ufls-and-uvls-models-cannot-work-together/).

`data.loads` holds a `qt.CMLD` for every record, with keys such as `("bus", 16, "1")` and `("area", 4, "*")`. For that a case keeps the single loads of its RAW file in `case.loads`, with their ID, area, zone and owner. `write_psse_raw` writes them too. The loads at a bus that have the same data become one element. Loads without a record stay impedances, and so do those whose reactive power is larger than the active one.

- The older records, whose names end in U1, have no value for FRCEL, the share of electronic load that comes back. It keeps its default of 0.8.
- Constants of motors and air conditioners do not count if their share is zero. Many files have zeros there.
- FB and the delays of the tap changer have [no effect](composite_load.md#limits).
- A motor A, B or C of type 1, which is a single-phase one, raises an error.

The reader finds the constants of the [example in the MISO modeling manual](https://cdn.misoenergy.org/20230809%20PSC%20Item%2003c%20MISO%20Planning%20Modeling%20Manual%20v4.3_CLEAN629772.pdf) (section 7.2) as its table lists them.

### Models that the reader does not know

They stop the reader with an error. It lists them and shows what to add if you want to do without them:

```text
ValueError: grid.dyr: the reader has no model for 2 STAB2A; 1 IEESGO. Say what to take instead, for example nothing: replace={'STAB2A': None, 'IEESGO': None}
```

Without its exciter a generator has a constant field voltage, and without its governor a constant power of the turbine. You can also give a control that comes close, for all units or from the constants of each record:

```python
data = pf.load_psse_dyr("grid.dyr", replace={"STAB2A": None, "IEESGO": lambda c: qt.TGOV1(t1_s=c[2])})
```

In the same way `replace={"IEELBL": qt.CMLD()}` turns another model of a load into a composite load. This also works for models that the reader knows. The [example](#a-grid-with-and-without-stabilizers) leaves out the stabilizers in this way. A stabilizer whose exciter is left out goes too.

`USRLOD` stands for all user-written loads that have no entry of their own. So `replace={"USRLOD": None}` ignores the composite loads of a file, and its loads stay impedances.

### Limits that exclude the load

Some files have limits that the power flow does not respect, for example a turbine whose largest power is below the power of its generator. Then `to_circuit` moves the limit to the operating point, and a warning tells both values.

### Special values

- KE = 0 and VRMAX = 0 of a DC exciter stand for values that follow from the start and from the saturation, [as in PSS/E](https://github.com/OpenIPSL/OpenIPSL/blob/d8b341e6291a3a316aa99d7f281079add25045f9/OpenIPSL/Electrical/Controls/PSSE/ES/BaseClasses/calculate_dc_exciter_params.mo).
- A time constant of zero becomes 1 ms in a block that needs one, such as TA of EXST1.
- Without a leakage reactance XL a generator gets one that is close to zero.
- The resistance RC/RFD of SCRX, which matters for a negative field current, has no effect.
- Generators at one bus have the reactive powers of the RAW file.

### Dynamic data against PSS/E

[PowerSimulationsDynamics.jl](https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl) keeps RAW and DYR files of small systems together with results that PSS/E calculated from them. The [script](../examples/compare_psse_dynamics.py) runs 15 of these cases for 20 s with a time step of 100 µs. At 1 s a line trips, in the last case a generator.

![Rotor angles, field voltage and frequencies from qtransient and PSS/E](../examples/psse_dynamics.png)

PSS/E calculates with phasors. It leaves out the transients of the stators and the lines, and what a speed other than the rated one does to voltages and reactances. To see how much this matters, the script also puts the same data and controls into a phasor simulation of its own that leaves out the same. Its results, in the last column, are closer to PSS/E in every case. So a large part of the differences comes from what PSS/E leaves out, and not from the data or the controls.

| Case | Quantity | Range in PSS/E | Difference of qtransient | Difference of the phasor simulation |
| --- | --- | --- | --- | --- |
| GENROU | Rotor angle | 4.32 degrees | 0.009 degrees | 0.004 degrees |
| GENROU, much saturation | Rotor angle | 3.05 degrees | 0.010 degrees | 0.003 degrees |
| GENROE | Rotor angle | 7.44 degrees | 0.011 degrees | 0.005 degrees |
| GENSAL | Rotor angle | 1.30 degrees | 0.023 degrees | 0.001 degrees |
| GENSAE | Rotor angle | 1.51 degrees | 0.027 degrees | 0.002 degrees |
| GENROU, SEXS | Field voltage | 0.366 per unit | 0.0013 per unit | 0.00001 per unit |
| GENROU, SEXS, IEEEST | Field voltage | 0.366 per unit | 0.0013 per unit | 0.00001 per unit |
| GENROU, ESAC1A | Rotor angle | 13.9 degrees | 0.050 degrees | 0.011 degrees |
| GENROU, ESAC1A, TGOV1 | Field voltage | 1.45 per unit | 0.016 per unit | 0.004 per unit |
| GENROU, ESAC1A, GAST | Field voltage | 1.44 per unit | 0.016 per unit | 0.004 per unit |
| GENROU, SEXS, HYGOV | Speed | 0.00057 per unit | 0.000002 per unit | 0.000001 per unit |
| GENSAL, EXST1, HYGOV | Field voltage | 3.93 per unit | 0.115 per unit | 0.037 per unit |
| Nine generators, one of which trips | Speed | 0.0119 per unit | 0.0010 per unit | 0.00006 per unit |

Of all rotor angles, that of the case with GAST differs the most from PSS/E, by 0.070 degrees of 13.9 degrees. In the phasor simulation the largest difference is 0.019 degrees.

In the last case 664 MW are lost, and the frequency falls by up to 0.77 Hz, but by 0.72 Hz in PSS/E. There the network receives as much power as the torque of the generators would give at rated speed, although they turn 1.2 % slower. The [recorded results](../benchmarks/psse_dynamics.csv) hold all cases and quantities. The files themselves are not in this repository. To repeat the comparison, run

```sh
git clone https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl
python examples/compare_psse_dynamics.py PowerSimulationsDynamics.jl --out benchmark-run
```

Models without such results are checked against [differential equations](generator_controls.md#checks): ESDC1A, ESDC2A, IEEEG1 and SEXS fed by the terminals. If ANDES is installed, the [tests](../tests/test_psse_dynamics.py) also compare EXDC2, IEEEX1, IEEET1, IEEEG1 and the input 3 of IEEEST with it. The field voltages agree to within 0.5 % of their range.

### A grid with and without stabilizers

The [two-area system](../examples/two_area_system.py) of Kundur's book is in the repository as [two_area.raw](../examples/two_area.raw) and [two_area.dyr](../examples/two_area.dyr). Its four generators have static exciters and stabilizers. The [example](../examples/two_area_stabilizer.py) connects a reactor of 50 Mvar between the areas for 0.1 s, once with all data of the files and once without the stabilizers.

![Angle between two generators and power of one of them, with and without stabilizers](../examples/two_area_stabilizer.png)

Without stabilizers the areas swing against each other with a growing amplitude. A [report of the IEEE PES Task Force](https://cloudpss.github.io/docs/assets/files/IEEE%20PES%20Task%20Force%20on%20Benchmark%20Systems%20for%20Stability%20Controls-816d8b5dc81ddc82a4d43bef30d9d553.pdf), from which the data come, has the oscillations that PSS/E finds in this case (tables 11 and 20):

| Oscillation without stabilizers | PSS/E, eigenvalues | PSS/E, fitted to a run | qtransient, fitted to a run |
| --- | --- | --- | --- |
| Between the areas | 0.611 Hz, growth rate 0.001 1/s | 0.609 Hz, 0.038 1/s | 0.605 Hz, 0.046 1/s |
| Inside the areas | 1.128 Hz, −0.656 1/s, and 1.160 Hz, −0.661 1/s | 1.122 Hz, −0.575 1/s | 1.124 Hz, −0.610 1/s |

The loads differ. Here they are impedances, while in the report their active power is proportional to the voltage. Half the time step gives the same numbers for qtransient. With the stabilizers the swing between the areas has 0.569 Hz and dies out with 0.547 1/s.

### Public files

The script [check_dyr_files.py](../examples/psse/check_dyr_files.py) reads DYR files. With a RAW file it also simulates 20 ms without a disturbance, in which nothing should change:

```sh
python examples/psse/check_dyr_files.py grid.raw grid.dyr
```

Of 61 different files from the repositories of [ANDES](https://github.com/CURENT/andes), [PowerSimulationsDynamics.jl](https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl) and [PowerSystems.jl](https://github.com/NREL-Sienna/PowerSystems.jl), the reader knows all models in 43. In the other 18 the script leaves some out, most often STAB2A, IEESGO, ST2CUT, ESST3A and IEEET2. Eleven files belong to RAW files of grids. Their runs start at rest: the voltages of the generators change by at most 5e-9 of their size. These are the largest grids:

| Grid | Buses | Generators | Models left out |
| --- | --- | --- | --- |
| [NPCC](https://github.com/CURENT/andes/tree/84700fe666d6dc085abfc028bd607d17d9b18c27/andes/cases/npcc) | 140 | 48 | None |
| [WECC](https://github.com/CURENT/andes/tree/84700fe666d6dc085abfc028bd607d17d9b18c27/andes/cases/wecc) | 179 | 29 | 4 ESST3A, 25 ST2CUT, 1 IEEEST |
| [Nordic 44](https://github.com/CURENT/andes/tree/84700fe666d6dc085abfc028bd607d17d9b18c27/andes/cases/nordic44) | 44 | 80 | 53 STAB2A, 12 IEEET2, 30 IEESGO |
| [WECC, reduced to 240 buses](https://github.com/NREL-Sienna/PowerSimulationsDynamics.jl/tree/03acde980eaae3e6c41a71958bce1556d05c1ab9/test/data_tests) | 243 | 109, and 37 inverters | None |

The [whole table](../benchmarks/psse_dyr_files.csv) names every file. A time step of the last grid takes about 3 ms, so a second of simulated time takes a minute at 50 µs.

### Limits of the reader

- **Generators and composite loads.** The reader leaves out nothing silently, but it has no models for other loads, relays, wind turbines, DC lines and FACTS devices. Name them in `replace`.
- **Data centers.** The reader does not know the records of PERC1 and PERC2. Name them in `replace`, and give the data of the load to the circuit, for example `to_circuit(case, dynamics=data, loads={(16, "1"): qt.DataCenter()})` ([guide](data_center.md)).
- **One bus.** An exciter holds the voltage of its own terminals. A stabilizer that listens to another bus and a turbine with two generators raise an error.
- **Loads without a record are impedances,** as in every [circuit from a power flow case](case_to_circuit.md#loads).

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
