# Data centers

`add_data_center` adds the load of a data center: IT equipment behind uninterruptible power supplies (UPS), and the drives of its cooling, behind a transformer. When the voltage falls too low, the power supplies change to their batteries within milliseconds. For the grid the load is gone then. It returns some seconds or minutes after the voltage, or only by hand. The logic is that of PERC1 and PERC2, the [standard models](https://www.powerworld.com/WebHelp/Content/TransientModels_HTML/Load%20Characteristic%20PERC1.htm) for such loads in PSS/E, PSLF and PowerWorld, with waveforms instead of phasors. The drives can also have a [diode bridge](#drives-with-a-diode-bridge), which shows their harmonics and the surge of power after a dip. Data centers need version 1.0.0rc13 or later, and the diode bridge is newer than that. The interface is experimental and can still change.

## A voltage dip sends it to its batteries

A fault at a 230 kV bus lasts for five cycles. The first run prints where the power of a data center comes from, before the fault and later. In the other runs the fault hits only one phase, and the protection looks at the voltage in two different ways.

```python
import qtransient as qt

def clear(now):
    if now.t >= 0.1 + 5 / 60:
        for phase in "abc":
            now.trip(f"fault {phase}")  # it ends at the next current zero

def simulate(model, phases="abc", ohm=5, t_end=17):
    """A data center of 100 MW at 230 kV. For five cycles its bus has a fault to ground."""
    net = qt.Circuit("campus")
    for k, phase in enumerate("abc"):
        net.add_voltage_source(f"V{phase}", f"grid.{phase}", "0", qt.sine(188e3, 60, -120 * k), r_series=1.0)
        net.add_inductor(f"L{phase}", f"grid.{phase}", phase, 40e-3)
        net.add_switch(f"fault {phase}", phase, "0", on_ohm=ohm, closed=False)
    faults = [qt.SwitchEvent(0.1, f"fault {phase}", True) for phase in phases]
    net.add_data_center("DC", ["a", "b", "c"], p_w=100e6, rated_v=230e3, frequency_hz=60, model=model)
    return qt.simulate(net, dt=100e-6, t_end=t_end, start="steady", events=faults, control=clear)

run = simulate(qt.DataCenter())
for t in (0, 1, 10, 17):
    grid, batteries = (run.signals[f"DC.{name}"][round(t / 100e-6)] / 1e6 for name in ("p", "it.backup"))
    print(f"{t:2d} s: {grid:.0f} MW from the grid, {batteries:.0f} MW from batteries")
for watch in ("positive", "phases"):
    run = simulate(qt.DataCenter(watch=watch), phases="a", ohm=20, t_end=0.5)
    print(f"{watch}: at least {run.signals['DC.it.v'].min():.2f} per unit, "
          f"{100 * run.signals['DC.it.on'][-1]:.0f} % of the IT equipment stays on the grid")
```

```text
 0 s: 100 MW from the grid, 0 MW from batteries
 1 s: 20 MW from the grid, 80 MW from batteries
10 s: 58 MW from the grid, 42 MW from batteries
17 s: 100 MW from the grid, 0 MW from batteries
positive: at least 0.86 per unit, 100 % of the IT equipment stays on the grid
phases: at least 0.67 per unit, 0 % of the IT equipment stays on the grid
```

**All phases.** The IT equipment takes 80 % of the power. Its supplies wait for 5 s until the voltage is stable, and return along a ramp of 10 s. The drives of the cooling stay on the grid, because they tolerate a dip of this length.

**One phase.** Many faults hit only one phase. Programs with phasors look at the positive sequence of the voltage, which falls less than the voltage of this phase. With `watch="phases"` the worst phase decides, and the load leaves the grid. Ask the manufacturer of the power supplies which voltage they measure.

## Three dips within a minute

On 10 July 2024 a line in the USA had six faults within 82 s, because it closed again several times. About 1,500 MW of data centers changed to their backup power, and most of it stayed there for hours. [NERC's review](https://nerc.com/pa/rrm/ea/Documents/Incident_Review_Large_Load_Loss.pdf) gives the times of the faults and the reason: some data centers count the dips, typically three within one minute, and then return only by hand. Most of the lost load left at the third dip. `lockout=3` adds such a counter. The run has the first four faults:

```python
import qtransient as qt

DIPS = [(0.000, 0.042), (0.532, 0.066), (15.860, 0.058), (21.279, 0.050)]  # begin and duration in s

def clear(now):
    if any(0 <= now.t - 1 - begin - seconds < 0.02 for begin, seconds in DIPS):
        for phase in "abc":
            now.trip(f"fault {phase}")

def simulate(model):
    net, faults = qt.Circuit("July 2024"), []
    for k, phase in enumerate("abc"):
        net.add_voltage_source(f"V{phase}", f"grid.{phase}", "0", qt.sine(188e3, 60, -120 * k), r_series=1.0)
        net.add_inductor(f"L{phase}", f"grid.{phase}", phase, 40e-3)
        net.add_switch(f"fault {phase}", phase, "0", on_ohm=5, closed=False)
        faults += [qt.SwitchEvent(1 + begin, f"fault {phase}", True) for begin, _ in DIPS]
    net.add_data_center("DC", ["a", "b", "c"], p_w=100e6, rated_v=230e3, frequency_hz=60, model=model)
    return qt.simulate(net, dt=200e-6, t_end=40, start="steady", events=faults, control=clear, keep=["DC.it.*"])

for lockout in (0, 3):
    on = simulate(qt.DataCenter(lockout=lockout)).signals["DC.it.on"]
    shares = [f"{100 * on[round((1 + begin) / 200e-6)]:.0f} %" for begin, _ in DIPS]
    print(f"lockout={lockout}: {', '.join(shares)} on the grid before each dip, {100 * on[-1]:.0f} % at the end")
```

```text
lockout=0: 100 %, 0 %, 100 %, 3 % on the grid before each dip, 100 % at the end
lockout=3: 100 %, 0 %, 100 %, 0 % on the grid before each dip, 0 % at the end
```

With the counter the load leaves for good at the third dip, as in the review.

## Drives with a diode bridge

The [most popular design](https://library.e.abb.com/public/0ef4e62fd124463eafcf33d55b741b15/Harmonics_in_HVAC_applications_EN_REV%20A.pdf) of a drive charges a capacitor through diodes, and an inverter feeds the motor from there. `cooling=qt.VFD()` puts such a bridge into the element, for all drives together. VFD stands for variable frequency drive. In this example the cooling takes 20 MW, and the voltage of the grid falls to 80 % for 0.2 s:

```python
import numpy as np
import qtransient as qt

def simulate(cooling):
    net = qt.Circuit("dip")
    for k, phase in enumerate("abc"):
        sine = qt.sine(188e3, 60, -120 * k)
        def wave(t, sine=sine):
            return sine(t) * (0.8 if 0.1 <= t < 0.3 else 1)
        wave.before_start = sine  # for start="steady"
        net.add_voltage_source(f"V{phase}", f"grid.{phase}", "0", wave, r_series=1.0)
        net.add_inductor(f"L{phase}", f"grid.{phase}", phase, 40e-3)
    model = qt.DataCenter(cooling=cooling)
    net.add_data_center("DC", ["a", "b", "c"], p_w=100e6, rated_v=230e3, frequency_hz=60, model=model)
    return qt.simulate(net, dt=1 / 60 / 400, t_end=0.5, start="steady")

for name, cooling in (("constant power", qt.PERC1()), ("diode bridge", qt.VFD())):
    run = simulate(cooling)
    cycles = run.signals["DC.cooling.p"][:-1].reshape(-1, 400)
    power = cycles.mean(axis=1) / 1e6
    harmonics = np.abs(np.fft.rfft(run.i("DC.a")[:400]))
    distortion = 100 * np.linalg.norm(harmonics[2:]) / harmonics[1]
    print(f"{name}: {power.min():.0f} to {power.max():.0f} MW, {distortion:.0f} % distortion")
```

```text
constant power: 16 to 24 MW, 0 % distortion
diode bridge: 3 to 37 MW, 15 % distortion
```

**The dip.** The powers are mean values of the cycles. When the voltage falls, the diodes block, and the motors live on the capacitor for about a cycle. When the voltage returns, the capacitor charges with a surge of power. A [detailed model in PSCAD](#against-pscad) shows the same.

**Harmonics.** The distortion is that of the current from the bus before the dip. The current of the drives alone has 31 %. That is 6 % of the whole current, but with the default data the filters and controllers of the power supplies amplify the fifth harmonic, so 15 % reach the grid. For a study of harmonics take the values of your equipment. Two data centers at one bus with `group="Dyn1"` and `group="YNyn0"` cancel most harmonics, and 1 % is left, as with a [twelve-pulse rectifier](rectifier.md#twelve-pulse-rectifier).

## Data centers in a grid

`powerflow.to_circuit` makes [circuits from power flow cases](case_to_circuit.md). `with_load` adds a load to a case, and `loads` tells which loads are data centers. The key `(16, "DC")` is the load `DC` at bus 16, and `20` stands for all of bus 20. The run begins at the operating point of the power flow.

```python
from pypower.api import case39

import qtransient as qt
from qtransient import powerflow as pf

case = pf.from_ppc(case39(), "IEEE 39-bus").with_load(16, p_mw=500, q_mvar=50)
loads = {(16, "DC"): qt.DataCenter(), 20: qt.DataCenter(lockout=3)}
net = pf.to_circuit(case, frequency_hz=60, loads=loads)
run = qt.simulate(net, dt=50e-6, t_end=0.02, start="steady")
for bus in (16, 20):
    it, cooling = (run.signals[f"data center {bus}.{name}.p"][0] / 1e6 for name in ("it", "cooling"))
    print(f"bus {bus}: {it:.0f} MW of IT equipment and {cooling:.0f} MW of cooling")
```

```text
bus 16: 399 MW of IT equipment and 100 MW of cooling
bus 20: 543 MW of IT equipment and 136 MW of cooling
```

In this [example](../examples/data_centers_ieee39.py) three data centers take 1,509 MW, about a quarter of all loads of the IEEE 39-bus system. All three phases of the line from bus 16 to bus 17 touch ground, and the breakers open 80 ms later.

![Power of the data centers, frequency and voltage after a fault](../examples/data_centers_ieee39.png)

| | Loads are impedances | Data centers return | They stay on backup |
| --- | ---: | ---: | ---: |
| Highest frequency | 60.27 Hz | 61.21 Hz | 61.21 Hz |
| Lowest frequency after that | 59.90 Hz | 59.66 Hz | 60.44 Hz |
| Frequency at 24 s | 60.01 Hz | 60.04 Hz | 60.50 Hz |

At 1 s the data centers take only 241 MW from the grid. So the generators speed up. The way back is a disturbance too: the load returns faster than the governors follow, and the frequency falls below its rated value.

## What the model consists of

| Part | Default | Source of the default |
| --- | --- | --- |
| Shares of IT equipment and cooling | 80 % and 20 % | An [EMT model](https://arxiv.org/abs/2611.08614) of a 100 MW data center, which its authors compare with PERC1 in PSS/E |
| IT equipment ceases | Below 0.7 per unit for 20 ms | NERC's [reference](https://www.nysrc.org/wp-content/uploads/2026/06/NYSRC-LLWG-5-Att.-4-NERC-Data-Center-Load-Modeling-Technical-Reference-1.pdf) for unknown settings (draft of June 2026, page 55) |
| IT equipment returns | Above 0.9 per unit, after 5 s, ramp of 10 s | [BPA](https://www.wecc.org/sites/default/files/documents/meeting/2026/15%20-%20KosterevD%20-%20PERC1%20Data%20Center%20Modeling_May%202026.pdf) shows about 4 to 10 s and 10 to 15 s |
| Cooling ceases and returns | Below 0.7 per unit for 0.1 s. Above 0.9 per unit, after 60 s, ramp of 30 s | The standard tier for drives in [PERC Studio](https://github.com/TimThacker/perc-studio/blob/main/docs/user/parameter_tiers.md) |
| Largest active current | 1.25 times the current at the start | PowerWorld's values for PERC1: load factor 0.8, limit 1 |
| Power factor | 1 | NERC's reference gives 0.99 to 1 for power supplies (page 22) |
| Counter of dips | None | `lockout=3` is typical according to NERC's review |
| Rectifiers | Phase-locked loop with 15 Hz, current control with 400 Hz, 5 % reactance, DC link with 0.8 kV at 480 V | An [open PSCAD model](https://github.com/xingyuz-phd/Generic-EMT-Modeling-of-Data-Center-Load) of a data center |
| Transformer | 8 % reactance | As in the [composite load](composite_load.md) |

Drives with `qt.VFD()` have these values instead of those for the cooling:

| Part | Default | Source of the default |
| --- | --- | --- |
| Line reactors | 3 % reactance | [ABB](https://library.e.abb.com/public/0ef4e62fd124463eafcf33d55b741b15/Harmonics_in_HVAC_applications_EN_REV%20A.pdf) names 3 to 5 % (page 8) |
| DC capacitors | Energy for 30 ms at rated power, 143 µF per kilowatt at 480 V | 75 to 360 µF per kilowatt in [published drives](https://mdpi.com/1996-1073/14/24/8257) |
| Inverters stop | Below 0.65 per unit of DC voltage | 430 V for drives of [Schneider](https://www.se.com/us/en/faqs/FA332668) at 480 V, which is 0.66, and 380 V for the 400 V class of [Yaskawa](https://www.manualslib.com/manual/2908851/Yaskawa-Ga800.html?page=494), which is 0.59 at 480 V |
| Inverters start again | Above 0.9 per unit, after 60 s, ramp of 30 s | The standard tier in PERC Studio, as above |
| Largest current | 1.1 per unit | [ABB](https://library.e.abb.com/public/02954f20cb09454ebf48714102f27d0b/Sizing_VFDs_for_HVAC_Applications_Based_on_the_NEC.pdf) allows 110 % for one minute for pumps and fans |

For a real study take the values of the data center. NERC's reference has sample values from manufacturers of power supplies in its appendix H. It corrected them before it published the reference on 30 July 2026, so use the published version and not the draft.

## The arguments

| Argument | Meaning |
| --- | --- |
| `nodes` | Phases a, b and c of the bus |
| `p_w`, `q_var` | Active and reactive power that the data center takes from the bus at the start, with `it_load` and `cooling_load` at 1. Without `q_var` the reactive power is what the transformer and the power factors give |
| `rated_v`, `frequency_hz` | Voltage of the bus between phases (RMS) and frequency |
| `model` | Data of the data center, a `qt.DataCenter` |
| `it_load`, `cooling_load` | Power that both loads want, over that at the start: a number or a function of time. A [control](control.md) changes them with `now.set("DC.it", 0.5)` and `now.set("DC.cooling", 0.5)` |
| `v_pu` | Voltage of the bus at which it takes these powers. Default 1 |
| `group` | Vector group of the transformer. Default `Dyn1` |
| `low_v` | Voltage between phases behind the transformer. It has no effect on the powers. Default 480 V |
| `hold_s` | In a run that begins from zero, the time in which nothing ceases. Default 0.2 s |

| Argument of `DataCenter` | Meaning |
| --- | --- |
| `it`, `cooling` | Data of both loads, each a `qt.PERC1` or a `qt.PERC2`. The cooling can also be a `qt.VFD` |
| `fit`, `fcooling` | Their shares of the power behind the transformer. The rest is a resistance |
| `lockout`, `window_s` | After so many dips within this time the IT equipment does not return in this run. Default 0, so that it always returns, and 60 s |
| `watch` | `"positive"` sequence, or `"phases"` for the RMS values of the three phases over one cycle. A `qt.VFD` looks at its DC voltage instead |
| `xxf_pu`, `rfdr_pu`, `xfdr_pu` | Transformer and a feeder behind it. A zero leaves them out |
| `ltc` | 1 chooses the tap of the transformer at the start, 0 does not |
| `current_loop_s`, `pll_hz`, `filter_x_pu`, `capacitor_pu`, `damping_pu`, `dc_pu` | [Rectifiers](#rectifiers) |

### PERC1

The names are those of the standard model in small letters, with the unit at the end. PSS/E calls `lfm` Ldfact.

| Argument of `PERC1` | Meaning |
| --- | --- |
| `lfm`, `qpratio` | Load factor, the power at the start over the rating, and reactive over active power |
| `vcease_pu`, `tcease_s`, `tdelay_s`, `fcease` | When the voltage has been below this limit for this time, this share of the load ceases after the delay |
| `vrecon_pu`, `trecon_s`, `tramp_s`, `frecon` | When the voltage has been above this limit for this time, this share of what has ceased returns along the ramp |
| `np`, `nq` | Exponents of the voltage: 0 is constant power, 1 constant current, 2 constant impedance |
| `ipmax_pu`, `ipmin_pu`, `iqmax_pu`, `iqmin_pu` | Limits of the active and the reactive current |
| `kdroop`, `dbfl_pu`, `dbfh_pu` | Active power that follows the frequency outside of a dead band |
| `kvp`, `tvp_s`, `kvq`, `tvq_s` | Power that follows changes of the voltage |
| `tap_s`, `tbp_s`, `taq_s`, `tbq_s` | Lead and lag time constants of both powers |
| `tt_s`, `tv_s`, `tf_s` | Time constants of the converter and of the measurement of voltage and frequency |

### PERC2

`qt.PERC2` has the same arguments and more limits. With them a load can follow a ride-through curve. This one stays on the grid for as long as ERCOT asks large electronic loads to (table in [PERC Studio](https://github.com/TimThacker/perc-studio/blob/main/docs/user/presets/ercot_nogrr282.md)):

```python
import qtransient as qt

ERCOT = qt.PERC2(vcease_pu=0.2, tcease_s=0.15, low=[(0.5, 0.25), (0.8, 0.5), (0.9, 2.0)], high=[(1.1, 2.0)],
                 vrecon_pu=0.9, trecon_s=0.1, tramp_s=1.0)

def stays(volts, seconds):
    """Whether the IT equipment stays on the grid when its voltage falls to this value for this time."""
    net = qt.Circuit("ride-through")
    for k, phase in enumerate("abc"):
        def wave(t, sine=qt.sine(188e3, 60, -120 * k)):
            return sine(t) * (volts if 0.4 <= t < 0.4 + seconds else 1)
        net.add_voltage_source(f"V{phase}", phase, "0", wave, r_series=1.0)
    net.add_data_center("DC", ["a", "b", "c"], p_w=100e6, rated_v=230e3, frequency_hz=60, model=qt.DataCenter(it=ERCOT))
    run = qt.simulate(net, dt=100e-6, t_end=0.7 + seconds)
    return run.signals["DC.it.on"].min() == 1

for volts, seconds in ((0.4, 0.2), (0.4, 0.3), (0.85, 1.9), (0.85, 2.1)):
    print(f"{volts} per unit for {seconds} s: {'stays' if stays(volts, seconds) else 'leaves'}")
```

```text
0.4 per unit for 0.2 s: stays
0.4 per unit for 0.3 s: leaves
0.85 per unit for 1.9 s: stays
0.85 per unit for 2.1 s: leaves
```

| Argument of `PERC2` | Meaning |
| --- | --- |
| `low`, `high` | Limits and times of the curve below and above the rated voltage |
| `trecon_low_s`, `tramp_low_s`, `trecon_high_s`, `tramp_high_s` | Times for the way back after these. By default `trecon_s` and `tramp_s` |
| `vhcease_pu`, `vhrecon_pu` | The load also ceases above the first voltage after `tcease_s`, and returns only below the second one |
| `imax_pu` | Limit of the whole current. The active current comes first |
| `slow`, `fast` | A frequency in hertz and a time. After this time below or above it the load ceases and does not return |

PSS/E multiplies the ramps of its PERC2 with Ldfact. Here they are the seconds that a ramp takes.

### VFD

The rating is the power at the start over `lfm`. One per unit of DC voltage is 1.35 times the voltage between two phases behind the transformer, so 648 V at 480 V.

| Argument of `VFD` | Meaning |
| --- | --- |
| `lfm` | Load factor, the power at the start over the rating |
| `reactor_pu`, `resistance_pu` | Reactance of the line reactors, and resistance of a phase with its diode. For a choke in the DC link give the reactance that it is worth on the AC side |
| `storage_s` | Energy of the DC capacitors at 1 per unit of voltage over the rating, in seconds |
| `ipmax_pu` | Largest DC current of the inverters. If they need more, the motors get less power |
| `vcease_pu`, `tcease_s`, `fcease` | When the DC voltage has been below this limit for this time, this share of the inverters stops |
| `vrecon_pu`, `trecon_s`, `tramp_s`, `frecon` | When the DC voltage has been above this limit for this time, this share of them starts again along the ramp |

## Read the results

| Name | Meaning |
| --- | --- |
| `run.i("DC.a")` | Current from the bus, also for b and c |
| `run.v("DC.low.a")` | Voltage behind the transformer |
| `run.signals["DC.p"]`, `run.signals["DC.q"]` | Power behind the transformer in W and var |
| `run.signals["DC.v"]`, `run.signals["DC.hz"]` | Voltage there between phases in V (RMS, positive sequence), and frequency of the phase-locked loop |
| `run.signals["DC.it.p"]`, `run.signals["DC.it.q"]` | Power of the IT equipment from the grid, also for `cooling` |
| `run.signals["DC.it.on"]` | Share of the IT equipment on the grid, also for `cooling` |
| `run.signals["DC.it.v"]` | Voltage that the protection sees in per unit, also for `cooling`. With `qt.VFD()` the latter is the DC voltage |
| `run.signals["DC.it.backup"]` | Power of the IT equipment that does not come from the grid |
| `run.signals["DC.cooling.missing"]` | Power that the cooling wants and does not get |
| `run.signals["DC.dips"]` | Number of voltage dips within the last `window_s` seconds |
| `run.i("DC.cooling.a")` | Current of the drives with `qt.VFD()`, also for b and c |

## Start and disturbances

With `start="steady"` the data center takes its power from the first sample on. A start is impossible if a load needs more current than its limit, and an error tells it. With `qt.VFD()` the run begins with the harmonics that repeat in every cycle. They cause losses in the filters, so the bus delivers up to 0.4 % more than `p_w` in our runs.

In a run from zero the voltages have to build up first, and until `hold_s` nothing ceases. The DC capacitors of `qt.VFD()` are charged then.

Faults can have any number of phases. Let them end at a zero of their current, as `now.trip` does in the first example. A `SwitchEvent` that opens a switch cuts its current off at once. In the first example the voltage behind the transformer would then jump to 3.1 per unit instead of 1.25. A breaker can cut the data center off and connect it again. Behind an open breaker the power falls to zero within a few milliseconds, and the voltage dies out within about a second.

IT equipment for artificial intelligence computes in pulses. `it_load=lambda t: 0.75 + 0.25 * math.sin(2 * math.pi * 0.5 * t)` lets the power move between 50 % and 100 % every two seconds. The power from the grid follows at once. In a [detailed model](#against-pscad) the power supplies follow a step some hundredths of a second later, and `tbp_s` can stand for that.

## Choose the time step

The [validation script](../examples/validate_data_center.py) solves the equations of a data center of 100 MW and its grid without a fixed time step. These are the largest errors in two of the eight cases:

| Time step | Current, all phases to 35 % | Voltage, all phases | Current, one phase to ground | Voltage, one phase |
| --- | --- | --- | --- | --- |
| 100 µs | 27 A | 4.1 V | 27 A | 11 V |
| 50 µs | 3.3 A | 0.74 V | 4.1 A | 1.6 V |
| 20 µs | 0.31 A | 0.089 V | 0.38 A | 0.17 V |
| 10 µs | 0.067 A | 0.02 V | 0.069 A | 0.031 V |
| Largest value | 888 A | 479 V | 960 A | 499 V |

The method is second order. 50 µs are enough for most runs. For long runs of whole grids 100 µs do, with errors up to 3 % in the first milliseconds after a fault.

With `qt.VFD()` the errors are of the same size. At 50 µs they are 3.1 A and 1.4 V in the first fault, and 3.1 A and 1.9 V in the second one.

## The model

Voltages and currents are space vectors in per unit of the rating of a load, its power at the start over `lfm`.

### Logic

A load measures the voltage $V$ with the time constant `tv_s`. The logic is the [pseudo-code of PERC1](https://www.powerworld.com/WebHelp/Content/TransientModels_HTML/Load%20Characteristic%20PERC1.htm): once $V$ has been below `vcease_pu` for `tcease_s`, nothing stops the load from ceasing. The connected share falls to $1 - F_{cease}$ then. When $V$ has been at least `vrecon_pu` for `trecon_s`, the share grows in a straight line to $1 - F_{cease} + F_{recon} F_{cease}$. A new dip on the way starts all over again. PERC2 has several limits with a timer each. A reason for a longer time replaces a shorter one, and so do its times for the way back.

A dip counts for `lockout` when $V$ has been below `vcease_pu` for `tcease_s`. The next one can only begin after $V$ has reached `vrecon_pu`.

### Power and current

A load wants the power $P = L_{fm} x(t)$, where $x$ is `it_load` or `cooling_load`. The current

$$
I_p = \frac{P}{V} \left( \frac{V}{V_0} \right)^{n_P}
$$

stays within its limits, and $I_q$ follows from the reactive power in the same way. Times the connected share it reaches the rectifiers with the time constant `tt_s`. So the power stays constant in a shallow dip, and below 0.8 per unit of voltage it falls with the voltage. If the bus has more reactive power at the start than the power factors explain, the rest is a constant reactive current that comes and goes with the load, as in PERC1. With `qt.VFD()` it belongs to the IT equipment alone, because the reactive power of a diode bridge follows from its voltage.

### Rectifiers

The phase-locked loop and the current control are those of the [grid-following inverter](grid_following.md#the-model). The rectifiers draw balanced currents, and the current follows its reference with the time constant `current_loop_s` $= \tau$. Changes of the voltage reach the controllers with half this time constant. Until then a rectifier behaves like the conductance $\tau \omega_0 / X$, where $X$ is the reactance `filter_x_pu` of its inductors. The controllers know at most the voltage `dc_pu` that the DC link allows. Above it the rectifiers draw more current, which limits overvoltages. Below 0.1 per unit they draw less current, and none without a voltage.

The filter capacitors `capacitor_pu` have a damping resistor `damping_pu` in series. The rectifiers make up for their reactive power.

A resistance that takes 0.2 % of the ratings stands for losses. It comes from us, not from a source. Without it the voltage behind an open breaker would never die out.

### Diode bridge of the drives

Three reactors, six diodes and the DC capacitor are elements of the network. The run finds the instants at which each diode turns on and off, as in a [rectifier](rectifier.md#the-model). The inverters take the current $i_m$ from the capacitor, so in per unit its voltage $u$ follows

$$
2 T_s \frac{du}{dt} = i_d - i_m ,\qquad i_m = \min \left( \frac{P_m}{u} , I_{max} \right) .
$$

Here $i_d$ is the current from the diodes, $T_s$ is `storage_s`, $I_{max}$ is `ipmax_pu`, and $P_m$ is the power of the motors, times `cooling_load` and the share of the inverters that works. Below 0.1 per unit of voltage the inverters take less current, and none without a voltage. When they stop, the diodes stay connected, so the capacitor charges again as soon as the voltage of the grid returns.

**Start in steady state.** The bridge draws a current that repeats in every cycle but is no sine. To find it, a small simulation runs the bridge alone until it repeats. Phasors give the voltages that up to 50 harmonics of this current cause in the network, where motors, generators, inverters and other loads respond to them too. With these voltages the bridge draws a slightly different current. [Anderson's method](https://doi.org/10.1145/321296.321305) repeats both until they agree, mostly after about six rounds.

### Together with the network

The currents of the next step follow from values that change slowly, so there is no delay between the network and the controls. The power supplies do not enter the matrix of the network with their controls, and neither does `qt.PERC1` for the cooling. So such a data center runs with every linear solver, also with a simulated [quantum solver](quantum_solvers.md). The diodes of `qt.VFD()` change this matrix and need the default solver.

## Checks

- **Differential equations.** The [validation script](../examples/validate_data_center.py) writes the grid, the transformer, the rectifiers and both loads as one system. SciPy solves it with a tolerance of 1e-10 from one decision of the logic to the next. It shares no code with the model. Five cases are dips to 77 % and to 35 %, a fault of one phase, a load with all parts of PERC1, and an IT load with pulses. In three more cases the drives have ideal diodes, and the script finds the instant at which each one changes. The errors fall with the square of the time step, see the [recorded results](../benchmarks/data_center.csv).
- **Pseudo-code of PERC1.** The logic agrees with the one that PowerWorld has published in 2,000 runs with random data and voltages. The largest difference is 4e-16.
- **Phasor model.** Programs such as PSS/E calculate PERC1 with phasors. The script has such a model too. In a dip of 0.3 s the IT load ceases 4.5 ms earlier with waveforms, and its return begins 1.5 ms apart. Later than 0.1 s after each change the voltage differs by at most 0.2 % and the power by 1.2 %.
- **Ride-through curve.** A load with the limits of ERCOT ceases for exactly those dips that are longer than the curve, for 81 depths and durations.
- **Harmonics.** At a stiff grid the current of the drives has 45 % distortion with reactors of 3 % and 36 % with 5 %. ABB [names](https://library.e.abb.com/public/0ef4e62fd124463eafcf33d55b741b15/Harmonics_in_HVAC_applications_EN_REV%20A.pdf) 35 to 45 % for drives with 3 to 5 % (page 9).
- **DC link.** When a breaker cuts the drives off, their DC voltage falls as the energy of the capacitors tells, and the inverters stop within 1 % of the time that follows from it.
- **Start with harmonics.** For 200 random sets of data, also close to resonance, the powers and voltages in the first cycle are within 0.2 % of those that a run from zero reaches after 0.7 s.

The [tests](../tests/test_data_center.py) also compare the powers at the start for eight sets of data, the ways back of PERC2, RMS values, a breaker that opens and closes, and HHL with sparse LU. [Those for the drives](../tests/test_vfd.py) start them beside motors, a composite load, generators and inverters. To repeat the comparisons, run

```sh
python -m pip install -e ".[test]"
python examples/validate_data_center.py --out benchmark-run
```

We have not compared the model with PSS/E or with measurements of a data center yet.

## Against PSCAD

[DC-EMT](https://arxiv.org/abs/2611.10179) is an open model of a data center for PSCAD, by X. Zhao, Y. Tang and J. Zhao. It is made of its parts: 40 power supplies of 1.5 MVA with their rectifiers, DC links, batteries and inverters, the servers behind them, and 40 drives with diode bridges and motors. PSCAD/EMTDC 5.0.2 ran it through four voltage dips that begin at 5 s. Before them the power supplies take 36.7 MW, the drives 10.2 MW and a static load 10 MW.

In qtransient one element stands for all of this behind the same grid voltage, first with a constant power for the drives (`qt.PERC1`) and then with their diode bridges (`qt.VFD`). The data follow from the parameters of the PSCAD project. Only the powers before the dip come from PSCAD's results.

For each dip the table has the voltage that is left and how long it stays there. After a dip to 45 % it takes another 2.75 s to rise, and after the others at most 0.04 s. Then come the times at which the power supplies leave the grid and begin to return, first in PSCAD and then in qtransient. The last two columns have the largest difference between the powers from the grid, for both kinds of drives.

| Dip | Leave (s) | Return (s) | Constant power (MW) | Diode bridge (MW) |
| --- | --- | --- | ---: | ---: |
| 45 %, 1 s | 5.260, 5.258 | 9.259, 9.260 | 10.1 | 4.7 |
| 45 %, 1 s, slow return | 5.260, 5.258 | 9.259, 9.260 | 10.1 | 4.7 |
| 60 %, 2 s | 5.719, 5.718 | 8.039, 8.040 | 27.9 | 3.3 |
| 70 %, 0.3 s | never | | 25.2 | 2.0 |

![Power from the grid in PSCAD and in qtransient, in two voltage dips and a pulse of the servers](../examples/pscad/pscad_data_center.png)

Both kinds tell how much load the grid loses and when it returns. They differ for 0.2 s after each change of the voltage:

- **Drives in a dip.** When the voltage falls, their diodes block, and the motors live on the DC capacitors for up to 0.15 s. When the voltage jumps back, the capacitors charge, and the data center takes 79.6 MW instead of 57 MW for a moment. With `qt.VFD()` the peak is 79.5 MW, and with a constant power there is none.
- **DC voltage of the drives.** With `qt.VFD()` it stays within 3.2 V of PSCAD's 674 V in the last dip, within 15 V in the third and within 41 V in the deepest ones.
- **What remains.** At a low DC voltage the motors of DC-EMT take less power, 7.8 MW instead of 10.1 MW, so in the deepest dip their capacitors last 16 ms longer. The power supplies take up to 2.3 MW more for a moment while they charge their DC links again.
- **Pulses.** From 12 s on the servers compute in pulses. In DC-EMT the power from the grid follows some hundredths of a second later and overshoots by up to 20 %. In qtransient it follows `it_load` at once, so the difference reaches 28 MW for a moment. With `tbp_s=0.03` it falls to 14 MW.
- **Times of the curve.** DC-EMT counts the time since the voltage left its normal range, and PERC2 the time below each limit. The script converts one into the other. Without this the supplies would leave 19 ms later in the third dip.

Both powers pass a meter with a time constant of 20 ms, as in the PSCAD project. The time step was 10 µs in PSCAD and 50 µs in qtransient. With half the step PSCAD's power changes by at most 0.5 MW. With 20 µs that of qtransient changes by at most 0.06 MW in the last dip.

The [PSCAD output](../examples/pscad/results) is archived with [every difference](../examples/pscad/pscad_data_center_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_data_center_with_pscad.py --out benchmark-run
```

The [script that ran the dips](../examples/pscad/run_data_center_benchmark.py) needs Windows with PSCAD 5 and its Python library `mhi.pscad`. It also needs two files of [DC-EMT](https://github.com/xingyuz-phd/Generic-EMT-Modeling-of-Data-Center-Load), which are not part of qtransient. Its first lines say where to put them. Close all PSCAD windows first, because an open one can hold the license, and double-click `run_data_center_benchmark.bat`.

## Speed

| Run | Time per step |
| --- | ---: |
| One data center | 0.04 ms |
| 5 data centers | 0.12 ms |
| 20 data centers | 0.38 ms |
| IEEE 39-bus system with ten generators | 0.24 ms |
| The same with three data centers | 0.33 ms |

These are medians of seven runs with 2,000 steps, for the grid of five runs with 1,000 steps, on one thread of a cloud machine with an Intel Xeon processor at 2.3 GHz and Python 3.13. With `qt.VFD()` a step takes 1.3 times as long for one data center, 1.5 times for 20 and twice as long in the grid with three. The start in steady state then takes about 0.3 s for each data center, and 2.4 s in the grid.

## Limits

- **All power supplies act alike.** A real data center has many of them, which do not cease at the same instant. Several data centers with different data at one bus come closer.
- **No DC links and batteries in detail.** The battery gives what the grid does not, for as long as it takes. For one converter with its DC link, use [`add_grid_following_inverter` and `add_battery`](battery.md).
- **One bridge for all drives.** With `qt.VFD()` all drives act alike, and their harmonics add up. In a real data center drives with different loads and reactors, and transformers with different vector groups, cancel a part of them. The speed and the torque of the motors are not in the model. Their power stays constant as long as the inverters can carry the current.
- **Motors beside a diode bridge.** Each change of a diode takes a little of the flux of an [induction motor](induction_motor.md) at the same bus. In our example the motor takes 1 % more reactive power than it should at a time step of 46 µs, 0.3 % at 23 µs and 0.1 % at 12 µs.
- **No backup generators.** They need more than 5 s to start according to NERC's reference (page 10), and they do not feed the grid.
- **No switching ripple.** The rectifiers of the power supplies draw sinusoidal currents. Harmonics come only from `qt.VFD()`.
- **Motors directly at the grid** are missing. Add an [induction motor](induction_motor.md) or a [composite load](composite_load.md) at the same bus.
- **DYR files.** The reader does not know records of PERC1 and PERC2 yet. Give the data with `loads` instead ([limits of the reader](psse.md#limits-of-the-reader)).
- **Unbalanced operation at the start.** With unbalanced voltages the first cycles are not quite steady.
- **No voltage tolerance.** Circuits with a data center run without `accuracy`.
