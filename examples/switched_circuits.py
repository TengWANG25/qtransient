"""Run a three-phase shunt fault and a synchronous buck on a fixed time grid."""

import numpy as np

import qtransient as qt
from qtransient.switching import ResistanceEvent, simulate_switched, synchronous_buck


def three_phase_fault():
    """Uncoupled 50 Hz grounded-wye branches with a finite phase A fault."""
    c = qt.Circuit("grounded wye")
    for phase, angle in zip("abc", (0, -120, 120)):
        src, mid = "src_" + phase, "mid_" + phase
        c.add_voltage_source("Vs_" + phase, src, "0", qt.sine(230*np.sqrt(2), 50, angle))
        c.add_resistor("line_" + phase, src, mid, 1)
        c.add_inductor("L_" + phase, mid, phase, 2e-3)
        c.add_resistor("load_" + phase, phase, "0", 20)
        c.add_resistor("shunt_" + phase, phase, "0", 1e6)
    events = [ResistanceEvent(.020, "shunt_a", .25), ResistanceEvent(.040, "shunt_a", 1e6)]
    return c, events


def main():
    c, events = three_phase_fault()
    grid = simulate_switched(c, 20e-6, .060, events)
    # The .020 s sample ends the healthy interval. The .040 s sample
    # is still in the faulted interval. Each window spans one full cycle.
    rms = [np.sqrt(np.mean(part**2)) for part in np.split(grid.v("a")[1:], 3)]
    print("Phase A RMS before, during and after the shunt fault (V)")
    print("  " + "  ".join(f"{value:.3f}" for value in rms))
    print(f"Peak fault-branch current {np.max(np.abs(grid.i('shunt_a'))):.3f} A")
    print(f"Maximum current imbalance {grid.residual_inf_a.max():.3g} A")

    c, events = synchronous_buck()
    buck = simulate_switched(c, 2e-6, .010, events)
    last_cycle = buck.v("out")[-50:]
    print("24 V synchronous buck at 40% duty, 10 kHz")
    print(f"  Final cycle mean {last_cycle.mean():.6f} V")
    print(f"  Sampled peak-to-peak ripple {np.ptp(last_cycle):.6f} V")
    print(f"  Matrix preparations {len(buck.solver['segments'])}")


if __name__ == "__main__":
    main()
