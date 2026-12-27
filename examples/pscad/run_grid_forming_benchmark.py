#!/usr/bin/env python3
"""Draw a grid-forming inverter in PSCAD/EMTDC and run it.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_grid_forming_benchmark.bat. It creates three new cases in a
new folder ``pscad_cases_<time>``, runs each case with four time steps, writes
``results\\pscad_gm_<case>.csv`` and unloads the cases. It does not change
PSCAD settings. A log goes to ``grid_forming_benchmark.log``.

The bridge, the filter and the grid are those of run_grid_following_benchmark.py.
About ninety blocks of the master library form the droops, the control of the
voltage and the limit of the current. The voltages of the grid and of the inverter
rise together within 50 ms. In the first case the grid then disappears, and its
impedance remains as the load of an island. In the second case the voltage of the
grid falls and turns for a tenth of a second. In the third case the grid is strong,
the droop is steep and the inverter measures its power too fast.
"""

from __future__ import annotations

import sys
from functools import partial

import run_grid_following_benchmark as gf
import run_transformer_benchmark as tx
from run_grid_following_benchmark import HERE, SIGNALS

# Per-unit values and time constants: the default values of the package. Bridge and filter are in the other script
INVERTER = dict(limit=1.2, q_droop=0.05, q_filter_s=0.01, voltage_filter_s=0.01, loop_s=0.17, grow_s=5e-3)
RISE = 50e-3  # s until the voltages have their full size
# Each case: short-circuit ratio of the grid, set-point of the power as (level, start and end of its ramp), droop, time
# constant with which the power is measured, and what happens to the voltage of the grid during its sag
CASES = [
    ("island", dict(end=0.5, rise=RISE, scr=1.0, x_over_r=0.5, power=(0.4, 60e-3, 70e-3), droop=0.01, p_filter_s=0.01,
                    fall=(200e-3, 205e-3, 9.0, 9.1), depth=0.0, phases="ABC", shift_deg=0.0)),
    ("sag", dict(end=0.4, rise=RISE, scr=5.0, x_over_r=10.0, power=(0.8, 60e-3, 80e-3), droop=0.03, p_filter_s=0.01,
                 fall=(200e-3, 205e-3, 300e-3, 305e-3), depth=0.4, phases="ABC", shift_deg=-20.0)),
    ("fast_filter", dict(end=0.25, rise=RISE, scr=20.0, x_over_r=10.0, power=(0.5, 50e-3, 150e-3), droop=0.05,
                         p_filter_s=2e-3, fall=(9.0, 9.1, 9.2, 9.3), depth=1.0, phases="ABC", shift_deg=0.0)),
]


def controls(canvas, data, c):
    """The signals of the grid and the controls of the inverter, in kV, kA, MW and Mvar."""
    b, inv = gf.grid(canvas, data, c), INVERTER
    limit, gain = inv["limit"] * c["amps"], gf.INVERTER["current_s"] / c["henry"]

    def lag(x, seconds, out):
        b("realpole", {"Limit": "0", "COM": "Real_Pole", "Reset": "0", "YO": "0.0", "G": "1.0", "T": f"{seconds!r} [s]",
                       "Max": "1.0E6", "Min": "-1.0E6", "Dim": "1"}, [x], [out])

    def size(x, y, out):
        """The length of a vector with these two components."""
        for name in (x, y):
            b("square", {"DPath": "1", "Dim": "1"}, [name], [f"{out}_{name}"])
        b.add(out + "_S", **{f"{out}_{x}": 1, f"{out}_{y}": 1})
        b("sqrt", {"DPath": "1", "Dim": "1"}, [out + "_S"], [out])

    # Voltage at the terminals and current of the bridge in the frame of the inverter
    b.to_dq(["V_TA", "V_TB", "V_TC"], "TH", "VD", "VQ")
    b.to_dq(["I_A", "I_B", "I_C"], "TH", "ID", "IQ")
    # The current behind the capacitors gives the power of the terminals
    for axis, other, sign in (("D", "Q", 1), ("Q", "D", -1)):
        b.gain("V" + axis, c["shunt"].real, "G" + axis)
        b.gain("V" + other, c["shunt"].imag, "C" + axis)
        b.add("O" + axis, **{"I" + axis: 1, "G" + axis: -1, "C" + axis: sign})
    for out, (one, two), sign, seconds in (("P", ("D", "Q"), 1, data["p_filter_s"]),
                                           ("Q", ("Q", "D"), -1, inv["q_filter_s"])):
        b.mult("V" + one, "OD", out + "1")
        b.mult("V" + two, "OQ", out + "2")
        b.add(out + "3", **{out + "1": 1, out + "2": sign})
        b.gain(out + "3", 1.5, out + "M")
        lag(out + "M", seconds, out + "F")
    # Droops: the frequency with its angle, and what the voltage at the terminals should be
    level, start, end = data["power"]
    b.ramp(start, end, "PB")
    b.gain("PB", level * c["mva"], "PO")
    b.add("PE", PO=1, PF=-1)
    b.gain("PE", c["w"] * data["droop"] / c["mva"], "WS")
    b.const(c["w"], "WN")
    b.add("W", WS=1, WN=1)
    b.integral("W", "TH")
    b.gain("QF", c["volts"] * inv["q_droop"] / c["mva"], "VF")
    b.add("VR", VP=1, VF=-1)
    # The voltage of the source rises at the start. Then a control corrects the voltage at the terminals
    b.add("EV", VR=1, VS=-1)
    b.gain("EV", 1 / inv["loop_s"], "ER")
    b.const(c["volts"] / RISE, "EU")
    b("compare", {"X": repr(RISE), "OL": "0", "OH": "1", "INTR": "0", "Dim": "1", "conv": "1"}, ["TM"], ["UP"])
    b("select", {"A": "1", "DPath": "1", "COM": "Selector", "Dim": "1"}, ["ER", "EU", "UP"], ["EI"])
    b.integral("EI", "VE")
    # Voltage across the filter, and the same with the reactance as far as it has grown
    b.const(1, "ONE")
    b.add("MO", ONE=1, MR=1)
    b.gain("W", c["henry"], "XL")
    for axis, other, sign in (("D", "Q", -1), ("Q", "D", 1)):
        b.gain("I" + axis, c["r"], "R" + axis)
        b.mult("XL", "I" + other, "X" + axis)
        b.add("D" + axis, **{"R" + axis: 1, "X" + axis: sign})
        b.mult("MO", "D" + axis, "N" + axis)
    # With this reference a current controller gives the voltage of the source. The limit shortens it
    b.add("FD", VE=1, VD=-1, ND=-1)
    b.add("FQ", VQ=-1, NQ=-1)
    for axis in "DQ":
        b.gain("F" + axis, gain, "H" + axis)
        b.add("J" + axis, **{"I" + axis: 1, "H" + axis: 1})
    size("JD", "JQ", "JS")
    b.const(limit, "LM")
    b("maxmin", {}, ["JS", "LM"], ["JM"])
    b.div("LM", "JM", "JF")
    for axis in "DQ":
        b.mult("JF", "J" + axis, "K" + axis)
        b.add("M" + axis, **{"K" + axis: 1, "I" + axis: -1})
        b.gain("M" + axis, 1 / gain, "L" + axis)
        b.add("E" + axis, **{"V" + axis: 1, "D" + axis: 1, "L" + axis: 1})
    b.to_abc("ED", "EQ", "TH", ["VBA", "VBB", "VBC"])
    # The control of the voltage sees what the terminals would have without the limit
    b.add("AD", VD=1, VE=1, ED=-1)
    b.add("AQ", VQ=1, EQ=-1)
    size("AD", "AQ", "AS")
    lag("AS", inv["voltage_filter_s"], "VS")
    # The reactance grows until the source drives no more than the limit
    b.add("YD", VE=1, VD=-1)
    size("YD", "VQ", "YS")
    b.const(c["r"], "RF")
    size("RF", "XL", "ZS")
    b.gain("ZS", limit, "ZL")
    b.div("YS", "ZL", "YR")
    b.add("YN", YR=1, ONE=-1)
    b.limit("YN", 0, 1e6, "YP")
    lag("YP", inv["grow_s"], "MR")
    return b


def build(canvas, short, data):
    """Draw one case. Returns the names of the signals to save."""
    gf.channels(canvas, gf.build_case(canvas, data, controls), SIGNALS)
    return SIGNALS


run_case = partial(gf.run_case, prefix="gm_", build=build)

if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "grid_forming_benchmark.log"))
