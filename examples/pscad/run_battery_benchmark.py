#!/usr/bin/env python3
"""Draw a battery and a storage plant in PSCAD/EMTDC and run them.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_battery_benchmark.bat. It creates two new cases in a new
folder ``pscad_cases_<time>``, runs each case with four time steps, writes
``results\\pscad_bt_<case>.csv`` and unloads the cases. It does not change PSCAD
settings. A log goes to ``battery_benchmark.log``.

The battery is the one of PSCAD's master library. Ten points give its voltage at
ten states of charge. Its resistance is drawn outside, in series with a resistor
and a capacitor in parallel. In the first case a current source discharges and
charges it. In the second it feeds the inverter of
run_grid_following_benchmark.py through a cable and a capacitor. There the
bridge takes its power from the DC side, and the DC voltage limits what it can
give. About fifty more blocks do that. The battery is almost empty, and two phases
of the grid voltage rise for a tenth of a second.
"""

from __future__ import annotations

import math
import sys
from functools import partial

import run_grid_following_benchmark as gf
import run_transformer_benchmark as tx
from run_grid_following_benchmark import HERE, INVERTER, ammeter, in_line
from run_pscad_benchmark import ELECTRICAL, INPUT, SCRATCH, describe, log, move_port_to, ports_of, value_text
from run_transformer_benchmark import voltmeter, wire

# State of charge in percent and open-circuit voltage in V: 200 lithium-ion cells in series
TABLE = [(100, 820.6), (80, 789.2), (60, 768.2), (40, 754.6), (30, 749.5), (20, 745.0), (15, 742.1), (10, 734.9),
         (5, 703.3), (0, 530.8)]
NOMINAL_V = 760.0
BATTERY = dict(r_ohm=10e-3, rc=(5e-3, 4.0), cable=(1e-3, 30e-6), farad=10e-3)  # ohm, F, H
HOLD = 0.98  # share of the largest bridge voltage that the current references use
CASES = [
    # Charge in Ah and state of charge at the start. The current is the sum of ramps (kA, start and end)
    ("discharge", dict(end=1.0, spacing_us=1000.0, ah=1.0, soc=25.0,
                       pulses=[(1.2, 50e-3, 100e-3), (-1.8, 600e-3, 650e-3)])),
    ("storage", {**gf.SAG, "ah": 0.5, "soc": 25.0, "depth": 1.12, "phases": "BC", "shift_deg": 0.0}),
]
DC = ("I_BT", "V_DC", "SOC")  # battery current in kA, DC voltage in kV, state of charge in percent
SIGNALS = {"discharge": DC, "storage": (*gf.SIGNALS, *DC)}


def controls(canvas, data, c):
    """The controls of the other script on a bridge that takes its power from the DC side."""
    b = gf.references(canvas, data, c)
    square = lambda x, out: b("square", {"DPath": "1", "Dim": "1"}, [x], [out])
    root = lambda x, out: b("sqrt", {"DPath": "1", "Dim": "1"}, [x], [out])
    largest = lambda x, y, out: b("maxmin", {}, [x, y], [out])
    # Largest voltage of the bridge, as the peak value of a phase
    b.gain("V_DC", 1 / math.sqrt(3), "TOP")
    # Smallest reactive current with which this voltage can hold the active current
    x, z = c["w"] * c["henry"], math.hypot(c["r"], c["w"] * c["henry"])
    b.gain("LV", x / z ** 2, "NI")
    b.gain("LV", c["r"] / z ** 2, "NR")
    b.add("NX", PL=1, NR=1)
    square("NX", "NS")
    b.gain("TOP", HOLD / z, "NO")
    square("NO", "NT")
    b.add("NU", NT=1, NS=-1)
    b.limit("NU", 0, 1e6, "NV")
    root("NV", "NW")
    b.add("NQ", NI=1, NW=-1)
    largest("QL", "NQ", "NM")
    # The current limit gives the active part what is left
    b.limit("NM", -c["limit"], c["limit"], "QF")
    square("QF", "FS")
    b.add("FR", LS=1, FS=-1)
    b.limit("FR", 1e-12, 1e6, "FT")
    root("FT", "FM")
    b.div("PL", "FM", "FP")
    b.limit("FP", -1, 1, "FQ")
    b.mult("FQ", "FM", "PF")
    # What the current controllers ask of the bridge
    b.to_dq(["I_A", "I_B", "I_C"], "TH", "ID", "IQ")
    b.add("ED", PF=1, ID=-1)
    b.add("EQ", QF=1, IQ=-1)
    kp, ki = c["henry"] / INVERTER["current_s"], c["r"] / INVERTER["current_s"]
    b.gain("W", c["henry"], "XL")
    b.mult("XL", "IQ", "DD")
    b.mult("XL", "ID", "DQ")
    for axis, sign in (("D", -1), ("Q", 1)):
        b.gain("E" + axis, kp, "K" + axis)
        b.add("A" + axis, **{"V" + axis: 1, "K" + axis: 1, "D" + axis: sign})
        b.add("B" + axis, **{"A" + axis: 1, "Y" + axis: 1})
        square("B" + axis, "SQ" + axis)
    # What it gives: the same direction and at most the largest voltage
    b.add("SZ", SQD=1, SQQ=1)
    root("SZ", "SY")
    b.limit("SY", 1e-6, 1e6, "SX")
    largest("SX", "TOP", "SM")
    for axis in "DQ":
        b.div("B" + axis, "SM", "M" + axis)
        b.mult("M" + axis, "TOP", "O" + axis)
        # The integral part follows the reference that this voltage can reach
        b.add("U" + axis, **{"O" + axis: 1, "B" + axis: -1})
        b.gain("U" + axis, 1 / kp, "T" + axis)
        b.add("H" + axis, **{"E" + axis: 1, "T" + axis: 1})
        b.gain("H" + axis, ki, "J" + axis)
        b.integral("J" + axis, "Y" + axis)
        b.mult("M" + axis, "I" + axis, "C" + axis)
    b.to_abc("OD", "OQ", "TH", ["VBA", "VBB", "VBC"])
    # DC current that gives the power of the bridge
    b.add("CS", CD=1, CQ=1)
    b.gain("CS", math.sqrt(0.75), "I_DC")
    return b


def battery(canvas, data):
    """The battery with its resistances. Returns the point where the cable or the current source begins."""
    x, y = 112, 74
    part = canvas.create_component("master:battery", *SCRATCH)
    table = {}
    for k, (soc, volts) in enumerate(TABLE, 1):
        table.update({f"SOCv{k}": f"{soc} [%]", f"V{k}": f"{volts / NOMINAL_V:.12g} [pu]",
                      f"SOCr{k}": f"{soc} [%]", f"R{k}": "1e-9 [pu]"})
    part.parameters(parameters={"Name": "BAT1", "Type": "1", "Enom": f"{NOMINAL_V / 1e3} [kV]",  # tabular data
                                "Qrated": f"{data['ah'] / 1e3!r} [kA*hr]", "Inom": "100 [%]",
                                "SOCint": f"{data['soc']} [%]", "SOC": gf.signal("SOC"), **table})
    log.info("  battery: %s", part.parameters())
    plus, minus = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)  # the upper terminal is the positive one
    if plus.x != minus.x:
        raise RuntimeError(f"unexpected terminals of the battery: {describe(part)}")
    move_port_to(part, plus, (x, y + 4))
    plus, minus = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    wire(canvas, (x, plus.y), (x, y), (x + 4, y))
    wire(canvas, (x, minus.y), (x, minus.y + 4))
    tx.ground(canvas, (x, minus.y + 4))
    end = ammeter(canvas, "I_BT", (x + 4, y))
    wire(canvas, (end.x, y), (end.x + 4, y))
    end = in_line(canvas, "master:resistor", {"R": value_text("R", BATTERY["r_ohm"])}, (end.x + 4, y))
    left = end.x + 4
    wire(canvas, (end.x, y), (left, y), (left + 4, y))
    wire(canvas, (left, y), (left, y - 6), (left + 4, y - 6))
    ohm, farad = BATTERY["rc"]
    one = in_line(canvas, "master:resistor", {"R": value_text("R", ohm)}, (left + 4, y))
    two = in_line(canvas, "master:capacitor", {"C": value_text("C", farad)}, (left + 4, y - 6))
    right = max(one.x, two.x) + 4
    wire(canvas, (one.x, y), (right, y), (right + 4, y))
    wire(canvas, (two.x, y - 6), (right, y - 6), (right, y))
    return right + 4, y


def dc_current(canvas, blocks, name, at):
    """A current source that takes the signal ``name`` in kA from ``at`` to ground."""
    part = canvas.create_component("master:src_ccin_1", *SCRATCH, 3)
    part.parameters(parameters={"Name": "IDC", "Cntrl": "1"})
    top, bottom = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    if top.x != bottom.x or (bottom.x, bottom.y) != tuple(part.location):  # it pushes a current out at its location
        raise RuntimeError(f"unexpected terminals of the current source: {describe(part)}")
    move_port_to(part, top, (at[0], at[1] + 4))
    top, bottom = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    wire(canvas, at, (top.x, top.y))
    wire(canvas, (bottom.x, bottom.y), (bottom.x, bottom.y + 4))
    tx.ground(canvas, (bottom.x, bottom.y + 4))
    (pin,) = [p for p in part.ports().values() if int(p.type) == INPUT]
    blocks.label(pin, name, tuple(part.location))


def build(canvas, short, data):
    """Draw one case. Returns the names of the signals to save."""
    if short == "discharge":
        canvas.parameters(size="34X44")
        blocks = gf.Blocks(canvas)
        blocks("time-sig", {}, [], ["TM"])
        for k, (level, start, end) in enumerate(data["pulses"]):
            blocks.ramp(start, end, f"R{k}")
            blocks.gain(f"R{k}", level, f"L{k}")
        blocks.add("I_DC", L0=1, L1=1)
        x, y = battery(canvas, data)
    else:
        blocks = gf.build_case(canvas, data, controls)
        x, y = battery(canvas, data)
        ohm, henry = BATTERY["cable"]
        end = in_line(canvas, "master:resistor", {"R": value_text("R", ohm)}, (x, y))
        wire(canvas, (end.x, y), (end.x + 4, y))
        end = in_line(canvas, "master:inductor", {"L": value_text("L", henry)}, (end.x + 4, y))
        wire(canvas, (end.x, y), (end.x + 4, y))
        x = end.x + 4
        tx.shunt(canvas, "C", BATTERY["farad"], (x, y))
    voltmeter(canvas, "V_DC", (x, y))
    wire(canvas, (x, y), (x + 8, y))
    dc_current(canvas, blocks, "I_DC", (x + 8, y))
    gf.channels(canvas, blocks, SIGNALS[short])
    return SIGNALS[short]


run_case = partial(gf.run_case, prefix="bt_", build=build)

if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "battery_benchmark.log"))
