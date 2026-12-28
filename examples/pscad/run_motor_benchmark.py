#!/usr/bin/env python3
"""Draw induction motors in PSCAD/EMTDC and run them.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_motor_benchmark.bat. It creates two new cases in a new
folder ``pscad_cases_<time>``, runs each case with four time steps, writes
``results\\pscad_mo_<case>.csv`` and unloads the cases. It does not change PSCAD
settings. A log goes to ``motor_benchmark.log``.

Both motors of PSCAD's master library run. In the first case the wound rotor
machine with a short-circuited rotor stands for a motor with one cage. It starts
from standstill. In the second case the squirrel cage machine has two cages and
turns from the beginning. It keeps its speed until 0.3 s and then rides through a sag
of two phases. In both cases the torque of the load grows with the square of the
speed. The grid is three sources behind resistance and inductance.

PSCAD lets the currents of both machines grow from zero to their full size during the
first 50 ms of a run. So the voltage of the grid stays at zero until 0.1 s and then
rises within 20 ms.
"""

from __future__ import annotations

import math
import sys
from functools import partial

import run_grid_following_benchmark as gf
import run_transformer_benchmark as tx
from run_grid_following_benchmark import HERE, ammeter, driven_source, in_line
from run_pscad_benchmark import INPUT, describe, log, port_named, ports_of, value_text
from run_transformer_benchmark import ROWS, voltmeter, wire

HZ, RISE = 60.0, (0.1, 0.12)  # Hz, s
FALL = (0.4, 0.405, 0.5, 0.505)  # s, the sag begins, is complete, ends and is over
CASES = [
    # Motor in VA, V, per unit and seconds, load at synchronous speed, speed at the start and until when it stays
    # constant, short-circuit power and X/R of the grid, what is left of the voltage in the sag and its phases
    ("start", dict(end=1.04, spacing_us=800.0, va=37.3e3, volts=460.0, stator=(0.01534, 0.05324), core=2.3057,
                   rotor=(0.04019, 0.05324), second=None, h=0.7916, load=0.9, speed=0.0, until=0.0, mva=1.0,
                   x_over_r=5.0, depth=1.0, phases="")),
    ("sag", dict(end=0.88, spacing_us=800.0, va=450e3, volts=4160.0, stator=(0.066, 0.046), core=3.86,
                 rotor=(0.298, 0.122), second=(0.018, 0.105), h=0.2653, load=0.8, speed=0.984, until=0.3, mva=10.0,
                 x_over_r=10.0, depth=0.4, phases="BC")),
]
#: Currents from the motor to the grid in kA, voltages at the motor in kV, speed and torque of the motor in per unit
SIGNALS = ("I_MA", "I_MB", "V_TA", "V_TB", "V_TC", "W_M", "T_E")
UNITS = {"I": "kA", "V": "kV", "W": "pu", "T": "pu"}


def grid(data):
    """Resistance and inductance of each phase."""
    ohm = data["volts"] ** 2 / (data["mva"] * 1e6) / math.hypot(1, data["x_over_r"])
    return ohm, ohm * data["x_over_r"] / (2 * math.pi * HZ)


def signals(canvas, data):
    """Voltages of the grid, and what the motor needs: speed, mode and torque of the load."""
    b = gf.Blocks(canvas)
    b("time-sig", {}, [], ["TM"])
    b.const(0, "NIL")
    b.ramp(*RISE, "RS")
    b.ramp(FALL[0], FALL[1], "SB")
    b.ramp(FALL[2], FALL[3], "SE")
    b.add("SG", SB=1, SE=-1)
    b.gain("SG", 1 - data["depth"], "SD")
    b.add("MS", RS=1, SD=-1)
    b.gain("TM", 2 * math.pi * HZ, "GW")
    b.const(data["volts"] * math.sqrt(2 / 3) / 1e3, "VP")
    b.to_abc("VP", "NIL", "GW", ["UA", "UB", "UC"])
    for phase in "ABC":
        b.mult("U" + phase, "MS" if phase in data["phases"] else "RS", "VG" + phase)
    b.const(data["speed"], "WS")
    # 1 while the speed is given, 0 when it follows the torques
    b("compare", {"X": repr(data["until"] or -1.0), "OL": "1", "OH": "0", "INTR": "0", "Dim": "1", "conv": "1"},
      ["TM"], ["MD"])
    b("square", {"DPath": "1", "Dim": "1"}, ["W_M"], ["WW"])
    b.gain("WW", data["load"], "TL")
    return b


def motor(canvas, blocks, data, at):
    """The motor with its terminals on the right. Returns them by phase."""
    pu = lambda value: f"{value!r} [pu]"
    w = f"{2 * math.pi * HZ!r} [rad/s]"
    common = {"Name": "M1", "MM": "0", "View": "0", "J": f"{2 * data['h']!r} [s]", "D": pu(0.0),
              "R1": pu(data["stator"][0]), "R2": pu(data["rotor"][0])}
    if data["second"]:
        phase_kv = data["volts"] / math.sqrt(3) / 1e3
        part = canvas.create_component("master:sqc100", *at)
        part.parameters(parameters={
            **common, "Cnfg": "1", "NOM": "1.0", "Iter": "1", "MSat": "0", "LSat": "0", "OMO": w,
            "Vbase": f"{phase_kv!r} [kV]", "Ibase": f"{data['va'] / 3e6 / phase_kv!r} [kA]",
            "R3": pu(data["second"][0]), "XL0": pu(data["stator"][1]), "XM0": pu(data["core"]),
            "X230": pu(data["rotor"][1]), "X3": pu(data["second"][1]), "SP": "W_M", "Telec": "T_E"})
    else:
        part = canvas.create_component("master:wound_rotor", *at)
        part.parameters(parameters={
            **common, "ERC": "0", "SNP": "1", "Cage": "0", "Msat": "0", "Lsat": "0", "OMEG": w, "TRN": "1.0",
            "Pbase": f"{data['va'] / 1e6!r} [MVA]", "Vbase": f"{data['volts'] / 1e3!r} [kV]", "Xmd": pu(data["core"]),
            "Xa": pu(data["stator"][1]), "Xkd1": pu(data["rotor"][1]), "Spd": "W_M", "Tel": "T_E"})
    log.info("  motor %s: %s", describe(part), part.parameters())
    pins = {p.name.upper(): p for p in part.ports().values() if int(p.type) == INPUT}
    for name, label in (("SPI", "WS"), ("SW", "MD"), ("TMI", "TL")):
        blocks.label(pins[name], label, tuple(part.location))
    return {phase: port_named(part, "N" + phase) for phase in ROWS}


def build(canvas, short, data):
    """Draw one case. Each phase is a row from the motor on the left to its source on the right."""
    canvas.parameters(size="34X44")
    blocks = signals(canvas, data)
    ohm, henry = grid(data)
    ends = motor(canvas, blocks, data, (28, ROWS["B"]))
    for phase, y in ROWS.items():
        port = ends[phase]
        wire(canvas, (port.x, port.y), (36, port.y), (36, y), (42, y), (46, y))
        voltmeter(canvas, "V_T" + phase, (42, y))
        end = ammeter(canvas, "I_M" + phase, (46, y))
        wire(canvas, (end.x, y), (52, y))
        end = in_line(canvas, "master:inductor", {"L": value_text("L", henry)}, (52, y))
        wire(canvas, (end.x, y), (58, y))
        far = driven_source(canvas, blocks, ohm, "G" + phase, "VG" + phase, (58, y), False)
        wire(canvas, (far.x, far.y), (far.x, far.y + 4))
        tx.ground(canvas, (far.x, far.y + 4))
    for k, name in enumerate(SIGNALS):
        channel = canvas.create_component("master:pgb", 110 + 18 * (k % 3), 30 + 10 * (k // 3))
        channel.parameters(parameters={"Name": name, "Group": "MO", "Units": UNITS[name[0]]})
        (pin,) = ports_of(channel, INPUT)
        blocks.label(pin, name, (pin.x + 2, pin.y))
    log.info("  %d control blocks", blocks.count)
    return SIGNALS


run_case = partial(gf.run_case, prefix="mo_", build=build)

if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "motor_benchmark.log"))
