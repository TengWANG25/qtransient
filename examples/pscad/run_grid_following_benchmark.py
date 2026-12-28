#!/usr/bin/env python3
"""Draw a grid-following inverter in PSCAD/EMTDC and run it.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_grid_following_benchmark.bat. It creates three new cases in
a new folder ``pscad_cases_<time>``, runs each case with four time steps, writes
``results\\pscad_gf_<case>.csv`` and unloads the cases. It does not change
PSCAD settings. A log goes to ``grid_following_benchmark.log``.

The inverter is drawn the way a user would do it, from about seventy blocks of the
master library: three sources that follow a signal stand for the averaged
bridge, behind the inductors of the filter. Blocks form the phase-locked loop,
the voltage filter, the current references with their limit and the PI current
controllers. The grid is three more sources behind resistance and inductance.
They grow from zero within 20 ms. In two cases they fall for a tenth of a second.
In the third the grid is weak and the loop is fast.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import run_transformer_benchmark as tx
from run_pscad_benchmark import (ELECTRICAL, INPUT, RESULTS, SCRATCH, describe, log, move_port_to, port_named, ports_of,
                                 safe, source_params, two_terminal, value_text, wait_until_idle)
from run_transformer_benchmark import ROWS, voltmeter, wire

HERE = Path(__file__).resolve().parent
OUTPUT = 2  # mhi.pscad.types.NodeType.OUTPUT

STEPS_US, SPACING_US = (50.0, 20.0, 10.0, 5.0), 400.0  # time steps and spacing of the saved samples
HZ, RISE = 60.0, 20e-3
# Rated power and voltage, then per-unit values and time constants: the default values of the package
INVERTER = dict(va=1e6, line_v=480.0, x=0.15, r=0.005, b=0.05, damping=0.5, current_s=1e-3, filter_s=5e-3, limit=1.1)
FALL = (160e-3, 165e-3, 260e-3, 265e-3)  # s, the sag begins, is complete, ends and is over
# Each case: short-circuit ratio, speed of the loop, set-points as (level, start and end of their ramp), what is left
# of the grid voltage during the sag, the phases that sag, and the shift of the angle of the grid during the sag
SAG = dict(end=0.36, scr=5.0, x_over_r=10.0, pll_hz=10.0, p=(0.8, 60e-3, 70e-3), q=(0.3, 120e-3, 125e-3))
CASES = [
    ("sag", {**SAG, "depth": 0.5, "phases": "ABC", "shift_deg": -20.0}),
    ("one_phase", {**SAG, "depth": 0.4, "phases": "A", "shift_deg": 0.0}),
    ("weak_grid", {**SAG, "end": 0.27, "scr": 1.7, "pll_hz": 50.0, "p": (0.8, 30e-3, 130e-3),
                   "q": (0.2, 30e-3, 130e-3), "depth": 1.0, "phases": "ABC", "shift_deg": 0.0}),
]
SIGNALS = ("I_GA", "I_GB", "V_TA", "V_TB", "V_TC", "W")  # currents from the grid in kA, voltages in kV, rad/s
COLUMNS, X_FIRST, Y_FIRST, DX, DY = 10, 14, 112, 16, 12  # where the blocks go, grid units
Q_LEADS = "-1"  # value of dqorder in PSCAD's dq0 transformation for a q axis 90 degrees ahead of the d axis


def signal(name):
    """Name of a signal in PSCAD, which declares it in Fortran beside variables of its own, such as SS and DELT."""
    return name if "_" in name else "S_" + name


class Blocks:
    """Control blocks in rows below the network. Data labels of the same name join them."""

    def __init__(self, canvas):
        self.canvas, self.count = canvas, 0

    def __call__(self, defn, params, inputs, outputs):
        at = X_FIRST + DX * (self.count % COLUMNS), Y_FIRST + DY * (self.count // COLUMNS)
        self.count += 1
        part = self.canvas.create_component("master:" + defn, *at)
        if params:
            part.parameters(parameters=params)
        for _ in range(100):  # an input that the settings turn off can take PSCAD a moment to remove
            ports = part.ports().values()
            ins = sorted((p for p in ports if int(p.type) == INPUT), key=lambda p: (p.x, p.y))
            outs = sorted((p for p in ports if int(p.type) == OUTPUT), key=lambda p: (p.y, p.x))
            if len(ins) == len(inputs) and len(outs) == len(outputs):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"{defn} has the inputs {ins} and the outputs {outs}")
        for port, name in [*zip(ins, inputs), *zip(outs, outputs)]:
            if name:
                self.label(port, name, tuple(part.location))

    def label(self, port, name, centre):
        """A data label two units away from a port, on the side that faces away from its block."""
        dx, dy = port.x - centre[0], port.y - centre[1]
        at = (port.x + int(math.copysign(2, dx)), port.y) if abs(dx) >= 2 else (port.x, port.y + int(math.copysign(2, dy)))
        part = self.canvas.create_component("master:datalabel", *SCRATCH)
        part.parameters(parameters={"Name": signal(name)})
        move_port_to(part, list(part.ports().values())[0], at)
        wire(self.canvas, (port.x, port.y), at)

    # ----------------------------------------------------- one method per kind of block
    def const(self, value, out):
        self("const", {"Value": repr(float(value)), "Dim": "1"}, [], [out])

    def gain(self, x, factor, out):
        self("gain", {"G": repr(float(factor)), "COM": "Gain", "Dim": "1", "DPath": "1"}, [x], [out])

    def mult(self, x, y, out):
        self("mult", {"DPath": "1", "Dim": "1"}, [x, y], [out])

    def div(self, x, y, out):
        self("div", {"DPath": "1", "Dim": "1"}, [x, y], [out])

    def add(self, out, **signs):
        """Sum of up to three signals, each with the factor 1 or -1."""
        params = {"DPath": "1", **dict.fromkeys("ABCDEFG", "0"), "Dim": "1"}
        where = "DBF" if len(signs) == 3 else "DF"  # from left to right and from top to bottom
        for place, sign in zip(where, signs.values()):
            params[place] = str(sign)
        self("sumjct", params, list(signs), [out])

    def limit(self, x, low, high, out):
        self("hardlimit", {"UL": repr(float(high)), "LL": repr(float(low)), "COM": "Hard_Limit", "Dim": "1",
                           "Limit": "0"}, [x], [out])

    def ramp(self, start, end, out):
        """0 until ``start``, 1 from ``end`` on, a straight line between."""
        slope = 1 / (end - start)
        self.gain("TM", slope, out + "G")
        self.const(-start * slope, out + "C")
        self.add(out + "S", **{out + "G": 1, out + "C": 1})
        self.limit(out + "S", 0, 1, out)

    def integral(self, x, out):
        self("integral", {"Extrn": "0", "Reset": "0", "Mthd": "0", "INTR": "0", "INTCLR": "0", "T": "1.0 [s]",
                          "Yo": "0.0", "YRst": "0.0", "YHi": "1.0E6", "YLo": "-1.0E6"}, [x], [out])

    def pi(self, x, gain, per_second, out):
        self("pi_ctlr", {"GP": repr(gain), "TI": f"{1 / per_second!r} [s]", "YHI": "1.0E6", "YLO": "-1.0E6",
                         "YINIT": "0.0", "Mthd": "0", "INTR": "0"}, [x], [out])

    def to_dq(self, x, angle, d, q):
        self("abcdq0", {"IDir": "1", "Theta": signal(angle), "dqorder": Q_LEADS}, x, [d, q, ""])

    def to_abc(self, d, q, angle, out):
        self("abcdq0", {"IDir": "0", "Theta": signal(angle), "dqorder": Q_LEADS}, [d, q, "NIL"], out)


def constants(data):
    """What the blocks need, in kV, kA, ohms, henries, farads and seconds."""
    inv = INVERTER
    volts, amps = inv["line_v"] * math.sqrt(2 / 3) / 1e3, inv["va"] / inv["line_v"] * math.sqrt(2 / 3) / 1e3
    ohm, w = volts / amps, 2 * math.pi * HZ
    farad, damping, speed = inv["b"] / ohm / w, inv["damping"] * ohm, 2 * math.pi * data.get("pll_hz", 0.0)
    grid_r = ohm / data["scr"] / math.hypot(1, data["x_over_r"])
    return dict(volts=volts, amps=amps, w=w, r=inv["r"] * ohm, henry=inv["x"] * ohm / w, farad=farad, damping=damping,
                shunt=1 / (damping + 1 / (1j * w * farad)), grid_r=grid_r, grid_h=grid_r * data["x_over_r"] / w,
                pll_gain=math.sqrt(2) * speed / volts, pll_integral=speed ** 2 / volts,
                mva=inv["va"] / 1e6, limit=inv["limit"] * amps)


def grid(canvas, data, c):
    """The signals of the grid: magnitude and angle, then the three phases."""
    b, fall = Blocks(canvas), data.get("fall", FALL)
    b("time-sig", {}, [], ["TM"])
    b.const(0, "NIL")
    b.ramp(0, data.get("rise", RISE), "RS")
    b.ramp(fall[0], fall[1], "SB")
    b.ramp(fall[2], fall[3], "SE")
    b.add("SG", SB=1, SE=-1)
    b.gain("SG", 1 - data["depth"], "SD")
    b.add("MS", RS=1, SD=-1)
    b.gain("TM", c["w"], "GW")
    b.gain("SG", math.radians(data["shift_deg"]), "GS")
    b.add("GT", GW=1, GS=1)
    b.const(c["volts"], "VP")
    b.to_abc("VP", "NIL", "GT", ["UA", "UB", "UC"])
    for phase in "ABC":
        b.mult("U" + phase, "MS" if phase in data["phases"] else "RS", "VG" + phase)
    return b


def references(canvas, data, c):
    """The signals of the grid, the phase-locked loop and the current references PL and QL of the inverter."""
    b = grid(canvas, data, c)
    # Phase-locked loop: a proportional and an integral part, then the angle
    b.to_dq(["V_TA", "V_TB", "V_TC"], "TH", "VD", "VQ")
    b.gain("VQ", c["pll_gain"], "WP")
    b.gain("VQ", c["pll_integral"], "WG")
    b.integral("WG", "WI")
    b.const(c["w"], "WN")
    b.add("W", WP=1, WN=1, WI=1)
    b.integral("W", "TH")
    # Current references from the set-points and the filtered voltage, with the current of the capacitor
    b("realpole", {"Limit": "0", "COM": "Real_Pole", "Reset": "0", "YO": "0.0", "G": "1.0",
                   "T": f"{INVERTER['filter_s']!r} [s]", "Max": "10.0", "Min": "-10.0", "Dim": "1"}, ["VD"], ["LF"])
    b.limit("LF", 0.1 * c["volts"], 100, "LV")
    for name, (level, start, end), sign, shunt in (("P", data["p"], 1, c["shunt"].real),
                                                   ("Q", data["q"], -1, c["shunt"].imag)):
        b.ramp(start, end, name + "R")
        b.gain(name + "R", sign * 2 / 3 * level * c["mva"], name + "O")
        b.div(name + "O", "LV", name + "I")
        b.gain("LV", shunt, name + "C")
        b.add(name + "W", **{name + "I": 1, name + "C": 1})
    # The limit keeps the reactive part and gives the active part what is left
    b.limit("QW", -c["limit"], c["limit"], "QL")
    b("square", {"DPath": "1", "Dim": "1"}, ["QL"], ["QS"])
    b.const(c["limit"] ** 2, "LS")
    b.add("RQ", LS=1, QS=-1)
    b("sqrt", {"DPath": "1", "Dim": "1"}, ["RQ"], ["RM"])
    b.div("PW", "RM", "PS")
    b.limit("PS", -1, 1, "PT")
    b.mult("PT", "RM", "PL")
    return b


def controls(canvas, data, c):
    """The signals of the grid and the controls of the inverter."""
    b = references(canvas, data, c)
    # Current controllers with feedforward of the voltage and decoupling
    b.to_dq(["I_A", "I_B", "I_C"], "TH", "ID", "IQ")
    b.add("ED", PL=1, ID=-1)
    b.add("EQ", QL=1, IQ=-1)
    kp, ki = c["henry"] / INVERTER["current_s"], c["r"] / INVERTER["current_s"]
    b.pi("ED", kp, ki, "YD")
    b.pi("EQ", kp, ki, "YQ")
    b.gain("W", c["henry"], "XL")
    b.mult("XL", "IQ", "DD")
    b.mult("XL", "ID", "DQ")
    b.add("BD", VD=1, YD=1, DD=-1)
    b.add("BQ", VQ=1, YQ=1, DQ=1)
    b.to_abc("BD", "BQ", "TH", ["VBA", "VBB", "VBC"])
    return b


def driven_source(canvas, blocks, ohm, name, volts, at, grid):
    """A source that follows a signal in kV. Its terminal NA is at ``at``. Returns the other one.

    A source of the grid looks to the right and has a grounded neutral, one of the
    bridge looks to the left and has none.
    """
    part = canvas.create_component("master:source_1", *SCRATCH, 2 if grid else 0)
    part.parameters(parameters={**source_params(dict(ac=False, vpk=1.0, phase_deg=0.0, freq=HZ, rs=ohm)),
                                "Name": name, "Cntrl": "1", "Grnd": "1" if grid else "0", "CUR": ""})
    na, nb = port_named(part, "NA"), port_named(part, "NB")
    if na is None or nb is None or na.y != nb.y or (na.x > nb.x) != grid:
        raise RuntimeError(f"unexpected ports of the source: {describe(part)}")
    move_port_to(part, na, at)
    (pin,) = [p for p in part.ports().values() if int(p.type) == INPUT]
    blocks.label(pin, volts, tuple(part.location))
    return port_named(part, "NB")


def ammeter(canvas, name, at):
    """An ammeter whose left terminal is at ``at``. Returns the right one. It counts a current to the right."""
    part = canvas.create_component("master:ammeter", *SCRATCH)
    part.parameters(parameters={"Name": name})
    move_port_to(part, ports_of(part, ELECTRICAL)[0], at)
    left, right = ports_of(part, ELECTRICAL)
    if left.y != right.y:
        raise RuntimeError(f"the ammeter does not lie flat: {left}, {right}")
    return right


def in_line(canvas, defn, params, at):
    """A two-terminal part from ``at`` to the right. Returns its other terminal."""
    part = two_terminal(canvas, defn, params, "h")
    move_port_to(part, ports_of(part, ELECTRICAL)[0], at)
    return ports_of(part, ELECTRICAL)[1]


def channels(canvas, blocks, names):
    """Output channels for these signals. A signal is in kA, kV or percent, after its first letter."""
    for k, name in enumerate(names):
        channel = canvas.create_component("master:pgb", 110 + 18 * (k % 3), 30 + 10 * (k // 3))
        unit = {"V": "kV", "W": "rad/s", "S": "%"}.get(name[0], "kA")
        channel.parameters(parameters={"Name": signal(name), "Group": "GF", "Units": unit})
        (pin,) = ports_of(channel, INPUT)
        blocks.label(pin, name, (pin.x + 2, pin.y))


def build_case(canvas, data, controls=controls):
    """Each phase is a row: grid, terminal with the filter capacitor below it, inductor and bridge."""
    canvas.parameters(size="34X44")
    c = constants(data)
    blocks = controls(canvas, data, c)
    stars = []
    for phase, y in ROWS.items():
        nb = driven_source(canvas, blocks, c["grid_r"], "G" + phase, "VG" + phase, (24, y), True)
        wire(canvas, (nb.x, nb.y), (nb.x, nb.y + 4))
        tx.ground(canvas, (nb.x, nb.y + 4))
        wire(canvas, (24, y), (30, y))
        end = in_line(canvas, "master:inductor", {"L": value_text("L", c["grid_h"])}, (30, y))
        wire(canvas, (end.x, end.y), (36, y))
        end = ammeter(canvas, "I_G" + phase, (36, y))
        wire(canvas, (end.x, end.y), (50, y), (60, y))  # the terminal of the inverter is (50, y)
        voltmeter(canvas, "V_T" + phase, (50, y))
        # The capacitor with its resistor hangs below. The three of them meet in a star without ground.
        low = y
        for kind, defn, value in (("R", "master:resistor", c["damping"]), ("C", "master:capacitor", c["farad"])):
            part = two_terminal(canvas, defn, {kind: value_text(kind, value)}, "v")
            move_port_to(part, min(ports_of(part, ELECTRICAL), key=lambda p: p.y), (60, low + 3))
            top, bottom = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)
            wire(canvas, (60, low), (top.x, top.y))
            low = bottom.y
        wire(canvas, (60, low), (66, low))
        # The bridge pushes its current to the left, so the ammeter lies the other way round
        wire(canvas, (60, y), (72, y))
        end = ammeter(canvas, "J_" + phase, (72, y))
        wire(canvas, (end.x, end.y), (78, y))
        end = in_line(canvas, "master:inductor", {"L": value_text("L", c["henry"])}, (78, y))
        wire(canvas, (end.x, end.y), (86, y))
        nb = driven_source(canvas, blocks, c["r"], "E" + phase, "VB" + phase, (86, y), False)
        blocks.gain("J_" + phase, -1, "I_" + phase)
        stars.append(((66, low), (nb.x, nb.y)))
    for one, two in zip(stars, stars[1:]):
        for p, q in zip(one, two):
            wire(canvas, p, q)
    log.info("  %d control blocks", blocks.count)
    return blocks


def build(canvas, short, data):
    """Draw one case. Returns the names of the signals to save."""
    channels(canvas, build_case(canvas, data), SIGNALS)
    return SIGNALS


def run_case(pscad, case, folder, out_file_cls, projects, prefix="gf_", build=build):
    short, data = case
    name = prefix + short
    log.info("=== case %s", name)
    prj = pscad.create_case(name, folder=str(folder))
    projects.append(prj)
    prj.parameters(time_duration=data["end"], PlotType="OUT")
    signals = build(prj.canvas("Main"), short, data)
    prj.save()
    rows = []
    for dt in STEPS_US:
        stem = f"{name}_{dt:g}us"
        prj.parameters(time_step=dt, sample_step=data.get("spacing_us", SPACING_US), output_filename=f"{stem}.out")
        prj.run()
        wait_until_idle(prj)
        temp = Path(prj.temp_folder)
        if not (temp / f"{stem}.inf").is_file():
            for m in safe(prj.messages) or []:
                log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
            raise RuntimeError(f"no EMTDC output {stem} in {temp}: {safe(prj.output)}")
        with out_file_cls(str(temp / stem)) as out:
            columns = [0] + [out.column(signal(name)) for name in signals]
            samples = [[f"{dt:g}"] + [f"{float(values[k]):.7g}" for k in columns]
                       for values in out if values]  # the first line of the files is blank
        rows += samples
        log.info("  step %g us: %d samples up to %s s", dt, len(samples), samples[-1][1])
    messages = safe(prj.messages)
    for m in messages if isinstance(messages, list) else [messages]:
        log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
    path = RESULTS / f"pscad_{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["STEP_US", "TIME", *signals])
        writer.writerows(rows)
    log.info("  saved %s", path)


if __name__ == "__main__":
    sys.exit(tx.main(CASES, run_case, HERE / "grid_following_benchmark.log"))
