#!/usr/bin/env python3
"""Build and run the transformer benchmark in PSCAD/EMTDC.

Run it like run_pscad_benchmark.py, whose helper functions it uses: on a
Windows computer with PSCAD 5 and the mhi.pscad automation library, or by
double-clicking run_transformer_benchmark.bat. It creates eight new cases in a
new folder ``pscad_cases_<time>``, runs each case, writes
``results\\pscad_xf_<case>.csv`` and unloads the cases. It does not change
PSCAD settings. A log goes to ``transformer_benchmark.log``.

Every case has the same network. Three 60 Hz sources with their impedance feed
the classical "3 Phase 2 Winding Transformer" of the master library, which has
leakage reactance, copper losses, core losses and a magnetizing current. An
unbalanced load is connected to its low-voltage side: three different resistors
to ground, and a capacitor on phase a. The cases differ in how the windings are
connected. The last one is a distribution transformer. All cases start from
rest, so every run contains the energization transient.
"""

from __future__ import annotations

import datetime
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import run_pscad_benchmark as base
from run_pscad_benchmark import (ELECTRICAL, INPUT, RESULTS, SCRATCH, log, move_port_to, oriented_source, port_named,
                                 ports_of, safe, source_params, two_terminal, value_text)

HERE = Path(__file__).resolve().parent

DT_US, T_END, HZ = 50.0, 0.03, 60.0
WYE, DELTA = 0, 1
# Ratings, losses in per unit, magnetizing current in percent, source impedance and load on the low-voltage side
TRANSMISSION = dict(mva=100.0, hv_kv=230.0, lv_kv=33.0, x_pu=0.10, copper_pu=0.005, core_pu=0.002, im_percent=1.0,
                    source_ohm=2.0, source_h=50e-3, load_ohm=(12.0, 15.0, 20.0), load_f=10e-6)
DISTRIBUTION = dict(mva=2.5, hv_kv=13.8, lv_kv=0.48, x_pu=0.0575, copper_pu=0.006, core_pu=0.002, im_percent=0.5,
                    source_ohm=0.1, source_h=1.5e-3, load_ohm=(0.12, 0.15, 0.20), load_f=1e-3)
# name, winding 1, winding 2, PSCAD's choice "Delta Lags or Leads Y", neutral of winding 1 grounded, data
CASES = [
    ("yn_yn", WYE, WYE, 1, True, TRANSMISSION),
    ("y_yn", WYE, WYE, 1, False, TRANSMISSION),
    ("yn_d_1", WYE, DELTA, 1, True, TRANSMISSION),
    ("yn_d_2", WYE, DELTA, 2, True, TRANSMISSION),
    ("d_yn_1", DELTA, WYE, 1, True, TRANSMISSION),
    ("d_yn_2", DELTA, WYE, 2, True, TRANSMISSION),
    ("d_d", DELTA, DELTA, 1, True, TRANSMISSION),
    ("distribution", DELTA, WYE, 2, True, DISTRIBUTION),
]
ROWS = {"A": 30, "B": 50, "C": 70}  # y of the three phases, grid units
X_TRANSFORMER = 56


def wire(canvas, *points):
    """One wire per piece, so that every corner and junction is a wire end point."""
    for p, q in zip(points, points[1:]):
        if tuple(p) != tuple(q):
            canvas.create_wire(tuple(p), tuple(q))


def ground(canvas, at):
    part = canvas.create_component("master:ground", *SCRATCH)
    move_port_to(part, ports_of(part, ELECTRICAL)[0], at)


def voltmeter(canvas, name, at):
    """A voltmeter to ground, above the point ``at``."""
    part = canvas.create_component("master:voltmetergnd", *SCRATCH)
    part.parameters(parameters={"Name": name})
    x, y = at
    move_port_to(part, ports_of(part, ELECTRICAL)[0], (x, y - 5))
    wire(canvas, (x, y), (x, y - 5))
    return name, "kV"


def shunt(canvas, kind, value, at):
    """A resistor or capacitor from the point ``at`` down to its own ground."""
    defn, pname = base.DEFN[kind]
    part = two_terminal(canvas, defn, {pname: value_text(kind, value)}, "v")
    x, y = at
    top = min(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    move_port_to(part, top, (x, y + 4))
    top, bottom = sorted(ports_of(part, ELECTRICAL), key=lambda p: p.y)
    wire(canvas, (x, y), (top.x, top.y))
    wire(canvas, (bottom.x, bottom.y), (bottom.x, bottom.y + 2))
    ground(canvas, (bottom.x, bottom.y + 2))


def transformer(canvas, w1, w2, lead, data):
    """The transformer in the three-phase view. Returns its ports by name and the names of its currents."""
    part = canvas.create_component("master:xfmr-3p2w", X_TRANSFORMER, ROWS["B"])
    params = {
        "Name": "T1", "Tmva": f"{data['mva']} [MVA]", "f": f"{HZ} [Hz]", "YD1": str(w1), "YD2": str(w2),
        "Lead": str(lead), "Xl": f"{data['x_pu']} [pu]", "Ideal": "0", "NLL": f"{data['core_pu']} [pu]",
        "CuL": f"{data['copper_pu']} [pu]", "Tap": "0", "View": "0", "Dtls": "0", "V1": f"{data['hv_kv']} [kV]",
        "V2": f"{data['lv_kv']} [kV]", "Enab": "0", "Im1": f"{data['im_percent']} [%]",
    }
    signals = []
    for side, w in (("1", w1), ("2", w2)):
        # The current of each winding: phase currents of a wye, phase-to-phase currents of a delta
        for name in ("AB", "BC", "CA") if w == DELTA else ("LA", "LB", "LC"):
            signal = f"I{side}{name[-1] if w == WYE else name}"
            params[f"I{name}{side}"] = signal
            signals.append((signal, "kA"))
    for name in ("YD1", "YD2", "Lead", "Ideal", "Tap", "View", "Enab"):
        log.info("  range of %s: %s", name, safe(part.range, name))
    part.parameters(parameters=params)
    log.info("  transformer %s: %s", base.describe(part), safe(part.parameters))
    ports = {p.name.upper(): p for p in part.ports().values() if int(p.type) == ELECTRICAL}
    missing = [p + s for s in "12" for p in "ABC" if p + s not in ports]
    if missing:
        raise RuntimeError(f"the transformer has no ports {missing}")
    return ports, signals


def build_case(canvas, w1, w2, lead, grounded, data):
    """Draw the network. The rail of each phase runs from its source on the left to its load on the right."""
    canvas.parameters(size="34X44")
    ports, currents = transformer(canvas, w1, w2, lead, data)
    peak = data["hv_kv"] * math.sqrt(2 / 3)
    signals = []
    for phase, angle, ohm in zip("ABC", (0.0, -120.0, 120.0), data["load_ohm"]):
        y = ROWS[phase]
        # Source with its resistance and reactance
        params = source_params(dict(ac=True, vpk=peak, phase_deg=angle, freq=HZ, rs=data["source_ohm"]))
        source = oriented_source(canvas, {**params, "Name": "V" + phase, "CUR": ""})
        move_port_to(source, port_named(source, "NA"), (24, y))
        na, nb = port_named(source, "NA"), port_named(source, "NB")
        wire(canvas, (na.x, na.y), (28, y))
        wire(canvas, (nb.x, nb.y), (nb.x, nb.y + 2))
        ground(canvas, (nb.x, nb.y + 2))
        reactor = two_terminal(canvas, "master:inductor", {"L": value_text("L", data["source_h"])}, "h")
        move_port_to(reactor, ports_of(reactor, ELECTRICAL)[0], (32, y))
        left, right = ports_of(reactor, ELECTRICAL)
        wire(canvas, (28, y), (left.x, left.y))
        wire(canvas, (right.x, right.y), (38, y))
        # The transformer
        p = ports[phase + "1"]
        wire(canvas, (38, y), (p.x - 4, y), (p.x - 4, p.y), (p.x, p.y))
        p = ports[phase + "2"]
        wire(canvas, (p.x, p.y), (p.x + 4, p.y), (p.x + 4, y), (72, y))
        # The load
        wire(canvas, (72, y), (78, y))
        shunt(canvas, "R", ohm, (78, y))
        if phase == "A":
            wire(canvas, (78, y), (86, y))
            shunt(canvas, "C", data["load_f"], (86, y))
        for node, x in (("S", 28), ("H", 38), ("L", 72)):
            signals.append(voltmeter(canvas, f"V_{node}{phase}", (x, y)))
    for side, w, wanted in (("1", w1, grounded), ("2", w2, True)):
        if w == WYE and wanted:
            p = ports["G" + side]
            wire(canvas, (p.x, p.y), (p.x, p.y + 2))
            ground(canvas, (p.x, p.y + 2))
    signals += currents
    # Output channels
    for k, (signal, unit) in enumerate(signals):
        channel = canvas.create_component("master:pgb", 20 + 18 * (k % 8), 100 + 10 * (k // 8))
        channel.parameters(parameters={"Name": signal, "Group": "T1", "Units": unit})
        (pin,) = ports_of(channel, INPUT)
        label = canvas.create_component("master:datalabel", *SCRATCH)
        label.parameters(parameters={"Name": signal})
        move_port_to(label, list(label.ports().values())[0], (pin.x - 4, pin.y))
        end = list(label.ports().values())[0]
        wire(canvas, (end.x, end.y), (pin.x, pin.y))
    return [s for s, _ in signals]


def run_case(pscad, case, folder, out_file_cls, projects):
    short, *settings = case
    name = "xf_" + short
    log.info("=== case %s", name)
    prj = pscad.create_case(name, folder=str(folder))
    projects.append(prj)
    prj.parameters(time_step=DT_US, time_duration=T_END, sample_step=DT_US, PlotType="OUT",
                   output_filename=f"{name}.out")
    signals = build_case(prj.canvas("Main"), *settings)
    prj.save()
    prj.run()
    base.wait_until_idle(prj)
    messages = safe(prj.messages)
    for m in messages if isinstance(messages, list) else [messages]:
        log.info("  message [%s] %s", getattr(m, "status", ""), getattr(m, "text", m))
    temp = Path(prj.temp_folder)
    keep = RESULTS / name
    keep.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.dta", "*.map", "*.inf", "Main.f"):
        for f in temp.glob(pattern):
            shutil.copy2(f, keep / f.name)
    infs = sorted(temp.glob("*.inf"))
    if not infs:
        raise RuntimeError(f"no EMTDC output in {temp}: {safe(prj.output)}")
    out = out_file_cls(str(temp / infs[0].stem))
    path = RESULTS / f"pscad_{name}.csv"
    out.toCSV(str(path))
    log.info("  columns %s -> %s (expected %s)", out.columns(), path, signals)


def main(cases, run, log_file: Path) -> int:
    """Run every case with ``run`` in a PSCAD of its own, or in one that already accepts scripts."""
    base.LOG_FILE = log_file
    base.setup_logging()
    base.use_writable_com_cache()
    import mhi.pscad
    from mhi.pscad.utilities.file import OutFile

    launched = False
    try:
        pscad = mhi.pscad.connect(timeout=30)
        log.info("connected to a running PSCAD, which will be left open")
    except Exception as exc:  # noqa: BLE001 - no usable running instance
        log.info("no running PSCAD to connect to (%s: %s); launching one", type(exc).__name__, exc)
        try:
            pscad = mhi.pscad.launch(minimize=True, splash=False, silence=True, timeout=120)
        except OSError as failed:
            log.error("PSCAD did not finish starting (%s). Another PSCAD window can hold the license, so close all of "
                      "them and start again", failed)
            return 2
        launched = True
    log.info("PSCAD %s; licensed=%s", safe(lambda: pscad.version), safe(pscad.licensed))
    loaded = safe(pscad.projects)
    log.info("projects already open: %s", loaded)
    for info in loaded if isinstance(loaded, list) else []:
        if info.get("type") == "Case":
            status = safe(lambda: pscad.project(info["name"]).run_status())
            if isinstance(status, tuple) and status[0] is not None:
                log.info("%s is running, so nothing was started", info["name"])
                return 2

    folder = HERE / f"pscad_cases_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir()
    RESULTS.mkdir(exist_ok=True)
    projects, failures, started = [], 0, time.time()
    try:
        for case in cases:
            try:
                run(pscad, case, folder, OutFile, projects)
            except Exception:  # noqa: BLE001 - keep going with the other cases
                failures += 1
                log.error("case %s failed:\n%s", case[0], traceback.format_exc())
    finally:
        for prj in projects:
            safe(prj.unload)
        if launched:
            safe(pscad.quit)
    log.info("done in %.0f s, %d of %d cases failed", time.time() - started, failures, len(cases))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(CASES, run_case, HERE / "transformer_benchmark.log"))
