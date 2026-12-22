#!/usr/bin/env python3
"""Build and run qtransient's EMT benchmark circuits in PSCAD/EMTDC.

Run it on a Windows computer with PSCAD 5 and the mhi.pscad automation
library, using the Python that has mhi.pscad installed, for example

    "C:\\Program Files\\Python311\\python.exe" run_pscad_benchmark.py

or double-click run_pscad_benchmark.bat. The script uses a running PSCAD if
there is one (and leaves it open), or else launches PSCAD minimized and closes
it at the end. It creates one new case per benchmark in a new folder
``pscad_cases_<time>``, runs each case, copies the EMTDC output files to
``results\\<case>\\``, writes ``results\\pscad_<case>.csv`` and unloads the
cases. It does not change PSCAD settings. A log goes to ``pscad_benchmark.log``.

The circuits match qtransient's tests and examples:

* ``rlc_step``: 1 V DC source behind 1 ohm, series 1 mH and 100 uF,
  dt = 10 us, 20 ms.
* ``line_ph90`` and ``line_ph0``: 60 Hz, 1 V peak source behind 1 ohm feeding
  a two-section lumped line (5 mH, 20 uF, 2 ohm, 5 mH, 20 uF) with a 50 ohm
  load, dt = 20 us, 20 ms, source phase 90 and 0 degrees.
* Start-up cases on the same line: ``line_ph30``, ``line_ph60``,
  ``line_ph135`` and ``line_ph225`` (other phases), ``line_ph90_dt50``
  (dt = 50 us) and ``line_dc`` (1 V DC source).

PSCAD meters report kV and kA. The script uses a 1 kV source, so because the
circuits are linear the PSCAD numbers in kV and kA equal qtransient's numbers
in V and A for a 1 V source.
"""

from __future__ import annotations

import datetime
import logging
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LOG_FILE = HERE / "pscad_benchmark.log"

log = logging.getLogger("pscad_benchmark")

# Elements are (kind, name, node_a, node_b, value) in SI units. Node "0" is
# ground. The source drives node "n1" through its internal resistance rs, which
# is the same circuit as qtransient's ideal source in series with Rs.
LINE = [
    ("L", "L1", "n1", "n2", 5e-3),
    ("C", "C1", "n2", "0", 20e-6),
    ("R", "R2", "n2", "n3", 2.0),
    ("L", "L2", "n3", "n4", 5e-3),
    ("C", "C2", "n4", "0", 20e-6),
    ("R", "Rload", "n4", "0", 50.0),
]
CASES = [
    dict(
        name="rlc_step",
        dt_us=10.0,
        t_end=0.02,
        source=dict(ac=False, vpk=1.0, phase_deg=0.0, freq=60.0, rs=1.0),
        elements=[("L", "L1", "n1", "n2", 1e-3), ("C", "C1", "n2", "0", 100e-6)],
        probes=["n1", "n2"],
    ),
    dict(
        name="line_ph90",
        dt_us=20.0,
        t_end=0.02,
        source=dict(ac=True, vpk=1.0, phase_deg=90.0, freq=60.0, rs=1.0),
        elements=LINE,
        probes=["n1", "n2", "n4"],
    ),
    dict(
        name="line_ph0",
        dt_us=20.0,
        t_end=0.02,
        source=dict(ac=True, vpk=1.0, phase_deg=0.0, freq=60.0, rs=1.0),
        elements=LINE,
        probes=["n1", "n2", "n4"],
    ),
]
# Start-up cases: other switch-on angles, another time step, and a DC source on
# the line, to pin down how EMTDC computes its first sample.
CASES += [
    dict(
        name=f"line_ph{ph}",
        dt_us=20.0,
        t_end=0.02,
        source=dict(ac=True, vpk=1.0, phase_deg=float(ph), freq=60.0, rs=1.0),
        elements=LINE,
        probes=["n1", "n2", "n4"],
    )
    for ph in (30, 60, 135, 225)
] + [
    dict(
        name="line_ph90_dt50",
        dt_us=50.0,
        t_end=0.02,
        source=dict(ac=True, vpk=1.0, phase_deg=90.0, freq=60.0, rs=1.0),
        elements=LINE,
        probes=["n1", "n2", "n4"],
    ),
    dict(
        name="line_dc",
        dt_us=20.0,
        t_end=0.02,
        source=dict(ac=False, vpk=1.0, phase_deg=0.0, freq=60.0, rs=1.0),
        elements=LINE,
        probes=["n1", "n2", "n4"],
    ),
]

# PSCAD master library definitions and their value parameter.
DEFN = {
    "R": ("master:resistor", "R"),
    "L": ("master:inductor", "L"),
    "C": ("master:capacitor", "C"),
}

ELECTRICAL = 3  # mhi.pscad.types.NodeType.ELECTRICAL
INPUT = 1  # mhi.pscad.types.NodeType.INPUT

Y0 = 20  # y of the top rail, grid units
X0 = 20  # x of node n1
SCRATCH = (70, 80)  # where new parts are created before they are moved


def value_text(kind: str, value: float) -> str:
    if kind == "R":
        return f"{value:.12g} [ohm]"
    if kind == "L":
        return f"{value:.12g} [H]"
    return f"{value * 1e6:.12g} [uF]"


def source_params(src: dict) -> dict:
    """Voltage Source Model 1, resistive impedance, fixed internal control."""
    vm = src["vpk"] / math.sqrt(2.0) if src["ac"] else src["vpk"]  # AC: RMS, DC: peak
    return {
        "Name": "Vs",
        "Type": "1",  # resistive source impedance
        "Grnd": "1",  # star point grounded
        "Spec": "0",  # magnitude and phase behind the source impedance
        "Cntrl": "0",  # fixed, internal control
        "AC": "1" if src["ac"] else "0",
        "Vm": f"{vm:.15g} [kV]",
        "Tc": "0.0 [s]",
        "Ph": f"{src['phase_deg']:.15g} [deg]",
        "f": f"{src['freq']:.15g} [Hz]",
        "R": f"{src['rs']:.15g} [ohm]",
        "CUR": "Is",
    }


def setup_logging() -> None:
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - logging only
        return f"<{type(exc).__name__}: {exc}>"


def ports_of(cmp, kind: int):
    ports = [p for p in cmp.ports().values() if int(p.type) == kind]
    return sorted(ports, key=lambda p: (p.x, p.y))


def describe(cmp) -> str:
    try:
        ports = [(p.name, p.x, p.y, int(p.type)) for p in cmp.ports().values()]
        return f"{cmp} at {tuple(cmp.location)} ports {ports}"
    except Exception as exc:  # noqa: BLE001 - logging only
        return f"{cmp} (ports unavailable: {exc})"


def move_port_to(cmp, port, target) -> None:
    """Move ``cmp`` so that ``port`` lands on ``target`` (grid units)."""
    x, y = cmp.location
    cmp.location = (x + target[0] - port.x, y + target[1] - port.y)


def two_terminal(canvas, defn: str, params: dict, want: str):
    """Create a two-terminal part whose ports are horizontal ('h') or vertical ('v')."""

    def ok(cmp) -> bool:
        ports = ports_of(cmp, ELECTRICAL)
        if len(ports) != 2:
            return False
        a, b = ports
        if want == "h":
            return a.y == b.y and a.x != b.x
        return a.x == b.x and a.y != b.y

    for orient in (0, 1, 2, 3):
        cmp = canvas.create_component(defn, SCRATCH[0], SCRATCH[1], orient)
        if ok(cmp):
            cmp.parameters(parameters=params)
            return cmp
        log.info("  orient %d of %s does not fit (%s): %s", orient, defn, want, describe(cmp))
        cmp.delete()
    cmp = canvas.create_component(defn, SCRATCH[0], SCRATCH[1])
    for _ in range(4):
        if ok(cmp):
            cmp.parameters(parameters=params)
            return cmp
        cmp.rotate_right()
    raise RuntimeError(f"could not orient {defn} ({want}): {describe(cmp)}")


def port_named(cmp, name: str):
    for p in ports_of(cmp, ELECTRICAL):
        if p.name == name:
            return p
    return None


def oriented_source(canvas, params: dict):
    """Voltage Source Model 1 with NA right of NB, or NA above NB."""
    for orient in (2, 0, 1, 3):
        vs = canvas.create_component("master:source_1", SCRATCH[0], SCRATCH[1], orient)
        vs.parameters(parameters=params)
        na, nb = port_named(vs, "NA"), port_named(vs, "NB")
        if na is not None and (
            nb is None
            or (na.y == nb.y and na.x > nb.x)
            or (na.x == nb.x and na.y < nb.y)
        ):
            log.info("  source orient %d: %s", orient, describe(vs))
            return vs
        log.info("  source orient %d does not fit: %s", orient, describe(vs))
        vs.delete()
    raise RuntimeError("could not orient the voltage source")


def build_case(canvas, case: dict) -> list:
    """Draw the circuit with wires only, so every junction is a wire end point."""
    elements = case["elements"]
    nodes = ["n1"]
    for _, _, a, b, _ in elements:
        for n in (a, b):
            if n != "0" and n not in nodes:
                nodes.append(n)
    shunts = {n: [e for e in elements if e[2] == n and e[3] == "0"] for n in nodes}

    # Each node owns one rail point per shunt branch, 6 grid units apart.
    rail = {}
    x = X0
    for n in nodes:
        m = max(1, len(shunts[n]))
        rail[n] = [x + 6 * j for j in range(m)]
        x = rail[n][-1] + 14  # room for one series element

    def wire(p, q):
        if tuple(p) != tuple(q):
            canvas.create_wire(tuple(p), tuple(q))

    for n in nodes:
        for x1, x2 in zip(rail[n], rail[n][1:]):
            wire((x1, Y0), (x2, Y0))

    # Series elements along the rail
    for kind, name, a, b, val in elements:
        if "0" in (a, b):
            continue
        if nodes.index(a) > nodes.index(b):
            a, b = b, a
        defn, pname = DEFN[kind]
        cmp = two_terminal(canvas, defn, {pname: value_text(kind, val)}, "h")
        left, _ = ports_of(cmp, ELECTRICAL)
        xa, xb = rail[a][-1], rail[b][0]
        move_port_to(cmp, left, (xa + 4, Y0))
        left, right = ports_of(cmp, ELECTRICAL)
        if right.x >= xb:
            raise RuntimeError(f"{name} is too long for the space between {a} and {b}")
        wire((xa, Y0), (left.x, left.y))
        wire((right.x, right.y), (xb, Y0))
        log.info("  %s %s: %s", name, value_text(kind, val), describe(cmp))

    # Shunt elements hang below their rail points, each with its own ground
    for n in nodes:
        for j, (kind, name, _, _, val) in enumerate(shunts[n]):
            defn, pname = DEFN[kind]
            cmp = two_terminal(canvas, defn, {pname: value_text(kind, val)}, "v")
            top, _ = sorted(ports_of(cmp, ELECTRICAL), key=lambda p: p.y)
            xn = rail[n][j]
            move_port_to(cmp, top, (xn, Y0 + 4))
            top, bottom = sorted(ports_of(cmp, ELECTRICAL), key=lambda p: p.y)
            wire((xn, Y0), (top.x, top.y))
            gnd = canvas.create_component("master:ground", *SCRATCH)
            (gp,) = ports_of(gnd, ELECTRICAL)
            move_port_to(gnd, gp, (bottom.x, bottom.y + 2))
            wire((bottom.x, bottom.y), (bottom.x, bottom.y + 2))
            log.info("  %s %s: %s; ground %s", name, value_text(kind, val), describe(cmp), describe(gnd))

    # Source to the left of n1. Its live terminal NA must face n1 so that the
    # wire to n1 does not run over the neutral terminal NB.
    vs = oriented_source(canvas, source_params(case["source"]))
    xn1 = rail["n1"][0]
    na = port_named(vs, "NA")
    move_port_to(vs, na, (xn1 - 4, Y0))
    na, nb = port_named(vs, "NA"), port_named(vs, "NB")
    wire((na.x, na.y), (xn1, Y0))
    if nb is not None:
        # The star point is grounded inside the source; grounding NB as well
        # keeps the reference explicit.
        gnd = canvas.create_component("master:ground", *SCRATCH)
        (gp,) = ports_of(gnd, ELECTRICAL)
        move_port_to(gnd, gp, (nb.x, nb.y + 2))
        wire((nb.x, nb.y), (nb.x, nb.y + 2))
    log.info("  source placed: %s", describe(vs))

    # Voltmeters above the probed nodes
    signals = []
    for n in case["probes"]:
        sig = f"V_{n}"
        vm = canvas.create_component("master:voltmetergnd", *SCRATCH)
        vm.parameters(parameters={"Name": sig})
        (vp,) = ports_of(vm, ELECTRICAL)
        xn = rail[n][0]
        move_port_to(vm, vp, (xn, Y0 - 5))
        wire((xn, Y0), (xn, Y0 - 5))
        signals.append((sig, "kV"))
        log.info("  meter %s: %s", sig, describe(vm))
    signals.append(("Is", "kA"))

    # Output channels: data label -> PGB
    for k, (sig, unit) in enumerate(signals):
        pgb = canvas.create_component("master:pgb", X0 + 18 * k, Y0 + 26)
        pgb.parameters(parameters={"Name": sig, "Group": case["name"], "Units": unit})
        (pin,) = ports_of(pgb, INPUT)
        dl = canvas.create_component("master:datalabel", *SCRATCH)
        dl.parameters(parameters={"Name": sig})
        dports = list(dl.ports().values())
        move_port_to(dl, dports[0], (pin.x - 4, pin.y))
        dport = list(dl.ports().values())[0]
        wire((dport.x, dport.y), (pin.x, pin.y))
        log.info("  channel %s: %s; label %s", sig, describe(pgb), describe(dl))
    return [s for s, _ in signals]


def wait_until_idle(prj, timeout: float = 600.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        status = safe(prj.run_status)
        if not isinstance(status, tuple) or status[0] is None:
            return
        time.sleep(0.5)
    raise TimeoutError(f"{prj} still running after {timeout} s")


def run_case(pscad, case: dict, cases_dir: Path, out_file_cls, projects: list) -> None:
    name = case["name"]
    log.info("=== case %s", name)
    prj = pscad.create_case(name, folder=str(cases_dir))
    projects.append(prj)
    prj.parameters(
        time_step=case["dt_us"],
        time_duration=case["t_end"],
        sample_step=case["dt_us"],
        PlotType="OUT",
        output_filename=f"{name}.out",
    )
    canvas = prj.canvas("Main")
    signals = build_case(canvas, case)
    prj.save()
    log.info("  saved %s; settings %s", prj.filename, safe(prj.parameters))

    t0 = time.time()
    prj.run()
    wait_until_idle(prj)
    log.info("  run finished in %.1f s", time.time() - t0)
    msgs = safe(prj.messages)
    if isinstance(msgs, list):
        for msg in msgs:
            log.info("  message [%s/%s] %s", msg.label, msg.status, msg.text)
    else:
        log.info("  messages: %s", msgs)
    log.info("  output:\n%s", safe(prj.output))

    temp = Path(prj.temp_folder)
    log.info("  temp folder %s: %s", temp, sorted(p.name for p in temp.glob("*"))[:40])
    infs = sorted(temp.glob("*.inf"))
    outs = sorted(temp.glob("*.out"))
    if not infs or not outs:
        raise RuntimeError(f"no EMTDC output in {temp}")
    dest = RESULTS / name
    dest.mkdir(parents=True, exist_ok=True)
    for f in infs + outs:
        shutil.copy2(f, dest / f.name)
    out = out_file_cls(str(temp / infs[0].stem))
    csv_path = RESULTS / f"pscad_{name}.csv"
    out.toCSV(str(csv_path))
    log.info("  columns %s -> %s (expected signals %s)", out.columns(), csv_path, signals)


def use_writable_com_cache() -> None:
    """Point pywin32's COM wrapper cache at the user's temp folder.

    pywin32 caches generated COM wrappers in site-packages\\win32com\\gen_py.
    When Python is installed under Program Files that folder is read-only for
    a normal user, and mhi.pscad fails on import. This changes the cache
    location for this process only.
    """
    import os
    import tempfile

    try:
        import win32com
    except ImportError:
        return
    gen_dir = os.path.join(tempfile.gettempdir(), "gen_py", "%d.%d" % sys.version_info[:2])
    os.makedirs(gen_dir, exist_ok=True)
    win32com.__gen_path__ = gen_dir
    gen_py = sys.modules.get("win32com.gen_py")
    if gen_py is not None:
        gen_py.__path__ = [gen_dir]
    log.info("COM wrapper cache: %s", gen_dir)


def main() -> int:
    setup_logging()
    use_writable_com_cache()
    import mhi.pscad
    from mhi.pscad.utilities.file import OutFile

    log.info("mhi.pscad %s, Python %s", mhi.pscad.VERSION, sys.version.split()[0])
    log.info("PSCAD installs: %s", safe(mhi.pscad.versions))
    log.info("Fortran compilers: %s", safe(mhi.pscad.fortran_versions))

    # Reuse a PSCAD that is already running (and leave it open afterwards);
    # otherwise launch one minimized, give it time to start, and close it at the end.
    launched = False
    try:
        pscad = mhi.pscad.connect(timeout=30)
        log.info("connected to a running PSCAD, which will be left open")
    except Exception as exc:  # noqa: BLE001 - no usable running instance
        log.info("no running PSCAD to connect to (%s: %s); launching one", type(exc).__name__, exc)
        pscad = mhi.pscad.launch(minimize=True, splash=False, silence=True, timeout=120)
        launched = True

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    cases_dir = HERE / f"pscad_cases_{stamp}"
    cases_dir.mkdir(parents=True)
    RESULTS.mkdir(exist_ok=True)
    projects: list = []
    failures = 0
    try:
        log.info("PSCAD %s; licensed=%s; logged_in=%s", safe(lambda: pscad.version), safe(pscad.licensed), safe(pscad.logged_in))
        settings = safe(pscad.settings)
        if isinstance(settings, dict):
            for key in ("fortran_version", "matlab_version", "cl_use_advanced"):
                log.info("setting %s = %r", key, settings.get(key))
        for case in CASES:
            try:
                run_case(pscad, case, cases_dir, OutFile, projects)
            except Exception:  # noqa: BLE001 - keep going with the other cases
                failures += 1
                log.error("case %s failed:\n%s", case["name"], traceback.format_exc())
    finally:
        for prj in projects:
            safe(prj.unload)
        if launched:
            safe(pscad.quit)
    log.info("done, %d of %d cases failed", failures, len(CASES))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
