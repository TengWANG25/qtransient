"""Write a power flow case as a PSS/E RAW file (format revision 33).

Revision 33 is used because PSS/E 34 to 36 still read it with
``psspy.readrawversion(0, '33', path)``, and other tools such as ANDES also
read it. Mapping from the MATPOWER model:

* bus type 1/2/3/4 -> IDE 1/2/3/4, one load and one fixed shunt per bus
  (MW and Mvar at 1 pu, same sign conventions as MATPOWER Pd/Qd and Gs/Bs)
* a branch with tap ratio 0 or 1 and no phase shift -> non-transformer branch
  (pi model with total charging B), which is electrically the same thing
* any other branch -> two-winding transformer with CW = CZ = CM = 1: ratio in
  pu of bus base voltage at winding 1, impedance in pu on the system base.
  PSS/E puts the ratio on the winding 1 side of the impedance, like MATPOWER
  puts the tap at the from end. Such branches must have zero charging,
  because a two-winding transformer cannot hold pi-model charging.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .case import (
    BASE_KV,
    BR_B,
    BR_R,
    BR_STATUS,
    BR_X,
    BS,
    BUS_AREA,
    BUS_I,
    BUS_TYPE,
    F_BUS,
    GEN_BUS,
    GEN_STATUS,
    GS,
    MBASE,
    PD,
    PG,
    PMAX,
    PMIN,
    QD,
    QG,
    QMAX,
    QMIN,
    REF,
    SHIFT,
    T_BUS,
    TAP,
    VA,
    VG,
    VM,
    Case,
)

_SECTIONS_AFTER_TRANSFORMERS = [
    "TWO-TERMINAL DC",
    "VSC DC LINE",
    "IMPEDANCE CORRECTION",
    "MULTI-TERMINAL DC",
    "MULTI-SECTION LINE",
    "ZONE",
    "INTER-AREA TRANSFER",
    "OWNER",
    "FACTS DEVICE",
    "SWITCHED SHUNT",
    "GNE",
]


def _f(x: float) -> str:
    return f"{x:.10g}"


def write_psse_raw(case: Case, path: str | Path, q_limits: bool = True, frequency: float = 60.0) -> Path:
    """Write ``case`` as a PSS/E RAW revision 33 file and return the path.

    ``q_limits=False`` writes generator reactive limits of +/-9999 Mvar, so
    PSS/E solves the same problem as qtransient (which does not enforce
    reactive limits) whatever its var-limit option is.
    """
    path = Path(path)
    bus = case.bus
    lines: list[str] = []
    w = lines.append

    w(f"0, {_f(case.base_mva)}, 33, 0, 1, {_f(frequency)}     / PSS(R)E RAW rev 33 written by qtransient")
    w(f"{case.name}")
    w("q_limits=" + ("as in case" if q_limits else "widened to +/-9999 Mvar"))

    for b in bus:
        n = int(b[BUS_I])
        w(
            f"{n}, 'BUS{n}', {_f(b[BASE_KV])}, {int(b[BUS_TYPE])}, {int(b[BUS_AREA])}, 1, 1, "
            f"{_f(b[VM])}, {_f(b[VA])}, 1.1, 0.9, 1.1, 0.9"
        )
    w("0 / END OF BUS DATA, BEGIN LOAD DATA")

    for b in bus:
        if b[PD] != 0 or b[QD] != 0:
            w(f"{int(b[BUS_I])}, '1', 1, {int(b[BUS_AREA])}, 1, {_f(b[PD])}, {_f(b[QD])}, 0, 0, 0, 0, 1, 1")
    w("0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA")

    for b in bus:
        if b[GS] != 0 or b[BS] != 0:
            w(f"{int(b[BUS_I])}, '1', 1, {_f(b[GS])}, {_f(b[BS])}")
    w("0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA")

    gen_count: dict[int, int] = defaultdict(int)
    for g in case.gen:
        n = int(g[GEN_BUS])
        gen_count[n] += 1
        qt, qb = (g[QMAX], g[QMIN]) if q_limits else (9999.0, -9999.0)
        qt, qb = min(qt, 9999.0), max(qb, -9999.0)  # MATPOWER allows Inf
        mbase = g[MBASE] if g[MBASE] > 0 else case.base_mva
        w(
            f"{n}, '{gen_count[n]}', {_f(g[PG])}, {_f(g[QG])}, {_f(qt)}, {_f(qb)}, {_f(g[VG])}, 0, "
            f"{_f(mbase)}, 0, 1, 0, 0, 1, {1 if g[GEN_STATUS] > 0 else 0}, 100, {_f(g[PMAX])}, {_f(g[PMIN])}, 1, 1"
        )
    w("0 / END OF GENERATOR DATA, BEGIN BRANCH DATA")

    ckt: dict[tuple[int, int], int] = defaultdict(int)
    transformers = []
    for br in case.branch:
        i, j = int(br[F_BUS]), int(br[T_BUS])
        ckt[(min(i, j), max(i, j))] += 1
        cid = ckt[(min(i, j), max(i, j))]
        status = 1 if br[BR_STATUS] > 0 else 0
        if br[TAP] in (0.0, 1.0) and br[SHIFT] == 0.0:
            w(
                f"{i}, {j}, '{cid}', {_f(br[BR_R])}, {_f(br[BR_X])}, {_f(br[BR_B])}, "
                f"0, 0, 0, 0, 0, 0, 0, {status}, 1, 0, 1, 1"
            )
        else:
            if br[BR_B] != 0:
                raise ValueError(
                    f"branch {i}-{j} is a transformer with line charging; PSS/E two-winding "
                    "transformers cannot represent that"
                )
            transformers.append((i, j, cid, status, br))
    w("0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA")

    for i, j, cid, status, br in transformers:
        w(f"{i}, {j}, 0, '{cid}', 1, 1, 1, 0, 0, 2, '            ', {status}, 1, 1")
        w(f"{_f(br[BR_R])}, {_f(br[BR_X])}, {_f(case.base_mva)}")
        w(f"{_f(br[TAP])}, 0, {_f(br[SHIFT])}, 0, 0, 0, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0, 0, 0")
        w("1, 0")
    w("0 / END OF TRANSFORMER DATA, BEGIN AREA DATA")

    ref_bus = {int(b[BUS_AREA]): int(b[BUS_I]) for b in bus if int(b[BUS_TYPE]) == REF}
    for area in sorted({int(a) for a in bus[:, BUS_AREA]}):
        w(f"{area}, {ref_bus.get(area, 0)}, 0, 10, 'AREA{area}'")
    previous = "AREA"
    for name in _SECTIONS_AFTER_TRANSFORMERS:
        w(f"0 / END OF {previous} DATA, BEGIN {name} DATA")
        previous = name
    w(f"0 / END OF {previous} DATA")
    w("Q")
    path.write_text("\n".join(lines) + "\n")
    return path


__all__ = ["write_psse_raw"]
