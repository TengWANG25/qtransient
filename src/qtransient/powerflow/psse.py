"""Read and write power flow cases as PSS/E RAW files.

:func:`load_psse_raw` reads the revisions 30 and 32 to 35. It turns the records into the
MATPOWER model of :class:`~qtransient.powerflow.Case`:

* a load of constant current takes the power that it has at the voltage in the file, and one
  of constant admittance becomes a shunt. Everything at a bus adds up
* a two-winding transformer has the ratios t1 and t2 on both sides of its impedance z. This is
  the same as the ratio t1 / t2 at the from end and the impedance t2^2 z, in per unit
* a three-winding transformer becomes three branches that meet at a bus of its own
* magnetizing admittances and the admittances at the ends of a line become shunts

A case has no place for DC lines, FACTS devices, induction machines and devices of the user.
If some are in service, the reader stops, unless the caller leaves them out.

:func:`write_psse_raw` writes revision 33, because PSS/E 34 to 36 still read it with
``psspy.readrawversion(0, '33', path)``, and other tools such as ANDES also read it. Mapping
from the MATPOWER model:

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

import math
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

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
    GEN_STATUS,
    GS,
    MBASE,
    PD,
    PG,
    PMAX,
    PMIN,
    PQ,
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


def write_psse_raw(case: Case, path: str | Path, q_limits: bool = True, frequency: float | None = None) -> Path:
    """Write ``case`` as a PSS/E RAW revision 33 file and return the path.

    ``q_limits=False`` writes generator reactive limits of +/-9999 Mvar, so
    PSS/E solves the same problem as qtransient (which does not enforce
    reactive limits) whatever its var-limit option is. ``frequency`` is the
    rated one, by default that of the case, or 60 Hz if it has none.
    """
    path = Path(path)
    frequency = frequency or case.frequency_hz or 60.0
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

    for g, (n, name) in zip(case.gen, case.units()):
        qt, qb = (g[QMAX], g[QMIN]) if q_limits else (9999.0, -9999.0)
        qt, qb = min(qt, 9999.0), max(qb, -9999.0)  # MATPOWER allows Inf
        mbase = g[MBASE] if g[MBASE] > 0 else case.base_mva
        w(
            f"{n}, '{name}', {_f(g[PG])}, {_f(g[QG])}, {_f(qt)}, {_f(qb)}, {_f(g[VG])}, 0, "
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


# -------------------------------------------------------------------------------------- reading
_START = ("bus", "load", "fixed shunt", "generator", "branch")
_REST = ("transformer", "area", "two-terminal DC", "VSC DC", "impedance correction", "multi-terminal DC",
         "multi-section line", "zone", "transfer", "owner", "FACTS", "switched shunt", "GNE", "induction machine")
_NEWER = ("system-wide", *_START, "switching device", *_REST, "substation")
#: Sections of a file in their order.
_SECTIONS = {
    30: ("bus", "load", "generator", "branch", "transformer", "area", "two-terminal DC", "VSC DC", "switched shunt",
         "impedance correction", "multi-terminal DC", "multi-section line", "zone", "transfer", "owner", "FACTS"),
    32: (*_START, *_REST), 33: (*_START, *_REST), 34: _NEWER, 35: _NEWER,
}
#: Columns that have moved from revision to revision, counted from 0: area and voltage of a bus, base of a generator,
#: shunts and status of a branch, status and susceptance of a switched shunt, correction table of a winding.
_COLUMNS = {
    30: dict(area=6, vm=8, mbase=8, shunts=9, on=13, switched=None, binit=7, table=13),
    32: dict(area=4, vm=7, mbase=8, shunts=9, on=13, switched=3, binit=9, table=13),
    34: dict(area=4, vm=7, mbase=8, shunts=19, on=23, switched=3, binit=9, table=22),
    35: dict(area=4, vm=7, mbase=9, shunts=19, on=23, switched=4, binit=11, table=23),
}
_COLUMNS[33] = _COLUMNS[32]
#: What a case cannot hold: how a caller names it, and its section.
_FOREIGN = {
    "two-terminal DC lines": "two-terminal DC", "VSC DC lines": "VSC DC",
    "multi-terminal DC lines": "multi-terminal DC", "FACTS devices": "FACTS", "GNE devices": "GNE",
    "induction machines": "induction machine",
}
#: Reactance in per unit of a branch without an impedance. PSS/E joins buses below this value.
_LEAST_X = 1e-4
_TOKEN = re.compile(r"'[^']*'|/.*|[^\s,'/]+|,")


class _Record:
    """One line of a file: values between commas or blanks. A slash begins a comment."""

    __slots__ = ("where", "fields")

    def __init__(self, line, where):
        self.where, self.fields, waits = where, [], True  # whether a value is still to come after a comma
        for token in _TOKEN.findall(line):
            if token[0] == "/":
                break
            if token != ",":
                self.fields.append(token.strip("'").strip())
            elif waits:
                self.fields.append("")
            waits = token == ","

    def number(self, k, default=0.0):
        """Value in column k, or its default if the file leaves it out."""
        text = self.fields[k] if k < len(self.fields) else ""
        try:
            return float(text.upper().replace("D", "E")) if text else default
        except ValueError:
            raise ValueError(f"{self.where}: {text!r} in column {k + 1} is not a number") from None

    def whole(self, k, default=0):
        # Check the token before any float conversion. Even a fractional bus
        # number that rounds to an existing bus must not attach a device there.
        text = self.fields[k] if k < len(self.fields) else ""
        if not text:
            return default
        try:
            value = Decimal(text.upper().replace("D", "E"))
            if value.is_finite() and value.copy_abs() < 2**53 and value == value.to_integral_value():
                return int(value)
        except InvalidOperation:
            pass
        raise ValueError(f"{self.where}: {text!r} in column {k + 1} must be a finite integer below 2**53 in magnitude")


def _split(path):
    """Revision, base power and frequency of a file, and the records of every section."""
    lines = [(number, line) for number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1) if not line.startswith("@!")]
    if len(lines) < 4 or lines[0][1].lstrip().startswith("{"):
        raise ValueError(f"{path.name}: this is not a RAW file of PSS/E. Save a RAWX file as RAW first")
    head = _Record(lines[0][1], f"{path.name}, line {lines[0][0]}")
    revision = head.whole(2)
    if revision not in _SECTIONS:
        raise ValueError(f"{path.name}: revision {revision} is not supported. Save the case as revision 33 in PSS/E")
    if head.whole(0):
        raise ValueError(f"{path.name}: this file changes a case (IC = {head.whole(0)}) and does not hold a whole one")
    names, sections, k = _SECTIONS[revision], {name: [] for name in _NEWER}, 0
    for number, line in lines[3:]:
        record = _Record(line, f"{path.name}, line {number}")
        if record.fields == ["Q"] or k == len(names):
            break
        if record.fields == ["0"]:
            k += 1
        elif record.fields:
            sections[names[k]].append(record)
    return revision, head.number(1, 100.0), head.number(5), sections


def _in_service(kind, records):
    """Names of the devices of this kind that are in service."""
    found, k = [], 0
    while k < len(records):
        first, more, status = records[k], 0, 1
        if kind in ("two-terminal DC", "VSC DC"):
            more = 2
        elif kind == "multi-terminal DC":
            more, status = sum(first.whole(j) for j in (1, 2, 3)), 4
        elif kind in ("FACTS", "induction machine"):
            status = 3 if kind == "FACTS" else 2
        elif kind == "GNE":  # its status begins the second line
            buses = first.whole(2)
            more = 1 + sum(-(-first.whole(3 + buses + j) // 10) for j in range(3))
        on = records[k + 1].whole(0, 1) if kind == "GNE" and k + 1 < len(records) else first.whole(status, 1)
        if on:
            found.append(first.fields[0])
        k += 1 + more
    return found


def _corrections(records, parts):
    """Impedance correction tables: values of the ratio or the angle, and factors. Complex ones have two ``parts``."""
    tables, k, width = {}, 0, 1 + parts
    while k < len(records):
        key, row = records[k].whole(0), [records[k].number(j) for j in range(1, len(records[k].fields))]
        k += 1
        while parts == 2 and k < len(records) and any(row[-width:]):  # it goes on in the next line
            row += [records[k].number(j) for j in range(len(records[k].fields))]
            k += 1
        points = np.array([row[j:j + width] for j in range(0, len(row) - width + 1, width)])
        points = points[points.any(axis=1)]
        tables[key] = points[:, 0], points[:, 1] + (1j * points[:, 2] if parts == 2 else 0)
    return tables


def _corrected(table, ratio, angle):
    """Factor for the impedance of a transformer. Values around 1 are ratios, others are angles in degrees."""
    at, factors = table
    x = ratio if 0.5 <= at.min() and at.max() <= 1.5 else angle
    return complex(np.interp(x, at, factors.real), np.interp(x, at, factors.imag))


def _windings(name, one, two, sides, kv, base):
    """Data of a transformer: ratio and angle of every winding, impedance of every pair, magnetizing admittance.

    ``one`` and ``two`` are its first two lines, ``sides`` those of its windings and ``kv`` the base voltages of
    their buses. Ratios count in per unit of these voltages, the others also on the base power of the case.
    """
    volts, impedance, magnetizing = (one.whole(k, 1) for k in (4, 5, 6))  # CW, CZ and CM
    if not {volts, impedance} <= {1, 2, 3} or magnetizing not in (1, 2):
        raise ValueError(f"{one.where}: {name} has unknown codes CW, CZ or CM")
    if (volts > 1 or impedance > 1 or magnetizing > 1) and not min(kv) > 0:
        raise ValueError(f"{one.where}: {name} needs the base voltages of its buses")
    rated = [side.number(1) or v for side, v in zip(sides, kv)]
    ratios = [side.number(0, v if volts == 2 else 1.0) for side, v in zip(sides, kv)]
    if volts > 1:
        ratios = [t * (r if volts == 3 else 1) / v for t, r, v in zip(ratios, rated, kv)]
    pairs = []
    for k in range(3 if len(sides) == 3 else 1):
        r, x, own = two.number(3 * k), two.number(3 * k + 1), two.number(3 * k + 2, base)
        if impedance == 3:  # load loss in W and magnitude of the impedance
            r = r / 1e6 / own
            x = math.sqrt(max(x * x - r * r, 0.0))
        pairs.append(complex(r, x) * (1 if impedance == 1 else base / own * (rated[k] / kv[k]) ** 2))
    g, b = one.number(7), one.number(8)
    if magnetizing == 2:  # no-load loss in W and exciting current
        scale = (kv[0] / rated[0]) ** 2
        g, size = g / 1e6 / base * scale, b * two.number(2, base) / base * scale
        b = -math.sqrt(max(size * size - g * g, 0.0))
    return ratios, [side.number(2) for side in sides], pairs, complex(g, b)


def load_psse_raw(path: str | Path, *, leave_out=()) -> Case:
    """Read a PSS/E RAW file of revision 30 or 32 to 35 as a :class:`Case`.

    Buses keep their numbers. A transformer with three windings gets a bus for the point at which
    they meet, with a number above all others. The voltages in the file become the voltages of the
    case, so a power flow starts from the solution of PSS/E. A generator holds its set-point, or
    the voltage in the file if it is at a reactive limit or regulates another bus.

    A case has no place for some devices. The reader raises an error if they are in service, unless
    ``leave_out`` names their kind. The kinds are ``"two-terminal DC lines"``, ``"VSC DC lines"``,
    ``"multi-terminal DC lines"``, ``"FACTS devices"``, ``"GNE devices"``, ``"induction machines"``
    and ``"impedance corrections"``. The last one stands for the tables that change the impedance of
    a transformer with its tap. The reader applies them to transformers with two windings, but not
    to those with three.
    """
    path = Path(path)
    leave_out = {leave_out} if isinstance(leave_out, str) else set(leave_out)
    unknown = leave_out - {*_FOREIGN, "impedance corrections"}
    if unknown:
        raise ValueError(f"leave_out: unknown kinds {sorted(unknown)}. Known are "
                         f"{', '.join([*_FOREIGN, 'impedance corrections'])}")
    revision, base, hertz, sections = _split(path)
    at = _COLUMNS[revision]
    foreign = {kind: _in_service(section, sections[section]) for kind, section in _FOREIGN.items()
               if kind not in leave_out}

    bus, place = [], {}
    for record in sections["bus"]:
        number = record.whole(0)
        place[number] = len(bus)
        g, b = (record.number(4), record.number(5)) if revision == 30 else (0.0, 0.0)
        bus.append([number, record.whole(3, 1), 0.0, 0.0, g, b, record.whole(at["area"], 1),
                    record.number(at["vm"], 1.0), record.number(at["vm"] + 1), record.number(2),
                    record.whole(at["area"] + 1, 1), 1.1, 0.9])
    if not bus:
        raise ValueError(f"{path.name}: the file has no buses")

    def row(record, k=0):
        """The bus whose number stands in column k. A minus sign only marks the metered end of a branch."""
        number = abs(record.whole(k))
        if number not in place:
            raise ValueError(f"{record.where}: there is no bus {number}")
        return bus[place[number]]

    for record in sections["load"]:
        if record.whole(2, 1):
            here = row(record)
            here[PD] += record.number(5) + record.number(7) * here[VM]
            here[QD] += record.number(6) + record.number(8) * here[VM]
            here[GS] += record.number(9)
            here[BS] += record.number(10)
            if revision >= 34 and record.whole(16):  # generation on the feeder of the load
                here[PD] -= record.number(14)
                here[QD] -= record.number(15)
    for record in sections["fixed shunt"]:
        if record.whole(2, 1):
            here = row(record)
            here[GS] += record.number(3)
            here[BS] += record.number(4)
    for record in sections["switched shunt"]:
        if at["switched"] is None or record.whole(at["switched"], 1):
            row(record)[BS] += record.number(at["binit"])

    gen, behind, names = [], [], []
    for record in sections["generator"]:
        here, m = row(record), at["mbase"]
        q, most, least = record.number(3), record.number(4, 9999.0), record.number(5, -9999.0)
        elsewhere = record.whole(7) not in (0, record.whole(0))
        held = here[VM] if elsewhere or min(abs(q - most), abs(q - least)) < 0.01 else record.number(6, 1.0)
        gen.append([here[BUS_I], record.number(2), q, most, least, held, record.number(m, base),
                    float(record.whole(m + 6, 1) > 0), record.number(m + 8, 9999.0), record.number(m + 9, -9999.0)])
        behind.append(complex(record.number(m + 1), record.number(m + 2, 1.0)))
        names.append((record.fields[1] if len(record.fields) > 1 else "") or "1")

    branch = []

    def join(start, end, z, charging=0.0, ratio=0.0, angle=0.0, on=True):
        z = z if abs(z) > 1e-6 else complex(0, _LEAST_X)
        branch.append([start[BUS_I], end[BUS_I], z.real, z.imag, charging, 0, 0, 0, ratio, angle, float(on), -360,
                       360])

    for record in sections["branch"]:
        ends, on, k = (row(record), row(record, 1)), record.whole(at["on"], 1) > 0, at["shunts"]
        join(*ends, complex(record.number(3), record.number(4)), record.number(5), on=on)
        for here in ends if on else ():
            here[GS] += record.number(k) * base
            here[BS] += record.number(k + 1) * base
            k += 2
    for record in sections["switching device"]:
        join(row(record), row(record, 1), complex(0, record.number(3)), on=record.whole(16, 1) > 0)

    tables = _corrections(sections["impedance correction"], 2 if revision >= 34 else 1)
    records, k, star = sections["transformer"], 0, 10 ** len(str(max(place)))
    while k < len(records):
        one = records[k]
        count = 3 if one.whole(2) else 2
        if len(records) < k + 2 + count:
            raise ValueError(f"{one.where}: the data of this transformer end too early")
        two, *sides = records[k + 1:k + 2 + count]
        k += 2 + count
        ends, status = [row(one, j) for j in range(count)], one.whole(11, 1)
        name = "transformer " + "-".join(f"{end[BUS_I]:g}" for end in ends)
        ratios, angles, pairs, magnetizing = _windings(name, one, two, sides, [end[BASE_KV] for end in ends], base)
        if status:
            ends[0][GS] += magnetizing.real * base
            ends[0][BS] += magnetizing.imag * base
        numbers = [side.whole(at["table"]) for side in (sides if count == 3 else sides[:1])]
        if any(numbers) and status and "impedance corrections" not in leave_out:
            if count == 3 or numbers[0] not in tables:
                foreign.setdefault("impedance corrections", []).append(name)
            else:
                pairs[0] *= _corrected(tables[numbers[0]], ratios[0], angles[0])
        if count == 2:
            join(*ends, pairs[0] * ratios[1] ** 2, ratio=ratios[0] / ratios[1], angle=angles[0], on=status > 0)
        elif status:
            star += 1
            first, second, third = pairs  # of the windings 1 and 2, 2 and 3, 3 and 1
            legs = (first + third - second) / 2, (first + second - third) / 2, (second + third - first) / 2
            bus.append([star, PQ, 0.0, 0.0, 0.0, 0.0, ends[0][BUS_AREA], two.number(9, 1.0), two.number(10),
                        ends[0][BASE_KV], ends[0][10], 1.1, 0.9])
            for end, leg, ratio, angle, off in zip(ends, legs, ratios, angles, (4, 2, 3)):
                join(end, bus[-1], leg, ratio=ratio, angle=angle, on=status != off)

    foreign = {kind: names for kind, names in foreign.items() if names}
    if foreign:
        found = "; ".join(f"{kind}: {', '.join(names[:5])}{', ...' if len(names) > 5 else ''}"
                          for kind, names in foreign.items())
        raise ValueError(f"{path.name}: a power flow case has no place for some devices in service ({found}). "
                         f"To read the file without them, use leave_out={list(foreign)}")
    return Case(path.stem, base, np.array(bus, dtype=float), np.array(gen, dtype=float).reshape(-1, 10),
                np.array(branch, dtype=float).reshape(-1, 13), hertz or None, np.array(behind, dtype=complex),
                tuple(names))


__all__ = ["load_psse_raw", "write_psse_raw"]
