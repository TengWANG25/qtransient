"""Power flow case data in MATPOWER format.

Column layout follows the MATPOWER case format (version 2). Only the
standard columns used by power flow are read; extra columns are kept.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

# bus columns
BUS_I, BUS_TYPE, PD, QD, GS, BS, BUS_AREA, VM, VA, BASE_KV, ZONE = range(11)
PQ, PV, REF, NONE = 1, 2, 3, 4
# gen columns
GEN_BUS, PG, QG, QMAX, QMIN, VG, MBASE, GEN_STATUS, PMAX, PMIN = range(10)
# branch columns
F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, RATE_B, RATE_C, TAP, SHIFT, BR_STATUS = range(11)


class Load(NamedTuple):
    """One of the loads at a bus. ``bus`` of a :class:`Case` has the sum of their powers in MW and Mvar."""

    bus: int
    ident: str
    area: int
    zone: int
    owner: int
    p_mw: float
    q_mvar: float


@dataclass
class Case:
    """A power flow case: MATPOWER-style ``bus``, ``gen`` and ``branch`` matrices.

    A PSS/E file also tells the rated frequency ``frequency_hz``, in ``gen_z_pu`` the impedance
    behind which each generator is a voltage source, on its own base, and in ``gen_ids`` what tells the
    generators at one bus apart. ``loads`` has every :class:`Load` in service, since dynamic data can refer to
    their IDs, areas, zones and owners. A MATPOWER case has none of them.
    """

    name: str
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    frequency_hz: float | None = None
    gen_z_pu: np.ndarray | None = None
    gen_ids: tuple[str, ...] | None = None
    loads: tuple[Load, ...] | None = None

    def __post_init__(self) -> None:
        self.bus = np.array(self.bus, dtype=float, ndmin=2)
        self.gen = np.array(self.gen, dtype=float, ndmin=2)
        self.branch = np.array(self.branch, dtype=float, ndmin=2)
        if self.gen_z_pu is not None:
            self.gen_z_pu = np.array(self.gen_z_pu, dtype=complex, ndmin=1)
        if self.gen_ids is not None:
            self.gen_ids = tuple(map(str, self.gen_ids))
        if self.loads is not None:
            self.loads = tuple(Load(*each) for each in self.loads)
        self._bus_index()

    def _bus_index(self) -> dict[int, int]:
        """Validate external numbering before indexing, including after in-place case edits."""
        fields = ((self.bus, 13), (self.gen, 10), (self.branch, 11))
        if any(a.ndim != 2 or a.shape[1] < n for a, n in fields):
            raise ValueError("bus, gen and branch need at least 13, 10 and 11 columns (MATPOWER format)")
        if self.gen_z_pu is not None and self.gen_z_pu.shape != (len(self.gen),):
            raise ValueError("gen_z_pu needs one impedance for each row of gen")
        if self.gen_ids is not None and len(self.gen_ids) != len(self.gen):
            raise ValueError("gen_ids needs one name for each row of gen")
        if not np.isfinite(self.base_mva) or self.base_mva <= 0:
            raise ValueError("base_mva must be finite and positive")
        if not np.isin(self.bus[:, BUS_TYPE], (PQ, PV, REF, NONE)).all():
            raise ValueError("bus type must be 1 (PQ), 2 (PV), 3 (reference) or 4 (isolated)")
        numbers = self.bus[:, BUS_I]
        if (not np.isfinite(numbers).all() or np.any(numbers != np.trunc(numbers))
                or np.any(np.abs(numbers) >= 2**53)):
            raise ValueError("bus numbers must be finite integers with magnitude below 2**53")
        index = {int(b): i for i, b in enumerate(numbers)}
        if len(index) != len(numbers):
            raise ValueError("duplicate bus numbers")
        # Compare the original values. Casting an endpoint such as 2.9 to
        # an integer first would silently wire the branch to bus 2.
        at_loads = np.array([load.bus for load in self.loads or ()], dtype=float)
        for label, ids in (("gen", self.gen[:, GEN_BUS]), ("branch", self.branch[:, [F_BUS, T_BUS]].ravel()),
                           ("loads", at_loads)):
            missing = np.setdiff1d(ids, numbers)
            if missing.size:
                raise ValueError(f"{label} data refers to unknown buses {missing[:5].tolist()}")
        return index

    def units(self) -> list[tuple[int, str]]:
        """Bus number and ID of every generator. Without IDs those at a bus are "1", "2" and so on."""
        seen, found = Counter(), []
        for k, bus in enumerate(self.gen[:, GEN_BUS]):
            seen[bus] += 1
            found.append((int(bus), str(seen[bus]) if self.gen_ids is None else self.gen_ids[k]))
        return found

    def loads_at(self, row: int) -> list[Load]:
        """The single loads at the bus in this row of ``bus``, which together have the power there.

        If somebody has changed the power since the file was read, they share the difference in proportion to their
        active power. Without single loads the bus has one with the ID "1".
        """
        number, p, q = int(self.bus[row, BUS_I]), float(self.bus[row, PD]), float(self.bus[row, QD])
        own = [load for load in self.loads or () if load.bus == number]
        if not own:
            area, zone = (int(self.bus[row, column]) for column in (BUS_AREA, ZONE))
            return [Load(number, "1", area, zone, 1, p, q)] if p or q else []
        total = sum(load.p_mw for load in own)
        more = p - total, q - sum(load.q_mvar for load in own)
        shares = [load.p_mw / total if total else 1 / len(own) for load in own]
        return [load._replace(p_mw=load.p_mw + share * more[0], q_mvar=load.q_mvar + share * more[1])
                for load, share in zip(own, shares)]

    def with_load(self, bus: int, p_mw: float, q_mvar: float = 0.0, ident: str = "DC") -> Case:
        """A copy of this case with one more load at a bus, such as a new data center.

        ``to_circuit(case, loads={(bus, "DC"): qt.DataCenter()})`` tells what kind of load it is. The reference bus
        gives its power as long as no generator gets another one.
        """
        index, ident = self._bus_index(), str(ident).strip()
        if bus not in index:
            raise ValueError(f"there is no bus {bus}")
        if not (np.isfinite(p_mw) and np.isfinite(q_mvar)):
            raise ValueError("the power of a load must be finite")
        loads = [load for row in range(len(self.bus)) for load in self.loads_at(row)]
        if any(load.bus == bus and load.ident == ident for load in loads):
            raise ValueError(f"bus {bus} has a load {ident!r} already")
        table = self.bus.copy()
        row = table[index[bus]]
        row[[PD, QD]] += p_mw, q_mvar
        new = Load(int(bus), ident, int(row[BUS_AREA]), int(row[ZONE]), 1, float(p_mw), float(q_mvar))
        return replace(self, bus=table, loads=(*loads, new))

    @property
    def n_bus(self) -> int:
        return self.bus.shape[0]

    def __repr__(self) -> str:
        return (
            f"Case({self.name!r}, buses={self.n_bus}, gens={self.gen.shape[0]}, "
            f"branches={self.branch.shape[0]}, baseMVA={self.base_mva:g})"
        )


def from_ppc(ppc: dict, name: str = "case") -> Case:
    """Build a :class:`Case` from a PYPOWER/MATPOWER-style dict (``baseMVA``, ``bus``, ``gen``, ``branch``)."""
    return Case(name, float(ppc["baseMVA"]), ppc["bus"], ppc["gen"], ppc["branch"])


def load_matpower(path: str | Path) -> Case:
    """Read a MATPOWER case file (``.m``, format version 2).

    Reads literal values of ``mpc.baseMVA``, ``mpc.bus``, ``mpc.gen`` and
    ``mpc.branch`` as text. MATLAB code is never evaluated. For scripts
    that calculate or modify the data, pass the evaluated data to
    :func:`from_ppc` instead.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    code = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    code = re.sub(r"\.\.\.[ \t]*\n", " ", code)

    version = re.search(r"mpc\.version\s*=\s*'(\d+)'", code)
    if version and version.group(1) != "2":
        raise ValueError(f"{path.name}: only MATPOWER case format version 2 is supported")

    # Some cases (e.g. case33bw) convert kW or ohms after the literal
    # matrices. Ignoring those writes would silently change the network.
    writes = re.finditer(
        r"\bmpc\s*\.\s*(baseMVA|bus|gen|branch)\b\s*(\([^;=]*\))?\s*=(?!=)", code
    )
    seen = set()
    for write in writes:
        field, index = write.groups()
        if index is not None or field in seen:
            raise ValueError(
                f"{path.name}: unsupported MATLAB modification of mpc.{field}. "
                "Pass the evaluated case data to from_ppc()."
            )
        seen.add(field)

    base = re.search(r"mpc\.baseMVA\s*=\s*([-+0-9.eE]+)\s*;", code)
    if not base:
        raise ValueError(f"{path.name}: mpc.baseMVA not found")
    func = re.search(r"function\s+\w+\s*=\s*(\w+)", code)

    def matrix(field: str) -> np.ndarray:
        m = re.search(rf"mpc\.{field}\s*=\s*\[(.*?)\]\s*;", code, re.S)
        if not m:
            raise ValueError(f"{path.name}: mpc.{field} not found")
        rows = []
        for row in re.split(r"[;\n]", m.group(1)):
            values = row.replace(",", " ").split()
            if values:
                rows.append([float(v) for v in values])
        if len({len(r) for r in rows}) != 1:
            raise ValueError(f"{path.name}: rows of mpc.{field} have different lengths")
        return np.array(rows)

    name = func.group(1) if func else path.stem
    return Case(name, float(base.group(1)), matrix("bus"), matrix("gen"), matrix("branch"))
