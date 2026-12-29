"""Read the dynamic data of generators from PSS/E files (DYR).

A record of such a file holds a bus number, the name of a model, the ID of a unit at this bus
and the constants of the model. A slash ends it. :func:`load_psse_dyr` collects the records of
every unit and turns them into the arguments of
:meth:`qtransient.Circuit.add_synchronous_generator` or
:meth:`qtransient.Circuit.add_grid_following_inverter`. :func:`to_circuit` puts them into the
circuit of a power flow case.

docs/psse.md has the models, the checks against PSS/E and the limits.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace as amended
from pathlib import Path
from types import SimpleNamespace

from ..regulators import ESAC1A, ESDC1A, ESDC2A, EXST1, GAST, HYGOV, IEEEG1, IEEEST, KINDS, SEXS, SIGNALS, TGOV1
from .psse import _TOKEN, _Record

#: Shortest time constant (s) of a block that needs one. PSS/E takes a zero there.
SHORTEST = 1e-3
#: A damper that does not change the reactance of the q axis still takes part in the saturation of GENROU. Then
#: the transient reactance has this share of the synchronous one.
BESIDE = 0.999
#: Some files have no leakage reactance. Then it is this share of the subtransient one.
LEAST = 1e-3


class _Unknown(ValueError):
    """Data that the models of the package do not have."""


class _Constants(SimpleNamespace):
    """Input constants and any changes made when constructing the model."""

    def adjusted(self, name, value, unit="pu"):
        old = getattr(self, name)
        if old != value:
            self.adjustments.append(f"{name.upper()} from {old:g} to {value:g} {unit}")
        return value

    def seconds(self, name):
        value = getattr(self, name)
        return self.adjusted(name, SHORTEST, "s") if 0 <= value < SHORTEST else value


# ---------------------------------------------------------------------- the models of the package
def _salient(kind):
    def make(c):
        if c.h <= 0:
            raise ValueError(f"{kind}: inertia H must be positive")
        leakage = dict(xl_pu=c.xl) if c.xl > 0 else dict(xl_pu=c.adjusted("xl", LEAST * c.x2), x0_pu=c.x2)
        return dict(xd_pu=c.xd, xq_pu=c.xq, xd1_pu=c.xd1, xd2_pu=c.x2, xq2_pu=c.x2, **leakage, td10_s=c.td1,
                    td20_s=c.td2, tq20_s=c.tq2, inertia_s=c.h, damping_pu=c.d, s10=c.s10, s12=c.s12, saturation=kind)
    return make


def _round(kind):
    """The same with a second damper in the q axis."""
    def make(c):
        xq1 = min(c.xq1, BESIDE * c.xq) if c.s10 > 0 and c.s12 > 0 else c.xq1
        return {**_salient(kind)(c), "xq1_pu": c.adjusted("xq1", xq1), "tq10_s": c.tq1}
    return make


def _classical(c):
    """Its reactance stands in the RAW file, so :func:`to_circuit` adds it."""
    if c.h < 0:
        raise ValueError("GENCLS: inertia H must be nonnegative")
    if c.h == 0 and c.d:
        c.adjustments.append("fixed voltage source ignores damping D")
    return dict(inertia_s=c.h, damping_pu=c.d) if c.h > 0 else None


def _sexs(c):
    return SEXS(k=c.k, ta_tb=c.tatb, tb_s=c.tb, te_s=c.seconds("te"), emin_pu=c.emin, emax_pu=c.emax)


def _scrx(c):
    if c.rcrfd:
        c.adjustments.append("RC/RFD has no effect for negative field current")
    return SEXS(k=c.k, ta_tb=c.tatb, tb_s=c.tb, te_s=c.seconds("te"), emin_pu=c.emin, emax_pu=c.emax,
                bus_fed=c.cswitch == 0)


def _exst1(c):
    return EXST1(ka=c.ka, ta_s=c.seconds("ta"), tb_s=c.tb, tc_s=c.tc, vrmin_pu=c.vrmin, vrmax_pu=c.vrmax, kc=c.kc,
                 kf=c.kf, tf_s=c.seconds("tf"), vimin_pu=c.vimin, vimax_pu=c.vimax, tr_s=c.tr)


def _rotating(kind, emin):
    """An exciter with a DC generator, whose field voltage has the lower limit ``emin``."""
    def make(c):
        low, high = c.vrmin, c.vrmax
        if not high:  # PSS/E finds it from the saturation
            if c.ke > 0:
                raise _Unknown("VRMAX = 0 together with a positive KE")
            high = c.adjusted("vrmax", c.se2 * c.e2)
            low = c.adjusted("vrmin", -high)
        if not c.ke:
            c.adjustments.append("KE determined at initialization")
        return kind(ka=c.ka, ta_s=c.seconds("ta"), vrmin_pu=low, vrmax_pu=high, ke=c.ke or None, te_s=c.seconds("te"),
                    kf=c.kf, tf_s=c.seconds("tf"), e1_pu=c.e1, se1=c.se1, e2_pu=c.e2, se2=c.se2,
                    tb_s=getattr(c, "tb", 0.0), tc_s=getattr(c, "tc", 0.0), tr_s=c.tr, emin_pu=emin)
    return make


def _esac1a(c):
    return ESAC1A(ka=c.ka, ta_s=c.seconds("ta"), vamin_pu=c.vamin, vamax_pu=c.vamax, te_s=c.seconds("te"), kf=c.kf,
                  tf_s=c.seconds("tf"), kc=c.kc, kd=c.kd, ke=c.ke, e1_pu=c.e1, se1=c.se1, e2_pu=c.e2, se2=c.se2,
                  vrmin_pu=c.vrmin, vrmax_pu=c.vrmax, tb_s=c.tb, tc_s=c.tc, tr_s=c.tr)


def _tgov1(c):
    return TGOV1(r_pu=c.r, t1_s=c.seconds("t1"), vmax_pu=c.vmax, vmin_pu=c.vmin, t2_s=c.t2, t3_s=c.t3, dt_pu=c.dt)


def _gast(c):
    return GAST(r_pu=c.r, t1_s=c.seconds("t1"), t2_s=c.seconds("t2"), t3_s=c.seconds("t3"), at_pu=c.at, kt=c.kt,
                vmax_pu=c.vmax, vmin_pu=c.vmin, dt_pu=c.dturb)


def _hygov(c):
    return HYGOV(r_pu=c.r, r_temp_pu=c.rtemp, tr_s=c.tr, tf_s=c.seconds("tf"), tg_s=c.seconds("tg"), velm_pu=c.velm,
                 gmax_pu=c.gmax, gmin_pu=c.gmin, tw_s=c.tw, at=c.at, dt_pu=c.dturb, qnl_pu=c.qnl)


def _ieeeg1(c):
    if c.jbus or c.k2 or c.k4 or c.k6 or c.k8:
        raise _Unknown("a second generator on the same turbine")
    return IEEEG1(k=c.k, t1_s=c.t1, t2_s=c.t2, t3_s=c.seconds("t3"), uo_pu=c.uo, uc_pu=c.uc, pmax_pu=c.pmax,
                  pmin_pu=c.pmin, t4_s=c.t4, k1=c.k1, t5_s=c.t5, k3=c.k3, t6_s=c.t6, k5=c.k5, t7_s=c.t7, k7=c.k7)


def _ieeest(c):
    signals = dict(zip((1, 3, 4, 5), SIGNALS))
    if c.ics not in signals:
        raise _Unknown(f"input {c.ics:g}. Known are 1, 3, 4 and 5")
    if c.ib not in (0, c.bus):
        raise _Unknown("a signal from another bus")
    return IEEEST(signals[c.ics], a1=c.a1, a2=c.a2, a3=c.a3, a4=c.a4, a5=c.a5, a6=c.a6, t1_s=c.t1, t2_s=c.t2,
                  t3_s=c.t3, t4_s=c.t4, t5_s=c.t5, t6_s=c.seconds("t6"), ks=c.ks, lsmax_pu=c.lsmax, lsmin_pu=c.lsmin,
                  vcu_pu=c.vcu, vcl_pu=c.vcl)


def _converter(c):
    c.adjustments.append("grid-following inverter at fixed active and reactive power")
    return {}


def _plant(c):
    c.adjustments.append("plant voltage and frequency controls omitted from fixed-power inverter")
    return {}


def _current_limit(c):
    c.adjustments.append("only IMAX and PQFLAG applied")
    return dict(current_limit_pu=c.imax, priority="p" if c.pqflag else "q")


_ROTOR = "h d xd xq xd1"
_DC = "tr ka ta tb tc vrmax vrmin ke te kf tf switch e1 se1 e2 se2"
#: What each model describes, the names of its constants in the order of the file, and how they become ours. The
#: first values of some models are integers or, for another generator, its ID.
_MODELS = {
    "GENROU": ("machine", f"td1 td2 tq1 tq2 {_ROTOR} xq1 x2 xl s10 s12", _round("GENROU")),
    "GENROE": ("machine", f"td1 td2 tq1 tq2 {_ROTOR} xq1 x2 xl s10 s12", _round("GENROE")),
    "GENSAL": ("machine", f"td1 td2 tq2 {_ROTOR} x2 xl s10 s12", _salient("GENSAL")),
    "GENSAE": ("machine", f"td1 td2 tq2 {_ROTOR} x2 xl s10 s12", _salient("GENSAE")),
    "GENCLS": ("machine", "h d", _classical),
    "SEXS": ("exciter", "tatb tb k te emin emax", _sexs),
    "SCRX": ("exciter", "tatb tb k te emin emax cswitch rcrfd", _scrx),
    "EXST1": ("exciter", "tr vimax vimin tc tb ka ta vrmax vrmin kc kf tf", _exst1),
    "IEEET1": ("exciter", _DC.replace(" tb tc", ""), _rotating(ESDC1A, None)),
    "IEEEX1": ("exciter", _DC, _rotating(ESDC1A, None)),
    "ESDC1A": ("exciter", _DC, _rotating(ESDC1A, 0.0)),
    "EXDC2": ("exciter", _DC, _rotating(ESDC2A, None)),
    "ESDC2A": ("exciter", _DC, _rotating(ESDC2A, 0.0)),
    "ESAC1A": ("exciter", "tr tb tc ka ta vamax vamin te kf tf kc kd ke e1 se1 e2 se2 vrmax vrmin", _esac1a),
    "TGOV1": ("governor", "r t1 vmax vmin t2 t3 dt", _tgov1),
    "GAST": ("governor", "r t1 t2 t3 at kt vmax vmin dturb", _gast),
    "HYGOV": ("governor", "r rtemp tr tf tg velm gmax gmin tw at dturb qnl", _hygov),
    "IEEEG1": ("governor", "jbus m k t1 t2 t3 uo uc pmax pmin t4 k1 k2 t5 k3 k4 t6 k5 k6 t7 k7 k8", _ieeeg1),
    "IEEEST": ("stabilizer", "ics ib a1 a2 a3 a4 a5 a6 t1 t2 t3 t4 t5 t6 ks lsmax lsmin vcu vcl", _ieeest),
    "REGCA1": ("inverter", "lvplsw", _converter),
    "REECA1": ("inverter control", "busr pfflag vflag qflag pflag pqflag vdip vup trv dbd1 dbd2 kqv iqh1 iql1 vref0 "
               "iqfrz thld thld2 tp qmax qmin vmax vmin kqp kqi kvp kvi vbias tiq dpmax dpmin pmax pmin imax",
               _current_limit),
    "REECB1": ("inverter control", "busr pfflag vflag qflag pqflag vdip vup trv dbd1 dbd2 kqv iqh1 iql1 vref0 tp qmax "
               "qmin vmax vmin kqp kqi kvp kvi tiq dpmax dpmin pmax pmin imax", _current_limit),
    "REPCA1": ("plant control", "", _plant),
}
#: Constants that are the ID of a unit and not a number.
_TEXT = {"m"}


@dataclass(frozen=True)
class _DyrRecord:
    """One source record in the order of the file. A reason means it was left out."""

    bus: int | None
    ident: str
    model: str
    part: str | None
    line: int
    reason: str = ""
    replacement: str = ""
    adjustments: tuple[str, ...] = ()


@dataclass
class Dynamics:
    """Dynamic data of the generators of a grid, by bus number and ID of the unit.

    ``machines`` has arguments of :meth:`qtransient.Circuit.add_synchronous_generator` and
    ``inverters`` those of :meth:`qtransient.Circuit.add_grid_following_inverter`. You can change them.
    A unit in ``sources`` keeps its internal voltage. ``models`` tells how many records of each model the
    file has, and ``left_out`` counts the records omitted. ``records`` preserves the import decisions in
    file order, including each record's ``bus``, ``ident``, ``model``, ``part``, first ``line``, any
    ``replacement``, ``adjustments`` and the ``reason`` for an omission. A skipped non-generator record
    can have ``bus=None``. Editing a machine after import leaves these decisions unchanged.
    """

    name: str
    machines: dict = field(default_factory=dict)
    inverters: dict = field(default_factory=dict)
    sources: set = field(default_factory=set)
    models: dict = field(default_factory=dict)
    left_out: dict = field(default_factory=dict)
    records: tuple[_DyrRecord, ...] = ()

    def __repr__(self) -> str:
        return (f"Dynamics({self.name!r}, machines={len(self.machines)}, inverters={len(self.inverters)}, "
                f"sources={len(self.sources)})")

    def __str__(self) -> str:
        def counted(models):
            return ", ".join(f"{count} {model}" for model, count in models.items())
        kinds = ((len(self.machines), "synchronous generator"), (len(self.inverters), "inverter"),
                 (len(self.sources), "voltage source"))
        parts = [f"{count} {kind}{'s' * (count != 1)}" for count, kind in kinds if count]
        return (f"{self.name}: {', '.join(parts) or 'no generators'}\nfrom {counted(self.models) or 'no records'}"
                + (f"\nwithout {counted(self.left_out)}" if self.left_out else ""))


def _records(path):
    """Records of a file. A slash ends each of them, and what follows it in the same line is a comment."""
    text, first = "", None
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if line.startswith("@!"):
            continue
        end = next((token.start() for token in _TOKEN.finditer(line) if token[0][0] == "/"), None)
        if line[:end].strip():
            text, first = f"{text} {line[:end]}", first or number
        if end is not None and first:
            yield first, _Record(text, f"{path.name}, line {first}")
            text, first = "", None
    if first:
        yield first, _Record(text, f"{path.name}, line {first}")


def _unit(bus, ident):
    """How the units of a RAW and a DYR file find each other. Blanks and case do not count."""
    return bus, str(ident).strip().upper() or "1"


def _made(entry, record, bus, begin, adjustments):
    """Turn the constants of a record, which begin at this field, into arguments or a control."""
    _, names, make = entry
    names, given = names.split(), len(record.fields) - begin
    if given < len(names):
        raise ValueError(f"{record.where}: {record.fields[1]} needs {len(names)} constants, but there are {given}")
    values = {}
    for k, name in enumerate(names, begin):
        if name in _TEXT:
            values[name] = record.fields[k]
            continue
        values[name] = record.number(k)
        if not math.isfinite(values[name]):
            raise ValueError(f"{record.fields[1]}: {name.upper()} in column {k + 1} must be finite")
        if name == "h" and values[name] == 0:
            if not record.fields[k]:
                raise ValueError(f"{record.fields[1]}: missing inertia H in column {k + 1}")
            try:
                record.whole(k)  # Verify exact zero, since an underflow must never select a fixed source.
            except ValueError:
                raise ValueError(f"{record.fields[1]}: inertia H in column {k + 1} underflows to zero") from None
    return make(_Constants(bus=bus, adjustments=adjustments, **values))


def _in_place(value, record, bus, begin, adjustments):
    """What a replacement gives for a record, and which part of a unit it is."""
    if callable(value):
        value = value([record.number(k) for k in range(begin, len(record.fields))])
    if value is None:
        return None, None, "None"
    if isinstance(value, str):
        entry = _MODELS.get(value.upper())
        if entry is None:
            raise ValueError(f"replace: there is no model {value!r}. Known are {', '.join(_MODELS)}")
        return entry[0], _made(entry, record, bus, begin, adjustments), value.upper()
    if isinstance(value, dict):
        return "machine", dict(value), "machine parameters"
    for part, kinds in KINDS.items():
        if isinstance(value, kinds):
            return part, value, type(value).__name__
    raise TypeError("replace: expected None, the name of a model, an exciter, governor or stabilizer, a dictionary "
                    f"with data of a generator, or a function that gives one of them, not {value!r}")


def _assemble(data, unit, own, records, filename):
    """Attach applicable controls and account for every other record of this unit."""
    machine, inverter = own.pop("machine", None), own.pop("inverter", None)
    if machine and inverter or not (machine or inverter):
        _, index = next(iter(own.values()), None) or machine
        rec = records[index]
        raise ValueError(f"{filename}, line {rec.line}: unit {rec.ident!r} at bus {rec.bus} has {rec.model}, but " + (
            "it is a machine and an inverter" if machine else "no model of its machine or inverter"))
    if inverter:
        data.inverters[unit] = {**inverter[0], **own.get("inverter control", ({},))[0]}
    elif machine[0] is None:
        data.sources.add(unit)
    else:
        data.machines[unit] = dict(machine[0])

    for part, (made, index) in own.items():
        rec = records[index]
        if inverter:
            if part in ("inverter control", "plant control"):
                continue
            reason = "an inverter cannot use a synchronous generator control"
        elif unit in data.sources:
            reason = "GENCLS with H = 0 is a fixed voltage source"
        elif part not in KINDS:
            reason = "a synchronous generator cannot use an inverter control"
        elif part == "stabilizer" and "exciter" not in own and not machine[0].get("exciter"):
            reason = "a stabilizer requires an exciter"
        else:
            data.machines[unit][part] = made
            continue
        records[index] = amended(rec, reason=reason)
        data.left_out[rec.model] = data.left_out.get(rec.model, 0) + 1
        warnings.warn(f"{filename}, line {rec.line}: left out {rec.model} for unit {rec.ident!r} at bus "
                      f"{rec.bus} because {reason}", stacklevel=3)


def load_psse_dyr(path: str | Path, *, replace=None) -> Dynamics:
    """Read the dynamic data of generators from a PSS/E file (DYR).

    ``to_circuit(case, dynamics=load_psse_dyr("grid.dyr"))`` builds the circuit with them. The reader
    knows these models:

    - machines GENROU, GENROE, GENSAL, GENSAE and GENCLS
    - exciters SEXS, SCRX, EXST1, IEEET1, IEEEX1, ESDC1A, EXDC2, ESDC2A and ESAC1A
    - governors TGOV1, GAST, HYGOV and IEEEG1
    - the stabilizer IEEEST
    - inverters REGCA1 with REECA1 or REECB1 and REPCA1. They become grid-following inverters that
      keep their active and reactive power, with the current limit of the file

    Any other model raises an error that lists what the file needs. ``replace`` says what to take
    instead, by the name of the model. None leaves its records out: without its exciter a generator
    has a constant field voltage, without its governor a constant power of the turbine. A value can
    also be

    - an exciter, governor or stabilizer such as ``qt.TGOV1(r_pu=0.04)``
    - the name of a model with the same constants, such as ``"GENROU"``
    - a function that gets the list of constants and gives one of these.

    For example, ``replace={"STAB2A": None, "IEESGO": lambda c: qt.TGOV1(t1_s=c[2])}``. This also
    replaces models that the reader knows. Only an explicit H of zero selects a fixed voltage source
    for GENCLS. A control that cannot act on its unit is reported in a warning and in ``left_out``.
    """
    path = Path(path)
    replace = {str(name).upper(): value for name, value in (replace or {}).items()}
    counts, left_out, unknown, special = Counter(), Counter(), Counter(), []
    records = []
    parts = defaultdict(dict)  # of every unit: what each of its models has become, and where it stands
    for line, record in _records(path):
        if len(record.fields) < 2:  # a zero or a Q ends some files
            continue
        model, begin = record.fields[1].upper(), 3
        if model == "USRMDL" and len(record.fields) > 3:  # its name comes later, and six numbers follow it
            model, begin = record.fields[3].upper(), 10
        counts[model] += 1
        if model not in _MODELS and model not in replace:
            unknown[model] += 1
            continue
        given = replace.get(model, model)
        ident = record.fields[2] if len(record.fields) > 2 else "1"
        try:
            bus = record.whole(0)
            if bus <= 0:
                raise ValueError(f"{record.where}: bus number must be positive")
        except ValueError:
            # Explicitly skipped extensions may name a device instead of a bus, e.g. ANDES Line 'Toggle'.
            if given is not None or model in _MODELS:
                raise
            bus = None
        adjustments = []
        try:
            part, made, target = _in_place(given, record, bus, begin, adjustments)
        except _Unknown as problem:
            special.append((model, record.where, str(problem)))
            continue
        except (ValueError, TypeError) as problem:
            text = str(problem)
            known = text.startswith((path.name, "replace"))
            raise type(problem)(text if known else f"{record.where}: {text}") from None
        unit = _unit(bus, ident)
        records.append(_DyrRecord(bus, unit[1], model, part, line, reason="excluded by replace" if part is None else "",
                                  replacement=target if model in replace else "", adjustments=tuple(adjustments)))
        if part is None:
            left_out[model] += 1
            continue
        if part in parts[unit]:
            raise ValueError(f"{record.where}: unit {unit[1]!r} at bus {bus} has two models of its {part}, the other "
                             f"one is in line {records[parts[unit][part][1]].line}")
        parts[unit][part] = made, len(records) - 1

    if unknown or special:
        what = [f"{count} {model}" for model, count in unknown.items()]
        what += [f"{model} with {text} ({where.split(', ')[1]})" for model, where, text in special]
        names = dict.fromkeys([*unknown, *(model for model, *_ in special)])
        raise ValueError(f"{path.name}: the reader has no model for {'; '.join(what)}. Say what to take instead, for "
                         f"example nothing: replace={dict.fromkeys(names)}")

    data = Dynamics(path.stem, models=dict(counts), left_out=dict(left_out))
    for unit, own in parts.items():
        _assemble(data, unit, own, records, path.name)
    data.records = tuple(records)
    return data


__all__ = ["Dynamics", "load_psse_dyr"]
