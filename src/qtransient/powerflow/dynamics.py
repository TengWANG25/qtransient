"""Read the dynamic data of generators and loads from PSS/E files (DYR).

A record of such a file holds a bus number, the name of a model, the ID of a unit at this bus
and the constants of the model. A slash ends it. :func:`load_psse_dyr` collects the records of
every unit and turns them into the arguments of
:meth:`qtransient.Circuit.add_synchronous_generator` or
:meth:`qtransient.Circuit.add_grid_following_inverter`. The record of a composite load becomes a
:class:`qtransient.CMLD`. It can also hold for all loads of an owner, a zone or an area.
:func:`to_circuit` puts them into the circuit of a power flow case.

docs/psse.md has the models, the checks against PSS/E and the limits.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from ..composite_load import CMLD, CMLDMotor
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


def _seconds(value):
    return max(value, SHORTEST) if value >= 0 else value


# ---------------------------------------------------------------------- the models of the package
def _salient(kind):
    def make(c):
        leakage = dict(xl_pu=c.xl) if c.xl > 0 else dict(xl_pu=LEAST * c.x2, x0_pu=c.x2)
        return dict(xd_pu=c.xd, xq_pu=c.xq, xd1_pu=c.xd1, xd2_pu=c.x2, xq2_pu=c.x2, **leakage, td10_s=c.td1,
                    td20_s=c.td2, tq20_s=c.tq2, inertia_s=c.h, damping_pu=c.d, s10=c.s10, s12=c.s12, saturation=kind)
    return make


def _round(kind):
    """The same with a second damper in the q axis."""
    def make(c):
        xq1 = min(c.xq1, BESIDE * c.xq) if c.s10 > 0 and c.s12 > 0 else c.xq1
        return {**_salient(kind)(c), "xq1_pu": xq1, "tq10_s": c.tq1}
    return make


def _classical(c):
    """Its reactance stands in the RAW file, so :func:`to_circuit` adds it."""
    return dict(inertia_s=c.h, damping_pu=c.d) if c.h > 0 else None


def _sexs(c):
    return SEXS(k=c.k, ta_tb=c.tatb, tb_s=c.tb, te_s=_seconds(c.te), emin_pu=c.emin, emax_pu=c.emax)


def _scrx(c):
    return SEXS(k=c.k, ta_tb=c.tatb, tb_s=c.tb, te_s=_seconds(c.te), emin_pu=c.emin, emax_pu=c.emax,
                bus_fed=c.cswitch == 0)


def _exst1(c):
    return EXST1(ka=c.ka, ta_s=_seconds(c.ta), tb_s=c.tb, tc_s=c.tc, vrmin_pu=c.vrmin, vrmax_pu=c.vrmax, kc=c.kc,
                 kf=c.kf, tf_s=_seconds(c.tf), vimin_pu=c.vimin, vimax_pu=c.vimax, tr_s=c.tr)


def _rotating(kind, emin):
    """An exciter with a DC generator, whose field voltage has the lower limit ``emin``."""
    def make(c):
        low, high = c.vrmin, c.vrmax
        if not high:  # PSS/E finds it from the saturation
            if c.ke > 0:
                raise _Unknown("VRMAX = 0 together with a positive KE")
            high = c.se2 * c.e2
            low = -high
        return kind(ka=c.ka, ta_s=_seconds(c.ta), vrmin_pu=low, vrmax_pu=high, ke=c.ke or None, te_s=_seconds(c.te),
                    kf=c.kf, tf_s=_seconds(c.tf), e1_pu=c.e1, se1=c.se1, e2_pu=c.e2, se2=c.se2,
                    tb_s=getattr(c, "tb", 0.0), tc_s=getattr(c, "tc", 0.0), tr_s=c.tr, emin_pu=emin)
    return make


def _esac1a(c):
    return ESAC1A(ka=c.ka, ta_s=_seconds(c.ta), vamin_pu=c.vamin, vamax_pu=c.vamax, te_s=_seconds(c.te), kf=c.kf,
                  tf_s=_seconds(c.tf), kc=c.kc, kd=c.kd, ke=c.ke, e1_pu=c.e1, se1=c.se1, e2_pu=c.e2, se2=c.se2,
                  vrmin_pu=c.vrmin, vrmax_pu=c.vrmax, tb_s=c.tb, tc_s=c.tc, tr_s=c.tr)


def _tgov1(c):
    return TGOV1(r_pu=c.r, t1_s=_seconds(c.t1), vmax_pu=c.vmax, vmin_pu=c.vmin, t2_s=c.t2, t3_s=c.t3, dt_pu=c.dt)


def _gast(c):
    return GAST(r_pu=c.r, t1_s=_seconds(c.t1), t2_s=_seconds(c.t2), t3_s=_seconds(c.t3), at_pu=c.at, kt=c.kt,
                vmax_pu=c.vmax, vmin_pu=c.vmin, dt_pu=c.dturb)


def _hygov(c):
    return HYGOV(r_pu=c.r, r_temp_pu=c.rtemp, tr_s=c.tr, tf_s=_seconds(c.tf), tg_s=_seconds(c.tg), velm_pu=c.velm,
                 gmax_pu=c.gmax, gmin_pu=c.gmin, tw_s=c.tw, at=c.at, dt_pu=c.dturb, qnl_pu=c.qnl)


def _ieeeg1(c):
    if c.jbus or c.k2 or c.k4 or c.k6 or c.k8:
        raise _Unknown("a second generator on the same turbine")
    return IEEEG1(k=c.k, t1_s=c.t1, t2_s=c.t2, t3_s=_seconds(c.t3), uo_pu=c.uo, uc_pu=c.uc, pmax_pu=c.pmax,
                  pmin_pu=c.pmin, t4_s=c.t4, k1=c.k1, t5_s=c.t5, k3=c.k3, t6_s=c.t6, k5=c.k5, t7_s=c.t7, k7=c.k7)


def _ieeest(c):
    signals = dict(zip((1, 3, 4, 5), SIGNALS))
    if c.ics not in signals:
        raise _Unknown(f"input {c.ics:g}. Known are 1, 3, 4 and 5")
    if c.ib not in (0, c.bus):
        raise _Unknown("a signal from another bus")
    return IEEEST(signals[c.ics], a1=c.a1, a2=c.a2, a3=c.a3, a4=c.a4, a5=c.a5, a6=c.a6, t1_s=c.t1, t2_s=c.t2,
                  t3_s=c.t3, t4_s=c.t4, t5_s=c.t5, t6_s=_seconds(c.t6), ks=c.ks, lsmax_pu=c.lsmax, lsmin_pu=c.lsmin,
                  vcu_pu=c.vcu, vcl_pu=c.vcl)


def _converter(c):
    return {}


def _current_limit(c):
    return dict(current_limit_pu=c.imax, priority="p" if c.pqflag else "q")


def _composite(c):
    """Data of a composite load. What has no share in it keeps the default data, since files often have zeros there."""
    own = {name: value for name, value in vars(c).items() if name in CMLD.__dataclass_fields__}
    for letter in "abc":
        if getattr(c, f"fm{letter}") > 0:
            motor = {name[2:]: value for name, value in vars(c).items() if name.startswith(f"{letter}_")}
            kind = motor.pop("mtyp")
            if kind != 3:
                raise _Unknown(f"motors {letter.upper()} of type {kind:g}, which are no three-phase motors")
            own[f"motor_{letter}"] = CMLDMotor(**motor)
    if not c.fmd > 0:
        own = {name: value for name, value in own.items() if name not in _AIR.split()}
    return CMLD(**{**own, "ltc": int(c.ltc)})


#: Constants of a composite load in the order of PSS/E, those of the motors A to C and of the air conditioners last.
#: Nothing uses fb, which PSS/E sets to 0, nor the times of the tap changer.
_FEEDER = ("mva bss_pu rfdr_pu xfdr_pu fb xxf_pu tfixhs tfixls ltc tmin tmax step vmin_pu vmax_pu tdel_s ttap_s "
           "rcmp_pu xcmp_pu fma fmb fmc fmd fel pfel vd1_pu vd2_pu pfs p1e p1c p2e p2c pfrq q1e q1c q2e q2c qfrq")
_MOTOR = ("mtyp lf rs_pu ls_pu lp_pu lpp_pu tpo_s tppo_s h_s etrq vtr1_pu ttr1_s ftr1 vrc1_pu trc1_s vtr2_pu ttr2_s "
          "ftr2 vrc2_pu trc2_s")
_AIR = ("tstall_s trst_s tv_s tf_s lfmd comppf vstall_pu rstall_pu xstall_pu lfadj kp1 np1 kq1 nq1 kp2 np2 kq2 nq2 "
        "vbrk_pu frst vrst_pu cmpkpf cmpkqf vc1off_pu vc2off_pu vc1on_pu vc2on_pu tth_s th1t th2t fuvr vtr1_pu ttr1_s "
        "vtr2_pu ttr2_s")
_CMLD = " ".join([_FEEDER, *(f"{letter}_{name}" for letter in "abc" for name in _MOTOR.split()), _AIR])
#: For which loads a record holds, by the letters 5 and 6 of its model, in the order in which PSS/E prefers them.
SCOPES = {"BL": "bus", "OW": "owner", "ZN": "zone", "AR": "area", "AL": "all"}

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
    "REPCA1": ("plant control", "", _converter),
    **{f"CMLD{scope}U1": ("load", _CMLD, _composite) for scope in SCOPES},
    **{f"CMLD{scope}U2": ("load", _CMLD + " frcel", _composite) for scope in SCOPES},
}
#: Constants that are the ID of a unit and not a number.
_TEXT = {"m"}


@dataclass
class Dynamics:
    """Dynamic data of the generators and loads of a grid.

    ``machines`` has arguments of :meth:`qtransient.Circuit.add_synchronous_generator` and
    ``inverters`` those of :meth:`qtransient.Circuit.add_grid_following_inverter`, by bus number and ID of the
    unit. You can change them. A unit in ``sources`` keeps its internal voltage. ``loads`` has a
    :class:`qtransient.CMLD` for the loads of a bus, an owner, a zone, an area or all of them. Its keys are such as
    ``("bus", 16, "1")`` and ``("area", 4, "*")``, with the ID of a load or a star at the end. ``models`` tells
    how many records of each model the file has, and ``left_out`` those that nothing stands for.
    """

    name: str
    machines: dict = field(default_factory=dict)
    inverters: dict = field(default_factory=dict)
    sources: set = field(default_factory=set)
    models: dict = field(default_factory=dict)
    left_out: dict = field(default_factory=dict)
    loads: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"Dynamics({self.name!r}, machines={len(self.machines)}, inverters={len(self.inverters)}, "
                f"sources={len(self.sources)}" + f", loads={len(self.loads)}" * bool(self.loads) + ")")

    def load(self, bus, ident="1", area=None, zone=None, owner=None):
        """The data for a load at this bus, or None. The narrowest kind comes first, and an ID before a star."""
        ident = _unit(bus, ident)[1]
        for kind, number in ("bus", bus), ("owner", owner), ("zone", zone), ("area", area), ("all", 0):
            for own in (ident, "*"):
                if (kind, number, own) in self.loads:
                    return self.loads[kind, number, own]
        return None

    def __str__(self) -> str:
        def counted(models):
            return ", ".join(f"{count} {model}" for model, count in models.items())
        kinds = ((len(self.machines), "synchronous generator"), (len(self.inverters), "inverter"),
                 (len(self.sources), "voltage source"), (len(self.loads), "record of composite loads"))
        parts = [f"{count} {kind if count == 1 else _several(kind)}" for count, kind in kinds if count]
        return (f"{self.name}: {', '.join(parts) or 'no generators'}\nfrom {counted(self.models) or 'no records'}"
                + (f"\nwithout {counted(self.left_out)}" if self.left_out else ""))


def _several(kind):
    first, *rest = kind.split(" of ")
    return " of ".join([first + "s", *rest])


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
            yield _Record(text, f"{path.name}, line {first}")
            text, first = "", None
    if first:
        yield _Record(text, f"{path.name}, line {first}")


def _unit(bus, ident):
    """How the units of a RAW and a DYR file find each other. Blanks and case do not count."""
    return int(bus), str(ident).strip().upper() or "1"


def _made(entry, record, bus, begin):
    """Turn the constants of a record, which begin at this field, into arguments or a control."""
    _, names, make = entry
    names, given = names.split(), len(record.fields) - begin
    if given < len(names):
        model = record.fields[3 if record.fields[1].upper() in ("USRMDL", "USRLOD") else 1].upper()
        raise ValueError(f"{record.where}: {model} needs {len(names)} constants, but there are {given}")
    values = {name: record.fields[begin + k] if name in _TEXT else record.number(begin + k)
              for k, name in enumerate(names)}
    return make(SimpleNamespace(bus=bus, **values))


def _in_place(value, record, bus, begin):
    """What a replacement gives for a record, and which part of a unit it is."""
    if callable(value):
        value = value([record.number(k) for k in range(begin, len(record.fields))])
    if value is None:
        return None, None
    if isinstance(value, str):
        entry = _MODELS.get(value.upper())
        if entry is None:
            raise ValueError(f"replace: there is no model {value!r}. Known are {', '.join(_MODELS)}")
        return entry[0], _made(entry, record, bus, begin)
    if isinstance(value, dict):
        return "machine", dict(value)
    if isinstance(value, CMLD):
        return "load", value
    for part, kinds in KINDS.items():
        if isinstance(value, kinds):
            return part, value
    raise TypeError("replace: expected None, the name of a model, an exciter, governor or stabilizer, a dictionary "
                    "with data of a generator, a CMLD for a load, or a function that gives one of them, not "
                    f"{value!r}")


def load_psse_dyr(path: str | Path, *, replace=None) -> Dynamics:
    """Read the dynamic data of generators and loads from a PSS/E file (DYR).

    ``to_circuit(case, dynamics=load_psse_dyr("grid.dyr"))`` builds the circuit with them. The reader
    knows these models:

    - machines GENROU, GENROE, GENSAL, GENSAE and GENCLS
    - exciters SEXS, SCRX, EXST1, IEEET1, IEEEX1, ESDC1A, EXDC2, ESDC2A and ESAC1A
    - governors TGOV1, GAST, HYGOV and IEEEG1
    - the stabilizer IEEEST
    - inverters REGCA1 with REECA1 or REECB1 and REPCA1. They become grid-following inverters that
      keep their active and reactive power, with the current limit of the file
    - composite loads CMLDBLU2, CMLDOWU2, CMLDZNU2, CMLDARU2 and CMLDALU2, and the older ones whose
      names end with U1

    Any other model raises an error that lists what the file needs. ``replace`` says what to take
    instead, by the name of the model. None leaves its records out: without its exciter a generator
    has a constant field voltage, without its governor a constant power of the turbine. A value can
    also be

    - an exciter, governor or stabilizer such as ``qt.TGOV1(r_pu=0.04)``, or a ``qt.CMLD()`` for a load
    - the name of a model with the same constants, such as ``"GENROU"``
    - a function that gets the list of constants and gives one of these.

    For example, ``replace={"STAB2A": None, "IEESGO": lambda c: qt.TGOV1(t1_s=c[2])}``. This also
    replaces models that the reader knows. ``"USRLOD"`` stands for all user-written loads, among them
    the composite ones, so ``replace={"USRLOD": None}`` leaves them impedances.
    """
    path = Path(path)
    replace = {str(name).upper(): value for name, value in (replace or {}).items()}
    counts, left_out, unknown, special, loads = Counter(), Counter(), Counter(), [], {}
    parts = defaultdict(dict)  # of every unit: what each of its models has become, and where it stands
    for record in _records(path):
        if len(record.fields) < 2:  # a zero or a Q ends some files
            continue
        model, begin = record.fields[1].upper(), 3
        if model == "USRMDL" and len(record.fields) > 3:  # its name comes later, and six numbers follow it
            model, begin = record.fields[3].upper(), 10
        elif model == "USRLOD" and len(record.fields) > 6:  # as many integers as the seventh field tells come first
            model, begin = record.fields[3].upper(), 11 + record.whole(6)
            if "USRLOD" in replace:  # stands for all user-written loads that have no entry of their own
                replace.setdefault(model, replace["USRLOD"])
        counts[model] += 1
        if model not in _MODELS and model not in replace:
            unknown[model] += 1
            continue
        given = replace.get(model, model)
        if given is None:
            left_out[model] += 1
            continue
        bus = record.whole(0)
        try:
            part, made = _in_place(given, record, bus, begin)
            if part is None:
                left_out[model] += 1
                continue
        except _Unknown as problem:
            special.append((model, record.where, str(problem)))
            continue
        except (ValueError, TypeError) as problem:
            text = str(problem)
            known = text.startswith((path.name, "replace"))
            raise type(problem)(text if known else f"{record.where}: {text}") from None
        unit = _unit(bus, record.fields[2] if len(record.fields) > 2 else "1")
        if part == "load":
            kind = SCOPES.get(model[4:6])
            if kind is None:
                raise ValueError(f"{record.where}: {model} is no model of a load, so a CMLD cannot take its place")
            key = kind, 0 if kind == "all" else unit[0], unit[1]
            if key in loads:
                raise ValueError(f"{record.where}: there is a second record for the loads {unit[1]!r} of "
                                 + (f"{kind} {bus}" if key[1] else "all buses"))
            loads[key] = made
            continue
        if part in parts[unit]:
            raise ValueError(f"{record.where}: unit {unit[1]!r} at bus {bus} has two models of its {part}, the other "
                             f"one is in line {parts[unit][part][1].rsplit(' ', 1)[1]}")
        parts[unit][part] = made, record.where, model

    if unknown or special:
        what = [f"{count} {model}" for model, count in unknown.items()]
        what += [f"{model} with {text} ({where.split(', ')[1]})" for model, where, text in special]
        names = dict.fromkeys([*unknown, *(model for model, *_ in special)])
        raise ValueError(f"{path.name}: the reader has no model for {'; '.join(what)}. Say what to take instead, for "
                         f"example nothing: replace={dict.fromkeys(names)}")

    data = Dynamics(path.stem, models=dict(counts), left_out=dict(left_out), loads=loads)
    for unit, own in parts.items():
        machine, inverter = own.pop("machine", None), own.pop("inverter", None)
        if machine and inverter or not (machine or inverter):
            _, where, model = next(iter(own.values()), None) or machine
            raise ValueError(f"{where}: unit {unit[1]!r} at bus {unit[0]} has {model}, but " + (
                "it is a machine and an inverter" if machine else "no model of its machine or inverter"))
        if inverter:
            data.inverters[unit] = {**inverter[0], **own.get("inverter control", ({},))[0]}
        elif machine[0] is None:
            data.sources.add(unit)
        else:
            if "stabilizer" in own and "exciter" not in own:  # it has nothing to act on
                model = own.pop("stabilizer")[2]
                data.left_out[model] = data.left_out.get(model, 0) + 1
            data.machines[unit] = {**machine[0], **{part: made for part, (made, *_) in own.items() if part in KINDS}}
    return data


__all__ = ["Dynamics", "load_psse_dyr"]
