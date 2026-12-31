"""Dynamic data from PSS/E files (DYR): every record, what a circuit makes of them, and runs with them."""

import ast
import csv
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path

import compare_psse_dynamics as comparison
import numpy as np
import pytest
import two_area_stabilizer as two_areas

import qtransient as qt
from qtransient import powerflow as pf
from qtransient.powerflow import dynamics

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/psse.md").read_text(encoding="utf-8")

ROUND = "8.0 0.03 0.4 0.05 6.5 0.1 1.8 1.7 0.3 0.55 0.25 0.2 0.04 0.27"
SALIENT = "6.0 0.05 0.06 3.2 0.2 1.05 0.7 0.32 0.24 0.14 0.15 0.5"
ROTOR = dict(xd_pu=1.8, xq_pu=1.7, xd1_pu=0.3, xd2_pu=0.25, xq2_pu=0.25, xl_pu=0.2, td10_s=8.0, td20_s=0.03,
             tq20_s=0.05, inertia_s=6.5, damping_pu=0.1, s10=0.04, s12=0.27, xq1_pu=0.55, tq10_s=0.4)
POLES = dict(xd_pu=1.05, xq_pu=0.7, xd1_pu=0.32, xd2_pu=0.24, xq2_pu=0.24, xl_pu=0.14, td10_s=6.0, td20_s=0.05,
             tq20_s=0.06, inertia_s=3.2, damping_pu=0.2, s10=0.15, s12=0.5)
ROTATING = dict(ka=40, ta_s=0.05, vrmin_pu=-4.1, vrmax_pu=5.2, ke=1.1, te_s=0.83, kf=0.07, tf_s=1.2, e1_pu=2.5, se1=0.1,
                e2_pu=3.5, se2=0.3, tr_s=0.02)
RECORDS = {
    "GENROU": (ROUND, ROTOR | dict(saturation="GENROU")),
    "GENROE": (ROUND, ROTOR | dict(saturation="GENROE")),
    "GENSAL": (SALIENT, POLES | dict(saturation="GENSAL")),
    "GENSAE": (SALIENT, POLES | dict(saturation="GENSAE")),
    "GENCLS": ("4.0 0.5", dict(inertia_s=4.0, damping_pu=0.5)),
    "SEXS": ("0.2 5 80 0.04 -3 4", qt.SEXS(k=80, ta_tb=0.2, tb_s=5, te_s=0.04, emin_pu=-3, emax_pu=4)),
    "SCRX": ("0.2 5 80 0.04 -3 4 0 10", qt.SEXS(k=80, ta_tb=0.2, tb_s=5, te_s=0.04, emin_pu=-3, emax_pu=4,
                                                bus_fed=True)),
    "EXST1": ("0.02 0.3 -0.2 1.5 8 150 0.03 6.1 -5.2 0.04 0.05 0.9", qt.EXST1(
        ka=150, ta_s=0.03, tb_s=8, tc_s=1.5, vrmin_pu=-5.2, vrmax_pu=6.1, kc=0.04, kf=0.05, tf_s=0.9, vimin_pu=-0.2,
        vimax_pu=0.3, tr_s=0.02)),
    "IEEET1": ("0.02 40 0.05 5.2 -4.1 1.1 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3", qt.ESDC1A(**ROTATING, emin_pu=None)),
    "IEEEX1": ("0.02 40 0.05 2 0.5 5.2 -4.1 1.1 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3",
               qt.ESDC1A(**ROTATING, tb_s=2, tc_s=0.5, emin_pu=None)),
    "ESDC1A": ("0.02 40 0.05 2 0.5 5.2 -4.1 1.1 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3",
               qt.ESDC1A(**ROTATING, tb_s=2, tc_s=0.5)),
    "EXDC2": ("0.02 40 0.05 2 0.5 5.2 -4.1 1.1 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3",
              qt.ESDC2A(**ROTATING, tb_s=2, tc_s=0.5, emin_pu=None)),
    "ESDC2A": ("0.02 40 0.05 2 0.5 5.2 -4.1 1.1 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3",
               qt.ESDC2A(**ROTATING, tb_s=2, tc_s=0.5)),
    "ESAC1A": ("0.01 2 0.5 300 0.03 15 -14 0.7 0.04 0.9 0.21 0.37 1.1 3 0.05 4 0.12 6.1 -5.4", qt.ESAC1A(
        ka=300, ta_s=0.03, vamin_pu=-14, vamax_pu=15, te_s=0.7, kf=0.04, tf_s=0.9, kc=0.21, kd=0.37, ke=1.1, e1_pu=3,
        se1=0.05, e2_pu=4, se2=0.12, vrmin_pu=-5.4, vrmax_pu=6.1, tb_s=2, tc_s=0.5, tr_s=0.01)),
    "TGOV1": ("0.05 0.4 1.1 0.1 2 7 0.3", qt.TGOV1(r_pu=0.05, t1_s=0.4, vmax_pu=1.1, vmin_pu=0.1, t2_s=2, t3_s=7,
                                                    dt_pu=0.3)),
    "GAST": ("0.05 0.4 0.1 3.5 0.95 2.5 1.2 -0.05 0.2", qt.GAST(
        r_pu=0.05, t1_s=0.4, t2_s=0.1, t3_s=3.5, at_pu=0.95, kt=2.5, vmax_pu=1.2, vmin_pu=-0.05, dt_pu=0.2)),
    "HYGOV": ("0.05 0.4 6 0.04 0.3 0.15 0.98 0.02 1.3 1.1 0.6 0.07", qt.HYGOV(
        r_pu=0.05, r_temp_pu=0.4, tr_s=6, tf_s=0.04, tg_s=0.3, velm_pu=0.15, gmax_pu=0.98, gmin_pu=0.02, tw_s=1.3,
        at=1.1, dt_pu=0.6, qnl_pu=0.07)),
    "IEEEG1": ("0 0 20 0.1 0.2 0.15 0.3 -0.4 1.05 0.05 0.25 0.2 0 6 0.3 0 0.5 0.4 0 0.6 0.1 0", qt.IEEEG1(
        k=20, t1_s=0.1, t2_s=0.2, t3_s=0.15, uo_pu=0.3, uc_pu=-0.4, pmax_pu=1.05, pmin_pu=0.05, t4_s=0.25, k1=0.2,
        t5_s=6, k3=0.3, t6_s=0.5, k5=0.4, t7_s=0.6, k7=0.1)),
    "IEEEST": ("3 0 0.1 0.01 0.02 0.001 0.03 0.002 0.2 0.05 0.3 0.06 4 5 12 0.1 -0.08 1.2 0.7", qt.IEEEST(
        "power", a1=0.1, a2=0.01, a3=0.02, a4=0.001, a5=0.03, a6=0.002, t1_s=0.2, t2_s=0.05, t3_s=0.3, t4_s=0.06,
        t5_s=4, t6_s=5, ks=12, lsmax_pu=0.1, lsmin_pu=-0.08, vcu_pu=1.2, vcl_pu=0.7)),
}
FLAGS_A = "0 0 1 1 0 1  0.8 1.2 0.02 -0.05 0.05 2 1 -1 1 0 0 0 0.05 0.4 -0.4 1.1 0.9 1 1 1 1 0 0.02 99 -99 1 0 1.3 0.02"
FLAGS_B = "0 0 1 1 0  0.8 1.2 0.02 -0.05 0.05 2 1 -1 1 0.05 0.4 -0.4 1.1 0.9 1 1 1 1 0.02 99 -99 1 0 1.25 0.02"


def read(tmp_path, text, name="grid.dyr", **options):
    (tmp_path / name).write_text(text)
    return pf.load_psse_dyr(tmp_path / name, **options)


# --------------------------------------------------------------------------------------- the reader
@pytest.mark.parametrize("model", RECORDS)
def test_every_model(model, tmp_path):
    constants, wanted = RECORDS[model]
    if isinstance(wanted, dict):
        data = read(tmp_path, f"7 '{model}' 1 {constants} /")
        assert data.machines == {(7, "1"): wanted}
        return
    text = f"7 '{model}' 1 {constants} /\n7 'GENROU' 1 {ROUND} /"
    if model == "IEEEST":
        text += "\n7 'SEXS' 1 0.1 10 100 0.05 -5 5 /"
    machine = read(tmp_path, text).machines[7, "1"]
    part = next(part for part, kinds in dynamics.KINDS.items() if isinstance(wanted, kinds))
    assert machine[part] == wanted and machine["xd_pu"] == 1.8


def test_every_model_makes_a_generator(tmp_path):
    """No model of the reader gives arguments that a circuit refuses."""
    base = dict(rated_va=1e8, rated_v=2e4, frequency_hz=60, poles=2)
    for model, (_, wanted) in RECORDS.items():
        part = {} if isinstance(wanted, dict) else {
            next(part for part, kinds in dynamics.KINDS.items() if isinstance(wanted, kinds)): wanted}
        if "stabilizer" in part:
            part["exciter"] = qt.SEXS()
        machine = wanted if isinstance(wanted, dict) and "xd_pu" in wanted else ROTOR
        qt.Circuit(model).add_synchronous_generator("G", list("abc"), **base, **machine, **part)


def test_inverters_and_sources(tmp_path):
    data = read(tmp_path, f"""1 'GENCLS' 1 0 0 /
        2 'REGCA1' 1 1 0.02 10 0.9 0.4 1.22 1.2 0.8 0.4 -1.3 0.02 0 99 -99 0.7 /
        2 'REECA1' 1 {FLAGS_A} /
        2 'REPCA1' 1 0 0 0 '0' 0 0 0 /
        2 'REGCA1' 2 1 0.02 10 0.9 0.4 1.22 1.2 0.8 0.4 -1.3 0.02 0 99 -99 0.7 /
        2 'REECB1' 2 {FLAGS_B.replace("0 0 1 1 0 ", "0 0 1 1 1 ")} /
        3 'REGCA1' 1 1 0.02 10 0.9 0.4 1.22 1.2 0.8 0.4 -1.3 0.02 0 99 -99 0.7 /""")
    assert data.sources == {(1, "1")} and not data.machines
    assert data.inverters == {(2, "1"): dict(current_limit_pu=1.3, priority="p"),
                              (2, "2"): dict(current_limit_pu=1.25, priority="p"), (3, "1"): {}}
    assert repr(data) == "Dynamics('grid', machines=0, inverters=3, sources=1)"
    assert str(data) == ("grid: 3 inverters, 1 voltage source\n"
                         "from 1 GENCLS, 3 REGCA1, 1 REECA1, 1 REPCA1, 1 REECB1")


def test_the_format_of_a_file(tmp_path):
    """Records go over several lines, blanks or commas separate values, and a slash begins a comment."""
    text = f"""/ a comment, and an empty line follows

@! another comment
  30, 'genrou', '1 ',  8.0, 0.03, 0.4, 0.05,   6.5, 0.1
      1.8 1.7 0.3 0.55
      2.5D-1 0.2 0.04 0.27 / the last constants of 'GENROU' / and more
  30 'SEXS' 1 0.2 5 80 0.04 -3 4 / 30 'NOTHING' 1
  30 'USRMDL' 1 'TGOV1' 5 0 0 7 2 3 0.05 0.4 1.1 0.1 2 7 0.3 /
  30 "GENSAL" b {SALIENT} /
  0 /
"""
    data = read(tmp_path, text.replace('"', "'"))
    assert data.machines == {
        (30, "1"): RECORDS["GENROU"][1] | dict(exciter=RECORDS["SEXS"][1], governor=RECORDS["TGOV1"][1]),
        (30, "B"): RECORDS["GENSAL"][1]}
    assert data.models == dict(GENROU=1, SEXS=1, TGOV1=1, GENSAL=1)


def test_special_values(tmp_path):
    direct = "0 40 0 5 0 {vrmax} -4.1 {ke} 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3".format
    data = read(tmp_path, f"""1 'GENROU' 1 8 0.03 0.4 0.05 6.5 0 1.8 0.55 0.3 0.55 0.25 0 0.04 0.27 /
        1 'ESDC1A' 1 {direct(vrmax=0, ke=0)} /
        2 'GENROU' 1 8 0.03 0.4 0.05 6.5 0 1.8 0.55 0.3 0.55 0.25 0.2 0 0 /
        2 'ESDC1A' 1 {direct(vrmax=5, ke=-0.1)} /""")
    one, two = data.machines[1, "1"], data.machines[2, "1"]
    assert one["xl_pu"] == pytest.approx(0.25e-3) and one["x0_pu"] == 0.25
    assert one["xq1_pu"] == pytest.approx(0.999 * 0.55) and two["xq1_pu"] == 0.55  # it matters for the saturation only
    assert (one["exciter"].vrmax_pu, one["exciter"].vrmin_pu, one["exciter"].ke) == (0.3 * 3.5, -0.3 * 3.5, None)
    assert (two["exciter"].vrmax_pu, two["exciter"].ke, two["exciter"].ta_s) == (5, -0.1, 1e-3)


MACHINE = f"5 'GENROU' 1 {ROUND} /\n"


def test_unknown_models_are_named_and_replaced(tmp_path):
    text = MACHINE + "5 'STAB2A' 1 1 2 3 /\n5 'IEESGO' 1 0.1 0 0.3 0 /\n6 'STAB2A' 1 1 2 3 /\n"
    with pytest.raises(ValueError, match="grid.dyr: the reader has no model for 2 STAB2A; 1 IEESGO. Say") as caught:
        read(tmp_path, text)
    suggested = ast.literal_eval(re.search(r"replace=(.*)$", str(caught.value))[1])
    assert suggested == {"STAB2A": None, "IEESGO": None}
    assert suggested == ast.literal_eval(re.search(r"nothing: replace=(\{.*\})\n", GUIDE)[1])
    data = read(tmp_path, text, replace=suggested)
    assert data.machines == {(5, "1"): RECORDS["GENROU"][1]} and data.left_out == dict(STAB2A=2, IEESGO=1)
    assert str(data).endswith("\nwithout 2 STAB2A, 1 IEESGO")

    # A control, a function of the constants, the data of a machine, or another model with the same constants
    data = read(tmp_path, text, replace={"stab2a": None, "IEESGO": lambda c: qt.TGOV1(t1_s=c[2])})
    assert data.machines[5, "1"]["governor"] == qt.TGOV1(t1_s=0.3)
    data = read(tmp_path, text, replace=dict(STAB2A=None, IEESGO=qt.GAST(), GENROU=dict(ROTOR, inertia_s=9)))
    assert data.machines[5, "1"] == dict(ROTOR, inertia_s=9, governor=qt.GAST())
    data = read(tmp_path, text.replace("GENROU", "GENTPJ1"), replace=dict(suggested, GENTPJ1="genrou"))
    assert data.machines[5, "1"] == RECORDS["GENROU"][1]
    data = read(tmp_path, MACHINE, replace=dict(GENROU=lambda c: None))
    assert not data.machines and data.left_out == dict(GENROU=1)


def test_a_stabilizer_leaves_with_its_exciter(tmp_path):
    text = MACHINE + "5 'ESST3A' 1 1 /\n" + f"5 'IEEEST' 1 {RECORDS['IEEEST'][0]} /"
    data = read(tmp_path, text, replace=dict(ESST3A=None))
    assert data.machines == {(5, "1"): RECORDS["GENROU"][1]} and data.left_out == dict(ESST3A=1, IEEEST=1)


@pytest.mark.parametrize("text, options, message", [
    (MACHINE + f"\n5 'IEEEST' 1 2 0 {'0 ' * 17}/", {},
     r"no model for IEEEST with input 2. Known are 1, 3, 4 and 5 \(line 3\)"),
    (MACHINE + f"5 'IEEEST' 1 1 9 {'0 ' * 17}/", {}, r"IEEEST with a signal from another bus \(line 2\)"),
    (MACHINE + "5 'IEEEG1' 1 6 1 20 0 0 0.1 0.3 -0.4 1 0 0.3 0.2 0.1 5 0.3 0 0.5 0.5 0 0 0 0 /", {},
     r"IEEEG1 with a second generator on the same turbine \(line 2\).*replace={'IEEEG1': None}"),
    (MACHINE + "5 'ESDC1A' 1 0 40 0 5 0 0 0 1 0.83 0.07 1.2 0 2.5 0.1 3.5 0.3 /", {},
     "VRMAX = 0 together with a positive KE"),
    ("5 'GENROU' 1 8.0 0.03 /", {}, "grid.dyr, line 1: GENROU needs 14 constants, but there are 2"),
    ("5 'GENCLS' 1 four 0 /", {}, "grid.dyr, line 1: 'four' in column 4 is not a number"),
    (MACHINE + "\n5 'TGOV1' 1 0 0.4 1.1 0.1 2 7 0.3 /", {},
     "grid.dyr, line 3: TGOV1: r_pu must be finite and positive"),
    (MACHINE + MACHINE, {}, "line 2: unit '1' at bus 5 has two models of its machine, the other one is in line 1"),
    ("5 'TGOV1' 1 0.05 0.4 1.1 0.1 2 7 0.3 /", {},
     "unit '1' at bus 5 has TGOV1, but no model of its machine or inverter"),
    (MACHINE + "5 'REGCA1' 1 1 /", {}, "it is a machine and an inverter"),
    (MACHINE, dict(replace=dict(GENROU="GENTPJ")), "replace: there is no model 'GENTPJ'. Known are GENROU, "),
    (MACHINE, dict(replace=dict(GENROU=3.0)), "replace: expected None, the name of a model, an exciter, .* not 3.0"),
])
def test_errors_of_the_reader(text, options, message, tmp_path):
    with pytest.raises((ValueError, TypeError), match=message):
        read(tmp_path, text, **options)


# ------------------------------------------------------------------------------- the circuit of a grid
RAW = """0, 100.0, 33, 0, 1, 60.0 / three buses

for the tests
1,'ONE',138,3,1,1,1,1.04,0
2,'TWO',138,2,1,1,1,1.02,0
3,'THREE',138,1,1,1,1,1.0,0
0 / load
3,'1',1,1,1,250,60
0 / fixed shunt
0 / generator
1,'1',120,0,999,-999,1.04,0,300,0.003,0.25,0,0,1,1,100,280,0
2,'1',90,0,999,-999,1.02,0,120,0.002,0.25,0,0,1,1,100,110,0
2,'b ',40,0,999,-999,1.02,0,60,0.004,0.24,0,0,1,1,100,55,0
0 / branch
1,2,'1',0.01,0.12,0,0,0,0,0,0,0,0,1,1,50
1,3,'1',0.01,0.12,0,0,0,0,0,0,0,0,1,1,50
2,3,'1',0.01,0.12,0,0,0,0,0,0,0,0,1,1,50
0 / transformer
0 / end
Q
"""
CONTROLS = """2 'EXST1' 1 0.02 99 -99 1 5 200 0.01 6 -5 0.03 0 1 /
2 'IEEEG1' 1 0 0 20 0 0 0.1 0.5 -1 1.0 0 0.3 0.3 0 5 0.3 0 0.5 0.4 0 0 0 0 /
2 'IEEEST' 1 1 0 0 0 0 0 0 0 0.2 0.03 0 0 5 5 5 0.1 -0.1 0 0 /
2 'ESAC1A' B 0.01 0 0 300 0.03 15 -14 0.7 0.04 0.9 0.21 0.37 1.1 3 0.05 4 0.12 6.1 -5.4 /
2 'HYGOV' B 0.05 0.4 6 0.04 0.3 0.15 1.0 0 1.3 1.2 0.6 0.07 /
"""
DYR = f"""1 'GENROU' 1 {ROUND} /
1 'TGOV1' 1 0.05 0.4 1.1 0 2 7 0 /
2 'GENROE' 1 {ROUND} /
2 'GENSAL' B {SALIENT} /
{CONTROLS}"""


def grid(tmp_path, shares=(0.3, 0.7)):
    """The case. The reactive power of the units at bus 2 has these shares."""
    (tmp_path / "grid.raw").write_text(RAW)
    case = pf.load_psse_raw(tmp_path / "grid.raw")
    flow = pf.newton_power_flow(case, tol=1e-12)
    v = flow.vm * np.exp(1j * np.radians(flow.va))
    q = (v * (pf.make_ybus(case) @ v).conj()).imag * 100
    case.gen[:, 2] = q[0], shares[0] * q[1], shares[1] * q[1]
    return case, flow


def still(net, dt=100e-6, end=0.05):
    """A run in which nothing may move."""
    run = qt.simulate(net, dt, end, start="steady")
    for name, curve in run.signals.items():
        kind = name.rsplit(".", 1)[1]
        if kind in ("v", "rpm", "efd", "pm"):
            np.testing.assert_allclose(curve, curve[0], rtol=1e-7, err_msg=name)
    return run


def test_a_grid_with_its_dynamic_data(tmp_path):
    case, flow = grid(tmp_path)
    assert case.units() == [(1, "1"), (2, "1"), (2, "b")]
    net = pf.to_circuit(case, dynamics=read(tmp_path, DYR))
    run = still(net)
    for name, row, bus in (("generator 1", 0, 0), ("generator 2 1", 1, 1), ("generator 2 2", 2, 1)):
        p, q, v = (run.signals[f"{name}.{key}"][0] for key in "pqv")
        assert v / 138e3 == pytest.approx(flow.vm[bus], abs=1e-5)
        if row:  # the first one gives the losses, too
            assert p / 1e6 == pytest.approx(case.gen[row, 1], abs=1e-3)
        assert q / 1e6 == pytest.approx(case.gen[row, 2], abs=0.02)
    model = net._controlled["generator 2 1"].model
    assert model._va == 120e6 and model._ra == 0.002 and "ESAC1A" in net.summary() and "IEEEST" in net.summary()

    # Reactive powers that belong to another solution do not count. The units share by their ratings then
    case.gen[1:, 2] += 30
    run = still(pf.to_circuit(case, dynamics=read(tmp_path, DYR)))
    one, other = (run.signals[f"generator 2 {k}.q"][0] for k in (1, 2))
    assert one / other == pytest.approx(120 / 60, rel=1e-3)


def test_a_classical_machine_and_a_source(tmp_path):
    case, _ = grid(tmp_path)
    net = pf.to_circuit(case, dynamics=read(tmp_path, "1 GENCLS 1 0 0 /\n2 GENCLS 1 5 1 /\n2 GENCLS B 1 0 /"))
    machine = net._controlled["generator 2 2"].model
    assert (machine._xd2, machine._xq, machine._ra, machine._twice_h) == (0.24, 0.24, 0.004, 2)
    assert "generator 1" not in net._controlled
    source = next(el for el in net.elements if el.name == "generator 1:L a")
    assert source.value == pytest.approx(0.25 * 138e3 ** 2 / 300e6 / (120 * math.pi))
    still(net)
    case.gen_z_pu[1] = 0.002
    with pytest.raises(ValueError, match="unit '1' at bus 2 is a GENCLS, so the case has to tell its reactance"):
        pf.to_circuit(case, dynamics=read(tmp_path, "1 GENCLS 1 0 0 /\n2 GENCLS 1 5 1 /\n2 GENCLS B 1 0 /"))


def test_units_without_data(tmp_path):
    case, _ = grid(tmp_path)
    only = read(tmp_path, DYR.split("\n2")[0])
    with pytest.raises(ValueError, match="no data for 2 generators in service: unit '1' at bus 2, 'B' at bus 2. With"):
        pf.to_circuit(case, dynamics=only)
    net = pf.to_circuit(case, dynamics=only, machines="typical")
    assert net._controlled["generator 1"].model._governor == qt.TGOV1(t1_s=0.4, vmax_pu=1.1, t2_s=2, t3_s=7)
    assert net._controlled["generator 2 1"].model._given == qt.SEXS()
    net = pf.to_circuit(case, dynamics=only, inverters=[2])
    assert not hasattr(net._controlled["generator 2 1"], "model")
    net = pf.to_circuit(case, dynamics=only, machines={2: dict(inertia_s=3)})
    assert net._controlled["generator 2 2"].model._twice_h == 6
    case.gen[1:, 7] = 0  # out of service
    case.gen[0, 1] = 250
    pf.to_circuit(case, dynamics=only)
    with pytest.raises(TypeError, match="dynamics: expected what load_psse_dyr gives, not 'grid.dyr'"):
        pf.to_circuit(case, dynamics="grid.dyr")


def test_own_data_replace_those_of_the_file(tmp_path):
    case, _ = grid(tmp_path)
    data = read(tmp_path, DYR)
    data.machines[1, "1"]["inertia_s"] = 4.2
    net = pf.to_circuit(case, dynamics=data, machines={2: dict(exciter=qt.SEXS(k=77))})
    assert net._controlled["generator 1"].model._twice_h == 8.4
    assert net._controlled["generator 2 1"].model._given.k == 77


def test_an_inverter_from_the_file(tmp_path):
    case, _ = grid(tmp_path)
    text = DYR.split("\n2")[0]
    for unit, limit in {"1": "1.25", "B": "0.5"}.items():  # the second one is too low for the power flow
        text += f"""
            2 'REGCA1' {unit} 1 0.02 10 0.9 0.4 1.22 1.2 0.8 0.4 -1.3 0.02 0 99 -99 0.7 /
            2 'REECB1' {unit} {FLAGS_B.replace('1.25', limit)} /"""
    with pytest.warns(UserWarning, match=r"moved. generator 2 2: current limit from 0.5 to 0\.69"):
        net = pf.to_circuit(case, dynamics=read(tmp_path, text))
    run = still(net)
    assert run.signals["generator 2 1.p"][0] == pytest.approx(90e6, rel=1e-6)
    first = net._controlled["generator 2 1"]
    assert first.limit / first.amps == pytest.approx(1.25)


def test_limits_move_to_the_power_flow(tmp_path):
    case, _ = grid(tmp_path)
    tight = DYR.replace("1.1 0 2 7 0 /", "0.3 0 2 7 0 /").replace("6 -5 0.03", "1 -5 0.03")
    with pytest.warns(UserWarning) as told:
        net = pf.to_circuit(case, dynamics=read(tmp_path, tight))
    message, = (str(w.message) for w in told)
    assert message.startswith("grid: the power flow lies outside some limits in the dynamic data, so they were moved.")
    assert re.search(r"generator 1: TGOV1 vmax_pu from 0\.3 to 0\.\d+; "
                     r"generator 2 1: EXST1 vrmax_pu from 1 to \d\.\d+$", message)
    still(net)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pf.to_circuit(case, dynamics=read(tmp_path, DYR))


#: Data of the example in section 7.2 of the MISO Planning Modeling Manual 4.3. Its motors D never stall.
COMPOSITE = """-1 0 0.02 0.02 1 0 1 1 1 0.9 1.1 0.00625 1 1.02 999 5 0 0 0.104 0.12 0.074 0.221 0.178 1 0.72 0.52 1
2 0.5 1 0.5 0 2 1 1 0 -1 3 0.8 0.01 3.1 0.1384 0.121 0.1028 0.0028 0.1 0 0.7 0.05 0.3 1 9999 0.6 0.02 0.7 1 99999 3
0.8 0.005 4 0.185 0.16 0.8 0.0044 0.5 2 0.7 0.05 0.3 1 9999 0.6 0.02 0.5 0.75 0.25 3 0.8 0.01 3.1 0.185 0.16 0.35
0.0036 0.15 2 0.7 0.05 0.3 1 9999 0.6 0.02 0.5 0.75 0.25 9999 0.3 0.025 0.05 1 0.98 0.45 0.1 0.1 0 0 1 6 2 12 3.2 11
2.5 0.86 0.2 0.95 1 -3.3 0.5 0.4 0.6 0.5 15 0.7 1.9 0.1 0.6 0.02 0 9999 0.5"""
RELAYS = dict(vtr1_pu=0.7, ttr1_s=0.05, ftr1=0.3, vrc1_pu=1, trc1_s=9999, vtr2_pu=0.6, ttr2_s=0.02)
EXAMPLE = qt.CMLD(
    rfdr_pu=0.02, xfdr_pu=0.02, xxf_pu=0, vmin_pu=1, vmax_pu=1.02, fma=0.104, fmb=0.12, fmc=0.074, fmd=0.221,
    fel=0.178, vd1_pu=0.72, vd2_pu=0.52, frcel=0.5, p1c=0.5, p2c=0.5, q1c=1, q2c=0,
    motor_a=qt.CMLDMotor(lf=0.8, rs_pu=0.01, ls_pu=3.1, lp_pu=0.1384, lpp_pu=0.121, tpo_s=0.1028, tppo_s=0.0028,
                         h_s=0.1, ftr2=0.7, vrc2_pu=1, trc2_s=99999, **RELAYS),
    motor_b=qt.CMLDMotor(lf=0.8, rs_pu=0.005, ls_pu=4, lp_pu=0.185, lpp_pu=0.16, tpo_s=0.8, tppo_s=0.0044, h_s=0.5,
                         etrq=2, ftr2=0.5, vrc2_pu=0.75, trc2_s=0.25, **RELAYS),
    motor_c=qt.CMLDMotor(lf=0.8, rs_pu=0.01, ls_pu=3.1, lp_pu=0.185, lpp_pu=0.16, tpo_s=0.35, tppo_s=0.0036, h_s=0.15,
                         etrq=2, ftr2=0.5, vrc2_pu=0.75, trc2_s=0.25, **RELAYS),
    tstall_s=9999, vstall_pu=0.45, lfadj=0, vc1off_pu=0.5, vc1on_pu=0.6, vtr2_pu=0)


def load_record(where, ident="*", kind="AR", version=2, data=COMPOSITE):
    """A record of a composite load as PSS/E writes it."""
    head = {1: "0 132 27 146 48", 2: "2 133 27 146 48 0 0"}[version]
    values = data.split()[:131 + version]
    number = dict(BL=1, OW=2, ZN=3, AR=4, AL=5)[kind]
    return f"{where} 'USRLOD' {ident} 'CMLD{kind}U{version}' 12 {number} {head} {' '.join(values)} /\n"


def test_records_of_composite_loads(tmp_path):
    """Constants go to the right places, for one load and for all loads of an area, a zone, an owner or the grid."""
    assert len(COMPOSITE.split()) == 133
    data = read(tmp_path, MACHINE + load_record(1) + load_record(3, "'b '", "BL", 1) + load_record(0, kind="AL"))
    assert data.loads["area", 1, "*"] == data.loads["all", 0, "*"] == EXAMPLE and len(data.machines) == 1
    older = data.loads["bus", 3, "B"]  # CMLDBLU1 has no frcel, so the default value stays
    assert older.frcel == 0.8 and older == qt.CMLD(**{**vars(EXAMPLE), "frcel": 0.8})
    assert repr(data) == "Dynamics('grid', machines=1, inverters=0, sources=0, loads=3)"
    assert str(data).startswith("grid: 1 synchronous generator, 3 records of composite loads\n"
                                "from 1 GENROU, 1 CMLDARU2")

    # The narrowest kind comes first, and an ID before a star
    data.loads = {("all", 0, "*"): 1, ("area", 4, "*"): 2, ("zone", 7, "*"): 3, ("zone", 7, "X"): 4,
                  ("owner", 2, "*"): 5, ("bus", 9, "*"): 6, ("bus", 9, "1"): 7}
    for given, wanted in (((8,), 1), ((8, "1", 4), 2), ((8, "1", 4, 7), 3), ((8, "x ", 4, 7), 4),
                          ((8, "X", 4, 7, 2), 5), ((9, "2", 4, 7, 2), 6), ((9, "1", 4, 7, 2), 7)):
        assert data.load(*given) == wanted
    del data.loads["all", 0, "*"]
    assert data.load(8) is None


def test_composite_loads_with_unusual_data(tmp_path):
    values = COMPOSITE.split()
    values[20], values[77:97] = "0", ["0"] * 20  # no motors C, and zeros for their data
    values[21], values[97:132] = "0", ["0"] * 35  # the same for the air conditioners
    data = read(tmp_path, load_record(1, data=" ".join(values))).loads["area", 1, "*"]
    assert data.motor_c == qt.CMLD().motor_c and data.fmc == data.fmd == 0 and data.tstall_s == qt.CMLD().tstall_s
    assert data.motor_a == EXAMPLE.motor_a and data.frcel == 0.5

    values = COMPOSITE.split()
    values[57] = "1"  # motors B are air conditioners
    with pytest.raises(ValueError, match=r"no model for CMLDARU2 with motors B of type 1, which are no three-phase "
                                         r"motors \(line 1\).*replace={'CMLDARU2': None}"):
        read(tmp_path, load_record(1, data=" ".join(values)))
    with pytest.raises(ValueError, match="line 1: CMLDARU2 needs 133 constants, but there are 132"):
        read(tmp_path, load_record(1, data=" ".join(COMPOSITE.split()[:132])))
    with pytest.raises(ValueError, match="line 1: CMLD.motor_a: ls_pu must be finite and positive"):
        read(tmp_path, load_record(1, data=COMPOSITE.replace("0.01 3.1 0.1384", "0.01 0 0.1384")))
    with pytest.raises(ValueError, match=r"line 2: there is a second record for the loads '\*' of area 1"):
        read(tmp_path, load_record(1) * 2)

    # Another load can become a composite one, but a machine cannot
    text = "3 'IEELBL' 1 1 2 3 /\n0 'LDFRAL' * 1 2 3 4 /\n" + load_record(1)
    with pytest.raises(ValueError, match="no model for 1 IEELBL; 1 LDFRAL"):
        read(tmp_path, text)
    data = read(tmp_path, text, replace=dict(IEELBL=qt.CMLD(fmd=0.3), LDFRAL=None,
                                             CMLDARU2=lambda c: qt.CMLD(fmd=c[21])))
    assert data.loads == {("bus", 3, "1"): qt.CMLD(fmd=0.3), ("area", 1, "*"): qt.CMLD(fmd=0.221)}
    assert data.left_out == dict(LDFRAL=1)
    with pytest.raises(ValueError, match="GENROU is no model of a load, so a CMLD cannot take its place"):
        read(tmp_path, MACHINE, replace=dict(GENROU=qt.CMLD()))


def test_user_written_loads_have_a_name_in_common(tmp_path):
    """In 1.0.0rc11 only USRLOD could leave them out. That still works, but the name of a model comes first."""
    text = MACHINE + load_record(1) + "3 'USRLOD' 1 'MYLOAD1' 12 1 0 2 0 0 0 1 2 /\n"
    data = read(tmp_path, text, replace=dict(usrlod=None))
    assert len(data.machines) == 1 and not data.loads and data.left_out == dict(CMLDARU2=1, MYLOAD1=1)
    data = read(tmp_path, text, replace=dict(USRLOD=None, CMLDARU2=qt.CMLD(fmd=0.4)))
    assert data.loads == {("area", 1, "*"): qt.CMLD(fmd=0.4)} and data.left_out == dict(MYLOAD1=1)


def test_a_grid_with_composite_loads(tmp_path):
    """Records find the loads by bus, ID and area. Those with the same data at a bus count as one."""
    raw = RAW.replace("3,'1',1,1,1,250,60\n", "3,'1',1,1,1,100,25\n3,'2',1,1,1,50,5\n3,'M',1,2,1,60,20\n"
                                              "3,'Z',1,2,1,40,10\n3,'off',0,1,1,70,10\n")
    (tmp_path / "grid.raw").write_text(raw)
    case = pf.load_psse_raw(tmp_path / "grid.raw")
    assert [load[:4] for load in case.loads] == [(3, "1", 1, 1), (3, "2", 1, 1), (3, "M", 2, 1), (3, "Z", 2, 1)]
    assert sum(load.p_mw for load in case.loads) == case.bus[2, 2] == 250
    text = DYR + load_record(1) + load_record(3, "M", "BL", 1)
    net = pf.to_circuit(case, dynamics=read(tmp_path, text))
    assert {"load 3 1", "load 3 2", "load 3 3"} <= net._names and "load 3" not in net._names
    run = still(net)
    flow = pf.newton_power_flow(case, tol=1e-12)
    for name, p, q in (("load 3 1", 150, 30), ("load 3 2", 60, 20), ("load 3 3", 40, 10)):
        v, i = (np.array([read_(node) for node in names]) for read_, names in (
            (run.v, ["3a", "3b", "3c"]), (run.i, [f"{name}.{x}" for x in "abc"])))
        assert (v * i).sum(axis=0)[-1] / 1e6 == pytest.approx(p, rel=1e-3)
    assert np.sqrt((v ** 2).sum(axis=0)[-1]) / 138e3 == pytest.approx(flow.vm[2], abs=2e-5)
    assert run.signals["load 3 1.D.p"][0] / run.signals["load 3 1.p"][0] == pytest.approx(0.221, rel=1e-3)
    assert net._controlled["load 3 1"].model.data == EXAMPLE

    # A file keeps the single loads, but none that takes nothing
    again = pf.load_psse_raw(pf.write_psse_raw(case, tmp_path / "again.raw"))
    assert again.loads == case.loads and case.loads_at(2) == list(case.loads) and not case.loads_at(0)
    case.loads += case.loads[0]._replace(ident="0", p_mw=0.0, q_mvar=0.0),
    assert pf.load_psse_raw(pf.write_psse_raw(case, tmp_path / "again.raw")).loads == case.loads[:-1]
    case.loads = again.loads

    # Data by bus number come first, and changes in the matrix of the case go to the loads by their share
    assert "load 3" in pf.to_circuit(case, dynamics=read(tmp_path, text), loads={3: None})._names
    case.bus[2, 2] = 500
    net = pf.to_circuit(case, dynamics=read(tmp_path, text), leave_out="load 3 2")
    assert "300 MW and 30 Mvar" in net.summary() and "load 3 2" not in net._names
    # A case without single loads knows the areas and zones of its buses
    case.loads, case.bus[2, 6] = None, 1
    assert case.loads_at(2) == [(3, "1", 1, 1, 1, 500, 60)]
    net = pf.to_circuit(case, dynamics=read(tmp_path, text))
    assert net._controlled["load 3"].model.data == EXAMPLE
    with pytest.raises(ValueError, match=r"loads data refers to unknown buses \[7.0\]"):
        pf.Case("bad", 100, case.bus, case.gen, case.branch, loads=[(7, "1", 1, 1, 1, 5.0, 1.0)])


def test_both_breakers_of_a_line_without_capacitance_open(tmp_path):
    case, _ = grid(tmp_path)
    net = pf.to_circuit(case, dynamics=read(tmp_path, DYR), breakers=["line 1-3"])

    def trip(now):
        for end in ("start", "end"):
            for phase in "abc":
                now.trip(f"breaker line 1-3.{end}.{phase}")

    run = qt.simulate(net, 100e-6, 0.05, start="steady", control=trip)
    assert len(run.events) == 6
    assert np.abs(run.i("line 1-3.start.a")[run.t > 0.02]).max() < 1e-3


def test_names_of_units_survive_a_round_trip(tmp_path):
    case, _ = grid(tmp_path)
    again = pf.load_psse_raw(pf.write_psse_raw(case, tmp_path / "again.raw"))
    assert again.units() == case.units() and case.gen_ids == ("1", "1", "b")
    with pytest.raises(ValueError, match="gen_ids needs one name for each row of gen"):
        pf.Case("bad", 100, case.bus, case.gen, case.branch, gen_ids=("1",))


# ----------------------------------------------------------------- the comparisons and the example
def trips_line_1_3(columns):
    return comparison.Case("", "", "", "", dict(enumerate(columns)), (1, 3), machine=(2, "1"))


def test_a_run_against_a_phasor_simulation(tmp_path):
    """The differences are what phasors leave out. A source at bus 1 keeps the frequency."""
    columns = ("rotor angle", 2), ("speed", 2), ("field voltage", 2), ("voltage", 3)
    case, (given, _) = trips_line_1_3(columns), grid(tmp_path)
    data = read(tmp_path, "1 'GENCLS' 1 0 0 /\n2" + DYR.split("\n2", 1)[1])
    times = np.arange(0, 1.8001, 0.01)
    ours, theirs = comparison.simulate(case, given, data, times, 200e-6), comparison.phasors(case, given, data, times)
    after = times > 1.05
    for key, share in zip(columns, (0.02, 0.05, 0.1, 0.1)):
        assert np.ptp(theirs[key]) > 0.0005
        assert np.abs(ours[key] - theirs[key])[after].max() < share * np.ptp(theirs[key]), key


ALONE = "2 'GENROU' 1 8.0 0.03 0.4 0.05 6.175 0.05 1.8 1.7 0.3 0.55 0.25 0.2 0.1 0.8 /\n"
SIMPLE = "2 'SEXS' 1 0.4 5.0 20.0 1.0 -50 50 /\n"
DIRECT = "2 '{}' 1 0.02 40.0 0.05 {}5.2 -4.16 1.0 0.83 0.0754 1.246 0 2.5 0.1 3.5 0.3 /\n".format


@pytest.mark.parametrize("name, controls", [
    ("IEEET1", DIRECT("IEEET1", "")), ("IEEEX1", DIRECT("IEEEX1", "1.0 0.5 ")), ("EXDC2", DIRECT("EXDC2", "1.0 0.5 ")),
    ("IEEEG1", SIMPLE + "2 'IEEEG1' 1 0 0 20 0.1 0.05 0.2 1 -1 1.2 0 0.3 0.2 0 5 0.3 0 0.5 0.5 0 0 0 0 /\n"),
    ("IEEEST", SIMPLE + "2 'IEEEST' 1 3 0 0 0 0 0 0 0 0 0 0 0.75 1.0 4.2 -2.0 0.1 -0.1 0 0 /\n")])
def test_controls_against_andes(name, controls, tmp_path):
    """Both simulations use phasors. ANDES reads the same files."""
    andes = pytest.importorskip("andes")
    columns, path = (("rotor angle", 2), ("speed", 2), ("field voltage", 2)), tmp_path / "grid.raw"
    path.write_text("\n".join(line for line in RAW.splitlines() if not line.startswith("2,'b ")))
    text = pf.write_psse_raw(pf.load_psse_raw(path), path).read_text()  # ANDES needs all columns of every record
    path.write_text(text.replace("300, 0, 1,", "300, 0, 1e-05,").replace("120, 0, 1,", "120, 0, 0.25,"))
    data = read(tmp_path, "1 'GENCLS' 1 0 0 /\n" + ALONE + controls)
    times = np.arange(0, 4, 0.02)
    ours = comparison.phasors(trips_line_1_3(columns), pf.load_psse_raw(path), data, times)

    andes.config_logger(stream_level=40)
    (tmp_path / "andes.dyr").write_text("1 'GENCLS' 1 100000.0 0.0 /\n" + ALONE + controls)
    system = andes.load(str(path), addfile=str(tmp_path / "andes.dyr"), setup=False, no_output=True,
                        default_config=True)
    line = next(k for k, ends in enumerate(zip(system.Line.bus1.v, system.Line.bus2.v)) if ends == (1, 3))
    system.add("Toggle", dict(model="Line", dev=system.Line.idx.v[line], t=1.0))
    system.setup()
    system.PQ.config.p2p = system.PQ.config.q2q = 0
    system.PQ.config.p2z = system.PQ.config.q2z = 1
    system.PFlow.config.tol = 1e-11
    system.PFlow.run()
    system.TDS.config.update(tf=4, tstep=1 / 240, fixt=1, no_tqdm=1, tol=1e-6)
    system.TDS.run()
    assert system.dae.ts.t[-1] >= 4
    machine, results = system.GENROU, system.dae.ts
    theirs = {"rotor angle": np.degrees(results.x[:, machine.delta.a[0]]),
              "speed": results.x[:, machine.omega.a[0]] - 1, "field voltage": results.y[:, machine.vf.a[0]]}
    after = np.abs(times - 1) > 0.03
    for key in columns:  # ANDES does not divide the power of the turbine by the speed, which changes the angle a little
        other, share = np.interp(times, results.t, theirs[key[0]]), 5e-3 if key[0] == "field voltage" else 15e-3
        assert np.abs(ours[key] - other)[after].max() < share * np.ptp(other), key


def test_oscillations_of_a_curve():
    t = np.arange(0, 12, 1e-3)
    parts = (2, -0.6, 1.12), (0.3, 0.04, 0.61)
    curve = 5 + sum(size * np.exp(rate * t) * np.cos(2 * np.pi * hertz * t) for size, rate, hertz in parts)
    found = two_areas.modes(t, curve)
    np.testing.assert_allclose(sorted(found), [(0.61, 0.04), (1.12, -0.6)], rtol=1e-4)


def test_the_two_area_files():
    """They hold the network of the older example, and the voltages in them are its solution."""
    import two_area_system as older

    case, flow = pf.load_psse_raw(ROOT / "examples/two_area.raw"), older.power_flow()
    ours = pf.newton_power_flow(case, tol=1e-10)
    np.testing.assert_allclose(ours.vm, flow.vm, atol=1e-6)
    np.testing.assert_allclose(ours.va - ours.va[2], flow.va - flow.va[2], atol=1e-4)
    np.testing.assert_allclose(case.bus[:, 7], ours.vm, atol=1e-5)
    np.testing.assert_allclose(case.bus[:, 8], ours.va, atol=1e-4)
    data = pf.load_psse_dyr(ROOT / "examples/two_area.dyr")
    assert str(data) == "two_area: 4 synchronous generators\nfrom 4 GENROE, 4 EXST1, 4 IEEEST"
    for (bus, _), machine in data.machines.items():
        assert {key: older.MACHINE[key] for key in older.MACHINE.keys() & machine.keys()} == {
            key: machine[key] for key in older.MACHINE.keys() & machine.keys()}
        assert machine["inertia_s"] == older.UNITS[bus][2]


def test_the_two_area_example_starts_at_rest():
    run = qt.simulate(two_areas.build_circuit(), two_areas.DT, 0.02, start="steady")
    np.testing.assert_allclose(two_areas.between(run), 25.94, atol=0.01)
    for unit in range(1, 5):
        assert np.ptp(run.signals[f"generator {unit}.p"]) < 1
        np.testing.assert_allclose(run.signals[f"generator {unit}.vs"], 0, atol=1e-10)
    net = two_areas.build_circuit(stabilizers=False)
    assert all(net._controlled[f"generator {unit}"].model._stabilizer is None for unit in range(1, 5))


def test_the_script_for_own_files(tmp_path):
    (tmp_path / "grid.raw").write_text(RAW)
    (tmp_path / "grid.dyr").write_text(DYR + "2 'STAB2A' 1 1 2 3 /")
    done = subprocess.run([sys.executable, str(ROOT / "examples/psse/check_dyr_files.py"), str(tmp_path / "grid.raw"),
                           str(tmp_path / "grid.dyr"), "--out", str(tmp_path)],
                          capture_output=True, text=True, check=True)
    assert "machines 3, inverters 0, sources 0, left_out 1 STAB2A, buses 3, limits_moved 0" in done.stdout
    row, = csv.DictReader((tmp_path / "psse_dyr_files.csv").open(encoding="utf-8", newline=""))
    assert float(row["voltage_change"]) < 1e-7 and float(row["speed_change"]) < 1e-7


# ------------------------------------------------------------------------------- what the pages say
def table(name):
    with (ROOT / "benchmarks" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_the_guide_has_the_results_against_psse():
    rows = table("psse_dynamics.csv")
    assert list(dict.fromkeys(row["case"] for row in rows)) == list(comparison.CASES)
    assert all(float(row["phasor_difference"]) < float(row["difference"]) for row in rows)
    names = {"Nine generators, one of which trips": "nine generators at two buses"}
    section = GUIDE.split("### Dynamic data against PSS/E")[1].split("### A grid with")[0]
    lines = re.findall(r"^\| (?!Case|---)(.*) \|$", section, re.M)
    assert len(lines) == 13
    for line in lines:
        case, quantity, *numbers = line.split(" | ")
        row = next(row for row in rows if row["case"] == names.get(case, case)
                   and row["quantity"].startswith(quantity.lower()))
        for text, key in zip(numbers, ("swing", "difference", "phasor_difference")):
            digits = len(text.split()[0].split(".")[1])
            assert float(text.split()[0]) == pytest.approx(float(row[key]), abs=0.51 * 10 ** -digits), (line, key)
    angles = [row for row in rows if row["unit"] == "degree"]
    assert max(float(row["difference"]) for row in angles) < 0.08
    assert max(float(row["phasor_difference"]) for row in angles) < 0.02
    assert round(max(float(row["swing"]) for row in angles)) == 14


def test_the_guide_has_the_results_for_public_files():
    rows = table("psse_dyr_files.csv")
    complete = sum(not row["left_out"] for row in rows)
    assert f"Of {len(rows)} different files" in GUIDE
    assert f"knows all models in {complete}. In the other {len(rows) - complete} " in GUIDE
    runs = [row for row in rows if row["buses"]]
    assert len(runs) == 11 and max(float(row["voltage_change"]) for row in runs) < 5e-9
    assert not any(row["note"] for row in rows)
    grids = (("140", "48", "None"), ("179", "29", "4 ESST3A, 25 ST2CUT, 1 IEEEST"),
             ("44", "80", "53 STAB2A, 12 IEEET2, 30 IEESGO"), ("243", "109, and 37 inverters", "None"))
    for buses, machines, left_out in grids:
        assert f"| {buses} | {machines} | {left_out} |" in GUIDE
        wanted = buses, machines.split(",")[0], left_out
        assert wanted in [(row["buses"], row["machines"], row["left_out"] or "None") for row in runs]


def test_the_pages_name_and_count_the_models():
    shown = GUIDE.split("## Read dynamic data")[1].split("### Models that")[0]
    names = [re.findall(r"\b[A-Z][A-Z\d]{3,}\b", line.split("|")[1]) for line in shown.splitlines() if line[:2] == "| "]
    assert sorted(sum(names, [])) == sorted(dynamics._MODELS) and len(dynamics._MODELS) == 33
    for page in ("README.md", "CHANGELOG.md"):
        assert "33 models" in (ROOT / page).read_text(encoding="utf-8")
