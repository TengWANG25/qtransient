"""PSS/E RAW files: what the writer writes, what the reader makes of every record, and a round trip through both."""

import numpy as np
import pytest

from qtransient import powerflow as pf


def case118():
    api = pytest.importorskip("pypower.api")
    return pf.from_ppc(api.case118(), "case118")


def sections(text):
    """Split a RAW file into its data sections (lists of records)."""
    lines = text.splitlines()[3:]
    out, current = [], []
    for line in lines:
        if line.strip() == "Q":
            break
        if line.split("/")[0].strip() == "0":
            out.append(current)
            current = []
        else:
            current.append(line)
    return out


def test_raw_structure(tmp_path):
    case = case118()
    text = pf.write_psse_raw(case, tmp_path / "c.raw", q_limits=False).read_text()
    header = text.splitlines()[0].split("/")[0].split(",")
    assert [h.strip() for h in header[:3]] == ["0", "100", "33"]
    sec = sections(text)
    assert len(sec) == 18  # bus ... GNE, the 18 data sections of revision 33 before induction machines
    bus, load, shunt, gen, branch, xfmr = sec[:6]
    assert len(bus) == 118 and len(gen) == 54 and len(shunt) == 14
    assert len(load) == int(np.sum((case.bus[:, 2] != 0) | (case.bus[:, 3] != 0)))
    n_xfmr = int(np.sum(~np.isin(case.branch[:, 8], [0.0, 1.0])))
    assert len(xfmr) == 4 * n_xfmr and len(branch) + n_xfmr == case.branch.shape[0]
    ids = [(min(int(r.split(",")[0]), int(r.split(",")[1])), max(int(r.split(",")[0]), int(r.split(",")[1])),
            r.split(",")[2].strip()) for r in branch]
    ids += [(min(int(r.split(",")[0]), int(r.split(",")[1])), max(int(r.split(",")[0]), int(r.split(",")[1])),
             r.split(",")[3].strip()) for r in xfmr[::4]]
    assert len(ids) == len(set(ids))  # parallel circuits get distinct IDs
    assert all(float(g.split(",")[4]) == 9999 and float(g.split(",")[5]) == -9999 for g in gen)


def test_transformer_with_charging_is_rejected(tmp_path):
    case = case118()
    k = int(np.flatnonzero(~np.isin(case.branch[:, 8], [0.0, 1.0]))[0])
    case.branch[k, 4] = 0.01
    with pytest.raises(ValueError, match="charging"):
        pf.write_psse_raw(case, tmp_path / "bad.raw")


def test_andes_reads_the_raw_file(tmp_path):
    andes = pytest.importorskip("andes")
    case = case118()
    path = pf.write_psse_raw(case, tmp_path / "case118.raw", q_limits=False)
    andes.config_logger(stream_level=40)
    ss = andes.load(str(path), setup=False, no_output=True, default_config=True)
    ss.setup()
    ss.PFlow.config.tol = 1e-10
    ss.PFlow.run()
    assert ss.PFlow.converged
    ref = pf.ac_power_flow(case, tol=1e-10)
    idx = list(ss.Bus.idx.v)
    order = [idx.index(int(b)) for b in ref.bus]
    assert np.max(np.abs(np.array(ss.Bus.v.v)[order] - ref.vm)) < 1e-6
    assert np.max(np.abs(np.rad2deg(np.array(ss.Bus.a.v))[order] - ref.va)) < 1e-4


# ------------------------------------------------------------------------------------- the reader
def raw(revision, *, dc=0, table=1, comment="/ a small grid, with every record that a case can hold"):
    """A file with four buses. The columns are those of the manual of PSS/E for this revision."""
    old, new, newest = revision == 30, revision >= 34, revision == 35
    rates = "10," * (12 if new else 3)
    lines = [f"0, 100.0, {revision}, 0, 1, 50.0 {comment}", "first title, with a comma", "second title"]

    def section(*records):
        lines.extend([*records, "0 / END OF DATA"])

    if new:
        section("GENERAL, THRSHZ=0.0001")
    shunts = {1: "0,0", 2: "1.0, 12.0", 3: "0,0", 4: "0,0"}
    buses = [(1, "'ONE / ,A'", 230, 3, "1.02,0.0"), (2, "'TWO'", 230, 1, "0.98,-4.0"),
             (3, "'THREE'", 20, 2, "1.01,-3.0"), (4, "'FOUR'", 33, 4, "1.0,0.0")]
    section(*(f"{k},{name},{kv},{kind},{shunts[k]},7,8,{volts},1" if old
              else f"{k},{name},{kv},{kind},7,8,1,{volts},1.1,0.9,1.1,0.9" for k, name, kv, kind, volts in buses))
    more = ",1,0,6.0,2.0,1" if new else ",1" * (not old)
    section(f"2,'1',1,7,8,50.0,20.0,10.0,5.0,4.0,-3.0,1{more}", f"2,'2',0,7,8,99,99,99,99,99,99,1{more}")
    if not old:
        section("2,'1',1,1.0,12.0", "3,'1',0,99,99")
    node = "0," if newest else ""
    generators = (f"1,'1',40,5,100,-100,1.02,0,{node}120,0.0,0.3,0,0,1.0,1,100,90,10,1,1.0",
                  f"3,'1',30,20,20,-20,1.05,0,{node}50,0.01,0.2,0,0,1.0,1,100,45,0,1,1.0",  # at its reactive limit
                  f"2,'1',7,3,9,-9,1.05,3,{node}10,,,0,0,1.0,1,100,8,0,1,1.0",  # regulates bus 3
                  f"3,'2',99,99,,,1.05,0,{node}50,0,1,0,0,1.0,0,100,,,1,1.0")
    name = "'NAME'," if new else ""
    branches = (f"1,2,'1',0.01,0.1,0.05,{name}{rates}0.001,0.01,0.002,0.02,1,1,50.0,1,1.0",
                f"1,-2,'2',0.02,2.0D-1,0.0,{name}{rates}9,9,9,9,0,1,50.0,1,1.0")
    section(*generators)
    section(*branches)
    if new:
        section(f"1,4,'1',0.0,{rates}1,1,1,2,'SWITCH'", f"1,3,'2',0.0,{rates}0,1,1,2,'OPEN'")

    def winding(ratio, nominal, angle, number=0):
        return f"{ratio},{nominal},{angle},{rates}0,0,{node}1.1,0.9,1.1,0.9,33,{number},0,0,0"

    transformers = ["2,3,0,'1',2,2,1,0.001,-0.002,2,'TWO WINDINGS',1,1,1.0", "0.005,0.1,50.0",
                    winding(235.75, 230.0, 30.0, table), "20.5,20.0",
                    "1,2,3,'1',1,1,1,0,0,2,'THREE WINDINGS',3,1,1.0",
                    "0.002,0.10,100,0.004,0.06,100,0.003,0.20,100,0.99,-2.0",
                    winding(1.05, 0, 0), winding(1.0, 0, 0), winding(1.0, 0, -30)]
    section(*transformers)
    section("7,1,0,0,'AREA'")
    two_terminal = [f"'LINE',{dc},8.0,100,500,0,0,0,'I',0,20,1", "1,1,20,5,0,5,230,0.4,1,1.5,0.5,0.006,0,0,0,'1',0",
                    "2,1,20,5,0,5,230,0.4,1,1.5,0.5,0.006,0,0,0,'1',0"]
    # Tables for the angle. In the first the impedance grows by 20 % from 0 to 60 degrees. The newer revisions have
    # complex factors, and the second table there needs two lines
    tables = ["1,0,1.0,60,1.2,0,0"]
    if new:
        tables = ["1,0,1.0,0,60,1.2,0,0,0,0", "2,-60,1,0,-30,1,0,0,1,0,10,1,0,20,1,0,40,1,0.2", "60,1,0.2,0,0,0"]
    switched = "2,'1',0,0,1,1.1,0.9,0,0,100,'',5.5" if newest else (
        f"2,0,{'' if old else '0,1,'}1.1,0.9,0,100.0,'',5.5,1,10")
    if old:
        for records in (two_terminal, [], [switched], tables, *[[]] * 6):
            section(*records)
    else:
        for records in (two_terminal, [], tables, *[[]] * 6, [switched], [], [], *[[]] * new):
            section(*records)
    if new:
        lines.insert(3, "@! a comment of the newer revisions")
    return "\n".join([*lines, "Q", "nothing after this line counts"])


def expected(revision):
    """The case that belongs to these records, by hand."""
    feeder = (6.0, 2.0) if revision >= 34 else (0.0, 0.0)
    pd, qd = 50 + 10 * 0.98 - feeder[0], 20 + 5 * 0.98 - feeder[1]
    # Bus 2 has a load of constant admittance, a fixed and a switched shunt, one at the end of a line, and the
    # magnetizing admittance of a transformer
    gs, bs = 4 + 1 + 0.2 + 0.1, -3 + 12 + 5.5 + 2 - 0.2
    bus = [[1, 3, 0, 0, 0.1, 1.0, 7, 1.02, 0, 230], [2, 1, pd, qd, gs, bs, 7, 0.98, -4, 230],
           [3, 2, 0, 0, 0, 0, 7, 1.01, -3, 20], [4, 4, 0, 0, 0, 0, 7, 1, 0, 33], [11, 1, 0, 0, 0, 0, 7, 0.99, -2, 230]]
    gen = [[1, 40, 5, 100, -100, 1.02, 120, 1, 90, 10], [3, 30, 20, 20, -20, 1.01, 50, 1, 45, 0],
           [2, 7, 3, 9, -9, 0.98, 10, 1, 8, 0], [3, 99, 99, 9999, -9999, 1.05, 50, 0, 9999, -9999]]
    branch = [[1, 2, 0.01, 0.1, 0.05, 0, 0, 1], [1, 2, 0.02, 0.2, 0, 0, 0, 0]]
    if revision >= 34:
        branch += [[1, 4, 0, 1e-4, 0, 0, 0, 1], [1, 3, 0, 1e-4, 0, 0, 0, 0]]
    t = 1.025  # both windings have 2.5 % more than the base voltage of their bus
    z = (0.005 + 0.1j) * 100 / 50 * (1 + 0.2 * 30 / 60) * t ** 2
    branch.append([2, 3, z.real, z.imag, 0, 1.0, 30, 1])
    # Status 3 means that only winding 3 is out of service
    legs = (0.0005, 0.12, 1.05, 0, 1), (0.0015, -0.02, 1, 0, 1), (0.0025, 0.08, 1, -30, 0)
    branch += [[end, 11, r, x, 0, ratio, angle, on] for end, (r, x, ratio, angle, on) in zip((1, 2, 3), legs)]
    return bus, gen, branch


@pytest.mark.parametrize("revision", [30, 32, 33, 34, 35])
def test_every_record_of_a_file(revision, tmp_path):
    path = tmp_path / "grid.raw"
    path.write_text(raw(revision))
    case, (bus, gen, branch) = pf.load_psse_raw(path), expected(revision)
    assert (case.name, case.base_mva, case.frequency_hz) == ("grid", 100, 50)
    np.testing.assert_allclose(case.bus[:, :10], bus, atol=1e-12)
    np.testing.assert_allclose(case.gen, gen, atol=1e-12)
    np.testing.assert_allclose(case.branch[:, [0, 1, 2, 3, 4, 8, 9, 10]], branch, atol=1e-12)
    np.testing.assert_allclose(case.gen_z_pu, [0.3j, 0.01 + 0.2j, 1j, 1j])


def test_a_correction_table_with_two_lines(tmp_path):
    """Its factor is 1 + 0.1j at 30 degrees."""
    (tmp_path / "grid.raw").write_text(raw(35, table=2))
    z = complex(*pf.load_psse_raw(tmp_path / "grid.raw").branch[4, 2:4])
    assert z == pytest.approx((0.01 + 0.2j) * 1.025 ** 2 * (1 + 0.1j), rel=1e-12)


def test_blanks_separate_values_too(tmp_path):
    text = raw(33).replace("3,'THREE',20,2,7,8,1,1.01,-3.0", "3 'THREE'  20 2   7 8 1 1.01 -3.0 / with blanks")
    (tmp_path / "blanks.raw").write_text(text)
    (tmp_path / "commas.raw").write_text(raw(33))
    one, other = (pf.load_psse_raw(tmp_path / f"{name}.raw") for name in ("blanks", "commas"))
    for field in ("bus", "gen", "branch"):
        np.testing.assert_array_equal(getattr(one, field), getattr(other, field))


def transformer(tmp_path, one, two, winding, other):
    """The branch that a transformer from 230 kV to 20 kV becomes, and what it adds to its first bus."""
    lines = ["0, 100, 33 /", "", "", "1,'A',230,3,1,1,1,1,0", "2,'B',20,1,1,1,1,1,0", "0", "0", "0", "1,'1',0,0", "0",
             "0", f"1,2,0,'1',{one}", two, winding, other, "0", "Q"]
    (tmp_path / "t.raw").write_text("\n".join(lines))
    case = pf.load_psse_raw(tmp_path / "t.raw")
    return case.branch[0, [2, 3, 8, 9]], case.bus[0, [4, 5]]


def test_codes_of_a_transformer(tmp_path):
    """The same 40 MVA transformer with all ways to write its ratio, its impedance and its magnetizing current."""
    ratios = {1: ("1.05,0,10", "0.98,0"), 2: ("241.5,0,10", "19.6,0"), 3: ("0.966,250,10", "0.98,20")}
    for cw, (first, second) in ratios.items():
        row, shunt = transformer(tmp_path, f"{cw},1,1,0.0004,-0.003", "0.01,0.2,100", first, second)
        np.testing.assert_allclose(row, [0.01 * 0.98 ** 2, 0.2 * 0.98 ** 2, 1.05 / 0.98, 10], rtol=1e-12)
        np.testing.assert_allclose(shunt, [0.04, -0.3], rtol=1e-12)
    # On the rating of the windings, 40 MVA and 250 kV, and with the load losses in watts
    on_base = (0.01 + 0.2j) * 100 / 40 * (250 / 230) ** 2
    for cz, own in ((2, "0.01,0.2,40"), (3, f"{0.01 * 40e6},{abs(0.01 + 0.2j)!r},40")):
        row, _ = transformer(tmp_path, f"1,{cz},1,0,0", own, "1.0,250,0", "1.0,20")
        np.testing.assert_allclose(row[:2], [on_base.real, on_base.imag], rtol=1e-9)
    # No-load losses of 30 kW and an exciting current of 0.5 %
    _, shunt = transformer(tmp_path, "1,1,2,30e3,0.005", "0.01,0.2,40", "1.0,230,0", "1.0,20")
    np.testing.assert_allclose(shunt, [0.03, -np.sqrt(0.2 ** 2 - 0.03 ** 2)], rtol=1e-12)


def test_what_a_case_cannot_hold_is_named(tmp_path):
    path = tmp_path / "grid.raw"
    path.write_text(raw(33, dc=1))
    with pytest.raises(ValueError, match=r"two-terminal DC lines: LINE.*leave_out=\['two-terminal DC lines'\]"):
        pf.load_psse_raw(path)
    case = pf.load_psse_raw(path, leave_out="two-terminal DC lines")
    np.testing.assert_allclose(case.bus[:, :10], expected(33)[0], atol=1e-12)
    with pytest.raises(ValueError, match="unknown kinds"):
        pf.load_psse_raw(path, leave_out=["DC"])
    path.write_text(raw(33, table=2))  # there is no such table
    with pytest.raises(ValueError, match="impedance corrections: transformer 2-3"):
        pf.load_psse_raw(path)
    z = pf.load_psse_raw(path, leave_out=["impedance corrections"]).branch[2, 2:4]
    np.testing.assert_allclose(z, np.array([0.01, 0.2]) * 1.025 ** 2)


@pytest.mark.parametrize("change, message", [
    (lambda text: text.replace("100.0, 33", "100.0, 29"), "revision 29 is not supported"),
    (lambda text: "1" + text[1:], "changes a case"),
    (lambda text: '{"network": {}}\n' * 9, "not a RAW file"),
    (lambda text: text.replace("2,'1',1,1.0,12.0", "5,'1',1,1.0,12.0"), "there is no bus 5"),
    (lambda text: text.replace("0.005,0.1,50.0", "0.005,x,50.0"), "'x' in column 2 is not a number"),
    (lambda text: text.replace("2,2,1,0.001", "4,2,1,0.001"), "unknown codes"),
])
def test_errors_of_the_reader(change, message, tmp_path):
    path = tmp_path / "grid.raw"
    path.write_text(change(raw(33)))
    with pytest.raises(ValueError, match=message):
        pf.load_psse_raw(path)


@pytest.mark.parametrize("bus", ["1.2", "1.00000000000000001", "NaN", "-inf", "1e300", "9007199254740992"])
def test_generator_cannot_be_silently_attached_to_a_different_bus(tmp_path, bus):
    path = tmp_path / "grid.raw"
    path.write_text(raw(33).replace("1,'1',40,5", f"{bus},'1',40,5"))
    with pytest.raises(ValueError, match=r"grid.raw, line \d+: .*column 1.*integer"):
        pf.load_psse_raw(path)


def test_whole_numbers_in_fortran_notation(tmp_path):
    path = tmp_path / "grid.raw"
    path.write_text(raw(33).replace("1,'1',40,5", "10D-1,'1',40,5"))
    assert pf.load_psse_raw(path).units()[0] == (1, "1")


def test_a_case_survives_a_round_trip(tmp_path):
    case = case118()
    case.frequency_hz = 50.0
    again = pf.load_psse_raw(pf.write_psse_raw(case, tmp_path / "case118.raw"))
    assert again.frequency_hz == 50.0 and pf.load_psse_raw(
        pf.write_psse_raw(case, tmp_path / "other.raw", frequency=60)).frequency_hz == 60
    np.testing.assert_allclose(again.bus[:, :10], case.bus[:, :10], rtol=1e-9)
    ours, theirs = (pf.newton_power_flow(one, tol=1e-10) for one in (case, again))
    np.testing.assert_allclose(theirs.vm, ours.vm, atol=1e-9)
    np.testing.assert_allclose(theirs.va, ours.va, atol=1e-7)
