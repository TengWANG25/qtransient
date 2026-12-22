"""PSS/E RAW writer: structure checks, and a round trip through ANDES when it is installed."""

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
