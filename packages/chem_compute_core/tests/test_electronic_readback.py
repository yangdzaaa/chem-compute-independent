import hashlib

import pytest
from _mcp_router_helpers import load_mcp_module
from test_electronic_sites import joined_inputs


def test_nonuniform_cross_fermi():
    import numpy as np
    from chem_compute_vasp.electronic_descriptors import moments
    from scipy.integrate import quad

    x = np.array([-2.0, -0.8, -0.1, 0.3, 1.7])
    y = np.array([0.0, 4.0, 2.0, 1.0, 3.0])
    for bounds in ((-1.23, 0.76), (-2.0, 1.7), (-0.4, 0.1)):
        a, b, c = [
            quad(lambda t, k=k: t**k * np.interp(t, x, y), *bounds, points=x)[0] for k in range(3)
        ]
        assert moments(x, y, bounds) == pytest.approx(
            (a, b / a, (c / a - (b / a) ** 2) ** 0.5), abs=1e-10
        )


def test_spin_grid(tmp_path):
    args = joined_inputs(tmp_path)
    sample = args["dos_batch"]["samples"][0]
    path = tmp_path / sample["path"]
    text = path.read_text().replace('name="ISPIN">1', 'name="ISPIN">2')
    text = text.replace(
        "</set></set></array></total>",
        '</set><set comment="spin 2"><r>-1 1 0</r><r>0.3 1 1</r><r>1 1 2</r></set></set></array></total>',
    )
    path.write_text(text)
    sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert data["errors"][0]["reason"] == "spin_energy_grid_mismatch"


@pytest.mark.parametrize("stream", [True, False])
def test_bad_dos_isolation(tmp_path, stream):
    args = joined_inputs(tmp_path)
    if stream:
        args["dataset"]["spectra"] = {"limit": 10}
    for sample in args["dos_batch"]["samples"][:3]:
        path = tmp_path / sample["path"]
        xml = path.read_text()
        if sample["id"] == "1":
            xml = xml[: xml.index("<dos>")] + xml[xml.index("</dos>") + 6 :]
        elif sample["id"] == "2":
            xml = xml.replace("<r>-1 1</r>", "<r>0.5 1</r>", 1)
        else:
            xml = xml.replace("<r>0 1</r>", "<r>0.01 1</r>", 1)
        path.write_text(xml)
        sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert data["errors"][0]["reason"] == "total_dos_missing"
    assert data["dataset"]["rows"][3]["metal.bader_net"] == 0.5
    assert not data["dataset"]["csv"]
    for key in ("2", "3"):
        row = next(r for r in data["rows"] if r["id"] == key and r["site"] == "metal")
        assert row["missing"] == ["projection_energy_grid_mismatch"]
        assert data["dataset"]["rows"][int(key) - 1]["dos.cell.total.unpolarized.states"] > 0
