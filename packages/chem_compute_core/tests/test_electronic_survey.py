import pytest
from _mcp_router_helpers import load_mcp_module
from test_electronic_sites import joined_inputs


def survey(root):
    args = joined_inputs(root)
    config = args["dataset"]
    for spec in config["files"].values():
        spec["context"] = dict(
            material_id=spec["energy"]["material_id"], facet="111", magnetic_state="unpolarized"
        )
    config["dos_windows"] = [
        dict(reference="fermi", window_ev=[-0.5, 0.5]),
        dict(reference="vacuum_upper", window_ev=[-5.5, -4.5]),
        dict(reference="vacuum_lower", window_ev=[-4.5, -3.5]),
    ]
    return args


def density_inputs(root):
    args = survey(root)
    args["dataset"].update(
        local_potential=True, grid_policy="periodic_fourier", charge_tolerance_e=0.05
    )
    for key, spec in args["dataset"]["files"].items():
        directory = root / key
        metal = spec["energy"]["material_id"]
        pos = (root / (key + ".pos")).read_text()
        spec["density_parts"] = [dict(file="slab", atoms=[1]), dict(file="hydrogen", atoms=[2])]
        (directory / "CHGCAR").write_text(pos + "\n2 2 2\n10 8 10 8 10 8 10 8\n")
        header = "test\n1\n4 0 0\n0 4 0\n0 0 4\n"
        (directory / "slab").write_text(header + metal + "\n1\nDirect\n1 0 0\n\n1 1 1\n8\n")
        (directory / "hydrogen").write_text(
            header + "H\n1\nDirect\n.5 .5 .5\n\n2 2 2\n1 1 1 1 1 1 1 1\n"
        )
        (directory / "ACF.dat").write_text("1 0 0 0 7.5 0 0\n2 2 2 2 1.5 0 0\nVACUUM CHARGE: 0\n")
    return args


def test_periodic_fourier(tmp_path):
    import numpy as np
    from pymatgen.core import Structure
    from pymatgen.io.vasp.outputs import Chgcar

    s = load_mcp_module("servers.electronic_survey")
    cell = [[3, 0, 0], [0.8, 4, 0], [0.9, -0.2, 5]]
    coords = [[0.1, 0.5, 0.2], [0.2, 0.7, 0.5], [0.4, 0.4, 0.7]]

    def wave(shape):
        x, y, z = np.indices(shape) / np.reshape(shape, (3, 1, 1, 1))
        return np.sin(2 * np.pi * (x + y)) + np.cos(2 * np.pi * z)

    shape = (6, 7, 8)
    target = Structure(cell, ["Fe", "C", "O"], coords)
    combined = Chgcar(target, {"total": np.ones(shape) * 12 + wave(shape)})
    parts = []
    for i, (symbol, charge) in enumerate(zip(["Fe", "C", "O"], [8, 2, 2], strict=True)):
        grid = (5, 4, 5)
        data = np.ones(grid) * charge
        if i == 0:
            data += wave(grid)
        ref = Structure(cell, [symbol], [np.add(coords[i], [1, -1, 1])])
        Chgcar(ref, {"total": data}).write_file(tmp_path / symbol)
        parts.append(dict(file=symbol, atoms=[i + 1]))
    diff, info = s.subtract_fragments(combined, parts, tmp_path, "periodic_fourier")
    assert np.max(abs(diff)) < 1e-8
    assert len(info) == 3
    parts[2]["atoms"] = [1]
    with pytest.raises(ValueError, match="partition"):
        s.subtract_fragments(combined, parts, tmp_path, "periodic_fourier")


def optical_inputs(root):
    import hashlib

    args = density_inputs(root)
    args["dataset"]["spectra"] = dict(polarization=[1, 0, 0], response="density", limit=1000)
    for item in args["dos_batch"]["samples"]:
        path = root / item["path"]
        rows = "<array><set><r>0 1 1 1 0 0 0</r><r>2 3 3 3 0 0 0</r></set></array>"
        dielectric = f'<dielectricfunction comment="density"><real>{rows}</real><imag>{rows.replace("3 3 3", "4 4 4")}</imag></dielectricfunction>'
        path.write_text(path.read_text().replace("</calculation>", dielectric + "</calculation>"))
        item["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return args


def test_separate_dataset_groups(tmp_path):
    args = optical_inputs(tmp_path)
    args["dos_batch"]["comparable_subsets"] = True
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    for key in ("3", "4"):
        args["dataset"]["files"][key]["context"]["facet"] = "100"
    result = render(args)
    assert not result["dataset"]["csv"]
    assert not result["feature_matrix"]["ml_export"]["csv"]
    groups = result["dataset_subsets"]
    assert [r["dataset"]["samples"] for r in groups] == [["1", "2"], ["3", "4"]]
    assert all(r["dataset"]["csv"] for r in groups)
    args["dos_batch"]["samples"][0]["task_id"] = "task3"
    bad = render(args)
    assert not bad["dataset_subsets"]


def test_spectral_export(tmp_path):
    import csv
    import io

    args = optical_inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    full = render(args)
    rows = list(csv.DictReader(io.StringIO(full["spectra"]["csv"])))
    assert {"absorption", "epsilon_real", "epsilon_imag", "cohp", "coop", "projection", "dos"} <= {
        r["quantity"] for r in rows
    }
    assert next(r for r in rows if r["quantity"] == "projection")["element"] == "Fe"
    assert full["dataset"]["csv"]
    args["dataset"]["spectra"].update(offset=1, limit=3)
    page = render(args)["spectra"]
    assert list(csv.DictReader(io.StringIO(page["csv"]))) == rows[1:4]
    assert page["next_offset"] == 4
    args["dataset"]["spectra"]["response"] = "absent"
    failed = render(args)
    assert failed["spectra"]["issues"]["1"]["optics"]
    assert failed["dataset"]["csv"] == full["dataset"]["csv"]


def test_fragment_name_isolation(tmp_path):
    args = density_inputs(tmp_path)
    args["dataset"]["files"]["2"]["density_parts"][1]["file"] = "slab"
    (tmp_path / "3.xml").unlink()
    result = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert result["status"] == "partial"
    assert result["dataset_summary"]["issues"]["2"]["chgdiff"] == "invalid_fragment_names"
    assert "3.xml" in result["survey"]["records"]["3"]["missing_files"]
    assert result["dataset"]["rows"][3]["metal.chgdiff"] == pytest.approx(1 / 64)


def test_chunks_and_recovery(tmp_path):
    args = optical_inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    args["dataset"]["chunk_size"] = 1
    first = render(args)
    args["dataset"]["chunk_size"] = 3
    second = render(args)
    assert first["spectra"] == second["spectra"]
    assert first["dataset"] == second["dataset"]
    path = tmp_path / "2.xml"
    data = path.read_bytes()
    path.write_bytes(data[:20])
    failure = render(args)
    assert failure["errors"][0]["id"] == "2"
    assert failure["dataset"]["rows"][2:] == first["dataset"]["rows"][2:]
    path.write_bytes(data)
    assert render(args)["dataset"] == first["dataset"]


def test_fragments(tmp_path):
    args = density_inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    result = render(args)
    data = result["dataset"]
    assert data["rows"][0]["metal.chgdiff"] == pytest.approx(1 / 64)
    assert data["sources"]["1"]["chgdiff"]["accumulation_e"] == pytest.approx(0.5)
    assert data["rows"][0]["metal.potential_minus_ef"] == 3
    assert data["csv"]
    args["dataset"]["grid_policy"] = "exact"
    assert render(args)["dataset"]["sources"]["1"]["issues"]["chgdiff"] == "grid_shape_mismatch"
    args["dataset"]["grid_policy"] = "periodic_fourier"
    path = tmp_path / "2" / "slab"
    path.write_text(path.read_text().replace("1 0 0", ".9 0 0"))
    assert (
        render(args)["dataset"]["sources"]["2"]["issues"]["chgdiff"] == "fragment_position_mismatch"
    )


def test_zero_and_recovery(tmp_path):
    args = survey(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    result = render(args)
    obs = result["survey"]["records"]["1"]
    local = [r for r in obs["moments"] if r["site"] == "metal"]
    assert [r["center_ev"] for r in local] == pytest.approx([0, -5, -4])
    assert [r["states"] for r in local] == pytest.approx([1] * 3)
    assert "density_states_per_ev" not in result["rows"][0]
    assert result["dataset"]["csv"]
    args["dataset"]["files"]["1"]["context"]["magnetic_state"] = "FM"
    (tmp_path / "2" / "LOCPOT").unlink()
    result = render(args)
    assert not result["dataset"]["csv"]
    assert "magnetic_state_conflict" in result["survey"]["records"]["1"]["issues"]
    assert "2/LOCPOT" in result["survey"]["records"]["2"]["missing_files"]
    assert result["survey"]["records"]["2"]["moments"][0]["states"] is not None
    assert result["survey"]["records"]["2"]["moments"][1]["reason"] == "vacuum_unverified"
