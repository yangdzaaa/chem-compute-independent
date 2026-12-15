import hashlib

import pytest
from _mcp_router_helpers import load_mcp_module
from test_electronic_sites import joined_inputs


def paired_inputs(root):
    args = joined_inputs(root)
    config = args["dataset"]
    config["components"] = ["bader", "ddec", "locpot", "bands", "occupied"]
    for item in args["dos_batch"]["samples"]:
        key = item["id"]
        spec = config["files"][key]
        metal = spec["energy"]["material_id"]
        clean = spec["energy"]["clean"]
        path = root / clean["path"]
        xml = path.read_text()
        xml = xml.replace(
            "</dos>",
            '<partial><array><field>energy</field><field>s</field><set><set><set comment="spin 1"><r>-1 2</r><r>0 2</r><r>1 2</r></set></set></set></array></partial></dos>',
        )
        path.write_text(xml)
        clean["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        folder = root / metal
        folder.mkdir()
        pos = f"clean\n1\n4 0 0\n0 4 0\n0 0 4\n{metal}\n1\nDirect\n0 0 0\n"
        (folder / "LOCPOT").write_text(pos + "\n1 1 12\n3 3 3 3 3 3 3 6 6 4 4 4\n")
        (folder / "ACF.dat").write_text("1 0 0 0 8 0 0\nVACUUM CHARGE: 0\n")
        (root / key / "ACF.dat").write_text("1 0 0 0 7.5 0 0\n2 2 2 2 1.5 0 0\nVACUUM CHARGE: 0\n")
        (folder / "DDEC6_even_tempered_net_atomic_charges.xyz").write_text(
            f"1\nclean\n{metal} 0 0 0 0\n"
        )
        (root / key / "DDEC6_even_tempered_net_atomic_charges.xyz").write_text(
            f"2\nads\n{metal} 0 0 0 .4\nH 2 2 2 -.4\n"
        )
        spec["pair"] = dict(
            directory=metal,
            facet="111",
            site="metal",
            clean_to_adsorbed=[1],
            max_shift_angstrom=0.1,
            valence_e=[8],
            charge_tolerance_e=0.01,
        )
    return args


def test_reordered_equivalent_sites():
    pair = load_mcp_module("servers.electronic_pairs")
    lattice = [[4, 0, 0], [0, 4, 0], [0, 0, 4]]
    clean = dict(
        symbols=["Fe", "Fe"], fractional=[[0, 0, 0], [0.5, 0.5, 0]], lattice_angstrom=lattice
    )
    ads = dict(
        symbols=["Fe", "H", "Fe"],
        fractional=[[0.5, 0.5, 0], [0, 0, 0.25], [1, 0, 0]],
        lattice_angstrom=lattice,
    )
    shifts, images = pair.mapping(
        ads, clean, [2], dict(clean_to_adsorbed=[3, 1], max_shift_angstrom=0.1)
    )
    assert shifts == [0, 0] and images[0] == [-1, 0, 0]
    with pytest.raises(ValueError, match="displacement"):
        pair.mapping(ads, clean, [2], dict(clean_to_adsorbed=[1, 3], max_shift_angstrom=0.1))


def test_numerics(tmp_path):
    from chem_compute_vasp.electronic_spectra import optics
    from scipy.constants import c, electron_volt, hbar

    args = joined_inputs(tmp_path)
    item = args["dos_batch"]["samples"][0]
    path = tmp_path / item["path"]
    text = path.read_text().replace("<r>2 0</r>", "<r>-1 1</r>")
    path.write_text(text)
    sample = dict(
        id="1",
        path=path.name,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        degeneracy_ev=0.001,
        projection=dict(atom=1, orbital="s"),
        kpath="test\n2\nLine-mode\nReciprocal\n0 0 0 ! G\n.5 0 0 ! X\n",
    )
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    data = render(
        dict(
            workdir=str(tmp_path),
            parse_only=True,
            analysis_batch=dict(samples=[sample], detail=True),
        )
    )
    record = data["records"][0]
    assert record["path_verified"]
    assert record["channels"]["unpolarized"]["degenerate"][0]["projection_sum"] == pytest.approx(
        1.2
    )
    assert record["edges"]["type"] == "unknown"
    rows = "<array><set><r>0 1 1 1 0 0 0</r><r>2 3 3 3 0 0 0</r></set></array>"
    path.write_text(
        f"<modeling><dielectricfunction><real>{rows}</real><imag>{rows.replace('3 3 3', '4 4 4')}</imag></dielectricfunction></modeling>"
    )
    assert optics(path, dict(polarization=[1, 1, 0]))["absorption_cm_inverse"][1] == pytest.approx(
        4 * electron_volt / (hbar * c * 100)
    )


def test_metal(tmp_path):
    args = joined_inputs(tmp_path)
    args["dataset"]["study"].update(metal_site="metal", near_degenerate_ev=1.01)
    args["dataset"]["study"]["features"].append("dos.cell.total.unpolarized.near_fermi_states")
    study = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)[
        "adsorption_study"
    ]
    fit = study["associations"][0]["by_metal"]
    assert fit["permutation_p"] == pytest.approx(2 / 24)
    assert len(fit["leave_one_out"]) == 4
    assert len(fit["near_degenerate"]) == 3
    assert study["collinearity"][0]["pearson"] == pytest.approx(1)
    assert study["ml_handoff"]["labels"][0]["element"] == "Fe"
    assert study["ml_handoff"]["leave_out_by"] == "element"


def test_pair(tmp_path):
    args = paired_inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    a = render(args)
    record = a["paired_changes"]["records"]["1"]
    assert record["changes"]["metal.bader_net"]["delta"] == 0.5
    assert record["changes"]["metal.ddec_net"]["delta"] == 0.4
    assert record["changes"]["work_function.upper"]["delta"] == -1
    assert record["changes"]["dos.metal.s.unpolarized.states"]["delta"] == pytest.approx(-2)
    args["dataset"]["files"]["1"]["pair"]["clean_to_adsorbed"] = [2]
    args["dataset"]["files"]["2"]["pair"]["directory"] = "absent"
    b = render(args)["paired_changes"]
    assert b["errors"]["1"] == "substrate_mapping_not_bijective"
    assert b["records"]["2"]["changes"]["metal.bader_net"]["delta"] is None
    assert b["records"]["3"]["changes"] == a["paired_changes"]["records"]["3"]["changes"]
