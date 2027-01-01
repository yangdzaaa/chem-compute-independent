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
    import numpy as np
    from ase.geometry import find_mic

    pair = load_mcp_module("servers.electronic_pairs")
    lattice = [[4, 0, 0], [1.2, 4, 0], [0.1, -0.2, 4]]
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
    choice = dict(clean_to_adsorbed=[3, 1], max_shift_angstrom=0.1, allow_rigid_rotation=True)
    rotated = dict(ads, lattice_angstrom=np.asarray(lattice) @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    assert pair.mapping(rotated, clean, [2], choice) == (shifts, images)
    stretched = dict(ads, fractional=[[0.25, 0, 0], [0, 0, 0.25], [0.75, 0, 0]])
    flat_clean = dict(clean, fractional=[[0, 0, 0], [0.5, 0, 0]])
    choice.update(max_shift_angstrom=1, mapping_analysis=dict(
        ambiguity_angstrom=0.01, neighbor_cutoff_angstrom=1.4,
    ))
    moved, _ = pair.mapping(stretched, flat_clean, [2], choice)
    analysis = pair.mapping_analysis(stretched, flat_clean, [3, 1], [1], moved, choice, None)
    assert analysis["equivalence_classes"] == [{"clean_atoms": [1, 2], "adsorbed_atoms": [1, 3]}]
    assert analysis["alternatives_by_clean_atom"] == {"1": [1, 3], "2": [1, 3]}
    assert analysis["site_membership_invariant"] is False
    assert pair.mapping_analysis(stretched, flat_clean, [3, 1], [1, 2], moved, choice, None)[
        "site_membership_invariant"
    ]
    before = dict(clean, fractional=[[0, 0, 0.2], [0.5, 0.5, 0.7]])
    after = dict(ads, fractional=[[0.5, 0.5, 0.7], [0, 0, 0.3], [0, 0, 1.2]])
    frame = {"origin_c": 0, "axis_sign": 1}
    images = [[0, 0, -1], [0, 0, 0]]
    assert pair.surface_pair_reason(before, after, frame, frame, [3, 1], images) is None
    moved_cut = dict(frame, origin_c=0.5)
    assert pair.surface_pair_reason(before, after, frame, moved_cut, [3, 1], images) == "pair_surface_branch_mismatch"
    mirrored = dict(ads, lattice_angstrom=np.asarray(lattice) @ np.diag([-1, 1, 1]))
    with pytest.raises(ValueError, match="improper_cell_rotation"):
        pair.mapping(mirrored, clean, [2], choice)
    with pytest.raises(ValueError, match="displacement"):
        pair.mapping(ads, clean, [2], dict(clean_to_adsorbed=[1, 3], max_shift_angstrom=0.1))
    alloy = dict(clean, symbols=["Fe", "Ni"])
    translated = dict(ads, symbols=["Ni", "O", "Fe", "C"], fractional=[
        [0.75, 0.4, 0.05], [0.1, 0.2, 0.3], [1.25, -0.09, 0.05], [0.6, 0.7, 0.3],
    ])
    shift = [-0.25, 0.1, -0.05]
    spec = dict(clean_to_adsorbed=[3, 1], max_shift_angstrom=0.1, adsorbed_origin_shift_fractional=shift)
    actual, _ = pair.mapping(translated, alloy, [2, 4], spec)
    mapped_delta = np.asarray(translated["fractional"])[[2, 0]] + shift - alloy["fractional"]
    _, expected = find_mic(mapped_delta @ lattice, np.asarray(lattice), pbc=True)
    assert actual == pytest.approx(expected)
    geom = pair.mapping_analysis(
        translated, alloy, [3, 1], [1, 2], actual,
        dict(spec, mapping_analysis={"ambiguity_angstrom": 0.01, "neighbor_cutoff_angstrom": 2}),
        {"origin_c": .8, "axis_sign": 1}, clean_surface={"origin_c": .75, "axis_sign": 1},
    )
    for side in ("clean", "adsorbed"):
        assert [entry["surface_height_fraction"] for entry in geom["coordination"][side]] == pytest.approx([0.25, 0.25])
    with pytest.raises(ValueError, match="mapped_species_mismatch"):
        pair.mapping(translated, alloy, [2, 4], dict(spec, clean_to_adsorbed=[1, 3]))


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


def test_total_dos_pair_without_projection_or_energy_label(tmp_path):
    import csv
    import io
    from xml.etree import ElementTree as ET

    import numpy as np
    from scipy.integrate import quad

    args = paired_inputs(tmp_path)
    sample = args["dos_batch"]["samples"][0]
    args["dos_batch"].update(samples=[sample], window_ev=[-0.7, 0.8], near_fermi_ev=0.24)
    config = args["dataset"]
    config.pop("study")
    config.update(
        components=["locpot", "bader", "cohp"],
        cell_dos_normalization="per_area",
        dos_windows=[{"reference": "fermi", "window_ev": [-0.7, 0.8]}],
    )
    spec = config["files"]["1"]
    config["files"] = {"1": spec}
    energy = spec.pop("energy")
    spec["pair"].update(clean=energy["clean"], material_id=energy["material_id"])
    references = []
    for entry, x, y, count in (
        (spec["pair"]["clean"], [-1, -0.5, 0.2, 1], [1, 4, 1, 2], 1),
        (sample, [-1, -0.1, 0.3, 1], [2, 1, 2, 4], 2),
    ):
        path = tmp_path / entry["path"]
        root = ET.parse(path).getroot()
        params = root.find(".//parameters")
        params.find("i[@name='LORBIT']").text = "0"
        rwigs = ET.SubElement(params, "v", {"name": "RWIGS", "type": "float"})
        rwigs.text = " ".join(["-1"] * count)
        dos = root.find(".//dos")
        dos.remove(dos.find("partial"))
        total = dos.find("total/array/set/set")
        del total[:]
        for e, d in zip(x, y, strict=True):
            ET.SubElement(total, "r").text = f"{e} {d} 0"
        path.write_bytes(ET.tostring(root))
        entry["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        area = quad(np.interp, -0.7, 0.8, args=(x, y), points=x)[0]
        near = quad(np.interp, -0.24, 0.24, args=(x, y), points=x)[0]
        references.append((area / 16, near / 16))
    result = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    paired = result["paired_changes"]
    assert not paired["errors"], paired
    changes = paired["records"]["1"]["changes"]
    for i, metric in enumerate(("states", "near_fermi_states")):
        feature = changes[f"dos.cell.total.unpolarized.{metric}"]
        assert feature["unit"] == "states/angstrom^2"
        assert feature["delta"] == pytest.approx(references[1][i] - references[0][i])
    assert changes["pdos_window.1.cell.total.unpolarized.states"]["delta"] == pytest.approx(
        references[1][0] - references[0][0]
    )
    skipped = changes["dos.metal.s.unpolarized.states"]
    assert skipped["delta"] is None
    assert skipped["clean_reason"] == skipped["adsorbed_reason"] == "projection_missing"
    assert changes["pdos_window.1.metal.s.unpolarized.states"]["delta"] is None
    assert not result["dataset"]["csv"]
    rows = list(csv.DictReader(io.StringIO(paired["csv"])))
    row = next(r for r in rows if r["feature"] == "dos.cell.total.unpolarized.states")
    assert float(row["delta"]) == changes[row["feature"]]["delta"]
    assert all(None not in row for row in rows)


def test_compressed_pair_grid_provenance_and_local_recovery(tmp_path, monkeypatch):
    import csv
    import gzip
    import io
    import os

    from chem_compute_vasp import electronic_field

    args = paired_inputs(tmp_path)
    cfg = args["dataset"]
    cfg.pop("study")
    cfg.update(components=["bader", "chgdiff"], incremental=True, grid_profiles=True)
    args["dos_batch"]["persistent_cache"] = True
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    reduce_grid = electronic_field.reduce_grid
    reads = []

    def count_reads(streams, shape, *options, **kwargs):
        if kwargs.get("difference"):
            reads.append(shape)
        return reduce_grid(streams, shape, *options, **kwargs)

    monkeypatch.setattr(electronic_field, "reduce_grid", count_reads)
    files = []
    for key, entry in cfg["files"].items():
        clean = tmp_path / entry["pair"]["directory"]
        clean_xyz = f"clean\n1\n4 0 0\n0 4 0\n0 0 4\n{clean.name}\n1\nDirect\n0 0 0\n"
        plain = tmp_path / key / "CHGDIFF"
        path = plain.with_suffix(".gz")
        path.write_bytes(gzip.compress(plain.read_bytes(), mtime=0))
        plain.unlink()
        (clean / "CHGDIFF.gz").write_bytes(
            gzip.compress((clean_xyz + "\n1 1 2\n-2 2\n").encode(), mtime=0)
        )
        files.append(path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    cold = render(args)
    assert len(reads) == 2 * len(files)
    pair = cold["paired_changes"]["records"]["1"]
    feature = pair["changes"]["metal.chgdiff"]
    assert feature["delta"] == pytest.approx(1 / 64)
    assert (
        pair["adsorbed_hashes"]["CHGDIFF.gz"] == hashlib.sha256(files[0].read_bytes()).hexdigest()
    )
    observations = list(csv.DictReader(io.StringIO(cold["dataset"]["observations_csv"])))
    observed = next(
        r for r in observations if r["sample_id"] == "1" and r["feature"] == "metal.chgdiff"
    )
    assert observed["source_sha256"] == pair["adsorbed_hashes"]["CHGDIFF.gz"]
    cfg["neutrality_tolerance_e"] = 1e-6
    revised = render(args)["paired_changes"]
    assert revised["records"]["1"]["changes"]["metal.chgdiff"] == feature
    assert len(reads) == 2 * len(files)
    cfg["neutrality_tolerance_e"] = 0.01
    path = files[0]
    original = path.read_bytes()
    stat = path.stat()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    damaged = render(args)["paired_changes"]
    assert (
        damaged["records"]["1"]["changes"]["metal.chgdiff"]["reason"]
        == "compressed_grid_corrupt_or_truncated"
    )
    assert (
        damaged["records"]["1"]["changes"]["metal.bader_net"] == pair["changes"]["metal.bader_net"]
    )
    assert damaged["records"]["2"] == cold["paired_changes"]["records"]["2"]
    assert len(reads) == 2 * len(files) + 1
    path.write_bytes(original[:-8])
    truncated = render(args)["paired_changes"]
    assert (
        truncated["records"]["1"]["changes"]["metal.chgdiff"]["reason"]
        == "compressed_grid_corrupt_or_truncated"
    )
    path.write_bytes(original)
    assert render(args)["paired_changes"] == cold["paired_changes"]
    assert len(reads) == 2 * len(files) + 2


def test_spin_moment_volume_and_periodic_bond_pair(tmp_path):
    from xml.etree import ElementTree as ET

    from scipy.integrate import quad

    args = paired_inputs(tmp_path)
    sample = args["dos_batch"]["samples"][0]
    args["dos_batch"]["samples"] = [sample]
    config = args["dataset"]
    spec = config["files"][sample["id"]]
    config["files"] = {sample["id"]: spec}
    config.pop("study")
    config["components"] = ["locpot", "moments", "chgdiff", "cohp"]
    config.update(
        grid_profiles=True, dos_windows=[{"reference": "fermi", "window_ev": [-0.6, 0.4]}]
    )
    spec["pair"]["bond_label"] = "1"
    for side, folder, ref, moment, density in (
        ("ads", tmp_path / "1", sample, -1.5, 3),
        ("clean", tmp_path / "Fe", spec["energy"]["clean"], -2, 2),
    ):
        path = tmp_path / ref["path"]
        root = ET.parse(path).getroot()
        root.find(".//parameters/i[@name='ISPIN']").text = "2"
        for index, block in enumerate(root.findall(".//dos/partial/array/set/set"), 1):
            down = ET.fromstring(ET.tostring(block[0]))
            down.set("comment", "spin 2")
            for row in down:
                energy, _ = row.text.split()
                row.text = f"{energy} {density if index == 1 else 1}"
            block.append(down)
        totals = root.find(".//dos/total/array/set")
        down_total = ET.fromstring(ET.tostring(totals[0]))
        down_total.set("comment", "spin 2")
        totals.append(down_total)
        path.write_bytes(ET.tostring(root))
        ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        extra = side == "ads"
        atoms = "Fe H\n1 1\nDirect\n0 0 0\n.5 .5 .5\n" if extra else "Fe\n1\nDirect\n0 0 0\n"
        pos = "pair\n1\n4 0 0\n0 4 0\n0 0 4\n" + atoms
        number = 1 if extra else 2
        (folder / "CHGDIFF").write_text(pos + f"\n1 1 2\n{-number} {number}\n")
        coords = "0 0 0 0 0 0\n" + ("2 2 2 0 0 0\n" if extra else "")
        rows = f"1 0 0 0 {moment}\n" + ("2 0 0 0 0\n" if extra else "")
        (folder / "OUTCAR").write_text(
            "Iteration 1( 1)\n E-fermi : 0.00000\n"
            + "magnetization (x)\n # of ion s p d tot\n---\n"
            + rows
            + f"---\ntot 0 0 0 {moment}\nPOSITION TOTAL-FORCE\n---\n"
            + coords
            + "---\n"
        )
        (folder / "lobsterout").write_text("finished successfully\nTotal spilling: 1 %\nTotal spilling: 1 %\n")
        orbitals = ("3d_z^2", "4s") if extra else ("4s", "3d_z^2")
        (folder / "COHPCAR.lobster").write_text(
            "title\n3 2 2 -1 0 0\naverage\nNo.1:Fe1->Fe1(4.0)\n"
            f"No.1:Fe1[{orbitals[0]}]->Fe1[{orbitals[1]}](4.0)\n"
            f"-1 0 0 -{number} 0 -{number} 0 0 0 -{number} 0 -{number} 0\n"
            f"0 0 0 -{number} -{number} -{number} -{number} 0 0 -{number} -{number} -{number} -{number}\n"
        )
        translation = -1 if extra else 1
        (folder / "ICOHPLIST.lobster").write_text(
            "label atom1 atom2 distance translation value\n"
            f"1 Fe1 Fe1 4 {translation} 0 0 -{number} -{number}\n"
        )
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    report = render(args)["paired_changes"]
    assert "1" in report["records"], report
    record = report["records"]["1"]
    changes = record["changes"]
    assert changes["metal.moment"]["delta"] == 0.5
    assert changes["metal.chgdiff"]["delta"] == pytest.approx(1 / 64)
    assert changes["cohp_window.up"]["delta"] == pytest.approx(quad(lambda x: 1, -1, 0)[0])
    assert changes["cohp_window.down"]["delta"] == pytest.approx(changes["cohp_window.up"]["delta"])
    assert changes["cohp_window.up"]["orbital_pairs"] == ["4s-3dz2"]
    assert changes["pdos_window.1.metal.s.down.states"]["delta"] == pytest.approx(1)
    assert changes["pdos_window.1.metal.s.up.states"]["delta"] == pytest.approx(-1)
    spec["pair"]["projection_frames"] = {
        "clean": {"spin_axis": [0, 0, 1]},
        "adsorbed": {"spin_axis": [1, 0, 0]},
    }
    spin_rotated = render(args)["paired_changes"]["records"]["1"]["changes"]
    assert spin_rotated["pdos_window.1.metal.s.up.states"]["reason"] == "spin_axis_incompatible"
    assert spin_rotated["pdos_window.1.metal.s.sum.states"] == changes["pdos_window.1.metal.s.sum.states"]
    spec["pair"].pop("projection_frames")
    charge = tmp_path / "1" / "CHGDIFF"
    charge.write_text(charge.read_text().rsplit(" 1\n", 1)[0] + "\n")
    bad = render(args)["paired_changes"]["records"]["1"]["changes"]
    assert bad["metal.chgdiff"]["delta"] is None
    assert bad["metal.chgdiff"]["reason"] == "field_grid_truncated"
    assert bad["metal.moment"] == changes["metal.moment"]
    outcar = tmp_path / "1" / "OUTCAR"
    original = outcar.read_text()
    projection, force = original.split("POSITION", 1)
    table = projection[projection.index("magnetization"):]
    earlier = projection.replace("-1.5", "-0.5")
    for ambiguous in (
        earlier + "Iteration 1( 2)\n E-fermi : 0.00000\nPOSITION" + force,
        original + table.replace("-1.5", "-0.5"),
    ):
        outcar.write_text(ambiguous)
        uncertain = render(args)["paired_changes"]["records"]["1"]["changes"]
        assert uncertain["metal.moment"]["clean"] == -2
        assert uncertain["metal.moment"]["delta"] is None
        assert uncertain["metal.moment"]["reason"] == "complete_final_magnetization_frame_required"
        assert uncertain["pdos_window.1.metal.s.sum.states"] == changes["pdos_window.1.metal.s.sum.states"]
    outcar.write_text(earlier + original.replace("1( 1)", "1( 2)") + table)
    assert render(args)["paired_changes"]["records"]["1"]["changes"]["metal.moment"] == changes["metal.moment"]
    outcar.write_text(original.replace("-1.5", "1.5"))
    flipped = render(args)["paired_changes"]["records"]["1"]
    assert flipped["spin_alignment"] == "mapped_sign_reversal"
    assert (
        flipped["changes"]["pdos_window.1.metal.s.down.states"]["reason"]
        == "spin_channel_sign_alignment_unverified"
    )
    assert flipped["changes"]["metal.moment"]["delta"] == 3.5


def test_pair_training_and_explanation_through_mcp(tmp_path):
    import copy
    import csv
    import io
    import json
    from xml.etree import ElementTree as ET

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    args = paired_inputs(tmp_path)
    signal = "metal.bader_net"
    config = args["dataset"]
    vacuum_feature = "pdos_window.2.metal.s.unpolarized.states"
    config["components"].remove("bands")
    config.update(
        dos_windows=[
            {"reference": "fermi", "window_ev": [-0.5, 0.5]},
            {"reference": "vacuum_upper", "window_ev": [-5.8, -5.2]},
        ],
        paired_training={
            "features": [signal, "work_function.upper"],
            "seed": 18,
            "folds": 4,
            "leave_out_by": "material_id",
        },
        incremental=True,
        workers=3,
    )
    args["dos_batch"]["persistent_cache"] = True

    def set_potential(ref, tag):
        path = tmp_path / ref["path"]
        root = ET.parse(path).getroot()
        params = root.find(".//parameters")
        for item in list(params):
            if item.get("name") in {"LVTOT", "LVHAR"}:
                params.remove(item)
        if tag:
            ET.SubElement(params, "i", {"name": tag, "type": "logical"}).text = "T"
        path.write_bytes(ET.tostring(root))
        ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    for ref in args["dos_batch"]["samples"]:
        set_potential(ref, "LVHAR")
        set_potential(config["files"][ref["id"]]["energy"]["clean"], "LVHAR")
    for key, spec in config["files"].items():
        folder = tmp_path / spec["pair"]["directory"]
        symbol = spec["energy"]["material_id"]
        poscar = folder / "POSCAR"
        poscar.write_text(f"clean\n1\n4 0 0\n0 4 0\n0 0 4\n{symbol}\n1\nDirect\n0 0 0\n")
        spec["pair"]["structure"] = {
            "path": str(poscar.relative_to(tmp_path)),
            "sha256": hashlib.sha256(poscar.read_bytes()).hexdigest(),
        }
        basin = 7.5 - 0.03 * int(key) ** 2
        (tmp_path / key / "ACF.dat").write_text(
            f"1 0 0 0 {basin:.6f} 0 0\n2 2 2 2 {9 - basin:.6f} 0 0\nVACUUM CHARGE: 0\n"
        )
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    server = start_mcp_server("compute", env_overrides=env)
    request_id = 2

    def call(name, arguments):
        nonlocal request_id
        request_id += 1
        return call_mcp_tool(server, name, arguments, request_id)

    def run():
        return invoke("electronic-post", "sumo_band_dos_render", args)

    def invoke(route, tool, arguments):
        reply = call("chem_compute_call_tool", dict(server=route, tool=tool, arguments=arguments))
        assert reply["handler_executed"], repr(reply.get("error"))
        return reply["result"]

    def ml(request):
        return invoke(
            "ml-train",
            "ml_train_evaluate_predictions",
            dict(project_root=str(tmp_path), request=request),
        )

    try:
        initialize_mcp(server)
        assert call("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        schemas = call(
            "chem_compute_list_tools",
            {
                "selections": {
                    "electronic-post": ["sumo_band_dos_render"],
                    "ml-train": ["ml_train_evaluate_predictions"],
                },
                "detail": "full",
            },
        )
        assert schemas["tool_count"] == 2
        report = run()
        paired = report["paired_changes"]
        assert hashlib.sha256(paired["csv"].encode()).hexdigest() == paired["sha256"]
        lines = list(csv.DictReader(io.StringIO(paired["csv"])))
        assert json.loads(lines[0]["clean_hashes"])["ACF.dat"]
        windows = paired["records"]["1"]["changes"]
        assert windows["pdos_window.1.metal.s.unpolarized.states"]["delta"] == pytest.approx(-1)
        vacuum = windows["pdos_window.2.metal.s.unpolarized.states"]
        assert vacuum["zero_ev"] == [6, 5] and vacuum["delta"] == pytest.approx(-0.6)
        handoff = paired["training_handoff"]
        assert handoff["status"] == "ready", handoff
        request = handoff["regression"]
        trace = handoff["source_readback"]["1"]
        training_row = next(row for row in request["rows"] if row["sample_id"] == "1")
        assert trace["feature_source_sha256"] == training_row["source_sha256"]
        binding = json.dumps(trace["feature_source_basis"], sort_keys=True, allow_nan=False).encode()
        assert hashlib.sha256(binding).hexdigest() == training_row["source_sha256"]
        assert trace["feature_source_basis"]["ordered_features"] == [signal, "work_function.upper"]
        assert trace["holdout_group"] == {"field": "material_id", "value": training_row["material_id"]}
        assert len({entry["isolated"]["source_sha256"] for entry in handoff["source_readback"].values()}) == 1
        assert all(feature["source"] == "paired_electronic:" + handoff["recipe_sha256"] for feature in request["features"])
        assert trace["feature_sources"] == {signal: "bader", "work_function.upper": "locpot"}
        for role in ("clean", "adsorbed", "isolated"):
            reference = trace[role]
            assert hashlib.sha256((tmp_path / reference["path"]).read_bytes()).hexdigest() == reference["source_sha256"]
        for role in ("clean", "adsorbed"):
            companion = trace["companions"][role]
            (acf,) = companion["files"][trace["feature_sources"][signal]]
            assert hashlib.sha256((tmp_path / companion["directory"] / acf).read_bytes()).hexdigest() == companion["sha256"][acf]
        terms = trace["energy_terms_ev"]
        assert terms["adsorbed"] - terms["clean"] - terms["isolated"] == pytest.approx(training_row["label"])
        assert "energy_terms_ev" not in training_row
        config["paired_training"]["features"].reverse()
        reordered = run()["paired_changes"]["training_handoff"]
        assert reordered["status"] == "ready"
        assert reordered["source_readback"]["1"]["feature_source_sha256"] != trace["feature_source_sha256"]
        config["paired_training"]["features"].reverse()
        # Exercise the handoff guard even when upstream identity checks are modeled as passed.
        pair_module = load_mcp_module("servers.electronic_pairs")
        conflicting = copy.deepcopy(paired)
        conflicting["records"]["2"]["clean_sha256"] = conflicting["records"]["1"]["clean_sha256"]
        provenance = []
        labels = []
        for row in request["rows"]:
            key = row["sample_id"]
            bound = handoff["source_readback"][key]
            pair = conflicting["records"][key]
            labels.append(dict(row, source_sha256=pair["adsorbed_sha256"]))
            provenance.append({
                "sample_id": key,
                "reason": None,
                "clean": dict(bound["clean"], source_sha256=pair["clean_sha256"]),
                "isolated": bound["isolated"],
                "terms_ev": list(bound["energy_terms_ev"].values()),
            })
        cross_group = pair_module.training_handoff(
            conflicting,
            {"ml_handoff": {"labels": labels, "target": request["target"], "blockers": []}, "observations": provenance},
            config["paired_training"], config, args["dos_batch"],
        )
        assert "1:2:cross_group_slab_source_reused" in cross_group["blockers"]
        assert cross_group["regression"] is None
        fitted = ml(request)
        assert "receipt" in fitted, repr(fitted)
        receipt = fitted["receipt"]
        assert len({row["group"] for row in receipt["predictions"]}) == 4
        assert all(row["held_out"] == row["material_id"] for row in receipt["predictions"])
        candidates = [{k: row[k] for k in ("sample_id", "values")} for row in request["rows"]]
        restored = ml(
            dict(
                operation="predict_grouped_v1",
                artifact=receipt["artifact"],
                expected_sha256=receipt["artifact_sha256"],
                features=request["features"],
                candidates=candidates,
            )
        )
        assert restored["receipt"]["predictions"] == receipt["export_check"]
        explain = dict(
            operation="feature_explanation_v1",
            scope="out_of_fold",
            source_kind="synthetic",
            regression=request,
            regression_receipt=receipt,
            bootstrap_repeats=0,
            permutation_repeats=2,
            local_sample_ids=["1"],
        )
        explanation = ml(explain)
        assert "receipt" in explanation, repr(explanation)
        (local,) = explanation["receipt"]["local"]
        assert local["baseline"] + sum(local["contributions"].values()) == pytest.approx(
            local["prediction"]
        )
        altered = copy.deepcopy(request)
        altered["features"][0]["unit"] = "eV"
        assert "receipt" not in ml(dict(explain, regression=altered))
        candidate_root = tmp_path / "candidate"
        candidate_root.mkdir()
        candidate_args = paired_inputs(candidate_root)
        candidate_batch = candidate_args["dos_batch"]
        candidate_spec = candidate_args["dataset"]["files"]["1"]
        candidate_sample = candidate_batch["samples"][0]
        candidate_sample.update(id="unlabelled-candidate", task_id="unlabelled-candidate")
        candidate_spec["energy"]["material_id"] = "Pd"
        candidate_spec["adsorption"].update(parent_id="Pd", substrate_id="Pd")
        for ref in (candidate_sample, candidate_spec["energy"]["clean"]):
            path = candidate_root / ref["path"]
            updated = path.read_text().replace("Fe", "Pd").replace(
                "</parameters>", '<i name="LVHAR" type="logical">T</i></parameters>'
            )
            path.write_text(updated)
            ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for rel in ("1.pos", "1/LOCPOT", "Fe/LOCPOT"):
            path = candidate_root / rel
            path.write_text(path.read_text().replace("Fe", "Pd"))
        candidate_batch["samples"] = [candidate_sample]
        candidate_batch.update({k: args["dos_batch"][k] for k in ("selections", "window_ev", "near_fermi_ev")})
        candidate_settings = candidate_args["dataset"]
        candidate_settings.pop("study")
        candidate_settings.update(
            components=["bader", "locpot"],
            files={"unlabelled-candidate": candidate_spec},
        )
        candidate_report = invoke("electronic-post", "sumo_band_dos_render", candidate_args)["paired_changes"]
        candidate_changes = candidate_report["records"]["unlabelled-candidate"]["changes"]
        feature_names = handoff["recipe"]["request_order"]
        assert all(
            candidate_changes[name]["reason"] is None
            and candidate_changes[name]["unit"] == handoff["recipe"]["features"][name]["unit"]
            for name in feature_names
        )
        candidate = dict(
            explain,
            scope="training",
            replay_model=True,
            expected_artifact_sha256=receipt["artifact_sha256"],
            candidate_explanation={"candidates": [
                {
                    "sample_id": "unlabelled-candidate",
                    "values": [candidate_changes[name]["delta"] for name in feature_names],
                },
            ]},
        )
        evaluated = ml(candidate)
        assert "receipt" in evaluated, repr(evaluated)
        (case,) = evaluated["receipt"]["portable_replay"]["candidates"]["records"]
        assert case["sample_id"] == "unlabelled-candidate"
        assert case["baseline"] + sum(case["contributions"].values()) == pytest.approx(
            case["prediction"]
        )
        candidate["candidate_explanation"] = {"candidates": [candidates[0]]}
        assert "receipt" not in ml(candidate)

        config["paired_training"]["features"] = [signal, vacuum_feature]
        compatible = run()["paired_changes"]["training_handoff"]
        assert compatible["status"] == "ready", compatible
        refs = (args["dos_batch"]["samples"][0], config["files"]["1"]["energy"]["clean"])
        originals = [(ref["source_sha256"], (tmp_path / ref["path"]).read_bytes()) for ref in refs]
        for tag in ("LVTOT", None):
            for ref in refs:
                set_potential(ref, tag)
            changed = run()["paired_changes"]
            assert changed["records"]["1"]["changes"][vacuum_feature]["delta"] is not None
            rejected = changed["training_handoff"]
            assert rejected["regression"] is None
            unknown = any(
                "potential_definition_unverified" in reason for reason in rejected["blockers"]
            )
            assert unknown == (tag is None)
            if tag:
                assert any(
                    "paired_feature_convention_mismatch" in reason for reason in rejected["blockers"]
                )
        for ref, (digest, contents) in zip(refs, originals, strict=True):
            (tmp_path / ref["path"]).write_bytes(contents)
            ref["source_sha256"] = digest
        config["paired_training"]["features"] = [signal, "work_function.upper"]
        near_copy = tmp_path / "2" / "ACF.dat"
        original_acf = near_copy.read_bytes()
        near_copy.write_text(
            "1 0 0 0 7.470000001 0 0\n2 2 2 2 1.529999999 0 0\nVACUUM CHARGE: 0\n"
        )
        duplicate = run()["paired_changes"]["training_handoff"]
        assert "1:2:cross_group_near_duplicate_features" in duplicate["blockers"]
        assert duplicate["regression"] is None
        assert duplicate["source_readback"] == {}
        near_copy.write_bytes(original_acf)
        assert run()["paired_changes"] == paired
        config["paired_training"]["leave_out_by"] = "element"
        wrong_groups = run()["paired_changes"]["training_handoff"]
        assert "leave_element_out_requires_verified_metals_and_two_groups_per_element" in wrong_groups["blockers"]
        config["paired_training"]["leave_out_by"] = "material_id"
    finally:
        server.kill()
        server.wait()

    server = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(server)
        warm = run()
        assert warm["paired_changes"] == paired
        assert warm["dataset_summary"]["disk_hits"] > report["dataset_summary"]["disk_hits"]
        poscar = tmp_path / config["files"]["2"]["pair"]["structure"]["path"]
        original = poscar.read_bytes()
        poscar.write_bytes(original.replace(b"0 0 0\n", b"0 0 1\n"))
        bad = run()["paired_changes"]
        assert bad["errors"]["2"] == "clean_structure_evidence_mismatch"
        assert bad["training_handoff"]["regression"] is None
        assert bad["records"]["1"] == paired["records"]["1"]
        poscar.write_bytes(original)
        assert run()["paired_changes"] == paired
    finally:
        server.kill()
        server.wait()


def test_paired_leave_element_out_through_mcp(tmp_path):
    from copy import deepcopy

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from test_electronic_adsorption import xml

    args = paired_inputs(tmp_path)
    config = args["dataset"]
    config["components"] = ["occupied"]
    config["study"].update(metal_site="metal", near_degenerate_ev=0.2)
    signal = "dos.cell.total.unpolarized.states"
    config["paired_training"] = dict(features=[signal], folds=3, seed=11, leave_out_by="element")
    for n, template in enumerate(args["dos_batch"]["samples"][2:4], 5):
        key = str(n)
        spec = deepcopy(config["files"][template["id"]])
        metal = spec["energy"]["material_id"]
        sample = deepcopy(template)
        sample.update(id=key, task_id="task" + key, path=key + ".xml")
        sample["evidence"]["structure"]["path"] = key + ".pos"
        path = tmp_path / sample["path"]
        path.write_text(xml([metal, "H"], -12 - n, n).replace(
            "</dos>", '<partial><array><field>energy</field><field>s</field><set>'
            + '<set><set comment="spin 1"><r>-1 1</r><r>0 1</r><r>1 1</r></set></set>' * 2
            + '</set></array></partial></dos>'
        ))
        (tmp_path / (key + ".pos")).write_bytes((tmp_path / (template["id"] + ".pos")).read_bytes())
        spec["energy"].update(
            material_id=f"{metal}-{key}", configuration_id="top" + key, rotation_group="rot" + key,
        )
        spec["adsorption"].update(parent_id=f"{metal}-{key}", substrate_id=f"{metal}-{key}")
        clean = spec["energy"]["clean"]
        duplicate = tmp_path / clean["path"]
        clean.update(id=f"clean-{key}", path=f"clean-{key}.xml")
        (tmp_path / clean["path"]).write_bytes(duplicate.read_bytes())
        spec["pair"]["directory"] = "clean-" + key
        (tmp_path / spec["pair"]["directory"]).mkdir()
        args["dos_batch"]["samples"].append(sample)
        config["files"][key] = spec
    for sample, metal in zip(args["dos_batch"]["samples"], ("Fe", "Fe", "Ni", "Ni", "Pd", "Pd"), strict=True):
        key = sample["id"]
        spec = config["files"][key]
        adsorbate_position = f"{0.5 + int(key) * 0.01:.2f} .5 .5"
        original_metal = spec["energy"]["material_id"].split("-")[0]
        for ref in (sample, spec["energy"]["clean"]):
            path = tmp_path / ref["path"]
            content = path.read_text().replace(original_metal, metal).replace(
                "<modeling>", f"<modeling><!-- {key} -->"
            )
            if ref is sample:
                content = content.replace("<v>.5 .5 .5</v>", f"<v>{adsorbate_position}</v>")
            path.write_text(content)
            ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        ads_structure = tmp_path / sample["evidence"]["structure"]["path"]
        ads_structure.write_text(
            ads_structure.read_text().replace(original_metal, metal).replace(".5 .5 .5", adsorbate_position)
        )
        pos = tmp_path / spec["pair"]["directory"] / "POSCAR"
        pos.write_text(f"clean\n1\n4 0 0\n0 4 0\n0 0 4\n{metal}\n1\nDirect\n0 0 0\n")
        spec["pair"]["structure"] = {
            "path": str(pos.relative_to(tmp_path)), "sha256": hashlib.sha256(pos.read_bytes()).hexdigest()
        }
    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        assert "ml-train" in call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, 2
        )["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "selections": {
                "electronic-post": ["sumo_band_dos_render"],
                "ml-train": ["ml_train_evaluate_predictions"],
            }, "detail": "full",
        }, 3)
        assert schema["tool_count"] == 2
        reply = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        }, 4)
        assert reply["handler_executed"]
        handoff = reply["result"]["paired_changes"]["training_handoff"]
        assert handoff["status"] == "ready", handoff["blockers"]
        train = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "ml-train", "tool": "ml_train_evaluate_predictions", "arguments": {
                "project_root": str(tmp_path), "request": handoff["regression"],
            },
        }, 5)
        assert train["handler_executed"]
        assert "receipt" in train["result"], repr(train["result"])
        predictions = train["result"]["receipt"]["predictions"]
        assert [row["held_out"] for row in predictions].count("Fe") == 2
        assert [row["held_out"] for row in predictions].count("Ni") == 2
        assert [row["held_out"] for row in predictions].count("Pd") == 2
    finally:
        server.kill()
        server.wait()


def test_reconstructed_site_and_projected_shells_through_mcp(tmp_path):
    from xml.etree import ElementTree as ET

    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from scipy.integrate import quad
    from test_electronic_adsorption import xml

    args = paired_inputs(tmp_path)
    args["dataset"].pop("study")
    args["dataset"].update(
        skill_example(
            "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="paired_descriptors"
        )["dataset"]
    )
    config = args["dataset"]
    config["components"] = ["occupied"]
    config["dos_windows"].append({"reference": "fermi", "window_ev": [-2, 0.8]})
    spec = config["files"]["1"]
    config["files"] = {"1": spec}
    spec["adsorption"]["atoms"] = [3]
    spec["pair"].update(
        clean_to_adsorbed=[1, 2], max_shift_angstrom=1.05,
        mapping_analysis={"ambiguity_angstrom": 0.01, "neighbor_cutoff_angstrom": 2.5},
    )
    args["dos_batch"]["samples"] = [sample := args["dos_batch"]["samples"][0]]
    sample.pop("evidence")
    selections = [
        {"site": "cell", "orbital": "total"},
        {"site": "metal", "orbital": "p", "atoms": [1]},
        {"site": "metal", "orbital": "d", "atoms": [1]},
    ]
    args["dos_batch"]["selections"] = selections
    sources = (
        (spec["energy"]["clean"], ["Fe", "Fe"], [0, 0.5], 1.0, [-1, -0.3, 0.1, 1], [2, 3, 4, 2]),
        (sample, ["Fe", "Fe", "H"], [0.25, 0.75], 2.0, [-1, -0.2, 0.4, 1], [1, 5, 2, 3]),
    )
    for ref, symbols, coords, fermi, x, y in sources:
        root = ET.fromstring(xml(symbols, -10, 1))
        positions = [f"{c} 0 0" for c in coords] + (["0.25 0 0.25"] if len(symbols) == 3 else [])
        for array in root.findall(".//varray[@name='positions']"):
            for element, position in zip(array, positions, strict=True):
                element.text = position
        dos = root.find(".//dos")
        dos.find("i[@name='efermi']").text = str(fermi)
        total = dos.find("total/array/set/set")
        del total[:]
        partial = ET.SubElement(ET.SubElement(dos, "partial"), "array")
        for orbital in ("energy", "s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2"):
            ET.SubElement(partial, "field").text = orbital
        projected = ET.SubElement(partial, "set")
        for energy in x:
            ET.SubElement(total, "r").text = f"{energy + fermi} 1 0"
        for _ in symbols:
            spin = ET.SubElement(ET.SubElement(projected, "set"), "set", {"comment": "spin 1"})
            for energy, density in zip(x, y, strict=True):
                ET.SubElement(spin, "r").text = f"{energy + fermi} " + " ".join([str(density)] * 9)
        path = tmp_path / ref["path"]
        path.write_bytes(ET.tostring(root))
        ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        routes = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)
        assert "electronic-post" in routes["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        assert "mapping_analysis" in str(schema["tools"][0]["inputSchema"])

        def read(request_id):
            replay = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, request_id)
            assert replay["handler_executed"], replay.get("error")
            result = replay["result"]
            pairs = result["paired_changes"]
            assert not pairs["errors"], pairs["errors"]
            return pairs["records"]["1"], result

        record, _ = read(4)
        assert record["mapping_analysis"]["alternatives_by_clean_atom"] == {"1": [1, 2], "2": [1, 2]}
        assert record["changes"]["pdos_window.1.metal.p.unpolarized.states"]["reason"] == "ambiguous_site_membership"
        assert record["changes"]["pdos_window.1.cell.total.unpolarized.states"]["delta"] == pytest.approx(0)
        for selection in selections[1:]:
            selection["atoms"] = [1, 2]
        record, result = read(5)
        assert record["mapping_analysis"]["site_membership_invariant"]
        shell = record["mapping_analysis"]["coordination"]["adsorbed"][0]
        assert shell["element"] == "Fe" and shell["neighbor_counts"]["H"] == 1
        changes = record["changes"]
        for orbital, degeneracy in (("p", 3), ("d", 5)):
            moments = []
            for _, _, _, _, x, y in sources:
                def integral(lo, hi, exponent, x=x, y=y):
                    return quad(
                        lambda energy: energy**exponent * np.interp(energy, x, y),
                        lo, hi, points=x,
                    )[0]
                area, first, second = (integral(-0.5, 0.5, k) for k in range(3))
                moments.append([
                    2 * degeneracy * area, first / area,
                    (second / area - (first / area)**2)**0.5,
                    2 * degeneracy * integral(-0.5, 0, 0),
                    2 * degeneracy * integral(-0.25, 0.25, 0),
                ])
            for feature, delta in zip(
                ("states", "center_ev", "width_ev", "occupied_states", "near_fermi_states"),
                np.subtract(*moments[::-1]), strict=True,
            ):
                assert changes[f"pdos_window.1.metal.{orbital}.unpolarized.{feature}"]["delta"] == pytest.approx(delta)
            assert changes[f"pdos_window.2.metal.{orbital}.unpolarized.states"]["reason"] == "window_outside_grid"
        diagnostics = result["survey"]["records"]["1"]["moments"]
        projected = next(item for item in diagnostics if item["orbital"] == "d" and item["states"] is not None)
        assert projected["grid_sensitivity"]["points"] == 4
        assert projected["grid_sensitivity"]["full_minus_coarse"][0] != 0
        spec["pair"]["clean_to_adsorbed"] = [2, 1]
        reassigned, _ = read(6)
        assert reassigned["mapping_analysis"]["site_membership_invariant"]
        assert reassigned["changes"] == changes
        selections.append({"site": "metal", "orbital": "px", "atoms": [1, 2]})
        spec["pair"]["projection_frames"] = {
            "clean": {"orbital_axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
            "adsorbed": {"orbital_axes": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]},
        }
        rotated, _ = read(7)
        assert rotated["projection_frame_status"]["orbital_axes"] == "mismatch"
        assert rotated["changes"]["pdos_window.1.metal.px.unpolarized.states"]["reason"] == "orbital_frame_rotated"
        assert rotated["changes"]["pdos_window.1.metal.p.unpolarized.states"] == changes["pdos_window.1.metal.p.unpolarized.states"]
        # Omitting optional neighbor analysis does not resolve a competing
        # full same-element assignment. Keep the declared comparison visible.
        del spec["pair"]["mapping_analysis"]
        for selection in selections[1:]:
            selection["atoms"] = [1]
        conditional, _ = read(8)
        assert conditional["clean_to_adsorbed"] == [2, 1]
        assert not conditional["mapping_analysis"]["site_membership_invariant"]
        assert "coordination" not in conditional["mapping_analysis"]
        name = "pdos_window.1.metal.p.unpolarized.states"
        value = conditional["changes"][name]
        assert value["declared_mapping_delta"] == pytest.approx(value["adsorbed"] - value["clean"])
        assert value["reason"] == "ambiguous_site_membership" and value["delta"] is None
        assert name not in conditional["available_features"]
        assert conditional["changes"]["pdos_window.1.cell.total.unpolarized.states"]["delta"] == pytest.approx(0)
    finally:
        server.kill()
        server.wait()


def test_pair_group_skill_example_stdio(tmp_path):
    import csv
    import io
    import json
    from xml.etree import ElementTree as ET

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = paired_inputs(tmp_path)
    config = args["dataset"]
    config.pop("study")
    config["components"] = ["locpot", "bader"]
    example = skill_example(
        "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="paired_descriptors"
    )
    args["parse_only"] = example["parse_only"]
    config.update(example["dataset"])
    config["dos_windows"].append({"reference": "vacuum_upper", "window_ev": [-5.8, -5.2]})
    # Sample 3 retains its upper plateau when only the lower one is nonflat.
    potential = tmp_path / "3" / "LOCPOT"
    original_potential = potential.read_text()
    potential.write_text(original_potential.replace("5 5 4 4 4", "5 5 4 4.5 4"))
    # Both sides of sample 4 have different VASP definitions for the same file name.
    for ref, tag in (
        (args["dos_batch"]["samples"][3], "LVTOT"),
        (config["files"]["4"]["energy"]["clean"], "LVHAR"),
    ):
        path = tmp_path / ref["path"]
        root = ET.parse(path).getroot()
        ET.SubElement(root.find(".//parameters"), "i", {"name": tag, "type": "logical"}).text = "T"
        path.write_bytes(ET.tostring(root))
        ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        assert (
            "electronic-post"
            in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        )
        schemas = call_mcp_tool(
            server,
            "chem_compute_list_tools",
            {
                "server": "electronic-post",
                "tool": "sumo_band_dos_render",
                "detail": "full",
            },
            3,
        )
        assert (
            schemas["tools"][0]["inputSchema"]["properties"]["dataset"]["properties"][
                "paired_groups"
            ]["type"]
            == "boolean"
        )

        def run(request_id):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "electronic-post",
                    "tool": "sumo_band_dos_render",
                    "arguments": args,
                },
                request_id,
            )
            assert response["handler_executed"], repr(response.get("error"))
            return response["result"]

        full = run(4)
        pairs = full["paired_changes"]
        assert not pairs["errors"], pairs["errors"]
        groups = pairs["groups"]
        assert groups[0]["samples"][:2] == ["1", "2"]
        vacuum = "pdos_window.2.metal.s.unpolarized.states"
        sample3 = pairs["records"]["3"]["changes"]
        assert sample3["work_function.lower"]["reason"] == "nonflat_vacuum_window"
        assert sample3["work_function.upper"]["delta"] == pytest.approx(-1)
        assert sample3[vacuum]["delta"] == pytest.approx(-0.6)
        assert pairs["columns"][vacuum]["family"] == "density_of_states"
        assert pairs["columns"][vacuum]["unavailable"]["4"] == "pair_potential_definition_mismatch"
        occ = pairs["records"]["1"]["changes"]["pdos_window.2.metal.s.unpolarized.occupied_states"]
        assert occ["integration_windows_ev"][0] is None
        assert occ["integration_windows_ev"][1] == pytest.approx([-5.8, -5.2])
        assert occ["delta"] == pytest.approx(0.6)
        assert (
            pairs["records"]["4"]["changes"][vacuum]["reason"]
            == "pair_potential_definition_mismatch"
        )
        assert pairs["records"]["4"]["changes"]["work_function.upper"]["delta"] is None
        assert (
            pairs["records"]["4"]["changes"]["dos.cell.total.unpolarized.states"]["delta"]
            is not None
        )
        assert "training_handoff" not in pairs
        for group in groups:
            features = [f["name"] for f in group["recipe"]["features"]]
            assert hashlib.sha256(group["csv"].encode()).hexdigest() == group["sha256"]
            for row in csv.DictReader(io.StringIO(group["csv"])):
                record = pairs["records"][row["sample_id"]]
                assert row["clean_sha256"] == record["clean_sha256"]
                assert [float(row[name]) for name in features] == [
                    record["changes"][name]["delta"] for name in features
                ]
        loose = tmp_path / "2" / "ACF.dat"
        original = loose.read_bytes()
        loose.write_bytes(b"invalid output\n")
        failed = run(5)["paired_changes"]
        assert failed["records"]["1"] == pairs["records"]["1"]
        assert failed["records"]["2"]["changes"]["metal.bader_net"]["delta"] is None
        assert failed["groups"][0]["samples"] != groups[0]["samples"]
        loose.write_bytes(original)
        assert run(6)["paired_changes"] == pairs
        config["detail"] = False
        summary = run(7)
        assert "paired_changes" not in summary
        assert (
            summary["dataset_summary"]["pairs"]["groups"][0]["recipe_sha256"]
            == groups[0]["recipe_sha256"]
        )
        observation = skill_example(
            "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="observation_page"
        )
        config.update(observation["dataset"])
        clean_path = tmp_path / config["files"]["2"]["energy"]["clean"]["path"]
        original_clean = clean_path.read_bytes()
        clean_path.unlink()
        failed = run(70)["dataset_summary"]["pairs"]
        assert failed["recovery"]["2"]["clean_xml_path"] == clean_path.name
        assert failed["recovery"]["2"]["adsorbed_xml_path"] == "2.xml"
        clean_path.write_bytes(original_clean)
        restored = run(71)["dataset_summary"]["pairs"]
        assert "recovery" not in restored
        assert restored["groups"][0]["features"] == [
            item["name"] for item in groups[0]["recipe"]["features"]
        ]
        config.pop("observation_page")
        # Identical feature availability does not merge different cutoffs.
        for ref in (
            args["dos_batch"]["samples"][1],
            config["files"]["2"]["energy"]["clean"],
        ):
            path = tmp_path / ref["path"]
            root = ET.parse(path).getroot()
            root.find(".//parameters/i[@name='ENMAX']").text = "500"
            path.write_bytes(ET.tostring(root))
            ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        config["detail"] = True
        changed = run(8)["paired_changes"]
        by_sample = {sample: group for group in changed["groups"] for sample in group["samples"]}
        assert by_sample["2"]["recipe"]["features"] == by_sample["1"]["recipe"]["features"]
        assert by_sample["2"]["recipe_sha256"] != by_sample["1"]["recipe_sha256"]
        assert by_sample["2"]["samples"] == ["2"]

        config["windows"]["lower"] = [0, 0.05]
        narrower = run(9)["paired_changes"]["records"]["1"]["changes"]
        assert narrower["work_function.lower"]["reason"] == "insufficient_vacuum_planes"
        assert narrower["work_function.upper"]["delta"] == pytest.approx(-1)
        config["windows"]["lower"] = [0, 0.2]
        config["local_potential"] = True
        for ref in (
            args["dos_batch"]["samples"][0],
            config["files"]["1"]["energy"]["clean"],
        ):
            path = tmp_path / ref["path"]
            root = ET.parse(path).getroot()
            params = root.find(".//parameters")
            ET.SubElement(params, "i", {"name": "LDIPOL", "type": "logical"}).text = "T"
            ET.SubElement(params, "i", {"name": "IDIPOL", "type": "int"}).text = "3"
            path.write_bytes(ET.tostring(root))
            ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        dipole = run(10)
        site_potential = dipole["paired_changes"]["records"]["1"]["changes"]["metal.potential_minus_ef"]
        assert site_potential["delta"] == pytest.approx(0)
        assert dipole["dataset"]["sources"]["1"]["platforms"]["upper"]["dipole_correction"]["IDIPOL"] == 3
        from gzip import compress

        config.update(skill_example(
            "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="charge_dipole"
        )["dataset"])
        raw_outputs = []
        for folder, structure, amplitude in (
            ("Fe", "check\n1\n4 0 0\n0 4 0\n0 0 4\nFe\n1\nDirect\n0 0 0\n", 2),
            ("1", (tmp_path / "1.pos").read_text(), 4),
        ):
            path = tmp_path / folder / "CHGDIFF"
            path.unlink(missing_ok=True)
            path = path.with_suffix(".gz")
            payload = compress(
                (structure + f"\n1 1 8\n0 {-amplitude} 0 {amplitude} 0 0 0 0\n").encode()
            )
            path.write_bytes(payload)
            raw_outputs.append((path, payload))
        dipole_name = "charge_difference.dipole_normal"
        charge = run(11)
        delta = charge["paired_changes"]["records"]["1"]["changes"][dipole_name]
        assert delta["unit"] == "e*angstrom"
        assert (delta["clean"], delta["adsorbed"], delta["delta"]) == pytest.approx((-0.25, -0.5, -0.25))
        q = charge["dataset"]["sources"]["1"]["chgdiff"]
        assert q["accumulation_e"] == pytest.approx(0.5)
        assert q["depletion_e"] == pytest.approx(-0.5)
        assert q["dipole"]["normal"] == [0, 0, 1]
        charges = charge["paired_changes"]["records"]["1"]["changes"]
        assert charges["charge_difference.charge.lower"]["delta"] == pytest.approx(0.25)
        assert charges["charge_difference.charge.upper"]["delta"] == pytest.approx(-0.25)
        assert sum(charges[f"{dipole_name}.{side}"]["delta"] for side in ("lower", "upper")) == pytest.approx(delta["delta"])
        broken, payload = raw_outputs[1]
        broken.write_bytes(payload[:-3])
        unavailable = run(12)["paired_changes"]["records"]["1"]["changes"][dipole_name]
        assert unavailable["reason"] == "compressed_grid_corrupt_or_truncated"
        broken.write_bytes(payload)
        assert run(13)["paired_changes"] == charge["paired_changes"]
        config["surface"]["axis_sign"] = -1
        reversed_normal = run(14)["paired_changes"]["records"]["1"]["changes"][dipole_name]
        assert reversed_normal["delta"] == pytest.approx(0.25)
        config["files"]["1"]["pair"]["clean_surface"] = dict(config["surface"], axis_sign=1)
        reversed_one = run(15)["paired_changes"]["records"]["1"]["changes"]
        assert reversed_one[dipole_name]["reason"] == "pair_surface_normal_mismatch"
        assert reversed_one["pdos_window.1.metal.s.unpolarized.states"]["delta"] is not None
        config["files"]["1"]["pair"].pop("clean_surface")
        broken.write_bytes(compress((tmp_path / "1.pos").read_bytes() + b"\n1 1 8\n0 0 0 4 0 0 0 0\n"))
        charged = run(16)["paired_changes"]["records"]["1"]["changes"]
        assert charged[dipole_name]["reason"] == "dipole_requires_neutral_charge_difference"
        broken.write_bytes(payload)
        assert run(17)["paired_changes"]["records"]["1"]["changes"] == run(14)["paired_changes"]["records"]["1"]["changes"]
        config["files"]["1"]["pair"]["clean_surface"] = dict(config["surface"], origin_c=0.76)
        different_cut = run(171)["paired_changes"]["records"]["1"]["changes"]
        assert different_cut["charge_difference.charge.upper"]["reason"] == "pair_side_charge_origin_mismatch"
        assert different_cut[dipole_name]["delta"] is not None
        config["files"]["1"]["pair"].pop("clean_surface")
        config["components"] = ["cohp"]
        config.pop("charge_dipole")
        for folder, amplitudes, translations in (
            ("Fe", (-1, -3), ("1 0 0", "0 1 0")),
            ("1", (-4, -2), ("0 -1 0", "-1 0 0")),
        ):
            directory = tmp_path / folder
            a, b = amplitudes
            (directory / "lobsterout").write_text("LOBSTER finished\nTotal spilling: 1 %\n")
            (directory / "COHPCAR.lobster").write_text(
                "title\n3 1 2 -1 0 0\naverage\nNo.1:Fe1->Fe1(4.0)\nNo.2:Fe1->Fe1(4.0)\n"
                f"-1 0 0 {a} 0 {b} 0\n0 0 0 {a} {a} {b} {b}\n"
            )
            (directory / "ICOHPLIST.lobster").write_text(
                "label atom1 atom2 distance translation value\n"
                f"1 Fe1 Fe1 4 {translations[0]} {a}\n2 Fe1 Fe1 4 {translations[1]} {b}\n"
            )
        for spec in (config["files"]["1"], config["files"]["1"]["pair"]):
            spec.pop("bond_label", None)
            spec["bond_labels"] = ["2", "1"]
        exported = run(18)
        result = exported["paired_changes"]
        name = "bond_set.icohp.unpolarized.mean"
        bond_change = result["records"]["1"]["changes"][name]
        assert (bond_change["clean"], bond_change["adsorbed"], bond_change["delta"]) == (-2, -3, -1)
        assert bond_change["member_count"] == 2
        observations = csv.DictReader(io.StringIO(exported["dataset"]["observations_csv"]))
        row = next(r for r in observations if r["sample_id"] == "1" and r["feature"] == name)
        assert row["spin"] == "unpolarized"
        assert json.loads(row["atom_indices_1based"]) == [1]
        assert json.loads(row["translation"]) == [[0, -1, 0], [-1, 0, 0]]
        listed = tmp_path / "1" / "ICOHPLIST.lobster"
        expected = listed.read_text()
        listed.write_text(expected.replace(" -4\n", " 4\n"))
        wrong_sign = run(19)["paired_changes"]
        assert wrong_sign["columns"][name]["unavailable"]["1"] == "bond_set_incomplete:1=integral_mismatch:unpolarized"
        assert wrong_sign["records"]["1"]["changes"]["bond_set.cohp_window.unpolarized.mean"]["delta"] == pytest.approx(-1)
        listed.write_text(expected)
        assert run(20)["paired_changes"] == result
        config["components"] = ["bader", "ddec"]
        clean_poscar = tmp_path / "Fe" / "POSCAR"
        clean_poscar.write_text("Fe\n1\n4 0 0\n0 4 0\n0 0 4\nFe\n1\nDirect\n0 0 0\n")
        config["files"]["1"]["pair"]["structure"] = {
            "path": "Fe/POSCAR", "sha256": hashlib.sha256(clean_poscar.read_bytes()).hexdigest(),
        }
        full = run(21)["paired_changes"]
        ads = args["dos_batch"]["samples"][0]
        original_xml = (tmp_path / ads["path"]).read_bytes()
        root = ET.fromstring(original_xml)
        dos = root.find(".//dos")
        dos.remove(dos.find("partial"))
        no_partial = ET.tostring(root)
        (tmp_path / ads["path"]).write_bytes(no_partial)
        ads["source_sha256"] = hashlib.sha256(no_partial).hexdigest()
        output = run(22)
        assert output["source_checks"]["1"]["structure"]["status"] == "matched"
        record = output["paired_changes"]["records"]["1"]
        assert record["clean_structure_status"] == "matched"
        changes = record["changes"]
        assert changes["dos.metal.s.unpolarized.states"]["reason"] == "projection_missing"
        for name in ("metal.bader_net", "metal.ddec_net"):
            assert changes[name]["delta"] == full["records"]["1"]["changes"][name]["delta"]
            assert changes[name]["delta"] is not None
        observed = next(r for r in csv.DictReader(io.StringIO(output["dataset"]["observations_csv"])) if r["sample_id"] == "1" and r["feature"] == "metal.bader_net")
        assert json.loads(observed["atom_indices_1based"]) == [1]
        (tmp_path / ads["path"]).write_bytes(original_xml)
        ads["source_sha256"] = hashlib.sha256(original_xml).hexdigest()
        assert run(23)["paired_changes"] == full
        config["components"] = []
        pair_entry = config["files"]["1"]["pair"]
        origin_example = skill_example(
            "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="pair_shifted_origin",
        )
        revised_xml = original_xml.replace(b"<v>0 0 0</v><v>.5 .5 .5</v>", b"<v>.25 0 0</v><v>.75 .5 .5</v>")
        assert revised_xml != original_xml
        (tmp_path / ads["path"]).write_bytes(revised_xml)
        ads["source_sha256"] = hashlib.sha256(revised_xml).hexdigest()
        ads_poscar = tmp_path / ads["evidence"]["structure"]["path"]
        shifted = ads_poscar.read_bytes().replace(b"0 0 0\n.5 .5 .5", b".25 0 0\n.75 .5 .5")
        ads_poscar.write_bytes(shifted)
        ads["evidence"]["structure"]["sha256"] = hashlib.sha256(shifted).hexdigest()
        assert run(24)["paired_changes"]["errors"]["1"] == "mapped_displacement_exceeded"
        origin_sample = origin_example["dataset"]["files"]["1"]
        config["files"]["1"]["directory"] = str(tmp_path / "1")
        pair_entry.update(
            dict(origin_sample["pair"], directory=pair_entry["directory"], site=pair_entry["site"])
        )
        registered = run(25)["paired_changes"]["records"]["1"]
        assert registered["adsorbed_origin_shift_fractional"] == [-0.25, 0, 0]
        assert registered["shifts_angstrom"] == [0]
        assert registered["changes"]["dos.metal.s.unpolarized.states"]["delta"] == full["records"]["1"]["changes"]["dos.metal.s.unpolarized.states"]["delta"]
    finally:
        server.kill()
        server.wait()


def test_site_pair_uses_each_dos_frame_and_checks_declared_structure(tmp_path):
    from copy import deepcopy
    from xml.etree import ElementTree as ET

    args = paired_inputs(tmp_path)
    config = args["dataset"]
    config.pop("study")
    config.update(components=["occupied"], dos_windows=[dict(reference="fermi", window_ev=[-1, 0])])
    samples = args["dos_batch"]["samples"]
    for item, role in zip(samples, ["clean", "adsorbed", "stale", "missing"], strict=True):
        spec = config["files"][item["id"]]
        energy = spec.pop("energy")
        spec["pair"].update(clean=energy["clean"], material_id=energy["material_id"])
        source = energy["clean"] if role == "clean" else item
        path = tmp_path / source["path"]
        root = ET.parse(path).getroot()
        calculation = root.find("calculation")
        if role == "missing":
            item.pop("evidence")
            calculation.remove(calculation.find("structure"))
        elif role == "stale":
            calculation.find("structure/varray/v").text = ".2 0 0"
        else:
            tail = deepcopy(calculation)
            tail.remove(tail.find("dos"))
            root.insert(list(root).index(calculation) + 1, tail)
            tail.find("structure/varray/v").text = ".2 0 0"
            root.find("structure[@name='finalpos']/varray/v").text = ".2 0 0"
        path.write_bytes(ET.tostring(root))
        source["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    result = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert len(result["sources"]) == 4
    pairs = result["paired_changes"]
    assert pairs["errors"] == {
        "3": "adsorbed_structure_evidence_mismatch",
        "4": "adsorbed_dos_structure_unavailable",
    }
    for key, role in (("1", "clean"), ("2", "adsorbed")):
        record = pairs["records"][key]
        assert record["dos_calculations_1based"] == {"clean": 1, "adsorbed": 1}
        assert record["dos_frame_issues"] == {role: "dos_not_final_calculation"}
        assert record["changes"]["pdos_window.1.metal.s.unpolarized.states"]["delta"] == -1
