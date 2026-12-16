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
        (folder / "lobsterout").write_text("finished successfully\nTotal spilling: 1 %\n")
        (folder / "COHPCAR.lobster").write_text(
            "title\n2 2 2 -1 0 0\naverage\nNo.1:Fe1->Fe1(4.0)\n"
            f"-1 0 0 -{number} 0 0 0 -{number} 0\n"
            f"0 0 0 -{number} -{number} 0 0 -{number} -{number}\n"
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
    assert changes["pdos_window.1.metal.s.down.states"]["delta"] == pytest.approx(1)
    assert changes["pdos_window.1.metal.s.up.states"]["delta"] == pytest.approx(-1)
    charge = tmp_path / "1" / "CHGDIFF"
    charge.write_text(charge.read_text().rsplit(" 1\n", 1)[0] + "\n")
    bad = render(args)["paired_changes"]["records"]["1"]["changes"]
    assert bad["metal.chgdiff"]["delta"] is None
    assert bad["metal.chgdiff"]["reason"] == "field_grid_truncated"
    assert bad["metal.moment"] == changes["metal.moment"]
    outcar = tmp_path / "1" / "OUTCAR"
    outcar.write_text(outcar.read_text().replace("-1.5", "1.5"))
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

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    args = paired_inputs(tmp_path)
    signal = "metal.bader_net"
    config = args["dataset"]
    config["components"].remove("bands")
    config.update(
        dos_windows=[
            {"reference": "fermi", "window_ev": [-0.5, 0.5]},
            {"reference": "vacuum_upper", "window_ev": [-5.8, -5.2]},
        ],
        paired_training={"features": [signal, "work_function.upper"], "seed": 18, "folds": 2},
        incremental=True,
        workers=3,
    )
    args["dos_batch"]["persistent_cache"] = True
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
        fitted = ml(request)
        assert "receipt" in fitted, repr(fitted)
        receipt = fitted["receipt"]
        assert len({row["group"] for row in receipt["predictions"]}) == 4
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
