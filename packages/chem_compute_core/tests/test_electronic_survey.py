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


def test_streamed_voxels_cross_blocks_and_reject_truncation(tmp_path):
    import numpy as np
    from chem_compute_vasp.electronic_field import read_grid_header, reduce_grid
    from pymatgen.core import Structure
    from pymatgen.io.vasp.outputs import Chgcar
    from scipy.ndimage import map_coordinates

    shape = (43, 39, 45)
    coords = [[0.99, -0.15, 0.21], [0.13, 0.28, 1.03]]
    structure = Structure([[4, 0, 0], [0.5, 6, 0], [0.2, 0.3, 7]], ["Fe", "H"], coords)
    reference = np.sin(np.arange(np.prod(shape)).reshape(shape) * 0.013)
    fragment = np.full(shape, 2.0)
    parent_path, part_path = tmp_path / "CHGCAR", tmp_path / "part"
    for path, data in ((parent_path, reference + fragment), (part_path, fragment)):
        Chgcar(structure, {"total": data}).write_file(path)
    with parent_path.open("rb") as parent, part_path.open("rb") as part:
        assert read_grid_header(parent)[1] == read_grid_header(part)[1] == shape
        result = reduce_grid([parent, part], shape, coords, difference=True)
    assert result["profile"] == pytest.approx(reference.mean(axis=(0, 1)), abs=1e-9)
    assert result["sites"] == pytest.approx(
        map_coordinates(reference, (np.array(coords) * shape).T, order=1, mode="grid-wrap"),
        abs=1e-9,
    )
    assert result["accumulation"] == pytest.approx(np.maximum(reference, 0).mean())
    assert result["depletion"] == pytest.approx(np.minimum(reference, 0).mean())
    with parent_path.open("rb") as parent, part_path.open("rb") as part:
        read_grid_header(parent)
        read_grid_header(part)
        selected = reduce_grid([parent, part], shape, [coords[1]], difference=True, planar=False)
    assert selected["profile"] is None
    assert selected["sites"] == pytest.approx(result["sites"][1:])
    assert selected["difference_integral"] == pytest.approx(reference.mean(), abs=1e-9)
    part_path.write_bytes(part_path.read_bytes()[:-140])
    with part_path.open("rb") as part:
        read_grid_header(part)
        with pytest.raises(ValueError, match="truncated"):
            reduce_grid([part], shape)


def static_inputs(root):
    import hashlib
    import json

    args = density_inputs(root)
    args["dataset"].update(require_static_evidence=True, grid_policy="exact", grid_profiles=True)
    args["dataset"]["components"].append("ddec")
    for sample in args["dos_batch"]["samples"]:
        key = sample["id"]
        spec = args["dataset"]["files"][key]
        metal = spec["energy"]["material_id"]
        directory = root / key
        source = root / sample["path"]
        source.write_text(
            source.read_text().replace(
                "</parameters>",
                '<i type="logical" name="LAECHG">T</i><i type="logical" name="LVHAR">T</i></parameters>',
            )
        )
        parent_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        sample["source_sha256"] = parent_sha
        slab = directory / "slab"
        slab.write_text(slab.read_text().replace("1 1 1\n8\n", "2 2 2\n8 8 8 8 8 8 8 8\n"))
        for filename, value in (("AECCAR0", 16), ("AECCAR2", 9)):
            (directory / filename).write_text(
                (root / (key + ".pos")).read_text() + "\n2 2 2\n" + f"{value} " * 8 + "\n"
            )
        (directory / "DDEC6_even_tempered_net_atomic_charges.xyz").write_text(
            f"2\nfixture\n{metal} 0 0 0 0.5\nH 2 2 2 -0.5\n"
        )
        basin = 7.4 + 0.03 * int(key) ** 2
        (directory / "ACF.dat").write_text(
            f"1 0 0 0 {basin:.6f} 0 0\n2 2 2 2 {9 - basin:.6f} 0 0\nVACUUM CHARGE: 0\n"
        )
        receipts = {}
        raw_names = {"CHGCAR", "AECCAR0", "AECCAR2", "LOCPOT", "vasprun.xml"}
        for name in (
            *raw_names,
            "ACF.dat",
            "DDEC6_even_tempered_net_atomic_charges.xyz",
            "COHPCAR.lobster",
            "ICOHPLIST.lobster",
            "COOPCAR.lobster",
            "ICOOPLIST.lobster",
            "lobsterout",
            "slab",
            "hydrogen",
        ):
            path = source if name == "vasprun.xml" else directory / name
            record_path = directory / (name + ".json")
            record_path.write_text(
                json.dumps(
                    dict(
                        artifact_receipt_id=f"{key}:{name}",
                        byte_size=path.stat().st_size,
                        uri=path.as_uri(),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        media_type="text/plain",
                        artifact_role="raw_output" if name in raw_names else "derived_output",
                        producer_ref="fixture",
                        run_ref=key if name in raw_names else f"{key}:post",
                        metadata=dict(
                            task_id=sample["task_id"],
                            parent_xml_sha256=parent_sha,
                            input_sha256={
                                density: hashlib.sha256(
                                    (directory / density).read_bytes()
                                ).hexdigest()
                                for density in ("CHGCAR", "AECCAR0", "AECCAR2")
                            },
                        ),
                    )
                )
            )
            receipts[name] = dict(
                id=name,
                path=str(record_path.relative_to(root)),
                source_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
            )
        spec["static_evidence"] = dict(
            receipts=receipts,
            electron_tolerance_e=0.01,
            charge_reference="paw_all_electron",
            ddec_expected_charge_e=0,
        )
    return args


def test_bond_window_skill_example_stdio(tmp_path):
    import hashlib
    from xml.etree import ElementTree as ET

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = joined_inputs(tmp_path)
    config = args["dataset"]
    config.pop("study")
    example = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="bond_window")
    args["parse_only"] = example["parse_only"]
    args["dos_batch"]["persistent_cache"] = True
    config.update(example["dataset"])
    for key, spec in config["files"].items():
        directory = tmp_path / key
        metal = spec["energy"]["material_id"]
        (directory / "lobsterout").write_text(
            f"setting up local basis functions...\n{metal} (pbeVaspFit2015) 3d 4s\n"
            "H (pbeVaspFit2015) 1s\nINFO: projected\n"
            "finished successfully\nabs. total spilling: 1.0e0 %\nabs. charge spilling: .75 %\n"
        )
        for kind in ("COHP", "COOP"):
            (directory / f"{kind}CAR.lobster").write_text(
                f"title\n2 1 3 -1 1 0\naverage\nNo.1:{metal}1->H2(3.4641)\n"
                "-1 0 0 -1 0\n0 0 0 1 0\n1 0 0 3 2\n"
            )
            (directory / f"I{kind}LIST.lobster").write_text(
                f"label atom1 atom2 distance translation value\n1 {metal}1 H2 3.4641 0 0 0 0\n"
            )
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        assert "bond_window_ev" in schema["tools"][0]["inputSchema"]["properties"]["dataset"]["properties"]

        def run(index):
            response = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)
            assert response["handler_executed"], response.get("error")
            return response["result"]

        first = run(4)
        good = first["dataset"]
        row = good["rows"][0]
        assert row["cohp_window.unpolarized"] == pytest.approx(1)
        assert row["coop_window.unpolarized"] == pytest.approx(1)
        assert good["sources"]["1"]["cohp"]["endpoint_basis"]["H"]["orbitals"] == ["1s"]
        assert good["sources"]["1"]["cohp"]["spilling_percent"] == [1]
        assert good["sources"]["1"]["cohp"]["charge_spilling_percent"] == [0.75]
        path = tmp_path / "1" / "ICOHPLIST.lobster"
        content = path.read_text()
        path.write_text(content.removesuffix(" 0\n") + " 2\n")
        bad = run(5)["dataset"]
        assert bad["rows"][0]["icohp.unpolarized"] is None
        assert bad["rows"][0]["cohp_window.unpolarized"] == row["cohp_window.unpolarized"]
        assert bad["sources"]["1"]["cohp"]["feature_issues"]["icohp.unpolarized"] == "integral_mismatch:unpolarized"
        assert bad["rows"][1:] == good["rows"][1:]
        path.write_text(content)
        assert run(6)["dataset"] == good
        config["bond_window_ev"] = [-0.25, 0.25]
        revised = run(7)
        assert revised["dataset"]["rows"][0]["cohp_window.unpolarized"] == pytest.approx(0.5)
        assert revised["dataset_summary"]["disk_hits"] >= 3 * len(config["files"])
        config["bond_window_ev"] = example["dataset"]["bond_window_ev"]
        warm = run(8)
        assert warm["dataset"] == good
        profile = tmp_path / "1" / "lobsterout"
        quality = profile.read_text()
        profile.write_text(quality + "abs. total spilling: 1.2 %\n")
        changed_log = run(9)
        assert changed_log["dataset"]["sources"]["1"]["issues"]["cohp"] == "lobster_spilling_spin_count_mismatch"
        assert changed_log["dataset_summary"]["disk_hits"] >= warm["dataset_summary"]["disk_hits"]
        profile.write_text(quality)
        assert run(10)["dataset"] == good
        config["components"].append("bader")
        del config["files"]["1"]["valence_e"]
        no_valence = run(11)["dataset"]
        assert no_valence["rows"][0]["metal.bader_basin"] == pytest.approx(7.5)
        assert no_valence["rows"][0]["metal.bader_net"] is None
        assert no_valence["sources"]["1"]["bader"]["feature_issues"]["metal.bader_net"] == "bader_valence_not_declared"
        config["files"]["1"]["valence_e"] = [8]
        malformed = run(12)["dataset"]
        assert malformed["rows"][0]["metal.bader_basin"] == pytest.approx(7.5)
        assert malformed["sources"]["1"]["bader"]["feature_issues"]["metal.bader_net"] == "bader_valence_atom_count_mismatch"
        config["files"]["1"]["valence_e"] = [8, 1]
        assert run(13)["dataset"]["rows"][0]["metal.bader_net"] == pytest.approx(0.5)
        sample = args["dos_batch"]["samples"][0]
        source = tmp_path / sample["path"]
        root = ET.fromstring(source.read_bytes())
        atomtypes = root.find(".//array[@name='atomtypes']")
        for i, label in enumerate(("atomspertype", "element", "mass", "valence", "pseudopotential")):
            node = ET.Element("field")
            node.text = label
            atomtypes.insert(i, node)
        atomtypes.find("set/rc/c[4]").text = "16"
        atoms = root.find(".//array[@name='atoms']")
        for i, label in enumerate(("element", "atomtype")):
            node = ET.Element("field")
            node.text = label
            atoms.insert(i, node)
        for i, node in enumerate(atoms.findall("set/rc"), 1):
            ET.SubElement(node, "c").text = str(i)
        payload = ET.tostring(root)
        source.write_bytes(payload)
        sample["source_sha256"] = hashlib.sha256(payload).hexdigest()
        mismatch = run(14)["dataset"]
        assert mismatch["rows"][0]["metal.bader_net"] is None
        assert mismatch["rows"][0]["metal.bader_basin"] == pytest.approx(7.5)
        assert mismatch["sources"]["1"]["bader"]["feature_issues"]["metal.bader_net"] == "bader_valence_vasprun_mismatch"
        config["files"]["1"]["valence_e"] = [16, 1]
        recovered = run(15)["dataset"]
        assert recovered["rows"][0]["metal.bader_net"] == pytest.approx(8.5)
        assert recovered["sources"]["1"]["bader"]["valence_source"] == "vasprun.xml.atominfo"
        curve = tmp_path / "1" / "COHPCAR.lobster"
        curve_payload = curve.read_text()
        curve.write_text(curve_payload.replace("Fe1->", "Co1->"))
        wrong_bond = run(16)["dataset"]
        assert wrong_bond["sources"]["1"]["issues"]["cohp"] == "curve_list_bond_species_mismatch"
        assert wrong_bond["rows"][0]["coop_window.unpolarized"] == pytest.approx(1)
        curve.write_text(curve_payload)
        assert run(17)["dataset"] == recovered
        listed = tmp_path / "1" / "ICOHPLIST.lobster"
        modern = listed.read_text()
        listed.write_text("label atom1 atom2 distance value multiplicity\n1 Fe1 H2 3.4641 0 2\n")
        legacy = run(18)["dataset"]
        assert legacy["sources"]["1"]["issues"]["cohp"] == "aggregated_bond_multiplicity_requires_periodic_images"
        listed.write_text(modern)
        assert run(19)["dataset"] == recovered
        config.update(components=["ddec"], charge_tolerance_e=0.01)
        ddec = tmp_path / "1" / "DDEC6_even_tempered_net_atomic_charges.xyz"
        ddec.write_text("2\ncharged DDEC\nFe 0 0 0 0.6\nH 2 2 2 0.4\n")
        root.find(".//parameters/i[@name='NELECT']").text = "16"
        revised = ET.tostring(root)
        source.write_bytes(revised)
        sample["source_sha256"] = hashlib.sha256(revised).hexdigest()
        charged = run(20)["dataset"]
        assert charged["rows"][0]["metal.ddec_net"] == pytest.approx(.6)
        assert charged["sources"]["1"]["ddec_reference"] == {
            "expected_net_charge_e": 1, "source": "vasprun.xml.atominfo_and_NELECT",
        }
        ddec.write_text("2\nneutral mismatch\nFe 0 0 0 0.6\nH 2 2 2 -0.6\n")
        assert run(21)["dataset"]["sources"]["1"]["issues"]["ddec"] == "charge_partition_residual_exceeded"
        ddec.write_text("2\ncharged DDEC\nFe 0 0 0 0.6\nH 2 2 2 0.4\n")
        assert run(22)["dataset"] == charged
    finally:
        server.kill()
        server.wait()


def test_compressed_lobster_skill_example_stdio(tmp_path):
    import gzip
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = joined_inputs(tmp_path)
    config = args["dataset"]
    config.pop("study")
    config.update(components=["cohp"], bond_window_ev=[-0.5, 0.5])
    args["dos_batch"]["persistent_cache"] = True
    workdir = tmp_path / "1"
    inputs = {
        "lobsterout": b"finished in 2 s\nabs. total  spilling: 1.3 %\n",
        "COHPCAR.lobster": (
            b"title\n2 1 3 -1 1 0\nAverage\nNo.1:Fe1->H2(3.4641)\n"
            b"-1 0 0 -1 0\n0 0 0 1 0\n1 0 0 3 2\n"
        ),
        "ICOHPLIST.lobster": b"label atom1 atom2 distance translation value\n1 Fe1 H2 3.4641 0 0 0 0\n",
    }
    for name, payload in inputs.items():
        (workdir / name).unlink(missing_ok=True)
        (workdir / (name + ".gz")).write_bytes(gzip.compress(payload, mtime=0))
    path = workdir / "COHPCAR.lobster.gz"
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    example = skill_example("chem-vasp-real-compute-runbook", "lobster_run_and_parse", case="compressed_bond")
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, 2,
        )["servers"]
        for index, name in enumerate(("lobster_run_and_parse", "sumo_band_dos_render"), 3):
            schema = call_mcp_tool(server, "chem_compute_list_tools", {
                "server": "electronic-post", "tool": name, "detail": "full",
            }, index)
            assert schema["tools"][0]["name"] == name
            assert schema["tools"][0]["inputSchema"]["properties"]["parse_only"]["type"] == "boolean"

        def run(name, arguments, index):
            result = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": name, "arguments": arguments,
            }, index)
            assert result["handler_executed"], result.get("error")
            return result["result"]

        options = dict(example, workdir=str(workdir))
        parsed = run("lobster_run_and_parse", options, 5)
        assert parsed["status"] == "ok"
        assert parsed["summary"]["spilling_by_occurrence_percent"] == [1.3]
        assert parsed["summary"]["cohp"]["source_sha256"] == digest
        fresh = run("sumo_band_dos_render", args, 6)["dataset"]
        assert fresh["rows"][0]["icohp.unpolarized"] == 0
        assert fresh["sources"]["1"]["hashes"][path.name] == digest
        path.write_bytes(payload[:-4])
        bad = run("lobster_run_and_parse", options, 7)
        assert bad["status"] == "partial"
        reason = "compressed_lobster_corrupt_or_truncated:COHPCAR.lobster.gz"
        assert bad["summary"]["cohp"]["reason"] == reason
        broken = run("sumo_band_dos_render", args, 8)["dataset"]
        assert broken["rows"][0]["icohp.unpolarized"] is None
        assert broken["rows"][1:] == fresh["rows"][1:]
        assert broken["sources"]["1"]["issues"]["cohp"] == reason
        plain = workdir / "COHPCAR.lobster"
        plain.write_bytes(inputs[plain.name])
        assert run("lobster_run_and_parse", options, 9)["summary"]["cohp"]["source"] == str(plain)
        plain.unlink()
        path.write_bytes(payload)
        assert run("sumo_band_dos_render", args, 10)["dataset"] == fresh
        log = workdir / "lobsterout.gz"
        log.write_bytes(gzip.compress(inputs["lobsterout"] + b"abs. total spilling: 1.3 %\n"))
        wrong_spin = run("lobster_run_and_parse", options, 11)
        assert wrong_spin["status"] == "partial"
        assert wrong_spin["summary"]["cohp"]["quality_issues"] == ["lobster_spilling_spin_count_mismatch"]
        log.write_bytes(gzip.compress(inputs["lobsterout"] + b"SKIPPING writing COHPCAR.lobster and ICOHPLIST.lobster...\n"))
        skipped = run("sumo_band_dos_render", args, 12)["dataset"]
        assert skipped["sources"]["1"]["issues"]["cohp"] == "lobster_log_skipped_curve_output"
        assert skipped["rows"][0]["icohp.unpolarized"] is None
        curve = inputs[plain.name]
        path.write_bytes(gzip.compress(curve.rsplit(b"\n", 2)[0] + b"\n"))
        truncated = run("lobster_run_and_parse", options, 13)
        assert truncated["summary"]["cohp"]["reason"] == "lobster_curve_point_count_mismatch"
        path.write_bytes(gzip.compress(curve.replace(b"title", b"ESCALE ; pCOOP file generated by LOBSTER.")))
        wrong_type = run("lobster_run_and_parse", options, 14)
        assert wrong_type["summary"]["cohp"]["reason"] == "lobster_population_kind_mismatch"
        path.write_bytes(payload)
        log.write_bytes(gzip.compress(inputs["lobsterout"], mtime=0))
        assert run("sumo_band_dos_render", args, 15)["dataset"] == fresh
        listing = workdir / "ICOHPLIST.lobster.gz"
        listing_payload = listing.read_bytes()
        listing.write_bytes(gzip.compress(inputs["ICOHPLIST.lobster"].removesuffix(b"0\n") + b"nan\n"))
        partial = run("sumo_band_dos_render", args, 16)["dataset"]
        assert partial["rows"][0]["icohp.unpolarized"] is None
        assert partial["rows"][0]["cohp_window.unpolarized"] == pytest.approx(1)
        assert partial["sources"]["1"]["cohp"]["feature_issues"]["icohp.unpolarized"] == "nonfinite_bond_list_integral"
        listing.write_bytes(listing_payload)
        assert run("sumo_band_dos_render", args, 17)["dataset"] == fresh
    finally:
        server.kill()
        server.wait()


def test_grid_slice_skill_example_stdio(tmp_path):
    import gzip
    import hashlib

    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    shape = (3, 4, 2)
    lattice = np.array([[2, 1, 0], [0, 4, 1], [1, 0, 3]])
    volume = np.linalg.det(lattice)
    a, b, c = np.indices(shape)
    charge = a + 3 * b + 7 * c
    spin = 0.25 * charge - 1
    header = "tilted\n1\n2 1 0\n0 4 1\n1 0 3\nAg\n1\nDirect\n0 0 0\n\n3 4 2\n"
    data = header + " ".join(map(str, charge.ravel(order="F"))) + "\n3 4 2\n"
    data += " ".join(map(str, spin.ravel(order="F"))) + "\n"
    payload = gzip.compress(data.encode(), mtime=0)
    args = skill_example("chem-vasp-real-compute-runbook", "critic2_run_and_parse", case="grid_slice")
    args["workdir"] = str(tmp_path)
    path = tmp_path / "CHGCAR.gz"

    def write(content):
        path.write_bytes(content)
        args["observation"]["source"] = {
            "id": "tilted-charge", "path": path.name,
            "source_sha256": hashlib.sha256(content).hexdigest(),
        }

    write(payload)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    server = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "critic2_run_and_parse", "detail": "full",
        }, 3)
        assert "slice_index_0based" in schema["tools"][0]["inputSchema"]["properties"]["observation"]["properties"]

        def run(index):
            response = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "critic2_run_and_parse", "arguments": args,
            }, index)
            assert response["handler_executed"], response.get("error")
            return response["result"]

        total = run(4)
        assert total["disk_hits"] == 0
        normal = np.cross(lattice[1], lattice[2])
        normal = normal / np.linalg.norm(normal)
        assert np.allclose(total["normal_cartesian"], normal)
        assert total["period_normal_angstrom"] == pytest.approx(normal @ lattice[0])
        assert total["slice"]["axes"] == ["b", "c"]
        assert np.allclose(total["slice"]["values"], charge[1] / volume)
        assert np.allclose(total["planar_average"], charge.mean(axis=(1, 2)) / volume)
        assert total["integral_e"] == pytest.approx(charge.mean())
        args["observation"].update(axis="b", component="diff")
        selected = run(5)
        assert np.allclose(selected["slice"]["values"], spin[:, 1] / volume)
        assert selected["integral_e"] == pytest.approx(spin.mean())
        assert selected["integral_mu_b"] == pytest.approx(spin.mean())
        write(gzip.compress(data.replace("\n3 4 2\n", "\n3 4 1\n", 2).encode(), mtime=0))
        assert run(6)["status"] == "blocked"
        write(payload[:-4])
        assert run(7)["reason"] == "compressed_grid_corrupt_or_truncated"
        write(payload)
        restored = run(8)
        assert restored == dict(selected, disk_hits=1)
        server.kill()
        server.wait()
        server = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(server)
        assert run(9) == restored
        multi = skill_example("chem-vasp-real-compute-runbook", "critic2_run_and_parse", case="grid_components")
        previous_options = args["observation"]
        args["observation"] = dict(multi["observation"], source=previous_options["source"])
        observed = run(90)
        spin_section = observed["component_results"]["diff"]
        assert spin_section["integral_mu_b"] == pytest.approx(spin.mean())
        assert spin_section["slice"] == selected["slice"]
        assert np.allclose(observed["component_results"]["total"]["slice"]["values"], charge[:, 1] / volume)
        args["observation"]["components"].reverse()
        assert run(91)["disk_hits"] == 1
        args["observation"]["components"].append("diff_x")
        partial = run(92)
        assert partial["status"] == "partial"
        assert partial["component_results"]["diff_x"] == {"reason": "component_unavailable"}
        write(payload[:-4])
        assert run(93)["reason"] == "compressed_grid_corrupt_or_truncated"
        write(payload)
        assert run(94)["component_results"] == partial["component_results"]
        args["observation"] = previous_options
        potential = tmp_path / "LOCPOT"
        potential.write_text(header + " ".join(["5"] * int(np.prod(shape))) + "\n")
        args["observation"].update(
            source={"id": "potential", "path": potential.name, "source_sha256": hashlib.sha256(potential.read_bytes()).hexdigest()},
            axis="c", component="total", vacuum_fraction=[0, 1], fermi_ev=2,
        )
        initial = run(10)
        assert initial["work_function_ev"] == 3 and initial["disk_hits"] == 0
        args["observation"]["fermi_ev"] = 2.5
        revised = run(11)
        assert revised["work_function_ev"] == 2.5 and revised["disk_hits"] == 1
        args["observation"]["axis"] = "a"
        assert run(12)["reason"] == "work_function_requires_c_axis_window_and_fermi"
        opts = args["observation"]
        for old in ("vacuum_fraction", "fermi_ev"):
            opts.pop(old)
        aug = "\naugmentation occupancies   1 2\n0.1 0.2\naugmentation occupancies (imaginary part)   1 2\n0.2 -0.1\n"
        trailer = "0.0E+00 0.0E+00 2.0E+00 0.0E+00\n"
        data = header + " ".join(map(str, charge.ravel(order="F"))) + aug
        for part in (spin, -spin, spin / 2):
            data += trailer + "3 4 2\n" + " ".join(map(str, part.ravel(order="F"))) + aug
        payload = gzip.compress(data.encode(), mtime=0)
        opts.update(component="diff_y", axis="b")
        write(payload)
        magnetization = run(13)
        assert magnetization["component_count"] == 4
        assert np.allclose(magnetization["planar_average"], -spin.mean(axis=(0, 2)) / volume)
        write(gzip.compress((data + trailer).encode(), mtime=0))
        assert run(14)["reason"] == "incomplete_spinor_grid_metadata"
        write(payload)
        assert run(15) == dict(magnetization, disk_hits=1)
    finally:
        server.kill()
        server.wait()


def test_static_receipts_source_mismatch_and_recovery(tmp_path):
    import hashlib
    import json
    from copy import deepcopy

    args = static_inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    good = render(args)
    assert good["dataset"]["csv"], good["dataset_summary"]
    for record in good["dataset"]["sources"].values():
        assert record["static_evidence"]["status"] == "matched"
        assert record["static_evidence"]["grids"]["CHGCAR"]["integral_e"] == 9
        assert record["chgdiff"]["reader"] == "streaming"
        assert record["chgdiff"]["planar_average_e_per_angstrom3"] == [0.0, 0.0]
    ref = args["dataset"]["files"]["2"]["static_evidence"]["receipts"]["COHPCAR.lobster"]
    path = tmp_path / ref["path"]
    original = path.read_text()
    for mode, reason in (
        ("parent", "derived_parent_xml_mismatch:COHPCAR.lobster"),
        ("run", "lobster_companion_run_mismatch"),
    ):
        corrupted = json.loads(original)
        if mode == "parent":
            corrupted["metadata"]["parent_xml_sha256"] = "0" * 64
        else:
            corrupted["run_ref"] = "different_lobster_attempt"
        path.write_text(json.dumps(corrupted))
        ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        bad = render(args)
        assert bad["dataset"]["sources"]["2"]["issues"]["cohp"] == reason
        assert bad["dataset"]["csv"] is None
        assert bad["dataset"]["rows"][0] == good["dataset"]["rows"][0]
    path.write_text(original)
    ref["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert render(args)["dataset"] == good["dataset"]
    incompatible = deepcopy(args)
    incompatible["dataset"]["files"]["2"]["static_evidence"]["charge_reference"] = "valence"
    result = render(incompatible)
    assert "incompatible_static_references" in result["dataset_summary"]["blockers"]
    assert result["dataset"]["csv"] is None


def test_static_dataset_to_feature_explanation_mcp(tmp_path):
    import copy
    import gzip
    import hashlib
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    args = static_inputs(tmp_path)
    args["dos_batch"]["persistent_cache"] = True
    args["dataset"].update(workers=3, chunk_size=2)
    feature = "metal.bader_net"
    signal = "dos.cell.total.unpolarized.states"
    args["dataset"]["study"]["features"] = [signal, feature]
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }

    def pipeline(*, explain=False):
        server = start_mcp_server("compute", env_overrides=env)
        sequence = 2

        def call(name, arguments):
            nonlocal sequence
            sequence += 1
            return call_mcp_tool(server, name, arguments, sequence)

        def domain(route, name, arguments):
            result = call(
                "chem_compute_call_tool", {"server": route, "tool": name, "arguments": arguments}
            )
            assert result["handler_executed"], repr(result.get("error"))
            return result["result"]

        def ml(request):
            return domain(
                "ml-train",
                "ml_train_evaluate_predictions",
                {"project_root": str(tmp_path), "request": request},
            )

        try:
            initialize_mcp(server)
            routes = call("chem_compute_list_servers", {"compact": True})
            assert {"electronic-post", "ml-train"} <= set(routes["servers"])
            schema = call(
                "chem_compute_list_tools",
                {
                    "selections": {
                        "electronic-post": ["sumo_band_dos_render"],
                        "ml-train": ["ml_train_evaluate_predictions"],
                    },
                    "detail": "full",
                },
            )
            assert schema["tool_count"] == 2
            assert "feature_explanation_v1" in str(schema["tools"])
            result = domain("electronic-post", "sumo_band_dos_render", args)
            if not explain:
                return result
            view = domain(
                "electronic-post",
                "sumo_band_dos_render",
                dict(args, dataset=dict(args["dataset"], detail=False)),
            )
            assert "dataset" not in view and view["dataset_summary"]["csv_available"]
            assert result["dataset"]["csv"], result["dataset_summary"]
            assert result["dataset"]["samples"] == ["1", "2", "3", "4"]
            request = {k: result[k] for k in ("feature_matrix", "dataset", "adsorption_study")}
            request.update(operation="matrix_regression_v1", seed=18, folds=2, trees=8, select_k=2)
            trained = ml(request)
            assert "receipt" in trained, repr(trained)
            report_request = dict(
                operation="feature_explanation_v1",
                regression=request,
                scope="out_of_fold",
                regression_receipt=trained["receipt"],
                source_kind="synthetic",
                permutation_repeats=3,
                bootstrap_repeats=0,
                local_sample_ids=["1"],
                single_features=[signal, feature],
                compact=False,
            )
            report = ml(report_request)
            assert "receipt" in report, repr(report)
            receipt = report["receipt"]
            assert receipt["evaluation_scope"] == "out_of_fold"
            assert receipt["scope_evidence"]["reference_prediction_rows_checked"] == 4
            assert all(
                not set(f["training_ids"]).intersection(f["evaluation_ids"])
                for f in receipt["fold_reports"]
            )
            (details,) = receipt["local"]
            assert details["baseline"] + sum(details["contributions"].values()) == pytest.approx(
                details["prediction"]
            )
            for field in ("feature_unit", "target_identity"):
                bad = copy.deepcopy(request)
                if field == "feature_unit":
                    bad["dataset"]["feature_units"][feature] = "eV"
                else:
                    bad["adsorption_study"]["ml_handoff"]["labels"][0]["source_sha256"] = "0" * 64
                refused = ml(dict(report_request, regression=bad))
                assert "receipt" not in refused
            assert "receipt" not in ml(dict(report_request, feature_preparation="global_prefit"))
            return result
        finally:
            server.kill()
            server.wait()

    cold = pipeline()
    warm = pipeline(explain=True)
    assert warm["dataset"] == cold["dataset"]
    assert warm["dataset_summary"]["disk_hits"] > cold["dataset_summary"]["disk_hits"]
    density = tmp_path / "2" / "CHGCAR"
    original = density.read_bytes()
    density.write_bytes(original[:-8])
    rejected = pipeline()
    assert rejected["dataset"]["csv"] is None
    assert "static_evidence" in rejected["dataset"]["sources"]["2"]["issues"]
    assert rejected["dataset"]["rows"][0] == warm["dataset"]["rows"][0]
    density.write_bytes(original)
    assert pipeline()["dataset"] == warm["dataset"]

    refs = args["dataset"]["files"]["2"]["static_evidence"]["receipts"]
    gz_path = density.with_suffix(".gz")
    compressed = gzip.compress(original, mtime=0)
    gz_path.write_bytes(compressed)
    density.unlink()
    refs[gz_path.name] = refs.pop(density.name)

    def update_receipt(name, **updates):
        ref = refs[name]
        receipt_path = tmp_path / ref["path"]
        receipt = json.loads(receipt_path.read_bytes())
        receipt.update(updates)
        receipt_path.write_text(json.dumps(receipt))
        ref["source_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()

    def bind_grid():
        digest = hashlib.sha256(gz_path.read_bytes()).hexdigest()
        update_receipt(gz_path.name, uri=gz_path.as_uri(), byte_size=gz_path.stat().st_size, sha256=digest)
        return digest

    digest = bind_grid()
    stale_partition = pipeline()["dataset"]["sources"]["2"]
    assert stale_partition["static_evidence"]["grids"]["CHGCAR"]["integral_e"] == 9
    assert stale_partition["issues"]["bader"] == "partition_input_digest_mismatch:ACF.dat"
    for name in ("ACF.dat", "DDEC6_even_tempered_net_atomic_charges.xyz"):
        receipt = json.loads((tmp_path / refs[name]["path"]).read_bytes())
        inputs = receipt["metadata"]["input_sha256"]
        inputs.pop(density.name)
        inputs[gz_path.name] = digest
        update_receipt(name, metadata=receipt["metadata"])
    compacted = pipeline()["dataset"]
    source = compacted["sources"]["2"]
    assert source["hashes"][gz_path.name] == digest
    assert source["static_evidence"]["grids"]["CHGCAR"]["file"] == gz_path.name
    assert source["bader_residual_e"] == 0 and source["ddec_residual_e"] == 0
    assert compacted["csv"] == warm["dataset"]["csv"]
    gz_path.write_bytes(compressed[:-4])
    bind_grid()
    broken = pipeline()["dataset"]
    assert broken["sources"]["2"]["issues"]["static_evidence"] == "compressed_grid_corrupt_or_truncated"
    assert broken["rows"][0] == compacted["rows"][0]
    gz_path.write_bytes(compressed)
    bind_grid()
    assert pipeline()["dataset"] == compacted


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


def test_spectral_export_optical_constants_uses_window_grid(tmp_path):
    import csv
    import io

    args = optical_inputs(tmp_path)
    args["dataset"]["spectra"].update(
        photon_window_ev=[0.25, 1.5],
        optical_constants={"model": "bulk", "surface_normal": [0, 0, 1]},
        selection={
            "reference": "photon",
            "quantities": ["epsilon_real", "refractive_index", "absorption"],
        },
    )
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    result = render(args)
    rows = list(csv.DictReader(io.StringIO(result["spectra"]["csv"])))
    derived = [
        row for row in rows
        if row["sample_id"] == "1" and row["quantity"] in {"refractive_index", "absorption"}
    ]
    assert [float(row["energy_ev"]) for row in derived] == pytest.approx([0.25, 0.25, 1.5, 1.5])
    assert all(row["unit"] in {"dimensionless", "cm^-1"} for row in derived)
    assert result["spectra"]["issues"]["1"]["optical_constants_grid"] == (
        "derived_quantities_use_interpolated_window_grid"
    )


def test_selected_pdos_skill_example_through_mcp(tmp_path):
    import csv
    import io

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = optical_inputs(tmp_path)
    config = args["dataset"]
    example = skill_example(
        "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="selected_pdos",
    )
    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        routes = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)
        assert "electronic-post" in routes["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        assert "atoms_1based" in str(schema["tools"][0]["inputSchema"])

        def read(request_id):
            reply = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, request_id)
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        full = read(4)
        original = list(csv.DictReader(io.StringIO(full["spectra"]["csv"])))
        args["parse_only"] = example["parse_only"]
        config.update(example["dataset"])
        filtered = read(5)
        all_selected = [
            row for row in original if row["quantity"] == "dos" and row["orbital"] == "s"
            and row["atoms_1based"] == "[1]" and -0.5 <= float(row["energy_ev"]) <= 0.5
        ]
        assert len(all_selected) == 4
        assert list(csv.DictReader(io.StringIO(filtered["spectra"]["csv"]))) == all_selected
        assert filtered["dataset"]["csv"] == full["dataset"]["csv"]
        assert filtered["feature_matrix"] == full["feature_matrix"]
        selection = config["spectra"]["selection"]
        selection["reference"] = "photon"
        assert read(6)["reason"] == "spectral_quantity_reference_mismatch"
        selection["reference"] = "E-E_F"
        assert read(7)["spectra"] == filtered["spectra"]
    finally:
        server.kill()
        server.wait()


def test_observation_page_skill_example_through_mcp(tmp_path):
    import csv
    import hashlib
    import io

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = optical_inputs(tmp_path)
    args["dataset"].pop("spectra")
    example = skill_example(
        "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="observation_page",
    )
    args["dos_batch"].update(example["dos_batch"])
    args["parse_only"] = example["parse_only"]
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        routes = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)
        assert "electronic-post" in routes["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        assert "observation_page" in str(schema["tools"][0]["inputSchema"])

        def read(request_id):
            reply = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, request_id)
            assert reply["handler_executed"], reply.get("error")
            return reply["result"]

        detailed = read(4)
        args["dataset"].update(example["dataset"])
        options = args["dataset"]["observation_page"]
        expected_rows = [
            row for row in csv.DictReader(io.StringIO(detailed["dataset"]["observations_csv"]))
            if row["feature"] in options["features"]
        ]
        first = read(5)["observations_page"]
        assert first["total"] == len(expected_rows) == 8
        assert hashlib.sha256(first["csv"].encode()).hexdigest() == first["sha256"]
        assert list(csv.DictReader(io.StringIO(first["csv"]))) == expected_rows[:2]
        options.update(offset=first["next_offset"], expected_manifest_sha256=first["manifest_sha256"])
        second = read(6)["observations_page"]
        assert list(csv.DictReader(io.StringIO(second["csv"]))) == expected_rows[2:4]
        path = tmp_path / "2" / "ACF.dat"
        original = path.read_bytes()
        path.unlink()
        stale = read(7)
        assert stale["reason"] == "observation_manifest_changed"
        recovery = stale["dataset_summary"]["recovery"]["2"]
        assert recovery["xml_path"] == "2.xml"
        assert recovery["component_files"]["bader"] == ["ACF.dat"]
        assert recovery["missing_features"]["metal.bader_net"]
        path.write_bytes(original)
        assert read(8)["observations_page"] == second
        sources = [tmp_path / item["path"] for item in args["dos_batch"]["samples"]]
        original_xml = [source.read_bytes() for source in sources]
        for source in sources:
            source.unlink()
        no_spin_basis = read(9)
        assert no_spin_basis["reason"] == "observation_manifest_changed"
        assert "dos.cell.total.unpolarized.states" in no_spin_basis["unavailable_features"]
        assert no_spin_basis["dataset_summary"]["recovery"]["2"]["source_error"]
        for source, content in zip(sources, original_xml, strict=True):
            source.write_bytes(content)
        assert read(10)["observations_page"] == second
    finally:
        server.kill()
        server.wait()


def test_observation_shard_skill_example_stdio(tmp_path):
    import csv
    import hashlib
    import io
    import json

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = joined_inputs(tmp_path)
    config = args["dataset"]
    config.pop("study")
    config["components"] = ["bader"]
    example = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="observation_shard")
    args["parse_only"] = example["parse_only"]
    args["dos_batch"].update(example["dos_batch"])
    config.update(example["dataset"])
    page = config["observation_page"]
    shard = page["shard"]
    shard["size"] = 2
    options = args["dos_batch"]
    samples = options["samples"]
    # The unselected files are absent. Reading the entire layout would see these failures.
    samples.extend({
        "id": f"candidate-{i}", "path": f"material-{i}/vasprun.xml", "source_sha256": "0" * 64,
    } for i in range(9996))
    page["features"] = ["dos.cell.total.unpolarized.states", "metal.bader_net"]
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    server = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        properties = schema["tools"][0]["inputSchema"]["properties"]
        assert properties["dos_batch"]["properties"]["samples"]["maxItems"] == 10000
        assert "shard" in properties["dataset"]["properties"]["observation_page"]["properties"]

        def run(index):
            response = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, index)
            assert response["handler_executed"], response.get("error")
            return response["result"]

        first = run(4)
        assert first["observation_shard"]["samples"] == ["1", "2"]
        assert first["observation_shard"]["total_samples"] == 10000
        assert first["dataset_summary"]["samples"] == 2
        assert first["dataset_summary"]["reused_dos"] == 0
        records = first["observations_page"]["records"]
        assert len(records) == 4
        page.update(encoding="csv", expected_manifest_sha256=first["observations_page"]["manifest_sha256"])
        warm = run(5)
        parsed = list(csv.DictReader(io.StringIO(warm["observations_page"]["csv"])))
        assert [(r["sample_id"], r["feature"], float(r["value"])) for r in parsed] == [
            (r["sample_id"], r["feature"], r["value"]) for r in records
        ]
        assert warm["dataset_summary"]["reused_dos"] == 2
        page.pop("expected_manifest_sha256")
        path = tmp_path / samples[2]["path"]
        payload = path.read_bytes()
        path.write_bytes(payload[:100])
        shard.update(index=1, expected_layout_sha256=first["observation_shard"]["layout_sha256"])
        failed = run(6)
        assert failed["observation_shard"]["samples"] == ["3", "4"]
        assert failed["dataset_summary"]["recovery"]["3"]["source_error"] == "source_hash_mismatch"
        path.write_bytes(payload)
        assert "3" not in run(7)["dataset_summary"]["recovery"]
        samples[2], samples[3] = samples[3], samples[2]
        assert run(8)["reason"] == "observation_shard_layout_changed"
        samples[2], samples[3] = samples[3], samples[2]
        withdrawn = samples.pop()
        assert run(81)["reason"] == "observation_shard_layout_changed"
        samples.append(withdrawn)
        samples[2]["source_sha256"] = hashlib.sha256(payload).hexdigest()
        shard["index"] = 0
        assert run(9)["observations_page"] == warm["observations_page"]
        layout_file = tmp_path / "samples.json"
        payload = json.dumps(options.pop("samples")).encode()
        layout_file.write_bytes(payload)
        options["sample_manifest"] = {
            "id": "candidates", "path": layout_file.name,
            "source_sha256": hashlib.sha256(payload).hexdigest(),
        }
        assert run(10)["observations_page"] == warm["observations_page"]
        layout_file.write_bytes(payload[:-1])
        assert run(11)["reason"] == "source_hash_mismatch"
        options["sample_manifest"]["source_sha256"] = hashlib.sha256(payload[:-1]).hexdigest()
        assert run(12)["reason"] == "observation_shard_manifest_invalid_json"
        layout_file.write_bytes(payload)
        options["sample_manifest"]["source_sha256"] = hashlib.sha256(payload).hexdigest()
        assert run(13)["observations_page"] == warm["observations_page"]
        alias = tmp_path / "copy.xml"
        alias.write_bytes((tmp_path / samples[0]["path"]).read_bytes())
        samples[1] = dict(samples[0], id="different-id", task_id="different-task", path=alias.name)
        payload = json.dumps(samples).encode()
        layout_file.write_bytes(payload)
        options["sample_manifest"]["source_sha256"] = hashlib.sha256(payload).hexdigest()
        shard.pop("expected_layout_sha256")
        shared = run(14)
        assert shared["dataset_summary"]["reused_dos"] == 2
        aliases = list(csv.DictReader(io.StringIO(shared["observations_page"]["csv"])))
        total = [r for r in aliases if r["feature"] == "dos.cell.total.unpolarized.states"]
        assert [(r["sample_id"], r["task_id"]) for r in total] == [("1", samples[0]["task_id"]), ("different-id", "different-task")]
        assert total[0]["value"] == total[1]["value"]
        assert shared["dataset_summary"]["compatibility"] == "incompatible"
        layout_file.unlink()
        assert run(15)["reason"] == "missing_or_oversized_local_file"
        layout_file.write_bytes(payload)
        assert run(16)["observations_page"] == shared["observations_page"]
    finally:
        server.kill()
        server.wait()


def test_locpot_reduction_survives_window_revision(tmp_path, monkeypatch):
    import gzip

    from test_electronic_paired import paired_inputs

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "cache"))
    args = paired_inputs(tmp_path)
    args["dos_batch"]["persistent_cache"] = True
    args["dos_batch"]["samples"] = args["dos_batch"]["samples"][:1]
    config = args["dataset"]
    config["components"] = ["locpot"]
    config["files"] = {"1": config["files"]["1"]}
    config.pop("study", None)
    path = tmp_path / "1" / "LOCPOT"
    compressed = path.with_suffix(".gz")
    original_grid = path.read_bytes()
    compressed.write_bytes(gzip.compress(original_grid, mtime=0))
    path.unlink()
    module = load_mcp_module("servers.electronic_dataset")
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    calls = []
    original = module.reduce_slab

    def capture(path, *args):
        calls.append(path)
        return original(path, *args)

    monkeypatch.setattr(module, "reduce_slab", capture)
    first = render(args)
    assert len(calls) == 2
    assert first["paired_changes"]["records"]["1"]["changes"]["work_function.upper"]["delta"] == -1
    config["windows"]["lower"] = [0, 0.05]
    second = render(args)
    assert len(calls) == 2
    delta = second["paired_changes"]["records"]["1"]["changes"]
    assert delta["work_function.lower"]["reason"] == "insufficient_vacuum_planes"
    assert delta["work_function.upper"]["delta"] == -1
    valid_gzip = compressed.read_bytes()
    compressed.write_bytes(valid_gzip[:-4])
    damaged = render(args)["paired_changes"]["records"]["1"]["changes"]
    assert damaged["work_function.upper"]["reason"] == "compressed_grid_corrupt_or_truncated"
    assert calls[-1] == compressed and len(calls) == 3
    compressed.write_bytes(valid_gzip)
    assert render(args)["paired_changes"] == second["paired_changes"]
    assert len(calls) == 3


def test_charge_checked_vacuum_skill_stdio(tmp_path):
    import gzip
    import hashlib

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = joined_inputs(tmp_path)
    cfg = args["dataset"]
    cfg.pop("study")
    cfg.update(skill_example(
        "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="charge_checked_vacuum",
    )["dataset"], local_potential=True)
    args["dos_batch"]["samples"] = args["dos_batch"]["samples"][:1]
    args["dos_batch"]["persistent_cache"] = True
    cfg["files"] = {"1": cfg["files"]["1"]}
    path = tmp_path / "1" / "CHGCAR.gz"
    header = (tmp_path / "1.pos").read_text()
    # The last two native planes sit in the lower window after the .75 cut.
    data = header + "\n1 1 12\n0 0 0 0 0 0 0 0 0 0 0.032 0.032\n"
    payload = gzip.compress(data.encode(), mtime=0)
    path.write_bytes(payload)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    server = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        assert "vacuum_density_limit_e_per_angstrom3" in schema["properties"]["dataset"]["properties"]

        def run(i):
            res = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, i)["result"]["dataset"]
            return res["rows"][0], res["sources"]["1"]

        values, source = run(4)
        assert values["work_function.lower"] is None
        assert values["work_function.upper"] == pytest.approx(5)
        assert source["vacuum_issues"] == {"lower": "vacuum_charge_above_limit"}
        check = source["platforms"]["lower"]["density_check"]
        assert check["peak_abs_e_per_angstrom3"] == pytest.approx(.032 / 64)
        assert check["source_sha256"] == hashlib.sha256(payload).hexdigest()
        path.unlink()
        missing, bad = run(5)
        assert bad["vacuum_issues"]["upper"] == "vacuum_density_missing"
        assert missing["metal.potential_minus_ef"] == values["metal.potential_minus_ef"]
        path.write_bytes(gzip.compress((header + "\n1 1 2\n0 0\n").encode()))
        assert run(6)[1]["vacuum_issues"]["upper"] == "vacuum_density_grid_mismatch"
        path.write_bytes(payload[:-5])
        assert run(7)[1]["vacuum_issues"]["upper"] == "compressed_grid_corrupt_or_truncated"
        path.write_bytes(payload)
        assert run(8) == (values, source)
        sample = args["dos_batch"]["samples"][0]
        xml = tmp_path / sample["path"]
        original = xml.read_bytes()
        conflict = original.replace(
            b"</parameters>",
            b'<i name="LVHAR" type="logical">T</i><i name="LVTOT" type="logical">T</i></parameters>',
        )
        xml.write_bytes(conflict)
        sample["source_sha256"] = hashlib.sha256(conflict).hexdigest()
        assert run(9)[1]["issues"]["locpot"] == "conflicting_locpot_definition"
        xml.write_bytes(original)
        sample["source_sha256"] = hashlib.sha256(original).hexdigest()
        assert run(10) == (values, source)
    finally:
        server.kill()
        server.wait()


def test_manifest_disappearance_after_layout(tmp_path, monkeypatch):
    import hashlib
    import json

    tool = load_mcp_module("servers.electronic_post")
    dataset = load_mcp_module("servers.electronic_dataset")
    manifest = tmp_path / "manifest.json"
    original = json.dumps([{"id": "first", "path": "first.xml", "source_sha256": "0" * 64}]).encode()
    manifest.write_bytes(original)
    reference = {"id": "manifest", "path": manifest.name, "source_sha256": hashlib.sha256(original).hexdigest()}
    schema = tool.dos_schema()["properties"]["samples"]
    shard = {"index": 0, "size": 1}
    before = dataset.manifest_layout

    def withdraw(*args):
        digest = before(*args)
        manifest.unlink()
        return digest

    monkeypatch.setattr(dataset, "manifest_layout", withdraw)
    with pytest.raises(ValueError, match="observation_shard_manifest_unreadable"):
        dataset.read_shard_manifest(tmp_path, reference, shard, schema)
    monkeypatch.setattr(dataset, "manifest_layout", before)
    manifest.write_bytes(original)
    assert dataset.read_shard_manifest(tmp_path, reference, shard, schema)[0][0]["id"] == "first"
    samples, layout, stamp = dataset.read_shard_manifest(tmp_path, reference, shard, schema)

    def invalidate(*args, **kwargs):
        manifest.write_bytes(original[:-1])
        return {"status": "ok"}

    monkeypatch.setattr(dataset, "material_dataset", invalidate)
    with pytest.raises(ValueError, match="observation_shard_manifest_changed_during_read"):
        dataset.observation_shard(
            tmp_path, {"samples": samples}, {"observation_page": {}, "files": {}},
            shard, layout=layout, manifest_stamp=stamp,
        )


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


def test_fragment_electron_balance_skill_stdio(tmp_path):
    import hashlib
    from xml.etree import ElementTree as ET

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    args = density_inputs(tmp_path)
    cfg = args["dataset"]
    cfg.update(skill_example(
        "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="fragment_electron_balance",
    )["dataset"])
    cfg.pop("study", None)
    args["dos_batch"]["samples"] = args["dos_batch"]["samples"][:1]
    args["dos_batch"]["persistent_cache"] = True
    cfg["files"] = {"1": cfg["files"]["1"]}
    parts = cfg["files"]["1"]["density_parts"]
    parts[0]["expected_electrons"], parts[1]["expected_electrons"] = 8, 1
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    proc = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(proc)
        assert "electronic-post" in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schema = call_mcp_tool(proc, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        assert "density_source_tolerance_e" in schema["properties"]["dataset"]["properties"]

        def run(i):
            result = call_mcp_tool(proc, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, i)["result"]["dataset"]
            return result["sources"]["1"], result["rows"][0]["metal.chgdiff"]

        good, value = run(4)
        assert good["chgdiff"]["source_electron_balance"]["combined_nelect_e"] == 9
        assert [part["electron_residual_e"] for part in good["chgdiff"]["fragments"]] == [0, 0]
        assert value == pytest.approx(1 / 64)
        directory = tmp_path / "1"
        slab, adsorbate = directory / "slab", directory / "hydrogen"
        original = [slab.read_text(), adsorbate.read_text()]
        slab.write_text(original[0].removesuffix("8\n") + "7\n")
        adsorbate.write_text(original[1].rsplit("\n", 2)[0] + "\n2 2 2 2 2 2 2 2\n")
        wrong, missing = run(5)
        assert wrong["issues"]["chgdiff"] == "fragment_density_nelect_mismatch:slab"
        assert missing is None
        slab.write_text(original[0])
        adsorbate.write_text(original[1])
        assert run(6) == (good, value)
        cfg.update(skill_example(
            "chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="collinear_spin_density",
        )["dataset"])
        sample = args["dos_batch"]["samples"][0]
        path = tmp_path / sample["path"]
        xml = ET.fromstring(path.read_bytes())
        xml.find(".//parameters/i[@name='ISPIN']").text = "2"
        for section in xml.findall(".//dos/total/array/set") + xml.findall(".//dos/partial/array/set/set"):
            channel = ET.fromstring(ET.tostring(section[0]))
            channel.set("comment", "spin 2")
            section.append(channel)
        raw = ET.tostring(xml)
        path.write_bytes(raw)
        sample["source_sha256"] = hashlib.sha256(raw).hexdigest()
        slab_total = original[0].replace("1 1 1\n8\n", "2 2 2\n8 8 8 8 8 8 8 8\n")
        slab.write_text(slab_total + "\n2 2 2\n1 1 1 1 1 1 1 1\n")
        adsorbate.write_text(original[1] + "\n2 2 2\n0 0 0 0 0 0 0 0\n")
        combined = directory / "CHGCAR"
        combined_total = combined.read_text()
        combined_spin = combined_total + "\n2 2 2\n3 1 3 1 3 1 3 1\n"
        combined.write_text(combined_spin)
        observed, observed_charge = run(7)
        assert observed_charge == pytest.approx(1 / 64)
        assert observed["chgdiff"]["integral_e"] == 0
        spin = observed["spin_chgdiff"]
        assert spin["integral_mu_b"] == 1
        assert spin["planar_average_mu_b_per_angstrom3"] == pytest.approx([1 / 64, 1 / 64])
        assert spin["source_electron_balance"]["combined_integral_e"] == 9
        adsorbate.write_text(original[1])
        partial, retained = run(8)
        assert partial["issues"]["spin_chgdiff"] == "collinear_spin_density_missing"
        assert retained == observed_charge
        adsorbate.write_text(original[1] + "\n2 2 2\n0 0 0 0 0 0 0 0\n")
        assert run(9) == (observed, observed_charge)
    finally:
        proc.kill()
        proc.wait()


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
