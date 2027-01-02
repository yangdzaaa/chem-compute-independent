"""Collected adsorption comparisons, using synthetic files and the public compute router."""

import csv
import io
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from jsonschema import validate
from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

from .test_real_adsorption_outputs import _sync_force_positions, _write_run


def _inputs(root):
    args = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_real_adsorption_qualify", case="three_runs"
    )["arguments"]
    for role, energy, atoms in (
        ("clean_slab", -10, (0,)),
        ("isolated_adsorbate", -1.5, (1,)),
        ("slab_adsorbate", -13.8, (0, 1, 2)),
    ):
        directory = _write_run(root, role, energy, atoms=atoms)
        for filename in ("POSCAR", "CONTCAR"):
            path = directory / filename
            path.write_text(path.read_text().replace("Pt C O\n1 1 1", "Pt C\n1 2"))
            args[role]["expected_" + filename.lower() + "_sha256"] = sha256(
                path.read_bytes()
            ).hexdigest()
        args[role].update(output_directory=str(directory), expected_atom_count=len(atoms))
    return args


def _call(args, tool="vasp_real_adsorption_qualify"):
    server = load_chem_mcp_server()
    request = {"server": tool.split("_")[0], "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(args, spec["inputSchema"])
    reply = server.chem_compute_call_tool(
        {**request, "execution_mode": "assist", "arguments": args}
    )
    assert reply["call_status"] == "ok", reply.get("error")
    return reply["result"]


def test_multiple_isolated_units_are_explicit_and_checked_against_atom_balance(tmp_path):
    args = _inputs(tmp_path)
    for count in (None, 3):
        result = _call(args if count is None else dict(args, isolated_reference_units=count))
        assert "adsorption_reference_composition_mismatch" in result["report"]["blockers"]
        assert result["report"]["adsorption_energy_ev"] is None
        assert result["report"]["adsorption_energy_ev_per_reference_unit"] is None
    result = _call(dict(args, isolated_reference_units=2))
    assert result["status"] == "PASS", result
    assert not result["publication_ready"]
    assert result["report"]["adsorption_energy_ev"] == pytest.approx(-0.8)
    assert result["report"]["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-0.4)


def _series(root):
    args = _inputs(root)
    covered = args.pop("slab_adsorbate")
    covered.update(isolated_reference_units=2, adsorbed_faces=2)
    single = dict(
        covered,
        isolated_reference_units=1,
        adsorbed_faces=1,
        task_id="single",
        execution_evidence_ref="execution.single",
        expected_atom_count=2,
        output_directory=str(_write_run(root, "single", -12.1, atoms=(0, 1))),
    )
    for role in (args["clean_slab"], covered, single):
        for name in ("POSCAR", "CONTCAR"):
            path = Path(role["output_directory"]) / name
            lines = path.read_text().splitlines()
            lines[2:5] = ["3 0 0", "1 20 0", "1 0 4"]
            path.write_text("\n".join(lines) + "\n")
            role["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        _sync_force_positions(Path(role["output_directory"]))
    missing = dict(covered, task_id="missing", output_directory=str(root / "missing"))
    args.update(
        slab_adsorbate=[single, missing, covered], periodic_boundary_flags=[True, False, True]
    )
    return args


def test_qualified_tasks_share_reads_and_keep_face_basis_and_original_sources(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = _series(project)
    reads = Counter()
    read = Path.read_bytes

    def tracked(path):
        if path.name == "OUTCAR":
            reads[path.parent.name] += 1
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", tracked)
    result = _call(args)
    assert result["status"] == "partial", result
    assert reads["clean_slab"] == reads["isolated_adsorbate"] == 1
    assert result["references"]["projected_area_angstrom2"] == pytest.approx(12)
    single, missing, double = result["rows"]
    assert single["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-0.6)
    assert double["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-0.4)
    assert double["adsorption_energy_ev_per_adsorbed_angstrom2"] == pytest.approx(-0.8 / 24)
    assert missing["blockers"] and "adsorption_energy_ev" not in missing
    table = list(csv.DictReader(io.StringIO(result["csv"])))
    assert table[1]["task_id"] == "missing" and not table[1]["adsorption_energy_ev"]
    assert float(table[2]["adsorption_energy_ev"]) == pytest.approx(-0.8)
    assert table[2]["counts"] == "[1, 2]" and float(table[2]["isolated_adsorbate_energy_ev"]) == -1.5
    assert table[2]["clean_slab_output_directory"] == args["clean_slab"]["output_directory"]
    doc = result["document"]
    file = dict(project_root=str(project), path="comparison.plot.json")
    assert (
        _call(dict(file, operation="save", document=doc), "visualization_scientific_plot")["status"]
        == "saved"
    )
    loaded = _call(dict(file, operation="load"), "visualization_scientific_plot")["document"]
    first, second = loaded["datasets"]
    assert first["points"][0]["y"] == pytest.approx(-0.6)
    assert second["points"][0]["x"] == 3
    assert second["points"][0]["y"] == pytest.approx(-0.4)
    source = second["source"]
    assert (
        source["point_sources"]["3"]["contcar_sha256"]
        == args["slab_adsorbate"][2]["expected_contcar_sha256"]
    )
    assert source["analysis_input_identity"]["references"]["clean_slab"]["energy_ev"] == -10


def test_unmatched_surface_or_coverage_not_plotted(tmp_path):
    args = _series(tmp_path)
    single, _, double = args["slab_adsorbate"]
    del single["adsorbed_faces"]
    single.update(coverage_known=False)
    double.update(isolated_reference_units=1)
    path = Path(double["output_directory"]) / "CONTCAR"
    path.write_text(path.read_text().replace("3 0 0", "4 0 0"))
    double["expected_contcar_sha256"] = sha256(path.read_bytes()).hexdigest()
    result = _call(args)
    assert result["status"] == "blocked" and "document" not in result
    assert {"adsorbed_faces_required", "surface_coverage_unknown"} <= set(
        result["rows"][0]["blockers"]
    )
    assert {"covered_clean_cell_mismatch", "adsorption_reference_composition_mismatch"} <= set(
        result["rows"][2]["blockers"]
    )


def test_unmarked_plane_does_not_default_to_first_two_vectors(tmp_path):
    args = _series(tmp_path)
    del args["periodic_boundary_flags"]
    result = _call(args)
    assert "document" not in result and result["references"]["projected_area_angstrom2"] is None
    assert result["rows"][0]["energy_ev"] == pytest.approx(-12.1)
    assert "shared_surface_basis_unavailable" in result["rows"][0]["blockers"]


def _observed_method(item, blocks, *, gga="PE", channels=None, spin=1):
    path = Path(item["output_directory"]) / "vasprun.xml"
    old = path.read_text().split("<calculation>", 1)[1]
    atomtypes = "".join(f"<rc><c>{n}</c><c>{s}</c></rc>" for s, n in blocks)
    tags = f'<i name="GGA">{gga}</i><i name="ISPIN">{spin}</i>'
    if channels is not None:
        tags += '<i name="LDAU">T</i><i name="LDAUTYPE">2</i>'
        tags += "".join(f'<v name="{tag}">{v}</v>' for tag, v in channels.items())
    else:
        tags += '<i name="LDAU">F</i>'
    path.write_text(
        f'<modeling><parameters>{tags}</parameters><atominfo><array name="atomtypes">'
        f'<set>{atomtypes}</set></array></atominfo><calculation>{old}'
    )


def test_xml_method_conflicts_keep_raw_terms_out_of_series_and_single_delta(tmp_path):
    args = _series(tmp_path)
    single, _, double = args["slab_adsorbate"]
    _observed_method(args["clean_slab"], [("Pt", 1)], channels=dict(LDAUL="2", LDAUU="3.5"))
    _observed_method(single, [("Pt", 1), ("C", 1)], channels=dict(LDAUL="2 -1", LDAUU="0 3.5"))
    _observed_method(double, [("Pt", 1), ("C", 2)], gga="91", channels=dict(LDAUL="2 -1", LDAUU="3.5 0"))
    result = _call(args)
    assert result["status"] == "blocked" and "document" not in result
    first, _, last = result["rows"]
    assert first["energy_ev"] == -12.1 and "adsorption_energy_ev" not in first
    assert first["blockers"] == ["adsorption_method_mismatch:LDAUU:Pt"]
    assert last["blockers"] == ["adsorption_method_mismatch:GGA"]
    review = first["method_review"]
    assert review["runs"]["isolated_adsorbate"]["source"] == "not_observed"
    assert review["runs"]["slab_adsorbate"]["task_id"] == "single"
    assert review["conflicts"] == [dict(roles=["clean_slab", "slab_adsorbate"], element="Pt",
                                        tag="LDAUU", values=[3.5, 0.0])]
    rows = list(csv.DictReader(io.StringIO(result["csv"])))
    assert json.loads(rows[0]["method_conflicts"]) == review["conflicts"]
    single.pop("adsorbed_faces")
    single.pop("isolated_reference_units")
    del args["periodic_boundary_flags"]
    report = _call(dict(args, slab_adsorbate=single))["report"]
    assert report["energy_terms_ev"]["slab_adsorbate"] == -12.1
    assert report["adsorption_energy_ev"] is None and report["method_review"] == review


def test_reordered_blocks_match_effective_u_not_slot_or_gas_spin(tmp_path):
    args = _series(tmp_path)
    single, _, double = args["slab_adsorbate"]
    for name in ("POSCAR", "CONTCAR"):
        path = Path(single["output_directory"]) / name
        lines = path.read_text().splitlines()
        lines[5] = "C Pt"
        lines[9], lines[10] = lines[10], lines[9]
        path.write_text("\n".join(lines) + "\n")
        single["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
    _sync_force_positions(Path(single["output_directory"]))
    _observed_method(args["clean_slab"], [("Pt", 1)], channels=dict(LDAUL="2", LDAUU="4", LDAUJ=".5"))
    _observed_method(args["isolated_adsorbate"], [("C", 1)], spin=2)
    _observed_method(single, [("C", 1), ("Pt", 1)],
                     channels=dict(LDAUL="-1 2", LDAUU="9 3.5", LDAUJ="2*0"))
    # The other task's XML declares an order inconsistent with its own POSCAR and CONTCAR.
    _observed_method(double, [("C", 2), ("Pt", 1)], channels=dict(LDAUL="-1 2", LDAUU="0 3.5"))
    result = _call(args)
    first, _, last = result["rows"]
    assert first["adsorption_energy_ev"] == pytest.approx(-.6)
    assert first["method_review"]["runs"]["slab_adsorbate"]["species_order"] == ["C", "Pt"]
    assert last["blockers"] == ["slab_adsorbate:xml_species_blocks_mismatch"]
    assert result["document"]["datasets"][0]["points"][0]["x"] == 1


def test_directory_alias_cannot_assign_two_face_counts_to_one_result(tmp_path):
    import shutil

    args = _series(tmp_path)
    single, _, double = args["slab_adsorbate"]
    alias = tmp_path / "archive"
    alias.symlink_to(tmp_path / "single", target_is_directory=True)
    moved = dict(single, output_directory=str(alias), task_id="swapped",
                 execution_evidence_ref="execution.swapped", adsorbed_faces=2)
    args["slab_adsorbate"] = [single, moved, double]
    result = _call(args)
    assert result["status"] == "partial"
    for row in result["rows"][:2]:
        assert row["blockers"] == ["ambiguous_covered_output_directory"]
        assert row["sharing_task_ids"] == ["single", "swapped"]
        assert row["energy_ev"] == -12.1 and "adsorption_energy_ev" not in row
    key = "adsorption_energy_ev_per_adsorbed_angstrom2"
    assert result["rows"][0]["declared_basis_only"][key] == pytest.approx(-.05)
    assert result["rows"][1]["declared_basis_only"][key] == pytest.approx(-.025)
    assert result["rows"][1]["requested_output_directory"] == str(alias)
    assert result["rows"][1]["output_directory"] == single["output_directory"]
    table = list(csv.DictReader(io.StringIO(result["csv"])))
    assert json.loads(table[0]["sharing_task_ids"]) == ["single", "swapped"]
    assert table[1]["requested_output_directory"] == str(alias)
    assert not table[1]["adsorption_energy_ev_per_adsorbed_angstrom2"]
    [dataset] = result["document"]["datasets"]
    assert [pt["x"] for pt in dataset["points"]] == [3]

    # Even two declared face conventions for one task ID are review-only.
    moved["task_id"] = single["task_id"]
    repeated = _call(args)["rows"][1]
    assert "ambiguous_task_id" in repeated["blockers"] and repeated["status"] == "excluded"
    assert repeated["declared_basis_only"][key] == pytest.approx(-.025)
    moved["task_id"] = "swapped"

    # The expected POSCAR disqualifies the erroneous association independently.
    moved["expected_poscar_sha256"] = "0" * 64
    first, second, _ = _call(args)["rows"]
    assert first["status"] == "review"
    assert "slab_adsorbate:poscar_hash_mismatch" in second["blockers"]

    # Identical energies and structures alone do not prove shared output identity.
    separate = shutil.copytree(tmp_path / "single", tmp_path / "another")
    moved.update(output_directory=str(separate), expected_poscar_sha256=single["expected_poscar_sha256"])
    assert _call(args)["status"] == "review"


def test_builder_to_initial_site_ticks_and_reopened_energy_plot(tmp_path, monkeypatch):
    from itertools import pairwise
    from xml.etree import ElementTree as ET

    from ase.io import read
    from chem_compute_core.scientific_plot import ScientificPlot
    from chem_compute_core.scientific_plot_render import build_figure

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = _inputs(project)
    slab, atom = project / "bare", project / "atom.xyz"
    slab.write_text("Pt\n1\n6 0 0\n0 6 0\n0 0 20\nPt\n2\nCartesian\n1 2 5\n3.5 2 5\n")
    atom.write_text("1\ncarbon\nC 0 0 0\n")

    def collect(item, directory, content):
        for name in ("POSCAR", "CONTCAR"):
            (directory / name).write_bytes(content)
            item["expected_" + name.lower() + "_sha256"] = sha256(content).hexdigest()
        atoms = read(directory / "POSCAR", format="vasp")
        item.update(expected_atom_count=len(atoms), output_directory=str(directory))
        output = directory / "OUTCAR"
        lines = output.read_text().splitlines()
        rows = [f"{i} {x} {y} {z} 0 0 0" for i, (x, y, z) in enumerate(atoms.positions, 1)]
        output.write_text("\n".join(lines[:3] + rows + lines[-4:]) + "\n")
        xml = ET.parse(directory / "vasprun.xml")
        forces = xml.find("./calculation/varray")
        for row in list(forces):
            forces.remove(row)
        for _ in atoms:
            ET.SubElement(forces, "v").text = "0 0 0"
        xml.write(directory / "vasprun.xml")

    collect(args["clean_slab"], _write_run(project, "bare-run", -10), slab.read_bytes())
    items = []
    for name, anchor, energy in (("one", [1], -11.7), ("two", [0, 1], -11.9)):
        directory = _write_run(project, name, energy)
        built = _call(dict(
            slab_path=str(slab), adsorbate_path=str(atom), output_dir=str(directory / "poses"), height=1.8,
            placement=dict(site_indices=anchor, molecule_index=0, molecule_axis=[0, 0, 1], direction="surface_normal"),
        ), "structure_build_adsorption_sites")
        item = dict(args["slab_adsorbate"], task_id=name, isolated_reference_units=1, adsorbed_faces=1,
                    execution_evidence_ref="exec." + name, candidate_manifest_path="poses/adsorption_candidates.json")
        collect(item, directory, Path(built["candidates"][0]["path"]).read_bytes())
        items.append(item)
    # An unrelated archived task has no manifest. It is not assigned to a nearby site.
    double = dict(items[0], task_id="other", isolated_reference_units=2, execution_evidence_ref="exec.other")
    collect(double, _write_run(project, "other", -13.2),
            slab.read_text().replace("Pt\n2\n", "Pt C\n2 2\n").encode() + b"1 2 6.8\n3.5 2 6.8\n")
    args.update(slab_adsorbate=[*items, double], periodic_boundary_flags=[True, True, False])
    result = _call(args)
    assert result["status"] == "review", result["rows"]
    config = dict(args, configuration_only=True, slab_adsorbate=items)
    del config["clean_slab"], config["isolated_adsorbate"]
    relative = _call(config)
    assert relative["configuration_comparison"]["delta_ev_per_cell"] == pytest.approx(-.2)
    assert relative["rows"][1]["substrate_indices_1based"] == [1, 2]
    assert "Energy only" in relative["configuration_comparison"]["site_interpretation"]
    config["endpoint_check"] = dict(same_order=True, ranges={"C-Pt": [.6, 1.2], "Pt-Pt": [.5, 1.35]},
                                    symprec_A=1e-4)
    distinct = _call(config)["endpoint_summary"]
    assert distinct["by_final_contacts"] == {"top_like": [1], "bridge_like": [2]}
    assert distinct["geometry_equivalence"]["groups"] == [[1], [2]]
    assert distinct["original_label_review_indices"] == []
    one, two, other = result["rows"]
    assert one["initial_site"]["slab_atoms_1based"] == [2]
    assert two["initial_site"]["source_sha256"] == "sha256:" + sha256(slab.read_bytes()).hexdigest()
    assert two["initial_site"]["clean_reference_byte_matches"] == ["POSCAR", "CONTCAR"]
    assert other["initial_site"]["status"] == "unverified"
    assert other["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-.1)
    table = list(csv.DictReader(io.StringIO(result["csv"])))
    assert [r["initial_site_type"] for r in table] == ["top", "bridge", ""]
    assert table[1]["initial_slab_atoms_1based"] == "[1, 2]"
    file = dict(project_root=str(project), path="sites.plot.json")
    _call(dict(file, operation="save", document=result["document"]), "visualization_scientific_plot")
    saved = _call(dict(file, operation="load"), "visualization_scientific_plot")["document"]
    plot = ScientificPlot.model_validate(saved)
    assert plot.x_axis.tick_labels == {1: "one\ntop 2", 2: "two\nbridge 1+2", 3: "other\n?"}
    assert "initial site" in plot.x_axis.label and len(plot.datasets) == 2
    assert plot.datasets[0].source.point_sources["2"]["initial_site"] == two["initial_site"]
    figure = build_figure(plot)
    figure.canvas.draw()
    boxes = [label.get_window_extent() for label in figure.axes[0].get_xticklabels()]
    assert all(not a.overlaps(b) for a, b in pairwise(boxes))
    assert all(box.y0 >= 0 and box.x0 >= 0 and box.x1 < figure.bbox.x1 for box in boxes)
    # Two different initial declarations reach the very same bridge geometry.
    # Match both hashes and the builder map; do not transfer the label by row order.
    moved = project / "one" / "CONTCAR"
    moved.write_bytes((project / "two" / "CONTCAR").read_bytes())
    items[0]["expected_contcar_sha256"] = sha256(moved.read_bytes()).hexdigest()
    args["endpoint_check"] = dict(same_order=True, ranges={"C-Pt": [.6, 1.2], "Pt-Pt": [.5, 1.35]})
    mismatch = _call(args)
    first = mismatch["rows"][0]
    assert first["endpoint_frame"]["status"] == "conflict"
    assert first["endpoint_frame"]["max_position_delta_ang"] == pytest.approx(1.25)
    assert first["final_site"]["assessment"] == "unverified"
    assert first["final_site"]["contcar_only"]["assessment"] == "bridge_like"
    assert first["energy_ev"] == -11.7 and "adsorption_energy_ev" not in first
    assert first["qualification_status"] == "blocked"

    def sync_last_force_table():
        output = moved.with_name("OUTCAR")
        lines = output.read_text().splitlines()
        positions = read(moved, format="vasp").positions
        lines[3:6] = [f"{x} {y} {z} 0 0 0" for x, y, z in positions]
        output.write_text("\n".join(lines) + "\n")

    sync_last_force_table()
    force_path = moved.with_name("OUTCAR")
    complete = force_path.read_text()
    for altered, status in (
        (complete.split(" reached required accuracy")[0], "unconfirmed"),
        (complete + " Iteration      2(   1)\n", "missing"),
        (" VRHFIN =Pt:\n VRHFIN =O:\n ions per type = 2 1\n" + complete, "conflict"),
        (" direct lattice vectors   reciprocal lattice vectors\n7 0 0\n0 6 0\n0 0 20\n" + complete, "conflict"),
    ):
        force_path.write_text(altered)
        review = _call(args)
        assert review["rows"][0]["endpoint_frame"]["status"] == status
        assert review["rows"][0]["final_site"]["assessment"] == "unverified"
        assert review["endpoint_summary"]["by_final_contacts"]["bridge_like"] == [2]
    force_path.write_text(complete)
    result = _call(args)
    first, second, missing = result["rows"]
    assert first["initial_site"]["type"] == "top" and second["initial_site"]["type"] == "bridge"
    for row in (first, second):
        end = row["final_site"]
        assert end["assessment"] == "bridge_like", end
        assert end["denticity"] == 1 and len(end["contacts"]) == 2
        assert end["endpoint_identity"]["source_poscar_sha256"] == row["contcar_sha256"]
        assert end["endpoint_identity"]["reference_sha256"] == row["poscar_sha256"]
    assert first["final_site"]["endpoint_identity"]["retain_original_label"] is False
    assert second["final_site"]["endpoint_identity"]["retain_original_label"] is True
    assert missing["final_site"]["assessment"] == "unverified"
    table = list(csv.DictReader(io.StringIO(result["csv"])))
    assert table[0]["final_contact_assessment"] == "bridge_like"
    assert json.loads(table[0]["final_site"]) == first["final_site"]
    plot = ScientificPlot.model_validate(result["document"])
    assert plot.datasets[0].source.point_sources["1"]["final_site"] == first["final_site"]
    assert "top > bridge_like" in plot.x_axis.tick_labels[1]
    summary = result["endpoint_summary"]
    assert summary["by_final_contacts"] == {"bridge_like": [1, 2], "unverified": [3]}
    assert summary["original_label_review_indices"] == [1, 3]
    assert summary["energy_review_indices"] == [1, 2, 3]
    assert "Review initial site labels: 2/3" in plot.title
    figure = build_figure(plot)
    figure.canvas.draw()
    assert figure.axes[0].title.get_window_extent().y1 <= figure.bbox.y1
    # The two initial sites reached the same geometry at different energies.
    assert "geometry_equivalence" not in summary
    args["endpoint_check"]["symprec_A"] = 1e-4
    matched = _call(args)
    geometry = matched["endpoint_summary"]["geometry_equivalence"]
    assert geometry["groups"] == [[1, 2]]
    assert geometry["skipped"] == [{"index": 3, "reason": "unverified"}]
    [audit] = geometry["energy_reviews"]
    assert audit["indices"] == [1, 2] and audit["raw_range_ev_per_cell"] == pytest.approx(.2)
    assert [r["task_id"] for r in audit["records"]] == ["one", "two"]
    assert all(r["energy_alignment"]["status"] == "unindexed" for r in audit["records"])
    # Same geometries and numeric energies do not establish a common ionic step.
    header, block = complete.split("TOTAL-FORCE", 1)
    for text, reason in (
        (complete.replace(" reached required accuracy", " TOTAL-FORCE" + block.split(" free")[0]
                          + " reached required accuracy"), "outcar_toten_precedes_terminal_force_table"),
        (header + "Iteration 2( 1)\n TOTAL-FORCE" + block, "relaxation_vasprun_ionic_step_mismatch"),
    ):
        force_path.write_text(text)
        replay = _call(args)
        [audit] = replay["endpoint_summary"]["geometry_equivalence"]["energy_reviews"]
        assert audit["indices"] == [1, 2] and audit["unresolved_energy_indices"] == [1]
        assert audit["records"][0]["energy_alignment"]["blockers"] == [reason]
        assert "raw_range_ev_per_cell" not in audit and "adsorption_energy_ev" not in replay["rows"][0]
        assert replay["rows"][0]["energy_ev"] == -11.7
    force_path.write_text(complete)
    assert [r["energy_ev"] for r in matched["rows"]] == [r["energy_ev"] for r in result["rows"]]
    assert matched["rows"][1]["final_site"]["geometry_group_indices"] == [1, 2]
    relative = _call(config)
    assert relative["endpoint_summary"]["geometry_equivalence"]["groups"] == [[1, 2]]
    assert relative["endpoint_summary"]["original_label_review_indices"] == [1]
    assert "energy_review_indices" not in relative["endpoint_summary"]
    assert "same final geometry" in relative["configuration_comparison"]["site_interpretation"]
    assert relative["configuration_comparison"]["delta_ev_per_cell"] == pytest.approx(-.2)
    # Same terminal bytes, different source partition: the endpoints were
    # not tested against each other. Do not override the energy blocker.
    other_slab = project / "other-bare"
    other_slab.write_text(slab.read_text().replace("Pt", "second source", 1))
    alternative = _call(dict(
        slab_path=str(other_slab), adsorbate_path=str(atom), output_dir=str(project / "two" / "alternative"),
        height=1.8, placement=dict(site_indices=[0, 1], molecule_index=0, molecule_axis=[0, 0, 1],
                                  direction="surface_normal"),
    ), "structure_build_adsorption_sites")
    assert Path(alternative["candidates"][0]["path"]).read_bytes() == moved.read_bytes()
    separate = dict(items[1], candidate_manifest_path="alternative/adsorption_candidates.json")
    split = _call(dict(config, slab_adsorbate=[items[0], separate]))
    assert split["endpoint_summary"]["geometry_equivalence"]["groups"] == [[1], [2]]
    pair = split["configuration_comparison"]
    assert "Identical CONTCAR bytes" in pair["site_interpretation"]
    assert "no cross-partition geometry comparison" in pair["site_interpretation"]
    assert "changed_builder_sources" in pair["blockers"] and "delta_ev_per_cell" not in pair
    # Old files with known substrate rows but no builder manifest still carry
    # the matched contacts. Their geometry cannot authenticate a seed label.
    legacy_items = [dict(item) for item in items]
    for item in legacy_items:
        item.pop("candidate_manifest_path")
    legacy = dict(config, slab_adsorbate=legacy_items, substrate_indices_1based=[1, 2])
    mapped = _call(legacy)
    first_moved = mapped["rows"][0]
    assert "initial_site" not in first_moved
    contact = first_moved["final_site"]
    assert contact["mapping_source"] == "declared_substrate_rows"
    assert contact["assessment"] == "bridge_like"
    assert len(contact["initial_contact_metrics"]) == 1 and len(contact["contacts"]) == 2
    assert "site_migration" in contact["endpoint_identity"]["events"]
    assert mapped["endpoint_summary"]["original_label_review_indices"] == [1, 2]
    assert "same final geometry" in mapped["configuration_comparison"]["site_interpretation"]
    assert mapped["configuration_comparison"]["delta_ev_per_cell"] == pytest.approx(-.2)
    # A task-local partition also binds old directories in an absolute
    # adsorption series. Missing evidence never borrows another row's map.
    local = [dict(item, substrate_indices_1based=[1, 2]) for item in legacy_items]
    old = _call(dict(args, slab_adsorbate=[*local, double]))
    assert old["endpoint_summary"]["geometry_equivalence"]["groups"] == [[1, 2]]
    assert old["endpoint_summary"]["by_final_contacts"]["unverified"] == [3]
    assert all("initial_site" not in r for r in old["rows"][:2])
    assert [r["adsorption_energy_ev"] for r in old["rows"]] == [r["adsorption_energy_ev"] for r in matched["rows"]]
    assert all(json.loads(r["final_site"])["geometry_group_indices"] == [1, 2]
               for r in list(csv.DictReader(io.StringIO(old["csv"])))[:2])
    plot = ScientificPlot.model_validate(old["document"])
    assert "Possible repeated endpoints" in plot.title
    figure = build_figure(plot)
    figure.canvas.draw()
    assert figure.axes[0].title.get_window_extent().y1 <= figure.bbox.y1
    wrong = _call(dict(args, slab_adsorbate=[dict(local[0], substrate_indices_1based=[1, 3]), legacy_items[1]]))
    assert [r["final_site"]["reason"] for r in wrong["rows"]] == [
        "unverified_clean_partition", "initial_site_unverified",
    ]
    assert not wrong["endpoint_summary"]["geometry_equivalence"]["groups"]
    assert wrong["endpoint_summary"]["raw_energy_indices"] == [1, 2]
    # No manifests, gas, names or user-supplied partitions. Ordered initial
    # substrate matches suggest the masks, not the identity of a final site.
    anonymous = project / "anonymous"
    for n, folder in enumerate(("one", "bare-run", "two")):
        target = anonymous / str(n)
        target.mkdir(parents=True)
        for name in ("POSCAR", "CONTCAR", "OUTCAR", "vasprun.xml"):
            (target / name).write_bytes((project / folder / name).read_bytes())
    inventory = dict(task_id="archives", reference_review_only=True, clean_search_root=str(anonymous))
    seen = _call(inventory)
    assert seen["endpoint_summary"]["candidate_indices"] == [1, 3]
    assert "final_site" not in seen["records"][0]["endpoint_candidate"]
    assert all(h["reasons"] == ["isolated_missing"] for h in seen["hypotheses"])
    assert all("substrate_indices_1based" not in h["partial_review_arguments"] for h in seen["hypotheses"])
    inventory.update(periodic_boundary_flags=[True, True, False], endpoint_check=args["endpoint_check"])
    endpoints = _call(inventory)
    geometry = endpoints["endpoint_summary"]["geometry_equivalence"]
    assert geometry["groups"] == [[1, 3]] and "energy_reviews" not in geometry
    assert endpoints["adsorption_energy_ev"] is None
    candidate = endpoints["records"][0]["endpoint_candidate"]
    assert candidate["substrate_indices_1based"] == [1, 2] and candidate["relaxed_clean"] == 2
    assert candidate["final_site"]["mapping_source"] == "ordered_archive_substrate_match"
    assert "site_migration" in candidate["final_site"]["endpoint_identity"]["events"]
    assert candidate["final_site"]["geometry_group_indices"] == [1, 3]
    [unknown] = endpoints["endpoint_summary"]["repeat_settings"]
    assert not unknown["method_conflicts"] and "GGA" in unknown["missing_or_ambiguous"]["1"]
    # A newly recovered gas record can affect reference eligibility but not
    # whether two covered endpoints match. Only compare their own settings.
    for i, gga, mesh, spin in ((0, "PE", 5, 1), (2, "91", 7, 2)):
        path = anonymous / str(i) / "vasprun.xml"
        path.write_text(path.read_text().replace(
            "<modeling>", f'<modeling><parameters><i name="GGA">{gga}</i><i name="ISPIN">{spin}</i></parameters>'
            f'<kpoints><generation param="Gamma"><v name="divisions">{mesh} {mesh} 1</v>'
            '<v name="usershift">0 0 0</v></generation></kpoints>'
        ))
    before_gas = _call(inventory)["endpoint_summary"]
    (anonymous / "3").mkdir()
    for name in ("POSCAR", "CONTCAR", "OUTCAR", "vasprun.xml"):
        (anonymous / "3" / name).write_bytes((project / "isolated_adsorbate" / name).read_bytes())
    recovered = _call(inventory)
    assert recovered["endpoint_summary"] == before_gas
    assert before_gas["geometry_equivalence"]["groups"] == [[1, 3]]
    [review] = before_gas["repeat_settings"]
    assert {c["tag"] for c in review["method_conflicts"]} == {"GGA", "k_mesh"}
    assert review["xml_parameter_differences"] == [dict(tag="ISPIN", values={"1": "1", "3": "2"})]
    assert all("review_method_or_sampling" in h["reasons"] for h in recovered["hypotheses"])
    assert recovered["adsorption_energy_ev"] is None
    # Replacing the initial file invalidates the ordered parent match.
    path = anonymous / "0" / "POSCAR"
    lines = path.read_text().splitlines()
    lines[-3], lines[-2] = lines[-2], lines[-3]
    path.write_text("\n".join(lines) + "\n")
    assert "endpoint_candidate" not in _call(inventory)["records"][0]
    for key, changed in (("candidate_manifest_path", "missing.json"), ("expected_poscar_sha256", "0"*64)):
        broken = _call(dict(legacy, slab_adsorbate=[dict(legacy_items[0], **{key: changed}), legacy_items[1]]))
        assert broken["rows"][0]["final_site"]["assessment"] == "unverified"
        assert broken["rows"][0]["energy_ev"] == -11.7
    # A periodic image still matches, but a height change at the same contact type does not.
    from ase.io import write

    atoms = read(moved, format="vasp")
    atoms.positions[-1] += atoms.cell[0]
    for dz, expected in ((0., [[1, 2]]), (.05, [[1], [2]])):
        atoms.positions[-1, 2] += dz
        write(moved, atoms, format="vasp", direct=True)
        items[0]["expected_contcar_sha256"] = sha256(moved.read_bytes()).hexdigest()
        if dz:
            sync_last_force_table()
        check = _call(args)["endpoint_summary"]
        assert check["by_final_contacts"]["bridge_like"] == [1, 2]
        assert check["geometry_equivalence"]["groups"] == expected
    # Rebase wrapped cells using all slab rows, never the adsorbate.
    shifted = read(project / "two" / "CONTCAR", format="vasp")
    shifted.positions += [3.2, .3, .1]
    shifted.wrap()
    for atom, expected in ((None, [[1, 2]]), (-1, [[1], [2]]), (0, [[1], [2]])):
        frame = shifted.copy()
        if atom is not None:
            frame.positions[atom, 2] += .05
        write(moved, frame, format="vasp", direct=True)
        saved = moved.read_bytes()
        items[0]["expected_contcar_sha256"] = sha256(saved).hexdigest()
        sync_last_force_table()
        checked = _call(config)
        assert moved.read_bytes() == saved
        geometry = checked["endpoint_summary"]["geometry_equivalence"]
        assert geometry["groups"] == expected
        assert bool(geometry["slab_alignments"]) == (atom != 0)
        assert checked["configuration_comparison"]["delta_ev_per_cell"] == pytest.approx(-.2)
    items[0]["expected_contcar_sha256"] = "0" * 64
    assert _call(args)["rows"][0]["final_site"]["reason"] == "final_hash_unverified"
    items[1]["candidate_manifest_path"] = str(project / "one" / "poses" / "adsorption_candidates.json")
    stale = _call(args)["rows"][1]
    assert stale["initial_site"]["status"] == "unverified" and "type" not in stale["initial_site"]
    assert stale["adsorption_energy_ev"] == pytest.approx(-.4)


def test_detached_svg_names_reference_pair_without_printing_paths(tmp_path, monkeypatch):
    from xml.etree import ElementTree as ET

    from chem_compute_core.scientific_plot import ScientificPlot
    from chem_compute_core.scientific_plot_render import build_figure

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    keys = []
    for name, ref in (("first", "a"), ("moved", "a"), ("other", "b")):
        root = project / name
        root.mkdir()
        args = _series(root)
        args["reference_state_ref"] = f"local/reference/{ref}"
        args["clean_slab"]["task_id"] = "unprinted/bare"
        result = _call(args)
        key = result["references"]["reference_pair_id"]
        keys.append(key)
        assert all(row["reference_pair_id"] == key for row in csv.DictReader(io.StringIO(result["csv"])))
        if name == "moved":
            continue
        doc = result["document"]
        location = dict(project_root=str(project), path=name + ".plot.json")
        _call(dict(location, operation="save", document=doc), "visualization_scientific_plot")
        exported = _call(dict(location, operation="export", formats=["svg"], output_stem=name),
                         "visualization_scientific_plot")
        assert exported["status"] == "exported"
        svg = ET.parse(project / (name + ".svg"))
        text = " ".join(node.text or "" for node in svg.findall(".//{*}text"))
        assert "Clean: Pt" in text and "Ref: C" in text and key in text
        assert "unprinted/" not in text and "local/reference/" not in text and str(project) not in text
        figure = build_figure(ScientificPlot.model_validate(doc))
        figure.canvas.draw()
        axis = figure.axes[0]
        title = axis.title.get_window_extent()
        assert 0 <= title.x0 < title.x1 <= figure.bbox.x1
        assert axis.bbox.y1 <= title.y0 < title.y1 <= figure.bbox.y1
    assert keys[0] == keys[1] and keys[1] != keys[2]


def test_single_and_series_use_the_same_slab_basis_not_the_gas_box(tmp_path):
    args = _series(tmp_path)
    single = args["slab_adsorbate"][0]
    args["slab_adsorbate"] = [single]

    def compare():
        item = {k: v for k, v in single.items() if k not in ("isolated_reference_units", "adsorbed_faces")}
        report = _call(dict(args, slab_adsorbate=item))["report"]
        [row] = _call(args)["rows"]
        assert row["surface_review"] == report["surface_review"]
        assert row["blockers"] == report["blockers"]
        assert row.get("adsorption_energy_ev") == report["adsorption_energy_ev"]
        return report

    baseline = compare()
    assert baseline["qualification_status"] == "pass"
    review = baseline["surface_review"]
    assert review["substrate_mask_check"] == {"Pt": "same_masks_at_same_direct_sites"}
    assert review["poscar_direct_mask_counts"]["isolated_adsorbate"] == {"C": {"TTT": 1}}
    for old, new, blocker in (
        ("3 0 0", "4 0 0", "covered_clean_cell_mismatch"),
        ("T T F", "F T T", "covered_clean_constraint_mismatch"),
    ):
        for name in ("POSCAR", "CONTCAR"):
            path = Path(single["output_directory"]) / name
            text = path.read_text()
            path.write_text(text.replace(old, new))
            single["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        report = compare()
        assert blocker in report["blockers"]
        assert report["energy_terms_ev"] == baseline["energy_terms_ev"]
        assert report["adsorption_energy_ev"] is None
        for name in ("POSCAR", "CONTCAR"):
            path = Path(single["output_directory"]) / name
            path.write_text(path.read_text().replace(new, old))
            single["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()


def test_increment_requires_unique_adjacent_same_face_task_and_compatible_outputs(tmp_path):
    import shutil

    args = _series(tmp_path)
    one, _, two = args["slab_adsorbate"]
    key = "incremental_adsorption_energy_ev"

    def compare(*others):
        result = _call(dict(args, slab_adsorbate=[two, *others]))
        row = result["rows"][0]
        assert row["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-.4)
        exported = next(csv.DictReader(io.StringIO(result["csv"])))
        assert json.loads(exported["increment"]) == row["increment"]
        if key in row:
            assert float(exported[key]) == row[key]
        else:
            assert not exported[key]
        return result["rows"]

    assert compare()[0]["increment"]["reason"] == "missing_previous_coverage"
    assert compare(one)[0]["increment"]["reason"] == "no_matching_face_count"
    two["adsorbed_faces"] = 1
    last, first = compare(one)
    assert first[key] == pytest.approx(-.6)
    assert first["increment"]["from_task_id"] == args["clean_slab"]["task_id"]
    assert last[key] == pytest.approx(-.2)
    assert last["increment"]["from_task_id"] == one["task_id"]
    assert last["increment"]["from_index"] == 2

    alternative = shutil.copytree(one["output_directory"], tmp_path / "alternative")
    other = dict(one, output_directory=str(alternative), task_id="alternative", execution_evidence_ref="alt")
    row = compare(one, other)[0]
    assert key not in row and row["increment"]["reason"] == "ambiguous_previous_coverage"
    excluded = compare(dict(one, expected_poscar_sha256="0" * 64))[0]
    assert key not in excluded and excluded["increment"]["reason"] == "excluded_previous_coverage"

    # Neither XML reference records GGA; only the pair exposes this mismatch.
    _observed_method(one, [("Pt", 1), ("C", 1)])
    _observed_method(two, [("Pt", 1), ("C", 2)], gga="91")
    last, first = compare(one)
    assert key not in last and last["increment"]["reason"] == "incompatible_adjacent_runs"
    assert last["increment"]["method_conflicts"][0]["tag"] == "GGA"
    assert first[key] == pytest.approx(-.6)


def test_increment_compares_covered_meshes_even_if_bare_sampling_is_unknown(tmp_path):
    args = _series(tmp_path)
    one, _, two = args["slab_adsorbate"]
    two["adsorbed_faces"] = 1
    args.update(slab_adsorbate=[two, one], plot_basis="coverage")

    def grid(item, mesh, shift="0 0 0"):
        xml = Path(item["output_directory"]) / "vasprun.xml"
        xml.write_text(
            f'<modeling><kpoints><generation param="Gamma"><v name="divisions">{mesh}</v>'
            f'<v name="usershift">{shift}</v></generation></kpoints><calculation>'
            + xml.read_text().split("<calculation>", 1)[1]
        )

    grid(args["isolated_adsorbate"], "1 1 1")
    grid(one, "5 1 5")
    grid(two, "5 1 5")
    key = "incremental_adsorption_energy_ev"
    assert _call(args)["rows"][0][key] == pytest.approx(-.2)
    for mesh, shift, tag in (("7 1 7", "0 0 0", "k_mesh"), ("5 1 5", ".5 0 0", "k_shift")):
        grid(two, mesh, shift)
        result = _call(args)
        last, first = result["rows"]
        assert first[key] == pytest.approx(-.6)
        assert last["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-.4)
        assert key not in last and last["increment"]["reason"] == "incompatible_adjacent_runs"
        conflict, = last["increment"]["method_conflicts"]
        assert conflict["roles"] == ["previous", "current"] and conflict["tag"] == tag
        assert not next(csv.DictReader(io.StringIO(result["csv"])))[key]


def test_coverage_plot_reopens_with_both_csv_observables_and_no_gap_interpolation(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = _series(project)
    one, _, two = args["slab_adsorbate"]
    two.update(adsorbed_faces=1)
    args.update(slab_adsorbate=[two, one])
    original = _call(args)
    args.update(plot_basis="coverage")
    result = _call(args)
    assert result["csv"] == original["csv"] and result["rows"] == original["rows"]
    file = dict(project_root=str(project), path="coverage.plot.json")
    tool = "visualization_scientific_plot"
    assert _call(dict(file, operation="save", document=result["document"]), tool)["status"] == "saved"
    plot = _call(dict(file, operation="load"), tool)["document"]
    assert plot["kind"] == "line"
    mean, step = plot["datasets"]
    assert "Mean" in mean["label"] and "Increment" in step["label"]
    assert [p["y"] for p in step["points"]] == pytest.approx([-.6, -.2])
    table = {r["index"]: r for r in csv.DictReader(io.StringIO(result["csv"]))}
    for dataset in (mean, step):
        assert [p["x"] for p in dataset["points"]] == [1, 2]
        source = dataset["source"]
        assert source["analysis_input_identity"]["references"] == result["references"]
        for pt in dataset["points"]:
            i = pt["point_id"]
            assert pt["y"] == float(table[i][source["data_note"]])
            assert source["point_sources"][i]["task_id"] == table[i]["task_id"]
    gap = _call(dict(args, slab_adsorbate=[two]))["document"]
    assert gap["kind"] == "scatter"
    [mean] = gap["datasets"]
    assert mean["points"] == [dict(point_id="1", x=2, y=pytest.approx(-.4))]
    assert mean["source"]["point_sources"]["1"]["increment"]["reason"] == "missing_previous_coverage"
    two.update(adsorbed_faces=2)
    mixed = _call(args)["document"]
    assert mixed["kind"] == "scatter" and all(len(s["points"]) == 1 for s in mixed["datasets"])


def test_covered_site_question_without_tool_name_finds_relative_energy_review():
    server = load_chem_mcp_server()

    def names(query):
        result = server.chem_compute_list_tools(dict(query=query, detail="index"))
        return [row["name"] for row in result["tools"]]

    tool = "vasp_real_adsorption_qualify"
    assert tool in names("两份覆盖结构没有气相参比,哪份更低,我能说哪个位点更稳?")
    assert tool in names("两份吸附结构哪个位点能量更低?缺什么参照?")
    assert tool not in names("两份气相分子哪个更稳定?")


def test_site_migration_energy_discovery_does_not_match_unrelated_co_spectra():
    server = load_chem_mcp_server()

    def finds(query):
        result = server.chem_compute_list_tools(dict(server="vasp", query=query, detail="index"))
        assert result["status"] == "ok"
        return any(item["name"] == "vasp_real_adsorption_qualify" for item in result["tools"])

    assert finds("CO 弛豫跑位后还能比较吸附能吗?")
    assert finds("顶位换到桥位,末态如何复核?")
    assert finds("adsorption site migration")
    assert not finds("CO 红外振动峰在哪?")
    assert not finds("NEB 势垒有多高?")


def test_legacy_folders_keep_raw_energy_separate_from_site_and_energy_gates(tmp_path):
    args = _series(tmp_path)
    one = args["slab_adsorbate"][0]
    args.update(slab_adsorbate=[one], endpoint_check=dict(same_order=True, ranges={"C-Pt": [.6, 1.2]}))
    single = dict(args, slab_adsorbate={
        k: v for k, v in one.items() if k not in ("isolated_reference_units", "adsorbed_faces")
    })
    passed = _call(single)
    assert passed["status"] == "PASS" and passed["final_site"]["assessment"] == "unverified"
    assert passed["report"]["adsorption_energy_ev"] == pytest.approx(-.6)

    bound = _call(args)["endpoint_summary"]
    assert bound["energy_review_indices"] == bound["original_label_review_indices"] == [1]
    for role in (one, args["clean_slab"], args["isolated_adsorbate"]):
        for key in ("expected_poscar_sha256", "expected_contcar_sha256", "expected_atom_count",
                    "execution_evidence_ref"):
            role.pop(key, None)
    legacy = _call(args)
    summary = legacy["endpoint_summary"]
    assert summary["raw_energy_indices"] == [1] and summary["energy_review_indices"] == []
    assert summary["by_final_contacts"] == {"unverified": [1]}
    assert "structure_adsorption_preflight" in summary["next_check"]
    [row] = legacy["rows"]
    assert row["energy_ev"] == -12.1 and "adsorption_energy_ev" not in row
    assert row["output_sha256"]["OUTCAR"] == sha256((tmp_path / "single" / "OUTCAR").read_bytes()).hexdigest()


def test_static_facets_keep_normalized_terms_separate_from_relaxed_series(tmp_path):
    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER, _static_texts

    args = _series(tmp_path)
    _, _, two = args["slab_adsorbate"]
    args["slab_adsorbate"] = [two]
    initial = _call(args)
    assert initial["rows"][0]["geometry_evidence"] == "ionic_converged"

    def mark_static(item):
        out = Path(item["output_directory"]) / "OUTCAR"
        xml = out.with_name("vasprun.xml")
        out.write_text(out.read_text().replace(IONIC_MARKER, "").replace(
            " TOTAL-FORCE", " NSW = 0\n IBRION = -1\n" + FINAL_CYCLE + " TOTAL-FORCE"
        ))
        header = _static_texts()[1].split("<calculation>", 1)[0]
        xml.write_text(header + "<calculation>" + xml.read_text().split("<calculation>", 1)[1])

    mark_static(args["isolated_adsorbate"])
    mixed = _call(args)
    [csv_row] = csv.DictReader(io.StringIO(mixed["csv"]))
    assert csv_row["isolated_adsorbate_geometry_evidence"] == "static"
    assert csv_row["clean_slab_geometry_evidence"] == csv_row["geometry_evidence"] == "ionic_converged"
    assert json.loads(csv_row["isolated_adsorbate_output_sha256"]) != initial["references"]["isolated_adsorbate"]["output_sha256"]
    assert "fixed_geometry_review" not in mixed["rows"][0]
    mark_static(args["clean_slab"])
    mark_static(two)
    static = _call(args)
    [row] = static["rows"]
    assert static["status"] == "blocked" and "document" not in static
    assert "adsorption_energy_ev" not in row and "increment" not in row
    fixed = row["fixed_geometry_review"]
    assert fixed["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-.4)
    assert fixed["reference_units_per_adsorbed_angstrom2"] == pytest.approx(2 / 24)
    [csv_row] = csv.DictReader(io.StringIO(static["csv"]))
    assert json.loads(csv_row["fixed_geometry_review"]) == fixed and not csv_row["adsorption_energy_ev"]
    two["expected_poscar_sha256"] = "0" * 64
    assert "fixed_geometry_review" not in _call(args)["rows"][0]


def test_two_surface_difference_uses_each_clean_slab_and_one_isolated_source(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first, other = _series(a), _series(b)
    one, _, _ = first["slab_adsorbate"]
    _, _, two = other["slab_adsorbate"]
    first["slab_adsorbate"] = [one]
    other.update(task_id="surface.b", slab_adsorbate=[two])
    other["clean_slab"].update(task_id="clean.b", execution_evidence_ref="exec.clean.b")
    for role in (two, other["clean_slab"]):
        for name in ("POSCAR", "CONTCAR"):
            path = Path(role["output_directory"]) / name
            path.write_text(path.read_text().replace("3 0 0", "6 0 0"))
            role["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        _sync_force_positions(Path(role["output_directory"]))
    # The clean cell has a different total, not just a different footprint.
    for name in ("OUTCAR", "vasprun.xml"):
        path = Path(other["clean_slab"]["output_directory"]) / name
        path.write_text(path.read_text().replace("-10.00000000", "-10.50000000"))

    def compare():
        result = _call(dict(first, compare_surface=other))
        assert result["rows"][0]["adsorption_energy_ev"] == pytest.approx(-.6)
        return result["surface_comparison"]

    result = compare()
    assert result["status"] == "review" and result["direction"] == "other_minus_first"
    assert result["reference_review"]["same_clean_task_and_artifacts"] is False
    assert result["other_row"]["adsorption_energy_ev"] == pytest.approx(-.3)
    assert result["difference"]["adsorption_energy_ev_per_reference_unit"] == pytest.approx(.45)
    assert result["difference"]["adsorption_energy_ev_per_adsorbed_angstrom2"] == pytest.approx(.6 / 12 - .3 / 48)
    assert not result["same_areal_density"] and not result["same_adsorbed_face_count"]

    gas = other["isolated_adsorbate"]
    path = Path(gas["output_directory"]) / "OUTCAR"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    conflict = compare()
    assert conflict["other_references"]["isolated_adsorbate"]["energy_ev"] == -1.5
    assert conflict["blockers"] == ["different_isolated_source"] and "difference" not in conflict
    path.write_bytes(original)
    _observed_method(one, [("Pt", 1), ("C", 1)])
    _observed_method(two, [("Pt", 1), ("C", 2)], gga="91")
    conflict = compare()
    assert "adsorption_method_mismatch:GGA" in conflict["blockers"] and "difference" not in conflict


def test_energy_only_checks_force_frame_without_manifest_or_endpoint_request(tmp_path):
    args = _series(tmp_path)
    item = args["slab_adsorbate"][0]
    folder = Path(item["output_directory"])
    final = folder / "CONTCAR"
    lines = final.read_text().splitlines()
    lines[10] = ".6 .5 .5 T T T"
    final.write_text("\n".join(lines) + "\n")
    item["expected_contcar_sha256"] = sha256(final.read_bytes()).hexdigest()
    item["expected_output_sha256"] = {
        n: sha256((folder / n).read_bytes()).hexdigest() for n in ("OUTCAR", "vasprun.xml")
    }

    batch = _call(args)
    row = batch["rows"][0]
    assert row["energy_ev"] == -12.1 and "adsorption_energy_ev" not in row
    assert "slab_adsorbate:relaxation_final_force_geometry_mismatch" in row["blockers"]
    assert row["endpoint_frame"]["max_position_delta_ang"] == pytest.approx(.3)
    assert json.loads(next(csv.DictReader(io.StringIO(batch["csv"])))["endpoint_frame"]) == row["endpoint_frame"]
    single = {k: v for k, v in item.items() if k not in ("isolated_reference_units", "adsorbed_faces")}
    report = _call(dict(args, slab_adsorbate=single))["report"]
    assert report["endpoint_frame"] == row["endpoint_frame"]
    assert report["energy_terms_ev"]["slab_adsorbate"] == -12.1
    assert report["adsorption_energy_ev"] is None

    # A sparse archive with no IBRION or iteration headers can still
    # contradict CONTCAR, but it cannot establish a reusable matched frame.
    diagnosis = _call(dict(workdir=str(folder)), "vasp_diagnose_convergence")
    assert "relaxation_final_force_geometry_mismatch" in diagnosis["structure_issues"]
    assert diagnosis["terminal_geometry_review"]["status"] == "needs_review"
    final.write_bytes((folder / "POSCAR").read_bytes())
    aligned = _call(dict(workdir=str(folder)), "vasp_diagnose_convergence")
    assert not aligned["structure_issues"] and aligned["terminal_geometry_review"] is None


def test_signed_reference_balance_never_rewrites_a_reaction(tmp_path):
    from chem_compute_vasp.analyze import _reference_balance

    roles = dict(clean_slab=Counter(Pt=2), slab_adsorbate=Counter(Pt=2, O=1))
    missing = _reference_balance(roles, 1)
    assert missing["missing_compositions"] == ["isolated_adsorbate"]
    assert missing["covered_minus_clean_atoms"] == {"O": 1}
    half = _reference_balance(dict(roles, isolated_adsorbate=Counter(O=2)), 1)
    assert half["status"] == "mismatch" and half["units_for_atom_balance"] == "1/2"
    roles["slab_adsorbate"] = Counter(Pt=2, O=1, H=1)
    wrong = _reference_balance(dict(roles, isolated_adsorbate=Counter(O=1)), 1)
    assert wrong["residual_atoms"] == {"H": 1} and "units_for_atom_balance" not in wrong
    roles["slab_adsorbate"]["Pt"] = 1
    deficit = _reference_balance(dict(roles, isolated_adsorbate=Counter(O=1, H=1)), 1)
    assert deficit["residual_atoms"] == {"Pt": -1}

    args = _series(tmp_path)
    one, _, two = args["slab_adsorbate"]
    first = dict(args, slab_adsorbate=[one])
    result = _call(dict(first, compare_surface=dict(args, slab_adsorbate=[two])))
    pair = result["surface_comparison"]
    assert pair["reference_review"]["same_clean_task_and_artifacts"] is True
    assert pair["reference_review"]["other_minus_first_atoms_per_cell"] == {"C": 1}
    assert pair["status"] == "review"  # A change in coverage does not bar normalized comparison.
    assert pair["other_row"]["reference_balance"]["residual_atoms"] == {}
    wrong = _call(dict(args, slab_adsorbate=[dict(two, isolated_reference_units=1)]))
    row = wrong["rows"][0]
    assert row["reference_balance"]["units_for_atom_balance"] == "2"
    assert row["energy_ev"] == -13.8 and "adsorption_energy_ev" not in row
    assert json.loads(next(csv.DictReader(io.StringIO(wrong["csv"])))["reference_balance"]) == row["reference_balance"]


def test_covered_pair_without_bare_or_gas_is_not_absolute_adsorption(tmp_path):
    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER, _static_texts

    args = _series(tmp_path)
    one, _, two = args["slab_adsorbate"]
    other = dict(one, task_id="other", execution_evidence_ref="exec.other")
    directory = _write_run(tmp_path, "other", -12.35, atoms=(0, 1))
    other["output_directory"] = str(directory)
    for name in ("POSCAR", "CONTCAR"):
        path = directory / name
        path.write_text((tmp_path / "single" / name).read_text().replace("0.500000", "0.400000"))
        other["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
    _sync_force_positions(directory)
    args.update(configuration_only=True, slab_adsorbate=[one, other], substrate_indices_1based=[1])
    del args["clean_slab"]
    result = _call(args)
    assert result["missing_for_absolute"] == ["clean_slab"]
    assert result["adsorption_energy_ev"] is None
    assert result["configuration_comparison"]["delta_ev_per_cell"] == pytest.approx(-.25)
    del args["isolated_adsorbate"]

    def pair(**changes):
        return _call(dict(args, **changes))["configuration_comparison"]

    assert pair(slab_adsorbate=[other, one])["delta_ev_per_cell"] == pytest.approx(.25)
    for replacement, reason in (
        (two, "changed_isolated_reference_units"),
        (dict(other, adsorbed_faces=2), "changed_adsorbed_faces"),
        (dict(other, structure_package_ref="another"), "covered_2:different_structure_package"),
        (dict(other, expected_contcar_sha256="0"*64), "covered_2:contcar_hash_mismatch"),
    ):
        mismatch = pair(slab_adsorbate=[one, replacement])
        assert "delta_ev_per_cell" not in mismatch and reason in mismatch["blockers"]

    for item in (one, other):
        out = Path(item["output_directory"]) / "OUTCAR"
        out.write_text(out.read_text().replace(IONIC_MARKER, "").replace(
            " TOTAL-FORCE", " NSW = 0\n IBRION = -1\n" + FINAL_CYCLE + " TOTAL-FORCE"
        ))
        xml = out.with_name("vasprun.xml")
        xml.write_text(_static_texts()[1].split("<calculation>")[0] + "<calculation>" +
                       xml.read_text().split("<calculation>")[1])
        if item is one:
            assert "changed_geometry_evidence" in pair()["blockers"]
    fixed = pair()
    assert fixed["geometry_evidence"] == "static" and fixed["delta_ev_per_cell"] == pytest.approx(-.25)
    xml.write_text(xml.read_text().replace("<parameters>", '<parameters><i name="ENCUT">450</i>'))
    assert "changed_method_parameters" in pair()["blockers"]
    xml.write_text(xml.read_text().replace("<modeling>", '<modeling><kpoints><generation param="Gamma">'
                                           '<v name="divisions">4 4 1</v></generation></kpoints>'))
    assert "changed_kpoints_generation" in pair()["blockers"]


def test_explicit_reference_review_does_not_subtract_or_assume_an_isolated_unit(tmp_path):
    args = _inputs(tmp_path)
    req = dict(task_id="inventory", slab_adsorbate=args["slab_adsorbate"], reference_review_only=True)
    only = _call(req)
    assert only["missing_for_absolute"] == ["clean_slab", "isolated_adsorbate"]
    assert not only["declared_basis"] and only["covered_partition"]["status"] == "not_declared"
    covered = only["observations"]["slab_adsorbate"]
    assert covered["energy_ev"] == -13.8 and covered["energy_source"] == "OUTCAR.TOTEN"
    assert only["adsorption_energy_ev"] is None
    partial = _call(dict(req, clean_slab=args["clean_slab"], substrate_indices_1based=[1]))
    assert partial["missing_for_absolute"] == ["isolated_adsorbate"]
    assert partial["covered_partition"]["remaining_atoms"] == {"C": 2}
    assert partial["covered_partition"]["substrate_atoms"] == {"Pt": 1}
    all_runs = _call(dict(args, reference_review_only=True, isolated_reference_units=2))
    assert not all_runs["missing_for_absolute"] and all_runs["adsorption_energy_ev"] is None
    assert not all_runs["can_promote_to_success"]
    unfinished = _write_run(tmp_path, "unfinished", -14.1, converged=False)
    candidate = dict(args["slab_adsorbate"], output_directory=str(unfinished))
    row = _call(dict(req, slab_adsorbate=candidate, substrate_indices_1based=[1]))
    assert row["covered_partition"]["status"] == "unverified"
    assert row["observations"]["slab_adsorbate"]["energy_ev"] == -14.1
    assert not row["observations"]["slab_adsorbate"]["convergence"]["ionic_converged"]
    assert row["observations"]["slab_adsorbate"]["parser_blockers"]


def test_clean_search_is_a_bounded_basis_screen_not_an_energy_ranking(tmp_path):
    args = _inputs(tmp_path)
    covered = args["slab_adsorbate"]
    root = tmp_path / "archive"
    root.mkdir()
    req = dict(task_id="inventory", slab_adsorbate=covered, reference_review_only=True,
               clean_search_root=str(root), substrate_indices_1based=[1, 2])

    def grid(path, mesh="3 3 1"):
        xml = path / "vasprun.xml"
        xml.write_text(xml.read_text().replace(
            "<modeling>", '<modeling><kpoints><generation param="Gamma">'
            f'<v name="divisions">{mesh}</v><v name="usershift">0 0 0</v></generation></kpoints>'
        ))

    _observed_method(covered, [("Pt", 1), ("C", 2)])
    grid(Path(covered["output_directory"]))
    for name in ("a-lower", "cell", "fixed", "moved", "unknown", "z-match", "link"):
        directory = _write_run(root, name, -99 if name == "a-lower" else -10, atoms=(1, 0))
        if name == "z-match":
            _observed_method({"output_directory": str(directory)}, [("C", 1), ("Pt", 1)], gga="91")
        if name != "unknown":
            grid(directory, "4 4 1" if name == "a-lower" else "3 3 1")
        pos = directory / "POSCAR"
        if name == "cell":
            pos.write_text(pos.read_text().replace("3.000000", "4.000000"))
        if name == "fixed":
            pos.write_text(pos.read_text().replace("T T F", "F F F"))
        if name == "moved":
            pos.write_text(pos.read_text().replace("0.500000", "0.500010"))
        if name == "link":
            pos.unlink()
            pos.symlink_to(root / "z-match" / "POSCAR")
    result = _call(req)
    assert result["adsorption_energy_ev"] is None
    assert result["missing_for_absolute"] == ["clean_slab", "isolated_adsorbate"]
    scan = result["clean_search"]
    assert not scan["truncated"] and scan["discovered"] == 7
    rows = {Path(r["output_directory"]).name: r for r in scan["rows"]}
    assert next(iter(rows)) == "z-match"
    assert rows["z-match"]["assessment"] == "candidate"
    assert rows["a-lower"]["conflicts"] == ["observed_mesh"]
    assert rows["cell"]["conflicts"] == ["input_cell"]
    assert "freedoms" in rows["fixed"]["conflicts"]
    assert rows["moved"]["unresolved"] == ["initial_site_correspondence"]
    assert all(rows[name]["assessment"] == "unverified" for name in ("link", "unknown", "moved"))
    assert [k for k, row in rows.items() if "clean_slab" in row] == ["z-match"]
    review = dict(task_id="selected", reference_review_only=True, slab_adsorbate=scan["slab_adsorbate"],
                  clean_slab=rows["z-match"]["clean_slab"])
    selected = _call(review)
    assert selected["method_review"]["blockers"] == ["adsorption_method_mismatch:GGA"]
    clean = selected["observations"]["clean_slab"]
    assert clean["energy_ev"] == -10 and clean["parser_blockers"] == ["authorized_execution_evidence_required"]
    assert selected["missing_for_absolute"] == ["isolated_adsorbate"] and selected["adsorption_energy_ev"] is None
    xml = root / "z-match" / "vasprun.xml"
    xml.write_text(xml.read_text().replace(">91<", ">PE<"))
    outcar = Path(covered["output_directory"]) / "OUTCAR"
    outcar.write_text(outcar.read_text() + "\n")
    replaced = _call(review)
    assert not replaced["method_review"]["blockers"]
    assert "vasprun_xml_hash_mismatch" in replaced["observations"]["clean_slab"]["parser_blockers"]
    assert "outcar_hash_mismatch" in replaced["observations"]["slab_adsorbate"]["parser_blockers"]
    assert not replaced["can_promote_to_success"]
    outcar.write_text(outcar.read_text()[:-1])
    for i in range(20):
        d = root / str(i)
        d.mkdir()
        (d / "INCAR").touch()
    limited = _call(req)["clean_search"]
    assert limited["truncated"] and len(limited["rows"]) == limited["inspection_limit"] < limited["discovered"]


def _oxygen_fraction(tmp_path):
    args = _series(tmp_path)
    one = args["slab_adsorbate"][0]
    cell = {k: v for k, v in one.items() if k not in ("isolated_reference_units", "adsorbed_faces")}
    # Synthetic Pt + O*, with a separately supplied whole O2 record.
    gas = _write_run(tmp_path, "oxygen", -3, atoms=(1, 2))
    isolated = dict(args["isolated_adsorbate"], output_directory=str(gas), expected_atom_count=2)
    for role in (cell, isolated):
        for name in ("POSCAR", "CONTCAR"):
            path = Path(role["output_directory"]) / name
            text = path.read_text().replace("Pt C\n1 1", "Pt O\n1 1").replace("C O\n1 1", "O\n2")
            path.write_text(text)
            role["expected_" + name.lower() + "_sha256"] = sha256(path.read_bytes()).hexdigest()
    req = dict(args, slab_adsorbate=cell, isolated_adsorbate=isolated, reference_state_ref="synthetic.O2",
               isolated_reference_units="1/2")
    return args, req


def test_single_reference_fraction_balances_atoms_without_counting_half_a_site(tmp_path):
    from jsonschema import ValidationError

    args, req = _oxygen_fraction(tmp_path)
    one = args["slab_adsorbate"][0]
    report = _call(req)["report"]
    assert report["reference_balance"]["status"] == "balanced"
    assert report["reference_balance"]["covered_minus_clean_atoms"] == {"O": 1}
    assert report["adsorption_energy_ev"] == pytest.approx(-0.6)
    assert report["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-1.2)
    assert "(1/2)" in report["energy_basis"]["formula"]
    mismatch = _call(dict(req, isolated_reference_units="1/3"))["report"]
    assert mismatch["reference_balance"]["residual_atoms"] == {"O": "1/3"}
    assert mismatch["adsorption_energy_ev"] is None
    unnamed = _call({k: v for k, v in req.items() if k != "reference_state_ref"})["report"]
    assert unnamed["energy_terms_ev"] == report["energy_terms_ev"] and unnamed["adsorption_energy_ev"] is None
    server = load_chem_mcp_server()
    [spec] = server.chem_compute_list_tools(
        {"server": "vasp", "tool": "vasp_real_adsorption_qualify", "detail": "input"}
    )["tools"]
    for invalid in ("1/0", "-1/2", "1.0/2", "1" * 100 + "/2", .5):
        with pytest.raises(ValidationError):
            validate(dict(req, isolated_reference_units=invalid), spec["inputSchema"])
    with pytest.raises(ValidationError):
        validate(dict(args, slab_adsorbate=[dict(one, isolated_reference_units="1/2")]), spec["inputSchema"])


def test_site_series_uses_whole_cell_differences_at_shared_fraction(tmp_path):
    from shutil import copytree

    from jsonschema import ValidationError

    _, req = _oxygen_fraction(tmp_path)
    a = req["slab_adsorbate"]
    other = copytree(a["output_directory"], tmp_path / "other")
    for name in ("OUTCAR", "vasprun.xml"):
        path = other / name
        path.write_text(path.read_text().replace("-12.10000000", "-12.30000000"))
    b = dict(a, task_id="other", execution_evidence_ref="synthetic.other", output_directory=str(other))
    single = [_call(dict(req, slab_adsorbate=it))["report"]["adsorption_energy_ev"] for it in (a, b)]
    batch = dict(req, slab_adsorbate=[dict(it, adsorbed_faces=1) for it in (a, b)])
    result = _call(batch)
    assert single == pytest.approx([-.6, -.8])
    assert [r["adsorption_energy_ev"] for r in result["rows"]] == single
    assert result["site_series"]["differences_ev_per_cell"][0]["minus_first"] == pytest.approx(-.2)
    assert "increment_convention" not in result and "increment" not in result["csv"]
    assert result["document"]["y_axis"]["unit"] == "eV/covered cell"
    assert [p["y"] for p in result["document"]["datasets"][0]["points"]] == single
    x, y = batch["slab_adsorbate"]
    for extra in (dict(plot_basis="coverage"), dict(slab_adsorbate=[x, dict(y, isolated_reference_units=1)])):
        with pytest.raises(ValidationError):
            _call(dict(batch, **extra))
    _observed_method(x, [("Pt", 1), ("O", 1)], gga="PE")
    _observed_method(y, [("Pt", 1), ("O", 1)], gga="91")
    conflict = _call(batch)
    assert "adsorption_method_mismatch:GGA" in conflict["site_series"]["blockers"]
    assert "differences_ev_per_cell" not in conflict["site_series"] and "document" not in conflict
    assert "adsorption_method_mismatch:GGA" in conflict["csv"]


def test_surface_energy_roles_use_executed_cutoff_and_slab_sampling_not_gas_mesh(tmp_path):
    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER

    args = _series(tmp_path)
    one = args["slab_adsorbate"][0]
    args["slab_adsorbate"] = [one]
    single = dict(args, slab_adsorbate={k: v for k, v in one.items()
                                       if k not in ("isolated_reference_units", "adsorbed_faces")})
    bare, gas = args["clean_slab"], args["isolated_adsorbate"]

    def settings(item, cutoff, mesh, *, static=False, xml_cutoff=None, shift="0 0 0", center="Gamma"):
        folder = Path(item["output_directory"])
        xml, out = folder / "vasprun.xml", folder / "OUTCAR"
        cycle = " NSW = 0\n IBRION = -1\n" + FINAL_CYCLE if static else ""
        header = out.read_text().splitlines()[0]
        tail = out.read_text().split(" TOTAL-FORCE", 1)[1]
        out.write_text(f"{header}\n ENMAX = 500 eV\n ENCUT = {cutoff} eV\n{cycle} TOTAL-FORCE"
                       + (tail.replace(IONIC_MARKER, "") if static else tail))
        mode = '<i name="NSW">0</i><i name="IBRION">-1</i>' if static else ""
        xml.write_text(
            f'<modeling><parameters>{mode}<i name="ENMAX">{xml_cutoff or cutoff}</i></parameters>'
            f'<kpoints><generation param="{center}"><v name="divisions">{mesh}</v>'
            f'<v name="usershift">{shift}</v></generation></kpoints><calculation>'
            + xml.read_text().split("<calculation>", 1)[1]
        )

    settings(one, 400, "11 11 1")
    settings(gas, 400, "1 1 1")
    settings(bare, 270, "11 11 1")
    wrong = _call(single)["report"]
    assert wrong["adsorption_energy_ev"] is None and wrong["energy_terms_ev"]["clean_slab"] == -10
    assert wrong["blockers"] == ["adsorption_method_mismatch:ENCUT"]
    assert _call(args)["rows"][0]["blockers"] == wrong["blockers"]
    assert _call(dict(single, reference_review_only=True))["method_review"]["blockers"] == wrong["blockers"]
    settings(bare, 400, "9 9 1")
    assert _call(single)["report"]["blockers"] == ["adsorption_method_mismatch:k_mesh"]
    settings(bare, 400, "11 11 1", shift=".5 0 0")
    assert _call(single)["report"]["blockers"] == ["adsorption_method_mismatch:k_shift"]
    settings(bare, 270, "11 11 1", xml_cutoff=400)
    assert _call(single)["report"]["blockers"] == ["clean_slab:conflicting_energy_setting:ENCUT"]
    settings(bare, 400, "11 11 1", static=True, center="Monkhorst-Pack")
    compatible = _call(single)["report"]
    assert compatible["blockers"] == ["clean_slab:ionic_convergence_not_proven"]
    assert compatible["adsorption_energy_ev"] == pytest.approx(-.6)
    assert compatible["method_review"]["runs"]["isolated_adsorbate"]["energy_settings"]["mesh"] == [1, 1, 1]
    series = _call(args)
    assert "document" not in series and "adsorption_energy_ev" not in series["rows"][0]
    review = series["rows"][0]["mixed_geometry_review"]
    assert review["static_roles"] == ["clean_slab"]
    assert review["electronic_difference_ev_per_cell"] == compatible["adsorption_energy_ev"]
    settings(gas, 270, "1 1 1")
    assert "mixed_geometry_review" not in _call(args)["rows"][0]


def test_clean_relaxation_transfer_is_explicit_and_separate_from_energy_review(tmp_path):
    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER

    args = _inputs(tmp_path)
    args.pop("isolated_adsorbate")
    args["reference_review_only"] = True
    relaxed = args["clean_slab"]
    parent = Path(relaxed["output_directory"])
    _sync_force_positions(parent)
    out = parent / "OUTCAR"
    out.write_text(" ENCUT = 270 eV\n" + out.read_text())
    folder = _write_run(tmp_path, "static", -11, atoms=(0,))
    _sync_force_positions(folder)
    out = folder / "OUTCAR"
    out.write_text(" ENCUT = 400 eV\n NSW = 0\n IBRION = -1\n" + FINAL_CYCLE
                   + out.read_text().replace(IONIC_MARKER, ""))
    xml = folder / "vasprun.xml"
    xml.write_text(xml.read_text().replace(
        "<modeling>", '<modeling><parameters><i name="NSW">0</i><i name="IBRION">-1</i></parameters>'
    ))
    static = args["clean_slab"] = dict(relaxed, output_directory=str(folder), task_id="static")
    assert _call(args)["clean_geometry_transfer"]["status"] == "not_declared"
    args["clean_relaxation"] = relaxed
    result = _call(args)
    link = result["clean_geometry_transfer"]
    assert link["status"] == "matched", link
    assert link["static_energy_ev"] == -11
    assert result["observations"]["clean_relaxation"]["energy_ev"] == -10
    assert "clean_relaxation" not in result["method_review"]["runs"]
    assert not link["energy_method_blockers"] and result["adsorption_energy_ev"] is None
    swapped = _call(dict(args, clean_slab=relaxed, clean_relaxation=static))["clean_geometry_transfer"]
    assert swapped["status"] == "unverified" and swapped["static_energy_ev"] is None
    pos = folder / "POSCAR"
    original = pos.read_text()
    for coordinate, status in (("1.000000", "matched"), ("0.020000", "conflict")):
        pos.write_text(original.replace("0.000000 0.000000 0.000000 T", f"{coordinate} 0.000000 0.000000 T"))
        static["expected_poscar_sha256"] = sha256(pos.read_bytes()).hexdigest()
        link = _call(args)["clean_geometry_transfer"]
        assert link["status"] == status
        if status == "conflict":
            assert "static_input_geometry_mismatch" in link["conflicts"]
    pos.write_text(original)
    assert _call(args)["clean_geometry_transfer"]["status"] == "unverified"  # stale pin
    static["expected_poscar_sha256"] = sha256(pos.read_bytes()).hexdigest()
    (parent / "OUTCAR").write_text((parent / "OUTCAR").read_text().replace(IONIC_MARKER, ""))
    assert _call(args)["clean_geometry_transfer"]["status"] == "unverified"


@pytest.mark.parametrize("multi", [False, True])
def test_anonymous_archive_screens_clean_static_without_energy_ranking(tmp_path, multi):
    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER

    def record(name, atoms, cutoff, *, static=False, value=-10, shifted=False):
        folder = _write_run(tmp_path, name, value, atoms=atoms)
        gas = atoms == (1, 2)
        if gas:
            for filename in ("POSCAR", "CONTCAR"):
                file = folder / filename
                file.write_text(file.read_text().replace("3.000000", "14.000000"))
        if shifted:
            for filename in ("POSCAR", "CONTCAR"):
                path = folder / filename
                path.write_text(path.read_text().replace(
                    "0.000000 0.000000 0.000000 T", "0.250000 0.000000 0.000000 T"
                ))
        _sync_force_positions(folder)
        out = folder / "OUTCAR"
        cycle = " NSW = 0\n IBRION = -1\n" + FINAL_CYCLE if static else ""
        head, tail = out.read_text().split(" TOTAL-FORCE")
        out.write_text(f"{head} ENCUT = {cutoff} eV\n{cycle} TOTAL-FORCE"
                       + (tail.replace(IONIC_MARKER, "") if static else tail))
        xml = folder / "vasprun.xml"
        mode = '<i name="NSW">0</i><i name="IBRION">-1</i>' if static else ""
        mesh = "1 1 1" if gas else "11 11 1"
        xml.write_text(xml.read_text().replace(
            "<modeling>", f'<modeling><parameters>{mode}<i name="GGA">PE</i></parameters>'
            f'<kpoints><generation param="Gamma"><v name="divisions">{mesh}</v>'
            '<v name="usershift">0 0 0</v></generation></kpoints>'
        ))
        return folder

    def screen():
        result = _call(dict(task_id="archive", clean_search_root=str(tmp_path), reference_review_only=True))
        assert result["adsorption_energy_ev"] is None and not result["can_promote_to_success"]
        [case] = result["hypotheses"]
        return case

    record("v3", (0,), 270)
    record("v7", (0, 1, 2), 400)
    assert screen()["reasons"] == ["isolated_missing"]
    record("v4", (1, 2), 400)
    item = screen()
    assert item["status"] == "check_one_clean_static"
    assert item["target_if_confirmed"]["mesh"] == [11, 11, 1]
    assert item["target_if_confirmed"]["cutoff_ev"] == 400
    record("v2", (0,), 400, static=True)
    item = screen()
    assert item["status"] == "static_candidate"
    selected = _call(item["review_arguments"])
    assert selected["clean_geometry_transfer"]["status"] == "matched"
    assert selected["adsorption_energy_ev"] is None
    if multi:
        # v8 has a different substrate and no isolated O. Neither its clean
        # parent nor the absent gas record should invalidate the CO review.
        record("v8", (0, 2), 400, shifted=True)
        record("v6", (0,), 270, shifted=True)
        mixed = _call(dict(task_id="mixed", clean_search_root=str(tmp_path), reference_review_only=True))
        linked = [case for case in mixed["hypotheses"] if case["substrate_matches"]]
        assert len(linked) == 2
        co, oxygen = linked
        assert co["status"] == "static_candidate" and co["review_arguments"]["clean_slab"] == (
            item["review_arguments"]["clean_slab"]
        )
        assert oxygen["reasons"] == ["isolated_missing"]
        assert "review_arguments" not in oxygen and "target_if_confirmed" not in oxygen
        partial = oxygen["partial_review_arguments"]
        assert "isolated_adsorbate" not in partial
        assert Path(partial["clean_slab"]["output_directory"]).name == "v6"
        verified = _call(partial)
        assert verified["missing_for_absolute"] == ["isolated_adsorbate"]
        assert verified["adsorption_energy_ev"] is None
        return
    linked = dict(item["review_arguments"])
    linked.pop("reference_review_only")
    linked.update(periodic_boundary_flags=[True, True, False], reference_state_ref="fixture.CO",
                  method_profile_ref="fixture.PE", structure_package_ref="fixture.slab",
                  isolated_reference_units=1, coverage_known=True, kpoint_density_ok=True,
                  vacuum_angstrom=15, vacuum_minimum_angstrom=12)
    missing = _call(linked)["report"]
    assert missing["adsorption_energy_ev"] is None
    assert "clean_relaxation:execution_evidence_missing" in missing["blockers"]
    for role in ("slab_adsorbate", "clean_slab", "clean_relaxation", "isolated_adsorbate"):
        linked[role] = dict(linked[role], execution_evidence_ref=f"synthetic:{role}")
    result = _call(linked)["report"]
    assert result["adsorption_energy_ev"] == 10
    assert result["clean_geometry_transfer"]["status"] == "matched"
    assert result["observations"]["clean_relaxation"]["execution_evidence_ref"] == "synthetic:clean_relaxation"
    assert "clean_slab:ionic_convergence_not_proven" in result["blockers"]
    for key in ("clean_relaxation", "reference_state_ref", "method_profile_ref", "periodic_boundary_flags"):
        assert _call({k: v for k, v in linked.items() if k != key})["report"]["adsorption_energy_ev"] is None
    changed = dict(linked["clean_relaxation"], expected_contcar_sha256="0" * 64)
    assert _call(dict(linked, clean_relaxation=changed))["report"]["adsorption_energy_ev"] is None
    file = record("v1", (0,), 400, static=True, value=-100) / "OUTCAR"
    ambiguous = screen()
    assert ambiguous["reasons"] == ["multiple_static_candidates"] and "review_arguments" not in ambiguous
    file.unlink()
    assert "inventory_incomplete" in screen()["reasons"]


def test_missing_static_preview_rechecks_group_and_keeps_clean_charge_and_moments(tmp_path):
    def record(name, atoms, cutoff, electrons, moments, mesh):
        folder = _write_run(tmp_path, name, -11, atoms=atoms)
        pos = folder / "POSCAR"
        if name == "p":
            pos.write_text(pos.read_text().replace("0.000000 0.000000 0.000000 T", "0.200000 0.000000 0.000000 T"))
        if name == "g":
            for file in (pos, folder / "CONTCAR"):
                file.write_text(file.read_text().replace("3.000000", "14.000000"))
        _sync_force_positions(folder)
        xml = folder / "vasprun.xml"
        xml.write_text(xml.read_text().replace(
            "<modeling>", f'<modeling><incar><v name="MAGMOM">{moments}</v></incar>'
            f'<parameters><i name="ISPIN">2</i><i name="NELECT">{electrons}</i>'
            f'<i name="ENMAX">{cutoff}</i><i name="GGA">PE</i>'
            '<i name="ISMEAR">0</i><i name="SIGMA">0.08</i></parameters>'
            f'<kpoints><generation param="Monkhorst-Pack"><v name="divisions">{mesh}</v>'
            '<v name="usershift">0.5 0 0</v></generation></kpoints>'
        ))
        return folder

    bare = record("p", (0,), 270, 11, "1.8", "10 10 1")
    covered = record("a", (0, 1, 2), 400, 21, "4 5 6", "10 10 1")
    record("g", (1, 2), 400, 10, "0 0", "1 1 1")
    archive = _call(dict(task_id="scan", clean_search_root=str(tmp_path), reference_review_only=True))
    link = archive["hypotheses"][0]["static_preview"]
    dest = tmp_path / "new"
    args = dict(link["arguments"], workdir=str(dest), periodic_boundary_flags=[True, True, False])
    result = _call(args, link["tool"])
    assert result["status"] == "preview", result
    assert not result["files_written"] and not result["local_potcar_read"] and not result["submit_handoff"]
    assert result["structure_identity"]["planned_sha256"] == sha256((bare / "CONTCAR").read_bytes()).hexdigest()
    assert result["target_vasp_version"] == "6.4.0"
    assert result["files"]["KPOINTS"]["content"].splitlines()[2:] == ["Monkhorst-Pack", "10 10 1", "0.5 0 0"]
    incar = result["files"]["INCAR"]["content"]
    for line in ("ENCUT = 400", "MAGMOM = 1.8", "NELECT = 11", "NSW = 0"):
        assert line in incar
    assert result["clean_static_review"]["archive_charge_review"]["residual_e_if_fixed_charge"] is None

    def types(name, values):
        xml = tmp_path / name / "vasprun.xml"
        rows = "".join(f"<rc><c>1</c><c>{symbol}</c><c>1</c><c>{z}</c></rc>" for symbol, z in values)
        xml.write_text(xml.read_text().replace(
            "<modeling>", '<modeling><atominfo><array name="atomtypes"><field>atomspertype</field>'
            f'<field>element</field><field>mass</field><field>valence</field><set>{rows}</set></array></atominfo>'
        ))

    def preview(**choices):
        scan = _call(dict(task_id="scan", clean_search_root=str(tmp_path), reference_review_only=True))
        options = scan["hypotheses"][0]["static_preview"]["arguments"]
        return _call(dict(args, **options, **choices), link["tool"])["clean_static_review"]

    before = {f: f.read_text() for f in tmp_path.glob("*/vasprun.xml")}
    types("a", [("Pt", 11), ("C", 4), ("O", 6)])
    types("g", [("C", 4), ("O", 6)])
    types("p", [("Pt", 11)])
    assert preview()["archive_charge_review"]["residual_e_if_fixed_charge"] == 0
    parent = bare / "vasprun.xml"
    original = parent.read_text()
    parent.write_text(original.replace('name="NELECT">11', 'name="NELECT">10'))
    charged = preview()
    assert charged["archive_charge_review"]["residual_e_if_fixed_charge"] == -1
    assert charged["unresolved"] == ["NELECT"] and "NELECT" not in charged["incar"]
    parent.write_text(original.replace("<c>11</c>", "<c>17</c>"))
    valence = preview()
    assert valence["archive_charge_review"]["valence_conflicts"]["Pt"] == {"clean": 17, "covered": 11}
    assert valence["unresolved"] == ["NELECT"]
    chosen = preview(incar_overrides=dict(NELECT=11, ISPIN=1))
    assert chosen["incar"]["NELECT"] == 11 and "MAGMOM" not in chosen["incar"]
    assert "ISPIN" in chosen["slab_setting_differences"]
    for file, content in before.items():
        file.write_text(content)
    xml = covered / "vasprun.xml"
    xml.write_text(xml.read_text().replace("400", "410"))
    assert _call(args, link["tool"])["blockers"] == ["clean_static_source_or_gap_changed"]
    assert not dest.exists()


def test_configuration_pair_checks_executed_static_settings(tmp_path):
    import shutil

    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER, _static_texts

    args = _series(tmp_path)
    one = args["slab_adsorbate"][0]
    first = Path(one["output_directory"])
    second = shutil.copytree(first, tmp_path / "second")
    other = dict(one, task_id="other", execution_evidence_ref="exec.other", output_directory=str(second))
    args.update(configuration_only=True, slab_adsorbate=[one, other], substrate_indices_1based=[1])
    del args["clean_slab"], args["isolated_adsorbate"]
    tags = """ TITEL = PAW_PBE Pt 07Jan2000
 TITEL = PAW_PBE C 07Jan2000
 NSW = 0
 IBRION = -1
 ISPIN = 2
 NELECT = 14
 ISMEAR = 0; SIGMA = 0.05
 generate k-points for: 3 1 1
 NKPTS = 2
"""
    for folder in (first, second):
        out = folder / "OUTCAR"
        out.write_text(out.read_text().replace(IONIC_MARKER, "").replace(
            " TOTAL-FORCE", tags + FINAL_CYCLE + " TOTAL-FORCE"
        ))
        xml = folder / "vasprun.xml"
        xml.write_text(_static_texts()[1].split("<calculation>")[0] + "<calculation>" +
                       xml.read_text().split("<calculation>")[1])
    original = out.read_text()
    for old, new, tag in (
        ("3 1 1", "5 1 1", "k_mesh"),
        ("Pt 07", "Pt_pv 07", "PAW_TITEL"),
        ("ISPIN = 2", "ISPIN = 1", "ISPIN"),
        ("NELECT = 14", "NELECT = 13", "NELECT"),
        ("ISMEAR = 0", "ISMEAR = -1", "ISMEAR"),
        ("SIGMA = 0.05", "SIGMA = 0.20", "SIGMA"),
    ):
        out.write_text(original.replace(old, new))
        result = _call(args)
        pair = result["configuration_comparison"]
        assert f"adsorption_method_mismatch:{tag}" in pair["blockers"]
        assert "delta_ev_per_cell" not in pair
        assert [row["energy_ev"] for row in result["rows"]] == [-12.1, -12.1]

    out.write_text(original.replace("NKPTS = 2", "NKPTS = 3").replace("TITEL =", "absent ="))
    pair = _call(args)["configuration_comparison"]
    assert pair["delta_ev_per_cell"] == 0
    review = pair["method_review"]
    assert not review["potential_file_identity_verified"] and not review["final_electronic_state_verified"]
    evidence = review["runs"]["covered_2"]["configuration_evidence"]
    assert evidence["paw_label_status"] == "not_verified"
    assert evidence["kpoints"]["outcar_nkpts"] == 3
    assert evidence["kpoints"]["observed_mesh"] == [3, 1, 1]
    xml.write_text(xml.read_text().replace("<parameters>", '<parameters><i name="SIGMA">0.20</i>'))
    assert "covered_2:conflicting_energy_setting:SIGMA" in _call(args)["configuration_comparison"]["blockers"]


def test_configuration_pair_hands_off_bound_final_moment_checks(tmp_path):
    import shutil

    from .test_static_output_parse import FINAL_CYCLE

    args = _series(tmp_path)
    one = args["slab_adsorbate"][0]
    first = Path(one["output_directory"])
    second = shutil.copytree(first, tmp_path / "second")
    other = dict(one, task_id="other", execution_evidence_ref="exec.other", output_directory=str(second))
    args.update(configuration_only=True, slab_adsorbate=[one, other], substrate_indices_1based=[1])
    del args["clean_slab"], args["isolated_adsorbate"]
    for folder in (first, second):
        out = folder / "OUTCAR"
        tags = " ISPIN = 2\n NIONS = 2\n VRHFIN = Pt:\n VRHFIN = C:\n ions per type = 1 1\n"
        table = (" magnetization (x)\n\n# of ion s p d tot\n-----\n"
                 " 1 0 0 1 1\n 2 0 0 -1 -1\n-----\ntot 0 0 0 0\n")
        out.write_text(out.read_text().replace(" TOTAL-FORCE", tags + FINAL_CYCLE + table + " TOTAL-FORCE"))

    pair = _call(args)["configuration_comparison"]
    follow = pair["local_moment_review"]
    assert follow["status"] == "not_checked"
    assert not pair["method_review"]["final_electronic_state_verified"]
    for request, run in zip(follow["runs"], [one, other], strict=True):
        assert request["task_id"] == run["task_id"]
        site = _call(request["arguments"], follow["tool"])["site_magnetization"]
        assert site["status"] == "ok", site
        assert site["geometry_check"] == site["species_check"] == "matched"
        assert site["outcar_sha256"] == request["expected_outcar_sha256"]
        assert site["structure_sha256"] == request["expected_structure_sha256"]
    # Exchange the terminal geometry after the comparison; the old call is not a credential.
    lines = out.read_text().splitlines()
    i = lines.index(" TOTAL-FORCE (eV/Angst)") + 2
    lines[i] = lines[i].replace("0.0 ", "0.3 ", 1)
    out.write_text("\n".join(lines) + "\n")
    site = _call(follow["runs"][1]["arguments"], follow["tool"])["site_magnetization"]
    assert site["status"] == "unavailable"
    assert "local_moment_review" not in _call(args)["configuration_comparison"]


def test_slab_smearing_conflicts_do_not_create_static_adsorption_differences(tmp_path):
    from .test_static_output_parse import FINAL_CYCLE, IONIC_MARKER, _static_texts

    args = _series(tmp_path)
    one = args["slab_adsorbate"][0]
    args["slab_adsorbate"] = [one]
    bare, gas = args["clean_slab"], args["isolated_adsorbate"]

    def static(item, mode, width, *, xml_only=False):
        out = Path(item["output_directory"]) / "OUTCAR"
        xml = out.with_name("vasprun.xml")
        tags = "" if xml_only else f" ISMEAR = {mode}; SIGMA = {width}\n"
        header = out.read_text().splitlines()[0]
        tail = out.read_text().split(" TOTAL-FORCE", 1)[1].replace(IONIC_MARKER, "")
        out.write_text(f"{header}\n{tags} NSW = 0\n IBRION = -1\n{FINAL_CYCLE} TOTAL-FORCE{tail}")
        head = _static_texts()[1].split("<calculation>", 1)[0]
        if xml_only and mode is not None:
            head = head.replace("</parameters>", f'<i name="ISMEAR">{mode}</i><i name="SIGMA">{width}</i></parameters>')
        xml.write_text(head + "<calculation>" + xml.read_text().split("<calculation>", 1)[1])

    static(gas, 0, .01)
    for left, right, tag in (
        ((0, .05), (-1, .20), "ISMEAR"), ((-1, .20), (0, .05), "ISMEAR"),
        ((0, .05), (0, .20), "SIGMA"), ((0, .05), (0, .05), None),
        ((-5, .05), (-5, .20), None), ((0, .05), (None, None), None),
    ):
        static(bare, *left)
        static(one, *right, xml_only=True)
        [row] = _call(args)["rows"]
        assert row["energy_ev"] == -12.1
        if tag:
            assert "fixed_geometry_review" not in row
            assert f"adsorption_method_mismatch:{tag}" in row["blockers"]
            assert "missing static energies" in row["method_review"]["next_check"]
        else:
            assert row["fixed_geometry_review"]["adsorption_energy_ev"] == pytest.approx(-.6)
    static(one, 0, .05, xml_only=True)
    out = Path(one["output_directory"]) / "OUTCAR"
    out.write_text(out.read_text().replace(" NSW", " ISMEAR = 0; SIGMA = 0.20\n NSW"))
    [row] = _call(args)["rows"]
    assert "slab_adsorbate:conflicting_energy_setting:SIGMA" in row["blockers"]
    assert "fixed_geometry_review" not in row


def test_adjacent_coverage_checks_width_when_clean_slab_has_no_smearing_record(tmp_path):
    args = _series(tmp_path)
    one, _, two = args["slab_adsorbate"]
    two["adsorbed_faces"] = 1
    args.update(slab_adsorbate=[two, one], plot_basis="coverage")
    for item, width in ((one, "0.05"), (two, "0.20")):
        out = Path(item["output_directory"]) / "OUTCAR"
        out.write_text(out.read_text().replace(" TOTAL-FORCE", f" ISMEAR = 0; SIGMA = {width}\n TOTAL-FORCE"))
    last, first = _call(args)["rows"]
    assert first["incremental_adsorption_energy_ev"] == pytest.approx(-.6)
    assert last["adsorption_energy_ev_per_reference_unit"] == pytest.approx(-.4)
    assert "incremental_adsorption_energy_ev" not in last
    assert last["increment"]["reason"] == "incompatible_adjacent_runs"
    assert last["increment"]["method_conflicts"] == [
        dict(roles=["previous", "current"], tag="SIGMA", values=[.05, .20])
    ]
