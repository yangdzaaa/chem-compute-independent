"""Project plots and selected-site surveys must agree on labelled XML projections."""

import hashlib
from itertools import count
from xml.etree import ElementTree as ET

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_electronic_adsorption import xml


def spectrum(symbols, labels, fermi, *, down=2, ispin=2, total_down=2):
    root = ET.fromstring(xml(symbols, -1, 9))
    root.find(".//parameters/i[@name='ISPIN']").text = str(ispin)
    dos = root.find(".//dos")
    dos.clear()
    ET.SubElement(dos, "i", name="efermi").text = str(fermi)

    def channel(parent, spin, density, *, total=False):
        block = ET.SubElement(parent, "set", comment=f"spin {spin}")
        for step in (-1, 0, 1):
            ET.SubElement(block, "r").text = f"{fermi + step} {density}" + (" 0" if total else "")

    total = ET.SubElement(ET.SubElement(ET.SubElement(dos, "total"), "array"), "set")
    channel(total, 1, 9, total=True)
    channel(total, total_down, 10, total=True)
    partial = ET.SubElement(ET.SubElement(dos, "partial"), "array")
    for field in ("energy", "s"):
        ET.SubElement(partial, "field").text = field
    body = ET.SubElement(partial, "set")
    for i, label in enumerate(labels, 1):
        ion = ET.SubElement(body, "set")
        if label:
            ion.set("comment", f"ion   {label}")
        density = 1 if symbols[(label or i) - 1] == "Fe" else 2
        channel(ion, 1, density)
        channel(ion, down, 3 * density)
    return ET.tostring(root)


def test_project_dos_labels_site_selection_and_cached_comparison(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    samples = []
    seq = count(2)
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)

        def analyze(tag, projection):
            args = dict(
                project_root=str(project),
                task_id=tag,
                engine="vasp",
                backend="local",
                analysis_kind="dos",
                dos_projection=projection,
                vasp_output_dir=f"03_计算/{tag}",
            )
            if projection == "element_spd":
                args["dos_elements"] = ["Fe"]
            result = call_mcp_tool(server, "chem_compute_project_analyze", args, next(seq))
            assert "analysis_result" in result, (tag, str(result)[:650])
            return result["analysis_result"]

        for tag, symbols, labels, fermi, options in [
            ("ordinary", ["Fe", "O"], [1, 2], 4, {}),
            ("reordered", ["O", "Fe"], [1, 2], -3, {}),
            ("legacy", ["Fe", "O"], [None, None], 0, {}),
            ("swapped", ["Fe", "O"], [2, 1], 4, {}),
            ("missing", ["Fe", "O"], [1, None], 4, {}),
            ("component", ["Fe", "O"], [1, 2], 4, {"down": 3}),
            ("badspin", ["Fe", "O"], [1, 2], 4, {"total_down": 3}),
            ("scalar", ["Fe", "O"], [1, 2], 4, {"ispin": 1}),
        ]:
            path = project / "03_计算" / tag / "vasprun.xml"
            path.parent.mkdir(parents=True)
            data = spectrum(symbols, labels, fermi, **options)
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            samples.append(
                dict(
                    id=tag,
                    path=str(path.relative_to(project)),
                    source_sha256=digest,
                    site_atoms={"metal": [symbols.index("Fe") + 1]},
                )
            )
            analysis = analyze(tag, "element_spd")
            if tag in ("ordinary", "reordered", "legacy"):
                plot = analysis["plot_data"]
                assert plot["source_sha256"] == digest
                assert plot["energy_reference"] == "E-E_F" and plot["fermi_energy_ev"] == fermi
                series = {s["label"]: s for s in plot["series"]}
                for label, spin, value in [("Fe s ↑", 1, 1), ("Fe s ↓", -1, 3)]:
                    assert series[label]["spin"] == spin
                    assert series[label]["points"] == [[-1, value], [0, value], [1, value]]
            else:
                assert (
                    "plot_data" not in analysis
                    and "vasp_dos_unavailable" in analysis["scientific_warnings"]
                )
                if tag in ("swapped", "missing", "component"):
                    total = analyze(tag, "total")["plot_data"]
                    assert [s["label"] for s in total["series"]] == ["Total ↑", "Total ↓"]

        def batch():
            args = dict(
                workdir=str(project),
                parse_only=True,
                dos_batch=dict(
                    samples=samples,
                    window_ev=[-1, 1],
                    near_fermi_ev=0.25,
                    curves=True,
                    persistent_cache=True,
                    selections=[
                        dict(site="metal", orbital="s", element="Fe", mapped=True),
                        dict(site="cell", orbital="total"),
                    ],
                ),
            )
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "electronic-post",
                    "tool": "sumo_band_dos_render",
                    "arguments": args,
                },
                next(seq),
            )
            assert response.get("result"), response.get("error")
            return response["result"]

        result = batch()
        hot = batch()
        assert hot["disk_hits"] >= 6 and hot["rows"] == result["rows"]
        assert result["reference"] == "E-E_F per sample"
        assert {e["id"]: e["reason"] for e in result["errors"]} == {
            "badspin": "invalid_total_spin",
            "scalar": "spin_mismatch",
        }
        rows = {(r["id"], r["site"], r["spin"]): r for r in result["rows"]}
        for tag in ("ordinary", "reordered", "legacy"):
            row = rows[tag, "metal", "sum"]
            assert row["atoms"] == ([2] if tag == "reordered" else [1])
            assert row["species"] == ["Fe"] and row["states"] == 8
            assert rows[tag, "metal", "up"]["states"] == 2
            assert rows[tag, "metal", "down"]["states"] == 6
        for tag in ("swapped", "missing", "component"):
            row = rows[tag, "metal", None]
            assert row["states"] is None
            assert row["projection_error"] == (
                "invalid_projection_spin" if tag == "component" else "projection_ion_order_mismatch"
            )
            assert rows[tag, "cell", "sum"]["states"] == 38


def test_dos_and_band_comparison_use_incar_field_direction(tmp_path):
    def source(name, content):
        filename = name + ".xml"
        (tmp_path / filename).write_text(content)
        return dict(
            id=name, path=filename, source_sha256=hashlib.sha256(content.encode()).hexdigest()
        )

    base = xml(["H", "H"], -1, 1)
    band = (
        base.replace('name="efermi">0', 'name="efermi">7')
        .replace('name="ICHARG">2', 'name="ICHARG">11')
        .replace("</parameters>", '<i type="int" name="NBANDS">2</i></parameters>')
        .replace(
            "</calculation>",
            '<eigenvalues><array><set><set comment="spin 1">'
            '<set comment="kpoint 1"><r>-1 1</r><r>3 0</r></set></set></set>'
            "</array></eigenvalues></calculation>",
        )
    )

    def field(content, axis, value=0.1, *, section="incar"):
        tags = (
            '<i type="logical" name="LDIPOL">T</i>'
            f'<i type="int" name="IDIPOL">{axis}</i><i name="EFIELD">{value}</i>'
        )
        if section == "incar":
            return content.replace("<incar/>", f"<incar>{tags}</incar>")
        return content.replace("</parameters>", tags + "</parameters>")

    scf = source("scf", field(base, 3))
    bands = [
        dict(source("matched", field(band, 3, section="parameters")), scf=scf),
        dict(source("changed", field(band, 1)), scf=scf),
        source("alone", field(band, 1)),
    ]
    dos = [scf, source("other-axis", field(base, 1)), source("other-strength", field(base, 3, 0.2))]
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)

        def run(number, **request):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "electronic-post",
                    "tool": "sumo_band_dos_render",
                    "arguments": dict(workdir=str(tmp_path), parse_only=True, **request),
                },
                number,
            )
            assert response.get("result"), response.get("error")
            return response["result"]

        result = run(2, analysis_batch=dict(detail=True, samples=bands))
        rows = {r["id"]: r for r in result["records"]}
        assert rows["matched"]["reference"] == "E-E_F of matched SCF"
        assert rows["matched"]["fermi_ev"] == 0
        assert rows["alone"]["fermi_ev"] == 7 and rows["alone"]["edges"]["type"] == "unknown"
        assert [(r["id"], r["reason"]) for r in result["errors"]] == [
            ("changed", "scf_method_mismatch")
        ]

        report = run(
            3,
            dos_batch=dict(
                samples=[dict(r, task_id=r["id"]) for r in dos],
                selections=[dict(site="cell", orbital="total")],
                window_ev=[-1, 1],
                near_fermi_ev=0.25,
            ),
        )
        assert report["compatibility"]["status"] == "incompatible"
        assert report["compatibility"]["mismatches"] == {
            "EFIELD": {"scf": 0.1, "other-axis": 0.1, "other-strength": 0.2},
            "IDIPOL": {"scf": 3, "other-axis": 1, "other-strength": 3},
        }
        assert [row["states"] for row in report["rows"]] == [2, 2, 2]


def test_adsorption_manifest_separates_shared_oxygen_and_feeds_editable_plot(tmp_path, monkeypatch):
    import csv
    import io
    from pathlib import Path

    from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
    from _mcp_test_helpers import skill_example
    from jsonschema import validate

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    server = load_chem_mcp_server()

    def call(tool, **arguments):
        req = {"server": tool.split("_")[0], "tool": tool}
        [spec] = server.chem_compute_list_tools({**req, "detail": "input"})["tools"]
        validate(arguments, spec["inputSchema"])
        reply = server.chem_compute_call_tool({**req, "execution_mode": "assist", "arguments": arguments})
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["result"]

    slab, oh = project / "POSCAR.slab", project / "OH.xyz"
    slab.write_text(
        "slab\n1\n12 0 0\n0 12 0\n2 0 24\nO Cu\n1 2\nSelective dynamics\nCartesian\n"
        "3 3 4 T F F\n6 3 4 T T T\n2 2 2 F F F\n"
    )
    oh.write_text("2\nOH\nO 0 0 0\nH 0 0 1\n")
    built = call(
        "structure_build_adsorption_sites", slab_path=str(slab), adsorbate_path=str(oh),
        output_dir=str(project / "poses"), height=1.8,
        placement=dict(site_indices=[0], molecule_index=0, molecule_axis=[0, 0, 1], direction="surface_normal"),
    )
    content = Path(built["candidates"][0]["path"]).read_bytes()
    (project / "POSCAR").write_bytes(content)
    parsed = load_mcp_module("servers.structure_poscar")._parse_poscar_bytes(content)
    symbols = parsed["atom_symbols"]
    assert symbols == ["O", "O", "Cu", "Cu", "H"]
    xml_path = project / "vasprun.xml"
    model = ET.fromstring(spectrum(symbols, range(1, 6), 3.25))
    for key, values in [("basis", parsed["lattice"]), ("positions", parsed["fractional"])]:
        for block in model.findall(f".//varray[@name='{key}']"):
            block.clear()
            block.set("name", key)
            for xyz in values:
                ET.SubElement(block, "v").text = " ".join(map(str, xyz))
    for i, ion in enumerate(model.findall(".//partial/array/set/set"), 1):
        for spin, group in enumerate(ion, 1):
            for r in group:
                r.text = f"{r.text.split()[0]} {i * spin}"

    config = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_dos", case="adsorption_sites")["arguments"]

    def measure():
        data = ET.tostring(model)
        xml_path.write_bytes(data)
        config.update(path=str(xml_path), source_sha256=hashlib.sha256(data).hexdigest())
        return call("vasp_parse_dos", **config)

    result = measure()
    assert result["status"] == "ok", result
    mapping = result["site_mapping"]
    assert mapping["site_atoms"] == {"adsorbate": [2, 5], "binding_atom": [2], "initial_site": [1]}
    assert [(r["source_name"], r["source_atom_1based"]) for r in mapping["rows"]] == [
        ("slab", 1), ("adsorbate", 1), ("adsorbate", 2),
    ]
    element = call(
        "vasp_parse_dos", path=str(xml_path), source_sha256=config["source_sha256"],
        projection="element_spd", elements=["O"],
    )
    oxygen = next(series for series in element["plot_data"]["series"] if series["label"] == "O s ↑")
    assert oxygen["points"][1][1] == 3  # Includes both the support and binding O.
    assert result["csv_sha256"] == hashlib.sha256(result["csv"].encode()).hexdigest()
    table = list(csv.reader(io.StringIO(result["csv"])))
    assert [float(row[0]) for row in table[1:]] == [-1, 0, 1]
    assert list(map(float, table[2][1:])) == [7, 14, 2, 4, 1, 2]
    doc = result["document"]
    assert [d["points"][1]["y"] for d in doc["datasets"]] == [7, 14, 2, 4, 1, 2]
    verified = call("visualization_scientific_plot", operation="validate", document=doc)
    assert verified["figure_identity"] == result["figure_identity"]
    doc["title"] = "OH and original O site"
    args = dict(project_root=str(project), path="oh.plot.json")
    saved = call("visualization_scientific_plot", operation="save", document=doc, **args)
    assert saved["status"] == "saved", saved
    loaded = call("visualization_scientific_plot", operation="load", **args)["document"]
    assert loaded["title"] == doc["title"]
    binding = loaded["datasets"][2]["source"]["spectrum_parameters"]
    assert binding["atoms"] == [2]
    assert binding["original_rows"] == [mapping["rows"][1]]
    exported = call("visualization_scientific_plot", operation="export", output_stem="oh", formats=["svg"], **args)
    assert exported["status"] == "exported", exported
    assert b"<svg" in (project / "oh.svg").read_bytes()
    positions = model.findall(".//structure[@name='finalpos']/varray/v")
    positions[0].text, positions[1].text = positions[1].text, positions[0].text
    assert measure()["reason"] == "ordered_positions_mismatch"

    # The ordered geometry changes between the original build and a DOS
    # calculation after relaxation. The final position alone is not lineage.
    positions[0].text, positions[1].text = positions[1].text, positions[0].text
    folder = project / "relaxed"
    folder.mkdir()
    (folder / "POSCAR").write_bytes(content)
    (folder / "INCAR").write_text("IBRION=2\nNSW=18\nEDIFFG=-0.03\nNELM=2\nEDIFF=1E-5\n")
    log = (
        "vasp.6.4.3\nNELM = 2\nIBRION = 2\nNSW = 18\nEDIFFG = -0.03\n"
        "VRHFIN =O:\n VRHFIN =Cu:\n VRHFIN =H:\n ions per type = 2 2 1\n NIONS = 5\n"
        "direct lattice vectors reciprocal lattice vectors\n12 0 0\n0 12 0\n2 0 24\n"
        "position of ions in fractional coordinates (direct lattice)\n"
    )
    log += "".join(" ".join(map(str, row)) + "\n" for row in parsed["fractional"])
    final = "trial\n1\n12 0 0\n0 12 0\n2 0 24\nO Cu H\n2 2 1\nSelective dynamics\nCartesian\n"
    for step in [1, 2]:
        log += f"Iteration {step}( 1)\nIteration {step}( 2)\naborting loop because EDIFF is reached\n"
        log += " POSITION TOTAL-FORCE\n ---\n"
        for index, (x, y, z) in enumerate(parsed["cartesian"]):
            if index == 1 and step == 2:
                x += .12
            log += f"{x} {y} {z} 0 0 {0.2 if step == 1 else 0.01}\n"
            if step == 2:
                flags = " ".join("T" if value else "F" for value in parsed["selective_flags"][index])
                final += f"{x} {y} {z} {flags}\n"
        log += " ---\n FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n free energy TOTEN = -1.5 eV\n"
    (folder / "OUTCAR").write_text(log + "reached required accuracy\nGeneral timing and accounting informations\n")
    (folder / "CONTCAR").write_text(final)
    xyz = list(map(float, positions[1].text.split()))
    xyz[0] += .01
    positions[1].text = " ".join(map(str, xyz))
    assert measure()["reason"] == "ordered_positions_mismatch"
    config["adsorption"]["relaxation_workdir"] = "relaxed"
    restored = measure()
    assert restored["status"] == "ok", restored
    assert restored["site_mapping"]["relaxation"]["terminal_iteration"] == 2
    assert restored["csv"] == result["csv"]
    (folder / "CONTCAR").write_bytes(content)
    assert measure()["reason"] == "vasp_site_relaxation_unverified"
