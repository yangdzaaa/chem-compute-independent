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
