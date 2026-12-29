"""Run only the named analysis and visualization examples over the real router."""

import hashlib
import itertools
import json
import os
import re
from pathlib import Path

import pytest
from _mcp_test_helpers import initialize_mcp, mcp_request, skill_example, start_mcp_server
from jsonschema import validate
from PIL import Image

ANALYSIS = "visualization_molecular_analysis"
PLOT = "visualization_scientific_plot"


@pytest.fixture
def router(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    # Portable servers strip inherited CHEM_* keys. Forward just the executable
    # that opted this fixture into native wavefunction tests.
    if executable := os.environ.get("CHEM_COMPUTE_MULTIWFN_EXECUTABLE"):
        env["CHEM_COMPUTE_MULTIWFN_EXECUTABLE"] = executable
    proc = start_mcp_server("compute", env_overrides=env)
    ids = itertools.count(2)

    def call(name, **arguments):
        response = mcp_request(proc, dict(jsonrpc="2.0", method="tools/call", id=next(ids),
                                          params=dict(name=name, arguments=arguments)))
        assert "error" not in response
        msg = response["result"]
        assert not msg.get("isError"), str(msg)[:500]
        return msg.get("structuredContent") or json.loads(msg["content"][0]["text"])

    try:
        initialize_mcp(proc)
        assert "visualization" in call("chem_compute_list_servers", compact=True)["servers"]
        catalog = call("chem_compute_list_tools", server="visualization", tools=[ANALYSIS, PLOT], detail="full")
        schemas = {t["name"]: t["inputSchema"] for t in catalog["tools"]}

        def invoke(tool, **arguments):
            params = {**arguments, "project_root": str(project)}
            validate(params, schemas[tool])
            result = call("chem_compute_call_tool", server="visualization", tool=tool, arguments=params)
            assert result["handler_executed"] and not result["can_promote_to_success"]
            return result["result"]

        yield project, invoke
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def example(tool, case, operation):
    skill = "chem-scientific-analysis" if tool == ANALYSIS else "chem-scientific-visualization"
    request = skill_example(skill, tool, case=case)
    assert (request["server"], request["tool"]) == ("visualization", tool)
    assert request["arguments"]["operation"] == operation
    return request["arguments"]


def test_field_units_sampling_and_boundary_through_stdio(router):
    project, invoke = router
    src = project / "LOCPOT"
    src.write_text("test\n1\n2 0 0\n0 1 0\n0 0 1\nH\n1\nDirect\n0 0 0\n\n2 1 1\n1 3\n")
    args = example(ANALYSIS, "periodic_profile", "profile")
    profile = invoke(ANALYSIS, **args)["result"]
    document = json.loads((project / profile["plot"]["path"]).read_bytes())
    dataset, = document["datasets"]
    assert dataset["source"]["source_sha256"] == profile["source_sha256"]
    assert dataset["source"]["field_parameters"]["grid_pbc"] == [True]*3
    assert [p["y"] for p in dataset["points"]] == [1, 2, 3, 2, 1]
    assert profile["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert profile["grid_pbc"] == [True]*3 and profile["y_unit"] == "eV"
    assert [p["y"] for p in profile["points"]] == [1, 2, 3, 2, 1]
    mismatch = invoke(ANALYSIS, **args, scalar_unit="hartree")
    assert mismatch["status"] == "blocked" and "scalar_unit_conflicts" in str(mismatch)
    reduced = invoke(ANALYSIS, field_path=src.name, operation="integrate", max_points=1)
    assert reduced["status"] == "blocked" and "full_grid" in str(reduced)
    full = invoke(ANALYSIS, field_path=src.name, operation="integrate")["result"]
    assert full["integral"] == 4 and full["unit"] == "(eV)*angstrom^3"
    cube = Path(__file__).parents[2] / "chem_compute_gaussian/tests/fixtures/nonorthogonal_origin.cube"
    (project / cube.name).write_bytes(cube.read_bytes())
    args.update(field_path=cube.name, parameters=dict(start=[1.2, -2.3, .4], end=[4.4, -1.5, .4], samples=5))
    args["plot_path"] = "cube.plot.json"
    profile = invoke(ANALYSIS, **args, scalar_unit="arbitrary")["result"]
    assert profile["grid_pbc"] == [False]*3 and profile["y_unit"] == "arbitrary"
    assert profile["points"][0]["y"] == -1.5 and profile["points"][-1]["y"] is None
    assert profile["unit_declaration"] == "explicit user analysis parameter"
    document = json.loads((project / profile["plot"]["path"]).read_bytes())
    assert document["datasets"][0]["points"][-1]["y"] is None
    assert invoke(PLOT, operation="validate", document=document)["figure_identity"] == profile["plot"]["figure_identity"]
    slice_args = example(ANALYSIS, "cube_plane", "slice")
    plane = invoke(ANALYSIS, **slice_args)["result"]
    assert plane["levels"] == [-.5, .5] and plane["contours"]
    assert all(v is None for v in plane["values"][-1])
    exported = invoke(ANALYSIS, operation="slice_export", document=plane, formats=["svg"], output_stem="plane")
    path = project / exported["artifacts"][0]["path"]
    assert "arbitrary" in path.read_text() and "0.5" in path.read_text()


def test_ir_batch_to_editable_plot_and_export_through_stdio(router):
    project, invoke = router
    # Minimal format witnesses. The second Gaussian intensity is a measured zero.
    (project / "input.log").write_text(
        "#p RHF/STO-3G Freq\n SCF Done: E(RHF) = -1\n Frequencies -- 1000 1200\n"
        " IR Inten -- 20 0\n Normal termination of Gaussian 16\n"
    )
    (project / "water.out").write_text("""|  1> ! HF STO-3G Freq
FINAL SINGLE POINT ENERGY -1
VIBRATIONAL FREQUENCIES
 6: 1010.00 cm**-1
 7: 1200.00 cm**-1
NORMAL MODES
IR SPECTRUM
-----------

Mode   freq       eps      Int      T**2         TX        TY        TZ
      cm**-1   L/(mol*cm) km/mol    a.u.
---------------------------------------------------------------------
 6: 1010.00 0.0001 42.0 0.1 ( 0.0 0.0 0.0 )
 7: 1200.00 0.0000 0.0 0.0 ( 0.0 0.0 0.0 )

****ORCA TERMINATED NORMALLY****
""")
    args = example(ANALYSIS, "ir_overlay", "spectra_batch")
    batch = invoke(ANALYSIS, **args)["result"]
    assert batch["plot"]["status"] == "saved", batch["rows"]
    assert batch["parsed_segments"] == 2 and not batch["scientifically_qualified"]
    assert all("points" not in row for row in batch["rows"])
    export = example(PLOT, "ir_export", "export")
    assert export["path"] == batch["plot"]["path"]
    path = project / export["path"]
    saved = json.loads(path.read_bytes())
    assert saved["figure_id"] == batch["analysis_id"]
    assert saved["x_axis"]["reverse"] and saved["x_axis"]["unit"] == "cm^-1"
    assert saved["y_axis"]["unit"] == "(km/mol)/(cm^-1)"
    assert [ds["label"] for ds in saved["datasets"]] == ["GAUSSIAN", "ORCA"]
    for row, dataset in zip(batch["rows"], saved["datasets"], strict=True):
        assert len(dataset["points"]) == 1001 and dataset["sticks"][1]["y"] == 0
        assert dataset["stick_unit"] == "km/mol"
        assert dataset["processing_id"] == row["processing_id"]
        assert dataset["source"]["analysis_id"] == row["analysis_id"]
        assert dataset["source"]["spectrum_parameters"]["basis"] == row["request"]["basis"]
        assert dataset["source"]["spectrum_parameters"]["method"] == row["request"]["method"]
        assert dataset["source"]["source_sha256"] == hashlib.sha256((project / row["path"]).read_bytes()).hexdigest()
    assert saved["datasets"][1]["sticks"][0]["point_id"] == "6"
    exported = invoke(PLOT, **export)
    assert exported["figure_identity"] == batch["plot"]["figure_identity"]
    assert exported["page_mm"] == [272.29, 208.41]
    assert len(exported["artifacts"]) == 2
    for item in exported["artifacts"]:
        artifact = project / item["path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == item["sha256"]
        if artifact.suffix == ".png":
            with Image.open(artifact) as png:
                assert png.size == tuple(int(mm / 25.4 * 600) for mm in exported["page_mm"])
                assert png.info["dpi"] == pytest.approx([600, 600], abs=.01)
        else:
            assert artifact.suffix == ".pdf"
            media = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", artifact.read_bytes())
            assert [float(v)*25.4/72 for v in media.groups()] == pytest.approx(exported["page_mm"])
    sources = args["parameters"]["sources"]
    sources[1]["options"] = {"normalize": True}
    incompatible = invoke(ANALYSIS, **args)["result"]
    assert incompatible["plot"]["status"] == "blocked" and "units" in incompatible["plot"]["reason"]
    del sources[1]["options"]
    sources[0]["expected_sha256"] = "0"*64
    stale = invoke(ANALYSIS, **args)["result"]
    assert stale["plot"]["status"] == "blocked" and stale["rows"][1]["status"] == "available"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == batch["plot"]["sha256"]
    sources[0]["expected_sha256"] = batch["rows"][0]["sha256"]
    conflict = invoke(ANALYSIS, **args, plot_base_sha256="0"*64)["result"]
    assert conflict["plot"]["reason"] == "file_revision_conflict"
    assert all(row["status"] == "available" and "points" not in row for row in conflict["rows"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == batch["plot"]["sha256"]
    refreshed = invoke(ANALYSIS, **args, plot_base_sha256=batch["plot"]["sha256"])["result"]
    assert refreshed["plot"]["status"] == "saved"


def test_verified_xvg_fit_and_workbench_plot_keep_explicit_units(router):
    from _mcp_router_helpers import load_mcp_module
    from chem_compute_md.msd_profile import GromacsMsdParameters
    from chem_compute_ops.workbench_projection import record_project_operation_result
    from test_output_identity import manifest

    project, invoke = router
    path = project / "msd.xvg"
    parse = load_mcp_module("mcp_project_analysis")._project_facade_gromacs_plot_result
    method = GromacsMsdParameters(
        analysis_selection="System", analysis_start_ps=0, analysis_end_ps=5,
        msd_restart_ps=1, msd_max_lag_ps=4, msd_fit_start_ps=1, msd_fit_end_ps=4,
    ).observation()
    request = dict(analysis_kind="msd", msd_parameters=method,
                   parser_parameters={"sampling_diagnostics_sha256": "stale"},
                   parser_contract="stale", plot_data={"stale": True})
    xvg = ('@ xaxis label "Time (ps)"\n@ yaxis label "MSD (nm\\S2\\N)"\n'
           '@ s0 legend "D[System] = 10"\n0 0\n1 .1\n2 .2\n3 .3\n4 .4\n')
    for conflict in [xvg.replace("ps", "ns"), xvg.replace("nm", "Å"), xvg.replace("(ps)", "/ ns")]:
        path.write_text(conflict)
        rejected = parse(request, collection=manifest(path))
        raw, fit = rejected["plot_data"], rejected["msd_fit_diagnostics"]
        assert raw["x_axis_label"] in conflict and raw["y_axis_label"] in conflict
        assert raw["series"][0]["label"] == "D[System] = 10" and "stale" not in raw
        assert fit["status"] == "unavailable" and "candidate_diffusion_cm2_s" not in fit
        assert not ({"fit_line", "residual_points", "slope"} & fit.keys())
        assert rejected["parser_contract"] == "chem.compute.md.xvg.v1"
        assert "sampling_diagnostics_sha256" not in rejected["parser_parameters"]
        assert rejected["plot_error"] == "xvg_msd_unit_conflict"
        assert rejected["output_identity"]["msd.xvg"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text(xvg.replace("D[System]", "D[Solvent]"))
    rejected = parse(request, collection=manifest(path))
    assert rejected["plot_error"] == "xvg_msd_group_conflict"
    assert rejected["plot_data"]["series"][0]["label"] == "D[Solvent] = 10"
    fit = rejected["msd_fit_diagnostics"]
    assert fit["status"] == "unavailable" and fit["reason"] == "xvg_msd_group_conflict"
    assert not ({"candidate_diffusion_cm2_s", "slope", "fit_line", "log_log_points"} & fit.keys())
    assert rejected["parser_parameters"]["msd_fit_diagnostics_sha256"] == hashlib.sha256(
        json.dumps(fit, sort_keys=True, allow_nan=False).encode()).hexdigest()
    for text, code in [
        ('@ title "RMSD"\n' + xvg, "xvg_msd_observable_conflict"),
        ('@ xaxis label "Time (ns)"\n' + xvg, "xvg_metadata_conflict"),
        (xvg.replace("4 .4", "0 .4"), "time_not_strictly_increasing"),
        (xvg.split("0 0\n")[0] + "0 0 0\n1 .1 .3\n2 .2 .6\n", "xvg_msd_single_group_required"),
    ]:
        path.write_text(text)
        invalid = parse(request, collection=manifest(path))
        assert invalid["plot_error"] == code
        assert invalid["plot_data"]["series"] and invalid["msd_fit_diagnostics"]["status"] == "unavailable"
        assert "candidate_diffusion_cm2_s" not in invalid["msd_fit_diagnostics"]
        view = record_project_operation_result(
            project_root=project, task_id="msd", engine="md", action="analyze",
            result={"status": "ok", "analysis_result": invalid},
        )
        raw = [f for f in json.loads(view.read_bytes())["figures"] if f["series"]]
        assert len(raw) == 1
        assert [s["label"] for s in raw[0]["series"]] == [s["label"] for s in invalid["plot_data"]["series"]]
        assert raw[0]["source_ref"]["ref_id"] == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        assert raw[0]["y_axis_label"] == invalid["plot_data"]["y_axis_label"]
        assert "仅显示原始曲线" in raw[0]["data_note"]
    path.write_text(xvg)
    data = parse(rejected, collection=manifest(path))
    assert data["msd_fit_diagnostics"]["status"] == "estimated"
    assert data["plot_data"]["raw_axis_labels"]["x"] == "Time (ps)"
    assert data["plot_data"]["raw_legend"] == "D[System] = 10"
    numeric = {**method, "analysis_selection": "0"}
    numeric = GromacsMsdParameters.model_validate(
        {key: numeric[key] for key in GromacsMsdParameters.model_fields}).observation()
    by_id = parse({**request, "msd_parameters": numeric}, collection=manifest(path))
    assert by_id["plot_data"]["raw_legend"] == "D[System] = 10"
    assert "plot_warning" not in data and "plot_error" not in data
    projection = record_project_operation_result(
        project_root=project, task_id="msd", engine="md", action="analyze",
        result={"status": "ok", "analysis_result": data},
    )
    figure = next(f for f in json.loads(projection.read_bytes())["figures"] if f["y_axis_label"] == "MSD (nm²)")
    args = example(PLOT, "analysis_figure", "from_figure")
    args["figure_id"] = figure["figure_id"]
    saved = invoke(PLOT, **args)
    assert saved["status"] == "saved", saved
    document = json.loads((project / saved["path"]).read_bytes())
    assert document["datasets"][0]["source"]["source_ref"]["ref_id"] == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    assert document["datasets"][0]["points"][-1]["y"] == .4
    assert document["x_axis"]["unit"] == "ps" and document["y_axis"]["unit"] == "nm²"
    assert all((s["x_unit"], s["y_unit"]) == ("ps", "nm²") for s in document["datasets"])
    assert invoke(PLOT, operation="validate", document=document)["figure_identity"] == saved["figure_identity"]


def test_project_figure_requires_one_readable_source_in_its_workspace(router):
    from chem_compute_ops.workbench_projection_store import _workspace_id, workbench_projection_path

    project, invoke = router
    source = workbench_projection_path(project)
    source.parent.mkdir(parents=True, exist_ok=True)
    local = _workspace_id(project)
    foreign = _workspace_id(project.parent / "other")
    args = example(PLOT, "analysis_figure", "from_figure")
    args.update(figure_id="curve.a", path="curve.plot.json")
    dest = project / args["path"]
    series = dict(series_id="s", label="Energy", points=[
        dict(point_id="zero", x=1, y=0), dict(point_id="gap", x=2, y=None, status="missing"),
    ])
    good = dict(figure_id="curve.a", figure_type="comparison", title="Energy", chart_type="line",
                x_axis_label="Step", y_axis_label="Energy", y_axis_unit="eV", series=[series])
    conflict = dict(good, figure_type="dos", task_ids=["vasp:test"],
                    output_identity={"DOSCAR": {"sha256": "a" * 64}},
                    source_ref={"ref_id": "sha256:" + "b" * 64, "ref_type": "output"})

    def view(workspace, figures):
        source.write_text(json.dumps(dict(workspace_id=workspace, figures=figures)))
        original = source.read_bytes()
        response = invoke(PLOT, **args)
        assert source.read_bytes() == original
        return response

    for workspace, figures, code in (
        (foreign, [good], "projection_workspace_mismatch"),
        ("", [good], "projection_workspace_mismatch"),
        (local, [good, good], "project_figure_ambiguous"),
        (local, [dict(good, data_status="unavailable")], "project_figure_unavailable"),
        (local, [conflict], "project_figure_unavailable"),
        (local, [dict(good, series=[])], "project_figure_no_data"),
        (local, [dict(good, series=[dict(series, points=series["points"][1:])])], "project_figure_no_data"),
    ):
        rejected = view(workspace, figures)
        assert rejected["status"] == "blocked" and code in rejected["blockers"], rejected
        assert not dest.exists()
    saved = view(local, [dict(conflict, figure_id="another"), good])
    assert saved["status"] == "saved"
    original = dest.read_bytes()
    assert [p["y"] for p in json.loads(original)["datasets"][0]["points"]] == [0, None]
    args["base_sha256"] = hashlib.sha256(original).hexdigest()
    assert view(foreign, [good])["status"] == "blocked"
    assert dest.read_bytes() == original
    # An old empty document can still be opened for repair, not published as a result.
    draft = dict(json.loads(original), datasets=[])
    (project / "empty.plot.json").write_text(json.dumps(draft))
    assert invoke(PLOT, operation="load", path="empty.plot.json")["document"]["datasets"] == []
    for operation in ("preview", "export"):
        blocked = invoke(PLOT, operation=operation, path="empty.plot.json",
                         output_stem="empty-output", formats=["svg"])
        assert blocked["status"] == "blocked" and "plot_has_no_visible_data" in blocked["blockers"]
    assert not list(project.glob("empty-output.*"))


def test_magnetic_overlay_requires_matching_references(router):
    from test_molecular_spectra import GAUSS, ORCA

    project, invoke = router
    (project / "magnetic.log").write_text(GAUSS)
    (project / "magnetic.out").write_text(ORCA)
    for kind, settings, mismatch in [
        ("nmr", dict(element="H", reference_name="TMS", reference_ppm=31,
                     reference_method="B3LYP", reference_basis="def2-SVP"), dict(reference_name="other")),
        ("epr", dict(microwave_ghz=9.5), dict(microwave_ghz=9.8)),
    ]:
        sources = [dict(kind=kind, engine=engine, path=path, method="B3LYP", basis="def2-SVP", fwhm=.1, **settings)
                   for engine, path in [("gaussian", "magnetic.log"), ("orca", "magnetic.out")]]
        args = dict(operation="spectra_batch", plot_path=f"{kind}.plot.json",
                    parameters=dict(detail="compact", sources=sources))
        reply = invoke(ANALYSIS, **args)["result"]
        assert reply["plot"]["status"] == "saved"
        document = json.loads((project / reply["plot"]["path"]).read_bytes())
        assert document["x_axis"]["reverse"] == (kind == "nmr")
        assert settings.items() <= document["datasets"][0]["source"]["spectrum_parameters"].items()
        sources[1].update(mismatch)
        conflict = invoke(ANALYSIS, **args)["result"]
        assert conflict["plot"]["reason"] == "plot_requires_matching_magnetic_reference"
        assert all(row["status"] == "available" for row in conflict["rows"])


def test_uv_vis_uses_printed_root_ids_and_distinguishes_density_conventions(router):
    from test_molecular_spectra import GAUSS

    project, invoke = router
    (project / "states.log").write_text(GAUSS)
    source = dict(engine="gaussian", path="states.log", method="B3LYP", basis="def2-SVP",
                  kind="uv_vis", fwhm=.2, options=dict(axis="nm", wavelength_density=True))
    args = dict(operation="spectra_batch", plot_path="states.plot.json", output_path="spectra.json",
                parameters=dict(detail="compact", sources=[source]))
    response = invoke(ANALYSIS, **args)
    assert response["plot"]["status"] == "saved"
    doc = json.loads((project / response["plot"]["path"]).read_bytes())
    ds, = doc["datasets"]
    assert [s["point_id"] for s in ds["sticks"]] == ["2", "3"]
    assert ds["source"]["spectrum_parameters"]["stick_id_field"] == "root"
    assert ds["x_unit"] == "nm" and ds["y_unit"] == "f/nm"
    assert ds["source"]["spectrum_parameters"]["fwhm_unit"] == "eV"
    assert json.loads((project / response["path"]).read_bytes())["plot"] == response["plot"]
    args.pop("output_path")
    source["options"]["normalize"] = True
    args["parameters"]["sources"].append(dict(source, options=dict(axis="nm", normalize=True)))
    blocked = invoke(ANALYSIS, **args)["result"]
    assert blocked["plot"]["reason"] == "plot_requires_matching_wavelength_density_convention"
