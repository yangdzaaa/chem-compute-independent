"""OUTCAR force history remains source-bound observation data."""

import json

from chem_compute_ops.workbench_projection import record_project_operation_result


def _result(rows, *, sha="a" * 64):
    return {
        "status": "review",
        "analysis_id": "analysis." + "b" * 64,
        "output_identity": {"OUTCAR": {"sha256": sha, "byte_size": 400}},
        "output_origin": "local_import",
        "analysis_result": {
            "outcar_summary": {
                "force_history_schema_version": "chem.compute.vasp.outcar-force-history.v1",
                "force_history": rows,
            },
            "convergence": {"status": "not_converged"},
        },
    }


def _figures(payload):
    return [
        figure
        for figure in payload["figures"]
        if figure["figure_type"] == "convergence_curve" and "力" in figure["title"]
    ]


def test_force_review_skill_preserves_raw_and_active_in_workbench(tmp_path):
    from chem_compute_ops.workbench_projection import workbench_projection_path
    from jsonschema import validate
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        skill_example,
        start_mcp_server,
    )

    root, evidence = tmp_path / "project", tmp_path / "evidence"
    root.mkdir()
    evidence.mkdir()
    tool = "chem_compute_project_analyze"
    args = skill_example("chem-scientific-analysis", tool, case="relax_force_review")
    args["project_root"] = str(root)
    folder = root / args["vasp_output_dir"]
    folder.mkdir()
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }) as server:
        initialize_mcp(server)
        catalog = call_mcp_tool(server, "chem_compute_list_servers", {}, 2)
        assert catalog["servers"]
        live = call_mcp_tool(server, "chem_compute_list_tools",
                             {"server": "chem-compute", "tool": tool, "detail": "full"}, 3)
        assert live["call_with"] == "direct" and live["tools"][0]["name"] == tool
        validate(args, live["tools"][0]["inputSchema"])
        empty = call_mcp_tool(server, tool, args, 4)
        assert "vasp_force_missing" in empty["scientific_warnings"]
        assert not empty["scientific_qualification_passed"]
        (folder / "INCAR").write_text("IBRION=2; NSW=30; EDIFFG=-.03; ISIF=2\n")
        (folder / "POSCAR").write_text(
            "Si\n1\n5 0 0\n0 5 0\n0 0 5\nSi\n2\nSelective dynamics\nDirect\n0 0 0 F F F\n0 0 .3 T T T\n"
        )
        (folder / "OUTCAR").write_text(
            " vasp.6.4\n NIONS = 2\n Iteration 1( 1)\n POSITION TOTAL-FORCE (eV/Angst)\n"
            "-----\n0 0 0 3 0 0\n0 0 1.5 0 0 .01\n-----\n free  energy   TOTEN  = -12.34 eV\n"
        )
        result = call_mcp_tool(server, tool, args, 5)
        assert result["workbench_projection_updated"] and not result["scientific_qualification_passed"]
        payload = json.loads(workbench_projection_path(root).read_text())
        raw, active = _figures(payload)
        for figure, expected in ((raw, 3), (active, .01)):
            assert figure["output_identity"]["OUTCAR"] == result["output_identity"]["OUTCAR"]
            assert figure["analysis_id"] == result["analysis_id"]
            assert figure["y_axis_unit"] == "eV/Å"
            assert figure["series"][0]["points"][0]["y"] == expected
        repeat = call_mcp_tool(server, tool, args, 6)
        assert repeat["analysis_id"] == result["analysis_id"]
        poscar = folder / "POSCAR"
        poscar.write_text(poscar.read_text().replace("F F F", "T T T"))
        changed = call_mcp_tool(server, tool, args, 7)
        assert changed["output_identity"]["OUTCAR"] == result["output_identity"]["OUTCAR"]
        assert changed["analysis_id"] != result["analysis_id"] and not changed["parse_reused"]
        current = json.loads(workbench_projection_path(root).read_text())
        latest = [f for f in _figures(current) if f["analysis_id"] == changed["analysis_id"]]
        assert len(latest) == 2
        assert [f["series"][0]["points"][0]["y"] for f in latest] == [3, 3]
        assert not changed["scientific_qualification_passed"]


def test_invalid_masks_and_discontinuous_blocks_do_not_create_a_force_curve(tmp_path):
    result = _result([
        {"step": 1, "ionic_iteration": 8, "max_force_ev_per_ang": 3, "active_max_force_ev_per_ang": .01},
        {"step": 3, "ionic_iteration": 9, "max_force_ev_per_ang": .1, "active_max_force_ev_per_ang": .2},
        {"step": 4, "ionic_iteration": 10, "max_force_ev_per_ang": -.3, "active_max_force_ev_per_ang": 0},
    ])
    result["analysis_result"]["outcar_summary"]["force_mask_warning"] = "unavailable"
    path = record_project_operation_result(project_root=tmp_path, task_id="test", engine="vasp",
                                           action="analyze", result=result)
    raw, active = _figures(json.loads(path.read_text()))
    assert [[p["y"] for p in s["points"]] for s in raw["series"]] == [[3], [.1, None]]
    assert active["data_status"] == "unavailable"
    assert not any(p["y"] is not None for s in active["series"] for p in s["points"])


def test_wrong_outcar_cannot_supply_either_force_figure(tmp_path):
    result = _result([{"step": 1, "max_force_ev_per_ang": .5, "active_max_force_ev_per_ang": .3}])
    result["analysis_result"]["outcar_summary"]["source_sha256"] = "b" * 64
    path = record_project_operation_result(project_root=tmp_path, task_id="test", engine="vasp",
                                           action="analyze", result=result)
    raw, active = _figures(json.loads(path.read_text()))
    assert all(f["data_status"] == "unavailable" and not f["series"] for f in (raw, active))


def test_workbench_force_series_separates_missing_ionic_iterations(tmp_path):
    rows = [
        {"step": index, "ionic_iteration": step, "max_force_ev_per_ang": 0.5}
        for index, step in enumerate((11, 12, 14, 15, 1), 1)
    ]
    path = record_project_operation_result(
        project_root=tmp_path, task_id="relax", engine="vasp", action="analyze", result=_result(rows),
    )
    for figure in _figures(json.loads(path.read_text())):
        assert figure["x_axis_label"] == "离子步号"
        assert [[p["x"] for p in s["points"]] for s in figure["series"]] == [[11, 12], [14, 15], [1]]
        assert "完整力块 3" in figure["series"][1]["points"][0]["label"]


def test_bad_force_frame_does_not_erase_good_history_or_bridge_gaps(tmp_path):
    result = _result([
        {"step": i, "max_force_ev_per_ang": 1, "active_max_force_ev_per_ang": active}
        for i, active in enumerate((0, 1.1, .02, True, None), 1)
    ])
    result["analysis_result"]["outcar_summary"].update(
        active_force_available=False, latest_force_block_complete=False,
    )
    path = record_project_operation_result(project_root=tmp_path, task_id="test", engine="vasp",
                                           action="analyze", result=result)
    raw, active = _figures(json.loads(path.read_text()))
    assert "末步未完整" in raw["data_note"] and "末步未完整" in active["data_note"]
    assert [p["y"] for p in active["series"][0]["points"]] == [0, None, .02, None, None]
    assert active["data_status"] == "preliminary"


def test_force_history_is_source_bound_and_keeps_observation_boundary(tmp_path):
    path = record_project_operation_result(
        project_root=tmp_path,
        task_id="relax",
        engine="vasp",
        action="analyze",
        result=_result(
            [
                {"step": 1, "max_force_ev_per_ang": 0.8, "active_max_force_ev_per_ang": 0.7},
                {"step": 2, "max_force_ev_per_ang": 0.2, "active_max_force_ev_per_ang": 0.1},
            ]
        ),
    )
    payload = json.loads(path.read_text())
    figures = _figures(payload)
    assert len(figures) == 2
    assert [point["x"] for point in figures[0]["series"][0]["points"]] == [1, 2]
    assert [point["y"] for point in figures[0]["series"][0]["points"]] == [0.8, 0.2]
    assert [point["y"] for point in figures[1]["series"][0]["points"]] == [0.7, 0.1]
    for figure in figures:
        assert figure["source_ref"] == {"ref_id": "sha256:" + "a" * 64, "ref_type": "artifact"}
        assert figure["data_status"] == "preliminary"
        assert figure["point_update"] == "replace"
        assert "不代表收敛合格" in figure["data_note"]
        assert "科学资格" in figure["data_note"]


def test_force_history_restart_segments_and_new_source_replace_current_curve(tmp_path):
    first = _result(
        [
            {"step": 1, "max_force_ev_per_ang": 0.8},
            {"step": 2, "max_force_ev_per_ang": 0.5},
            {"step": 1, "max_force_ev_per_ang": 0.3},
        ]
    )
    path = record_project_operation_result(
        project_root=tmp_path,
        task_id="relax",
        engine="vasp",
        action="analyze",
        result=first,
    )
    payload = json.loads(path.read_text())
    assert [
        [point["x"] for point in series["points"]] for series in _figures(payload)[0]["series"]
    ] == [
        [1, 2],
        [1],
    ]
    second = _result([{"step": 1, "max_force_ev_per_ang": 0.04}], sha="c" * 64)
    second["analysis_id"] = "analysis." + "d" * 64
    path = record_project_operation_result(
        project_root=tmp_path,
        task_id="relax",
        engine="vasp",
        action="analyze",
        result=second,
    )
    payload = json.loads(path.read_text())
    current = [
        figure for figure in _figures(payload) if figure["analysis_id"] == second["analysis_id"]
    ]
    assert len(current) == 2
    assert current[0]["source_ref"] == {"ref_id": "sha256:" + "c" * 64, "ref_type": "artifact"}
    assert current[0]["series"][0]["points"][0]["y"] == 0.04


def test_empty_or_invalid_force_history_clears_current_curve(tmp_path):
    path = record_project_operation_result(
        project_root=tmp_path,
        task_id="relax",
        engine="vasp",
        action="analyze",
        result=_result([{"step": 1, "max_force_ev_per_ang": 0.8}]),
    )
    empty = _result([])
    empty["analysis_id"] = "analysis." + "e" * 64
    path = record_project_operation_result(
        project_root=tmp_path,
        task_id="relax",
        engine="vasp",
        action="analyze",
        result=empty,
    )
    payload = json.loads(path.read_text())
    current = [
        figure for figure in _figures(payload) if figure["analysis_id"] == empty["analysis_id"]
    ]
    assert len(current) == 2
    assert all(
        figure["series"] == [] and figure["data_status"] == "unavailable" for figure in current
    )
    assert all("不能沿用旧曲线" in figure["data_note"] for figure in current)
