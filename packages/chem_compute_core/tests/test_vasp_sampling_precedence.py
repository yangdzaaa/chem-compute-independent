"""A written KSPACING value cannot override a primary KPOINTS file."""

from _mcp_router_helpers import load_chem_mcp_server
from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.project_engine import VaspProjectEngine
from test_vasp_defect_handoff import call

_CODE = "incar_kspacing_ignored_by_kpoints"


def test_edited_spacing_preserves_inputs_and_surfaces_effective_mesh(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    (root / "POSCAR").write_text("Al\n1\n4 0 0\n0 4 0\n0 0 4\nAl\n1\nDirect\n0 0 0\n")
    # Public synthetic metadata only, not a potential.
    pot = root / "POTCAR"
    pot.write_text("TITEL = PAW_PBE Al 01Jan2000\nVRHFIN = Al: s2p1\nEnd of Dataset\n")
    plan = call(
        "vasp_recommend_task_settings", workdir=str(root), task_family="relax",
        periodic_boundary_flags=[True] * 3, maximum_reciprocal_spacing_inv_angstrom=.4,
    )["application_plan"]
    dest = root / "03_计算" / "preview"
    params = dict(plan["preview_parameters"], workdir=str(dest), defer_potcar=False, potcar_path=str(pot))
    tool = plan["preview_tool"]
    before = call(tool, **params)
    assert "sampling_review" not in before
    assert params["kpoints"] == [4, 4, 4]
    params["incar_overrides"].update(ENCUT=378, EDIFF="2E-5", EDIFFG="-0.04", KSPACING="0.18")
    preview = call(tool, **params)
    assert preview["status"] == "preview" and not dest.exists()
    review = preview["sampling_review"]
    assert _CODE in preview["warnings"]
    assert review["effective_source"] == "KPOINTS" and review["mode"] == "Gamma"
    assert review["mesh"] == [4, 4, 4] and review["ignored_incar"] == {"KSPACING": "0.18"}
    assert preview["files"]["KPOINTS"]["content"] == before["files"]["KPOINTS"]["content"]
    params.update(write=True, parameter_reasons={
        key: "仅用于本次输入优先级测试。未验证数值收敛。" for key in preview["missing_incar_parameter_reasons"]
    })
    preview = call(tool, **dict(params, write=False))
    assert preview["sampling_review"] == review and not dest.exists()
    built = call(tool, **params)
    assert built["status"] == "compiled", built.get("blockers")
    assert built["sampling_review"] == review
    for name in ("INCAR", "KPOINTS"):
        assert (dest / name).read_text() == preview["files"][name]["content"]
    tags = incar_values((dest / "INCAR").read_text())
    for key, value in params["incar_overrides"].items():
        assert tags[key] == str(value)
    result = call("vasp_validate_input_set", workdir=str(dest))
    assert result["status"] == "ok" and _CODE in result["warnings"]
    assert result["input_settings"]["sampling_review"] == review
    audit = call("vasp_task_readiness_audit", workdir=str(dest), task_family="relax", stage="preflight")
    [finding] = [f for f in audit["findings"] if f["check_id"] == "kpoints." + _CODE]
    assert finding["risk"] == "REVIEW" and finding["actual_value"] == review

    job = load_chem_mcp_server().chem_compute_project_prepare({
        "engine": "vasp", "task_family": "relax", "backend": "local", "task_id": "mesh-review",
        "project_root": str(root), "source_directory": str(dest), "execute": False,
    })
    assert job["status"] == "planned", job.get("blockers")
    assert job["task_family_check"]["details"]["sampling_review"] == review, job.keys()
    engine = VaspProjectEngine(None)
    files = {name: (dest / name).read_bytes() for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR")}
    updated, changes = engine.adjust_recovery_inputs(files, {"incar_overrides": {"NSW": 30}})
    assert changes.keys() == {"NSW"} and updated["KPOINTS"] == files["KPOINTS"]
    for inputs in (files, updated):
        report = engine.check(inputs, {"workdir": str(dest), "task_family": "relax"})
        assert not report["blockers"] and _CODE in report["warnings"]
        assert report["task_family_check"]["details"]["sampling_review"] == review
    (dest / "INCAR").write_text("ENCUT=378; EDIFF=2E-5 ! KSPACING=0.18\n")
    result = call("vasp_validate_input_set", workdir=str(dest))
    assert _CODE not in result["warnings"] and "sampling_review" not in result["input_settings"]


def test_band_path_never_reports_a_fictitious_mesh(tmp_path):
    result = call(
        "vasp_input_bundle_compile", workdir=str(tmp_path), task_family="band",
        kpoints_strategy="line", line_path=["G 0 0 0", "X 0.5 0 0"], defer_potcar=True,
        incar_overrides={"KSPACING": 0.2}, write=False,
    )
    assert result["sampling_review"]["mesh"] is None
    assert result["sampling_review"]["mode"] == "Line-mode"
    assert "0.5 0 0 ! X" in result["files"]["KPOINTS"]["content"]


def test_builtin_template_matches_plan_and_readback_on_reuse(tmp_path):
    from itertools import count

    from _mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        start_mcp_server,
        write_minimal_vasp_input_set,
    )

    wd = tmp_path / "reuse"
    write_minimal_vasp_input_set(wd)
    incar = wd / "INCAR"
    original = incar.read_bytes() + b"kspacing=0.14 ! KSPACING=0.44\n"
    incar.write_bytes(original)
    path = wd / "KPOINTS"
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as proc:
        initialize_mcp(proc)
        ids = count(3)

        def route(tool, arguments, server="vasp"):
            reply = call_mcp_tool(
                proc, "chem_compute_call_tool",
                dict(server=server, tool=tool, arguments=arguments), next(ids),
            )
            assert reply.get("result"), reply
            return reply["result"]

        def generate(mode, write, **options):
            return route(
                "vaspkit_generate_kpoints", dict(workdir=str(wd), mode=mode, write=write, **options),
                "vaspkit-vtst",
            )

        for mode, options in (
            ("gamma", {}), ("gamma_only", {}), ("Gamma", {"mesh": [3, 3, 1]}),
            ("mp", {"mesh": [4, 2, 1], "shift": [.5, 0, 0]}),
            ("slab-2d", {"mesh": [3, 3, 1]}),
        ):
            before = path.read_bytes()
            plan = route("vasp_kpoints_plan", dict(strategy=mode, **options))
            preview = generate(mode, False, **options)
            assert not preview["written"] and path.read_bytes() == before
            assert preview["mesh"] == options.get("mesh", [1, 1, 1])
            assert preview["sampling_review"]["ignored_incar"] == {"KSPACING": "0.14"}
            written = generate(mode, True, **options)
            assert written["written"] and _CODE in written["warnings"]
            assert path.read_text() == preview["content"] == plan["content"] == written["content"]
            actual = route("vasp_validate_input_set", {"workdir": str(wd)})["input_settings"]
            assert actual["sampling_review"] == preview["sampling_review"] == written["sampling_review"]
            assert actual["kpoints"]["mesh"] == preview["mesh"]
            assert incar.read_bytes() == original

        before = path.read_bytes()
        for mode, options in (
            ("gamma-only", {"mesh": [3, 3, 1]}), ("gamma_only", {"shift": [.5, 0, 0]}),
            ("gamma", {"mesh": []}), ("gamma", {"mesh": [1, 0, 1]}),
            ("slab", {"mesh": [3, 3, 5]}), ("mp", {"mesh": [3, 3]}),
            ("line", {"mesh": [3, 3, 1]}), ("gamma", {"line_path": ["G 0 0 0", "X .5 0 0"]}),
        ):
            invalid = generate(mode, True, **options)
            assert not invalid["written"] and invalid["problems"] and invalid["content"] is None
            assert path.read_bytes() == before and incar.read_bytes() == original


def test_split_project_preparation_preserves_sampling_and_blocks_mismatches(tmp_path, monkeypatch):
    from _mcp_test_helpers import write_minimal_vasp_input_set

    root = tmp_path / "project"
    source = root / "source"
    write_minimal_vasp_input_set(source)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    dest = root / "03_计算" / "grid_01"
    bundle = dict(poscar_path=str(source / "POSCAR"), potcar_path=str(source / "POTCAR"))
    sampling = dict(
        kpoints=[3, 3, 1], kpoints_strategy="gamma",
        incar_overrides={"KSPACING": "0.17", "ENCUT": 510},
        parameter_reasons={"encut": "沿用本体系截断能测试的选值。"},
    )
    prepare = load_chem_mcp_server().chem_compute_project_prepare
    args = dict(
        engine="vasp", task_family="static", backend="local", task_id="grid_01",
        project_root=str(root), local_bundle_dir=str(dest), input_bundle_arguments=bundle,
        preflight_arguments=sampling, execute=False,
    )
    result = prepare(args)
    assert result["status"] == "planned", result.get("blockers")
    generation = result["prepare_stages"]["local_generation"]
    assert generation["kpoints_plan"]["mesh"] == [3, 3, 1]
    assert generation["sampling_review"]["ignored_incar"] == {"KSPACING": "0.17"}
    bad = prepare(dict(args, preflight_arguments=dict(sampling, parameter_reasons={"ENCUT": "why"})))
    assert "ENCUT" not in generation["missing_incar_parameter_reasons"]
    assert "incar_parameter_reason_requires_chinese:ENCUT" in bad["blockers"]
    reasons = {"KSPACING": "保留模板间距以检查网格优先级。"}
    for defined in (reasons, dict(reasons, ENCUT=sampling["parameter_reasons"]["encut"])):
        both = prepare(dict(args, input_bundle_arguments=dict(bundle, parameter_reasons=defined)))
        merged = both["prepare_stages"]["local_generation"]
        assert {"ENCUT", "KSPACING"}.isdisjoint(merged["missing_incar_parameter_reasons"])
    conflict = prepare(dict(args, execute=True, input_bundle_arguments=dict(
        bundle, parameter_reasons={"ENCUT": "这是一个不同的说明。"},
    )))
    assert "vasp_compiler_preflight_conflict" in conflict["blockers"]
    assert "incar_parameter_reason_conflict:ENCUT" in conflict["blockers"]
    for change in ({"kpoints": [1, 1, 1]}, {"incar_overrides": {"KSPACING": "0.19"}}):
        blocked = prepare(dict(args, input_bundle_arguments=bundle | change))
        assert "vasp_compiler_preflight_conflict" in blocked["blockers"]
    invalid = prepare(dict(args, preflight_arguments=dict(sampling, kpoints_strategy="gamma-only")))
    assert "invalid_kpoints" in invalid["blockers"]
    assert not (dest / "KPOINTS").exists() and not (dest / "INCAR").exists()


def test_native_spacing_pins_absence_and_never_overwrites_old_mesh(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    # Reciprocal lengths including 2 pi: .25133, 1.5708, 1.25664 per Angstrom.
    (root / "POSCAR").write_text("Al\n1\n0 0 25\n4 0 0\n0 5 0\nAl\n1\nDirect\n0 0 0\n")
    (root / "POTCAR").write_text("TITEL = PAW_PBE Al 01Jan2000\nVRHFIN = Al: s2p1\nEnd of Dataset\n")
    dest = root / "03_计算" / "spacing"
    tool = "vasp_input_bundle_compile"
    check = "vasp_validate_input_set"
    flags = [False, True, True]
    args = dict(
        workdir=str(dest), poscar_path=str(root / "POSCAR"), potcar_path=str(root / "POTCAR"),
        task_family="static", periodic_boundary_flags=flags, kpoints_strategy="kspacing",
        incar_overrides={"KSPACING": "0.30", "KGAMMA": ".FALSE."},
    )
    expected = {"centering": "Monkhorst", "mesh": [1, 6, 5], "shift": [0, 0, 0]}
    preview = call(tool, **args, expected_kpoints=expected)
    assert preview["status"] == "preview" and not dest.exists()
    assert "KPOINTS" not in preview["files"] and "KPOINTS" not in preview["required_inputs"]
    assert preview["sampling_review"]["scope"] == "predicted_initial_mesh"
    for change, problem in (
        ({"incar_overrides": {}}, "incar_kspacing_positive_number_required"),
        ({"incar_overrides": {"KSPACING": "0"}}, "reciprocal_spacing_must_be_positive_finite"),
        ({"incar_overrides": {"KSPACING": ".3", "KGAMMA": "wrong"}}, "incar_kgamma_invalid"),
        ({"kpoints": [1, 6, 5]}, "incar_kspacing_conflicting_request"),
        ({"expected_kpoints": {"mesh": [1, 6, 5]}}, "kpoints_expectation_mismatch"),
        ({"incar_overrides": {"KSPACING": ".2"}}, "vacuum_axis_a_requires_one_point_zero_shift"),
    ):
        bad = call(tool, **dict(args, **change), write=True)
        assert problem in bad["blockers"] and not dest.exists()
    assert bad["kpoints_plan"]["mesh"] == [2, 8, 7]
    assert bad["kpoints_plan"]["kgamma_default"]
    args.update(write=True, parameter_reasons={
        key: "验证原生网格预测。" for key in preview["missing_incar_parameter_reasons"]
    })
    result = call(tool, **args)
    assert result["status"] == "compiled" and not (dest / "KPOINTS").exists()
    assert result["input_summary"]["status"] == "ok"
    manifest = result["submit_handoff"]["input_bundle_summary"]["input_identity_manifest"]
    assert manifest["require_kspacing"] and manifest["file_hashes"]["KPOINTS"] is None
    read = dict(workdir=str(dest), periodic_boundary_flags=flags, expected_kpoints=expected)
    observed = call(check, **read, require_kspacing=True, expected_manifest=manifest)
    assert observed["status"] == "ok" and observed["input_settings"]["kpoints"] == expected
    assert observed["input_settings"]["sampling_review"] == preview["sampling_review"]
    # Even an identical regular mesh disables automatic regeneration after cell changes.
    stale = b"prior\n0\nMonkhorst\n1 6 5\n0 0 0\n"
    (dest / "KPOINTS").write_bytes(stale)
    assert _CODE in call(check, **read)["warnings"]
    assert "incar_kspacing_no_longer_verified" in call(check, **read, expected_manifest=manifest)["problems"]
    conflict = "incar_kspacing_requires_absent_kpoints"
    assert conflict in call(check, **read, require_kspacing=True)["problems"]
    for write in (False, True):
        assert conflict in call(tool, **dict(args, write=write))["blockers"]
        assert (dest / "KPOINTS").read_bytes() == stale


def test_native_project_seals_only_spacing_inputs(tmp_path, monkeypatch):
    from _mcp_test_helpers import skill_example

    root = tmp_path / "project"
    source = root / "spacing"
    source.mkdir(parents=True)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    (source / "POSCAR").write_text("Al\n1\n4 0 0\n0 5 0\n0 0 25\nAl\n1\nDirect\n0 0 0\n")
    (source / "POTCAR").write_text("TITEL = PAW_PBE Al 01Jan2000\nVRHFIN = Al: s2p1\nEnd of Dataset\n")
    (source / "INCAR").write_text("NSW=0; ENCUT=400; EDIFF=1E-6; KSPACING=.30; KGAMMA=.FALSE.\n")
    args = skill_example("chem-vasp-real-compute-runbook", "chem_compute_project_prepare", case="native_spacing")
    args["project_root"] = str(root)
    prepare = load_chem_mcp_server().chem_compute_project_prepare
    plan = prepare(args)
    assert plan["status"] == "planned", plan.get("blockers")
    result = prepare(dict(args, execute=True))
    assert result["status"] == "prepared", result.get("blockers")
    assert result["input_identity"] == plan["input_identity"]
    assert set(result["input_identity"]) == {"INCAR", "POSCAR", "POTCAR"}
    assert result["preparation_plan"]["check"]["require_kspacing"]
    workdir = result["preparation_plan"]["local_bundle_dir"]
    read = call("vasp_validate_input_set", workdir=workdir, **args["scientific_spec"])
    assert read["status"] == "ok"
    assert read["input_settings"]["sampling_review"] == plan["task_family_check"]["details"]["sampling_review"]
    assert read["input_settings"]["kpoints"]["mesh"] == [6, 5, 1]
    stale = b"hand\n0\nGamma\n2 2 1\n0 0 0\n"
    (source / "KPOINTS").write_bytes(stale)
    pinned = prepare(dict(args, task_id="spacing-pinned"))
    assert "incar_kspacing_requires_absent_kpoints" in pinned["blockers"]
    explicit = prepare(dict(args, task_id="explicit", scientific_spec={}))
    assert explicit["status"] == "planned" and _CODE in explicit["warnings"]
    assert (source / "KPOINTS").read_bytes() == stale
