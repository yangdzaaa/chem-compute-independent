from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_bridge_snapshots import item as observation
from test_campaign_periodic_handoff import assessment, linked, request
from test_kinetics_inference import problem as problem
from test_md_replica_handoff import multi as multi
from test_periodic_neb_handoff import receipt as neb_receipt


def task(key, handoff, family="microkinetics", **fields):
    return dict(task_id=key, task_family=family, gate_status="PASS", handoff=handoff, **fields)


def test_fit_pause_review_and_forward_replay(problem, tmp_path, monkeypatch):
    from test_kinetics_inference import analytic

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    call = "chem_compute_campaign_plan_followups"
    options = dict(
        task_family="bridge_batch",
        changes_only=True,
        batch_ref="fit",
        project_id="test",
        source_ref="analytical",
        detail_ids=["fit", "predict"],
    )

    def batch(**parts):
        process = start_mcp_server("compute")
        try:
            initialize_mcp(process)
            assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
            schema = call_mcp_tool(
                process,
                "chem_compute_list_tools",
                dict(
                    server="chem-compute",
                    tool=call,
                    detail="full",
                ),
                2,
            )
            assert schema["tools"][0]["inputSchema"]
            return call_mcp_tool(process, call, dict(task=options | parts), 3)
        finally:
            process.terminate()
            process.communicate(timeout=10)

    problem["settings"]["bootstrap_replicates"] = 12
    problem["settings"]["experiment_design"] = dict(
        candidates=[
            dict(
                id="transient-plan", training_template="low", observation_times_s={"coverage": 2.0}
            )
        ]
    )
    condition = next(row for row in problem["conditions"] if row["id"] == "withheld")
    baseline = condition.pop("network")
    held = task("held", baseline)
    parent = task(
        "fit",
        dict(model="fit_kinetics", document=problem, max_forward_solves=1),
        depends_on=["held"],
        condition_network_from={"withheld": "held"},
    )
    child = task(
        "predict",
        dict(model="open", time_s=0.02),
        depends_on=["fit"],
        fit_from_task=dict(
            task_id="fit",
            condition_id="withheld",
            max_validation_weighted_rmse=1e-4,
            propagate_bootstrap=True,
        ),
    )
    paused = batch(items=[child, parent, held, observation("other")])
    assert paused["pending"] == 1
    assert paused["details"]["predict"]["status"] == "BLOCK"
    assert paused["details"]["predict"]["caveats"] == [
        "dependency_failed_or_missing:['fit'] pending:['fit']"
    ]
    token = paused["snapshot_token"]
    warm = batch(since_token=token, changes=[])
    assert "details" in warm, warm
    assert warm["details"]["fit"] == paused["details"]["fit"]
    assert warm["solver_invocations"] == 0
    fixed = deepcopy(parent)
    fixed["handoff"]["max_forward_solves"] = 20000
    result = batch(since_token=token, changes=[fixed], resume_ids=["fit"])
    assert result["status"] == "ok", result["details"]["predict"]
    out = result["details"]["predict"]["required_followups"][0]
    assert out["fit_evidence"]["condition_id"] == "withheld"
    assert out["fit_evidence"]["condition_network_task_id"] == "held"
    uncertainty = out["fit_evidence"]["forward_uncertainty"]
    assert uncertainty["status"] == "estimated", uncertainty
    assert uncertainty["samples"] >= 10
    lower, upper = uncertainty["intervals"]["coverage"]["X*"]
    assert 0 <= lower < upper <= 1
    assert (
        out["fit_evidence"]["parameters_ev"]
        == result["details"]["fit"]["required_followups"][0]["parameter_values_ev"]
    )
    assert out["species"]["X*"]["g_ev"] == pytest.approx(
        baseline["species"]["X*"]["g_ev"] + out["fit_evidence"]["parameters_ev"]["surface_g"]
    )
    assert result["solver_invocations"] == 2 and result["reused"] == 2
    plan = skill_example("chem-reaction-kinetics", call, case="fit-design-forward")["task"]
    plan["task_id"] = "design"
    designed = batch(
        since_token=result["snapshot_token"], changes=[plan], detail_ids=["fit", "design"]
    )
    assert designed["status"] == "ok", designed
    assert designed["solver_invocations"] == 1 and designed["reused"] == 4
    point = designed["details"]["design"]["required_followups"][0]
    evidence = point["fit_evidence"]
    assert evidence["model_applicability"]["status"] == "outside_marginal_training_range"
    assert evidence["model_applicability"]["holdout_includes_output_endpoint"] is False
    assert (
        evidence["model_applicability"]["outside"]["observation_end_s"]["value"] == point["time_s"]
    )
    early = point["time_s"]
    template = next(row["network"] for row in problem["conditions"] if row["id"] == "low")
    assert evidence["experiment_design"]["validation_at_design"] is False
    assert 2.0 in evidence["experiment_design"]["conditions"]["observation_time_s"]
    reference = analytic(template, evidence["parameters_ev"])
    assert point["coverage"]["X*"] == pytest.approx(reference[0](early), abs=1e-8)
    cov = evidence["forward_uncertainty"]["joint_parameter_output"]
    records = designed["details"]["fit"]["required_followups"][0]["uncertainty"]["replicates"]
    samples = [
        row["estimate"]["values_ev"] for row in records if row["index"] in cov["draw_indices"]
    ]
    ids = [row["id"] for row in problem["parameters"]]
    sampled = [analytic(template, dict(zip(ids, row, strict=True)))[0](early) for row in samples]
    a = cov["fields"].index("parameter_ev:surface_g")
    b = cov["fields"].index("coverage_per_site:X*")
    assert cov["covariance"][a][b] == pytest.approx(
        np.cov(np.array(samples)[:, ids.index("surface_g")], sampled)[0, 1], abs=1e-11
    )
    plan["fit_from_task"]["design_id"] = "other"
    failed_design = batch(
        since_token=designed["snapshot_token"], changes=[plan], detail_ids=["design"]
    )
    assert failed_design["details"]["design"]["caveats"] == [
        "fit_replay_design_requires_evaluated_fixed_network_training_template"
    ]
    plan["fit_from_task"]["design_id"] = "transient-plan"
    recovered_design = batch(
        since_token=failed_design["snapshot_token"], changes=[plan], detail_ids=["design"]
    )
    assert recovered_design["snapshot_token"] == designed["snapshot_token"]
    limited = deepcopy(plan)
    limited["fit_from_task"]["require_training_marginal_support"] = True
    refused_domain = batch(
        since_token=recovered_design["snapshot_token"], changes=[limited], detail_ids=["design"]
    )
    assert refused_domain["details"]["design"]["caveats"] == [
        "fit_replay_outside_or_unassessed_training_marginal_support"
    ]
    limited["handoff"]["time_s"] = 1.0
    within = batch(
        since_token=refused_domain["snapshot_token"], changes=[limited], detail_ids=["design"]
    )
    domain = within["details"]["design"]["required_followups"][0]["fit_evidence"][
        "model_applicability"
    ]
    assert domain["status"] == "within_marginal_training_ranges"
    assert domain["joint_support_assessed"] is False
    bad = deepcopy(child)
    bad["fit_from_task"]["max_validation_weighted_rmse"] = -1.0
    rejected = batch(since_token=result["snapshot_token"], changes=[bad])
    assert rejected["failed"] == 1 and rejected["reused"] == 3
    altered_held = deepcopy(held)
    altered_held["gate_status"] = "BLOCK"
    blocked = batch(since_token=result["snapshot_token"], changes=[altered_held])
    assert blocked["failed"] == 3 and blocked["reused"] == 1


def test_fit_replay_blocks_poor_holdout_hidden_by_pooled_score(problem, tmp_path, monkeypatch):
    from test_kinetics_inference import make_condition

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    bad = make_condition("noisy-held-condition", 1.1, 305, "holdout")
    bad["observations"] = bad["observations"][:1]
    bad["observations"][0]["value"] += 5 * bad["observations"][0]["noise"]["sigma"]
    problem["conditions"].append(bad)
    settings = skill_example(
        "chem-reaction-kinetics",
        "chem_compute_campaign_plan_followups",
        case="fit-bootstrap-holdout",
    )["task"]["handoff"]["document"]["settings"]
    problem["settings"].update(settings)
    problem["output"] = {"detail": "summary"}
    fit = task("fit", dict(document=problem, model="fit_kinetics", max_forward_solves=5000))
    forward = task(
        "forward",
        {"model": "open"},
        depends_on=["fit"],
        fit_from_task=dict(task_id="fit", condition_id="low", max_validation_weighted_rmse=3.0),
    )
    envelope = dict(
        project_id="fixture",
        source_ref="analytic",
        batch_ref="holdout-row-guard",
        task_family="bridge_batch",
        changes_only=True,
        detail_ids=["fit", "forward"],
    )
    process = start_mcp_server("compute")
    campaign = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=campaign, detail="full"),
            3,
        )
        assert schema["tools"][0]["inputSchema"]
        result = call_mcp_tool(
            process, campaign, dict(task=envelope | {"items": [fit, forward]}), 4
        )
        validation = result["details"]["fit"]["required_followups"][0]["independent_validation"]
        assert "conditions" not in validation
        assert validation["metrics"]["weighted_rmse"] == pytest.approx(5 / np.sqrt(6))
        assert validation["condition_metrics"]["noisy-held-condition"][
            "weighted_rmse"
        ] == pytest.approx(5)
        assert result["details"]["forward"]["caveats"] == [
            "fit_replay_requires_each_holdout_condition_to_pass"
        ]
        assert result["details"]["fit"]["required_followups"][0]["sample_replay"]["status"] == (
            "independent_validation_or_local_fit_unresolved"
        )
        # Revised held-out evidence leaves the training estimate unchanged.
        bad["observations"][0]["value"] -= 5 * bad["observations"][0]["noise"]["sigma"]
        fixed = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(envelope, since_token=result["snapshot_token"], changes=[fit])),
            5,
        )
        assert fixed["status"] == "ok", fixed
        assert (
            fixed["details"]["fit"]["required_followups"][0]["sample_replay"]["status"] == "sampled"
        )
        accepted = fixed["details"]["forward"]["required_followups"][0]["fit_evidence"]
        assert accepted["scientific_qualification"] == "not_assessed"
        assert accepted["data_origin_verified"] is False
        assert max(accepted["validation_weighted_rmse_by_condition"].values()) < 1e-5
        collinear = deepcopy(fit)
        parameters = collinear["handoff"]["document"]["parameters"]
        parameters.append(dict(parameters[0], id="duplicated_transition_shift"))
        rank = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(envelope, since_token=fixed["snapshot_token"], changes=[collinear])),
            6,
        )
        fit_report = rank["details"]["fit"]["required_followups"][0]
        assert fit_report["sensitivity"]["status"] == "rank_deficient"
        assert rank["details"]["forward"]["caveats"] == [
            "fit_replay_requires_identifiable_fit_and_passing_holdout"
        ]
        recovered = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(envelope, since_token=rank["snapshot_token"], changes=[fit])),
            7,
        )
        assert recovered["snapshot_token"] == fixed["snapshot_token"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_fit_interval_withholds_nonphysical_barriers_and_unresolved_selectivity(problem):
    from chem_compute_campaign.bridge_fit import _propagate, _selectivity_intervals
    from chem_compute_campaign.kinetics_inference import bind_inference_document
    from chem_compute_campaign.kinetics_inference_forward import prepare
    from chem_compute_campaign.open_kinetics import net_product_selectivity, window_production

    spec, _ = bind_inference_document(problem)
    prepared = prepare(spec)["withheld"]
    # Inject a damaged forward network after the inference bound checks.
    prepared.network["species"]["X*"]["g_ev"] += 20.0
    values = [p.initial_ev for p in spec.parameters]
    bootstrap = dict(
        status="estimated",
        level=0.95,
        usable=10,
        replicates=[{"estimate": {"status": "converged", "values_ev": values}}] * 10,
    )
    report = _propagate(prepared, spec.parameters, {}, bootstrap, ())
    assert report["status"] == "unusable_fit_samples", report
    assert report["unusable_samples"] == {"negative_free_energy_barrier": 10}
    assert report["intervals"] is None

    resolution = {"Cout": 0.01, "Nout": 0.01}
    rates = [
        {"Cout": 2.0, "Nout": 3.0},
        {"Cout": -0.01, "Nout": 3.0},
        {"Cout": 0.0, "Nout": 0.01},
    ]
    selection = _selectivity_intervals(
        [(row, resolution) for row in rates], ["Cout", "Nout"], 0.025
    )
    assert selection == {
        "status": "unresolved_samples",
        "unresolved_samples": {"negative_net_product": 1, "unresolved_denominator": 1},
        "intervals": None,
    }
    start_amounts = {"Cout": 2.0**50, "Nout": 2.0**50}
    end_amounts = dict(start_amounts, Cout=start_amounts["Cout"] + 0.25)
    prediction = dict(
        time_s=4.0,
        yield_per_site=end_amounts,
        flux_resolution_per_site_s=resolution,
        history=[dict(time_s=2.0, yield_per_site=start_amounts)],
    )
    window_rates, numerical_resolution = window_production(prediction, 2.0)
    assert window_rates == {"Cout": 0.125, "Nout": 0.0}
    assert net_product_selectivity(window_rates, window_rates, numerical_resolution)["status"] == (
        "unresolved_denominator"
    )


def test_paired_spatial_interval_withholds_near_zero_flux_denominator():
    from chem_compute_campaign.bridge_spatial import compare_bootstrap_conditions

    products = ["Cout", "Nout"]
    parents = {}
    for index, count in enumerate([0, 0, 1e-12]):
        comparison = dict(
            frame_ref="fixture",
            particle_ids={"L": 1},
            mapping_ref="fixture",
            spatial_design_sha256="fixture",
            window_s=[2.0, 20.0],
            products=products,
            mean_field_fit_evidence=dict(
                bootstrap_index=index,
                condition_id="source",
                problem_sha256="fixture",
                task_id="fit",
            ),
            mean_field_flux_per_site_s=dict.fromkeys(products, count),
            kmc_flux_per_site_s={
                name: dict(mean=count, standard_error=count / 10) for name in products
            },
        )
        parents[str(index)] = dict(
            mean_field_comparison=comparison,
            replicas=[dict(seed=2 * index + 1), dict(seed=2 * index + 2)],
        )
    result = compare_bootstrap_conditions(parents)["conditions"]["source"]
    assert result["kmc_selectivity"]["values"] == {"Cout": 0.5, "Nout": 0.5}
    assert all(
        row["status"] == "denominator_unresolved" and row["ci95"] is None
        for row in result["paired_flux_uncertainty"]
    )
    second_design = deepcopy(parents)
    for row in second_design.values():
        row["mean_field_comparison"]["spatial_design_sha256"] = "new-size"
        for replica in row["replicas"]:
            replica["seed"] += 10
    combined = parents | {f"larger-{key}": row for key, row in second_design.items()}
    grouped = compare_bootstrap_conditions(combined, {"group_by_design": True})
    assert set(grouped["conditions"]["source"]) == {"fixture", "new-size"}
    assert all(row["draw_indices"] == [0, 1, 2] for row in grouped["conditions"]["source"].values())


def _md_receipt(
    process,
    workdir,
    aimd=False,
    irregular=False,
    double=False,
    revised=False,
    changing_cell=False,
    two_surface_sites=False,
    isolate_seed_two=False,
    delayed_aimd=False,
    mlp=False,
    mlp_segments=False,
):
    top = workdir / "top.gro"
    top.write_text(
        ("sample\n4\n" if two_surface_sites else "sample\n3\n")
        + "    1ELE     PT    1   0.000   0.000   0.000\n"
        + "    2MOL      C    2   0.100   0.100   0.100\n"
        + "    2MOL      N    3   0.200   0.100   0.100\n"
        + ("    3ELE     PT    4   0.800   0.000   0.000\n" if two_surface_sites else "")
        + " 5 5 5\n"
    )
    path = workdir / "samples.xtc"
    times = np.arange(132 if mlp_segments else 6, dtype=np.float32)
    symbols = ["Pt", "C", "N", "Pt"] if two_surface_sites else ["Pt", "C", "N"]
    surface = [0, 3] if two_surface_sites else [0]
    coords = np.zeros((len(times), len(symbols), 3), np.float32)
    coords[:, 1, 2] = np.where(times % 3 == 0, 0.4, 0.1)
    coords[:, 2, 2] = 0.15
    if two_surface_sites:
        coords[:, 3, 0] = 0.8
    if double:
        coords[:, 1, 0] = 0.1
        coords[:, 2, 0] = 0.2
    source_options = {}
    if irregular:
        times = np.array([0, 1, 3, 4, 6, 8], dtype=np.float32)
        source_options.update(sampling_tick_ps=1.0, max_interval_ps=2.0)
    if changing_cell:
        source_options["molecules"] = [
            dict(atom_index=index, masses_da=[mass]) for index, mass in ((1, 12), (2, 14))
        ]
    if aimd:
        from ase import Atoms
        from ase.io import write

        top = path = workdir / "trajectory.extxyz"
        if mlp:
            if mlp_segments:
                segments = [
                    _mlp_geometry_page(process, workdir, coords[:129], page_limit=128),
                    _mlp_geometry_page(process, workdir, coords[129:], offset=129, page_limit=128),
                ]
                page = kinetics_case("mlp-contiguous-segments")["handoff"]["md_analysis"][
                    "mlp_trajectory"
                ]
                page["segments"] = segments
                path.write_bytes(
                    b"".join(
                        row["value"]["extxyz"].encode()
                        for segment in segments
                        for row in segment["pages"]
                    )
                )
            else:
                page = _mlp_geometry_page(process, workdir, coords)
                path.write_bytes(page["value"]["extxyz"].encode())
        else:
            write(
                path,
                [Atoms("PtCN", positions=frame * 10, cell=[50] * 3, pbc=True) for frame in coords],
            )
        source_options["aimd"] = dict(frame_interval_fs=2.0, first_step=10, step_interval=2)
        if delayed_aimd:
            source_options["aimd"].update(first_time_ps=1.0, frame_interval_fs=1000.0)
            source_options.update(sampling_tick_ps=1.0, max_interval_ps=1.0)
    else:
        mdtraj = pytest.importorskip("mdtraj")

        def save(file, coordinates, grid):
            boxes = np.repeat((5 * np.eye(3, dtype=np.float32))[None], len(grid), axis=0)
            if changing_cell:
                boxes[2, 0, 0] = 4.0
            with mdtraj.open(str(file), "w") as stream:
                stream.write(
                    coordinates,
                    time=grid,
                    step=(100 * np.arange(6, dtype=np.int32) if double else grid.astype(np.int32)),
                    box=boxes,
                )

        save(path, coords, times)
        if double:
            second = workdir / "second.xtc"
            shifted = coords.copy()
            shifted[:, 1, 2] = [0.1, 0.4, 0.1, 0.1, 0.4, 0.1]
            shifted[:, 2, 2] = [0.1, 0.1, 0.1, 0.4, 0.1, 0.1]
            if revised:
                shifted[2, 1, 2] = 0.4
            save(second, shifted, np.array([0, 2, 4, 5, 7, 9], dtype=np.float32))
            source_options["replicas"] = [dict(seed=2, paths=[str(second)])]
            if isolate_seed_two:
                source_options["isolate_failures"] = True
                source_options["replicas"][0]["paths"] = [str(workdir / "missing.xtc")]
    named = dict(server="md-analysis", tool="md_analysis_interface")
    listing = call_mcp_tool(process, "chem_compute_list_tools", dict(named, detail="full"), 3)
    assert listing["tools"][0]["inputSchema"]
    example = {}
    if double:
        example = skill_example("chem-md-real-compute-runbook", named["tool"], case="joined")
        # The kinetic fixture uses two layers and an irregular time grid.
        example.pop("transport_fit_ps")
    payload = call_mcp_tool(
        process,
        "chem_compute_call_tool",
        dict(
            named,
            arguments=example
            | dict(
                topology=str(top),
                paths=[str(path)],
                seed=1,
                discard_ps=0,
                stride=1,
                block_frames=2,
                extract=list(range(len(times))),
                surface=surface,
                carbon=[1],
                nitrogen=[2],
                edges_nm=[0.0, 0.25, 0.5],
                joint_blocks=True,
                **source_options,
            ),
        ),
        4,
    )
    if isolate_seed_two:
        assert payload["result"]["status"] == "partial", repr(payload)
    else:
        assert payload["status"] == "ok", repr(payload)
    return dict(
        result=payload["result"],
        paths=[str(path)],
        topology=str(top),
        sampling_ref="fixture",
        temperature_k=300.0,
        symbols=symbols,
        particle_ids=list(range(1, len(symbols) + 1)),
        surface=surface,
        carbon=[1],
        nitrogen=[2],
        **({"mlp_trajectory": page} if mlp else {}),
        **({"charge_mapping": example["charge_profile"]} if double else {}),
        **(
            dict(replica_paths=[[str(path)], [str(second)]], independent_replicas_ref="fixture")
            if double
            else {}
        ),
    )


def _mlp_geometry_page(
    process, workdir, coords, *, offset=0, page_limit=None, trajectory_id="controlled-md"
):
    from chem_compute_ml.mlp_fitting_data import digest, json_bytes

    tool = {"server": "ml-train", "tool": "mlp_read_receipt"}
    schema = call_mcp_tool(process, "chem_compute_list_tools", dict(tool, detail="full"), 75)
    assert schema["tools"][0]["inputSchema"]
    case = skill_example(
        "chem-real-compute-orchestration",
        "chem_compute_campaign_plan_followups",
        case="mlp-trajectory-source",
    )["task"]["handoff"]["md_analysis"]["mlp_trajectory"]
    frames = [
        dict(
            step=10 + i * 2,
            time_fs=i * 2.0,
            geometry=dict(
                species=["Pt", "C", "N"],
                positions_angstrom=(frame * 10).tolist(),
                cell_angstrom=(50 * np.eye(3)).tolist(),
                pbc=[True] * 3,
            ),
            momenta_ase=[[0.0] * 3] * 3,
            potential_energy_ev=-i * 0.01,
            fixed_indices=[],
        )
        for i, frame in enumerate(coords, offset)
    ]
    result = dict(
        status="ok",
        trajectory_id=trajectory_id,
        parent_id="controlled-Pt",
        model_sha256="a" * 64,
        run_sha256=digest({"trajectory": trajectory_id}),
        segment_start_step=frames[0]["step"] - 2,
        end_step=frames[-1]["step"],
        sample_stride=2,
        momenta_restored=True,
        frames=frames,
    )
    raw = json_bytes(
        dict(
            version="chem.compute.ml.mlp-workflow.v1",
            operation="dynamics",
            request_sha256=digest({"trajectory": trajectory_id, "segment_start_frame": offset}),
            result=result,
            result_sha256=digest(result),
        )
    )
    file = workdir / f"mlp-dynamics-fixture-{trajectory_id}-{offset}.json"
    file.write_bytes(raw)
    from hashlib import sha256

    ref = dict(path=str(file), sha256=sha256(raw).hexdigest())

    def read(section, offset=0, limit=1):
        response = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(
                tool,
                arguments=dict(
                    project_root=str(workdir),
                    request=dict(
                        operation="inspect",
                        section=section,
                        receipt=ref,
                        offset=offset,
                        limit=limit,
                    ),
                ),
            ),
            76,
        )
        assert not response["error"], response
        return response["result"]

    pages = []
    start = 0
    while start is not None:
        pages.append(read(case["section"], start, page_limit or len(coords)))
        start = pages[-1]["value"]["next_offset"]
    return dict(pages=pages, summary=read("summary")) if page_limit is not None else pages[0]


def kinetics_case(case):
    return skill_example("chem-reaction-kinetics", "chem_compute_campaign_plan_followups",
                         case=case, reference="cases.md")["task"]


def test_project_mlp_pages_to_interface_without_full_trajectory(tmp_path, monkeypatch):
    from hashlib import sha256
    from json import dumps
    from time import perf_counter

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    call = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=call, detail="full"),
            2,
        )["tools"][0]["inputSchema"]
        xyz = np.tile(np.array([[0, 0, 0], [0, 0, 0.1], [0, 0, 0.5]]), (132, 1, 1))
        xyz[-1, 2, 2] = 0.15
        first, second = _mlp_geometry_page(process, tmp_path, xyz, page_limit=128)["pages"]
        args = kinetics_case("mlp-trajectory-block")
        schema = call_mcp_tool(
            process,
            call,
            {"task": args | {"snapshot_page": {"trajectory_block": {"schema": True}}}},
            3,
        )["schema"]
        assert set(schema["required"]) == {"page", "particle_ids"}
        assert schema["properties"]["page"]["$ref"].endswith("/_Page")
        block = args["snapshot_page"]["trajectory_block"]
        block["page"] = first
        start = perf_counter()
        result = call_mcp_tool(process, call, {"task": args}, 10)
        compact_seconds = perf_counter() - start
        assert result["status"] == "ok", result
        assert result["coverage"] == "partial_page"
        assert result["materialized"] is False and result["complete_trajectory"] is False
        assert result["source_frame_range"] == [0, 128]
        assert [row["source_frame"] for row in result["selection"]] == [126, 127]

        block["include_extxyz"] = True
        start = perf_counter()
        raw = call_mcp_tool(process, call, {"task": args}, 11)
        raw_seconds = perf_counter() - start
        text = raw.pop("extxyz")
        assert raw == result
        assert text == first["value"]["extxyz"]
        assert sha256(text.encode()).hexdigest() == result["block_sha256"]
        compact_bytes = len(dumps(result).encode())
        raw_bytes = len(dumps(raw | {"extxyz": text}).encode())
        print(
            f"128-frame page compact={compact_bytes} bytes/{compact_seconds:.4f}s "
            f"with_extxyz={raw_bytes} bytes/{raw_seconds:.4f}s",
            flush=True,
        )
        assert compact_bytes < raw_bytes / 4
        block.update(page=second, selection=[128, 131], cursor=result["next_cursor"])
        block.pop("include_extxyz")
        resumed = call_mcp_tool(process, call, {"task": args}, 12)
        assert resumed["clock_status"] == "previous_page_boundary_checked", resumed
        assert resumed["source_frame_range"] == [128, 132] and resumed["next_cursor"] is None
        assert resumed["md_aimd_grid"] == dict(
            first_step=266, first_time_ps=0.256, step_interval=2, frame_interval_fs=2.0
        )
        assert [
            (row["source_frame"], row["block_frame"], row["selection_index"])
            for row in resumed["selection"]
        ] == [(128, 0, 0), (131, 3, 1)]

        handoff = resumed["handoff"] | dict(
            center=1, neighbors=[2, 3], cutoff_angstrom=2.0, equilibrated_after_ps=0, target="dft"
        )
        structure = call_mcp_tool(
            process, call, {"task": task("frame", handoff, "md_interface")}, 13
        )
        representative = structure["required_followups"][0]
        assert representative["geometry_only"]
        assert representative["time_ps"] == pytest.approx(0.256)
        assert representative["contact_ids"] == [2]
        assert not list(tmp_path.glob("*.extxyz"))

        block_path = tmp_path / "frames-128-131.extxyz"
        block_bytes = second["value"]["extxyz"].encode()
        assert sha256(block_bytes).hexdigest() == resumed["block_sha256"]
        block_path.write_bytes(block_bytes)
        tool = dict(server="md-analysis", tool="md_analysis_interface")
        assert call_mcp_tool(process, "chem_compute_list_tools", dict(tool, detail="full"), 20)[
            "tools"
        ][0]["inputSchema"]
        md = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(
                tool,
                arguments=dict(
                    topology=str(block_path),
                    paths=[str(block_path)],
                    aimd=resumed["md_aimd_grid"],
                    discard_ps=0,
                    stride=1,
                    block_frames=2,
                    extract=[row["block_frame"] for row in resumed["selection"]],
                    surface=[0],
                    carbon=[1],
                    nitrogen=[2],
                    edges_nm=[0.0, 0.25, 0.5],
                    joint_blocks=True,
                ),
            ),
            21,
        )
        assert not md["error"] and md["result"]["status"] == "ok", md
        local = md["result"]
        assert local["frames"] == 4
        for snapshot, index in zip(local["snapshots"], resumed["selection"], strict=True):
            assert snapshot["source_frame"] == index["block_frame"]
            assert snapshot["step"] == index["step"]
            assert snapshot["time_ps"] == pytest.approx(index["time_fs"] * 1e-3)

        block["selection"] = [127]
        rejected = call_mcp_tool(process, call, {"task": args}, 14)
        assert rejected["caveats"] == ["trajectory_block_selection_must_be_unique_in_page"]
        block.update(selection=[128, 131], particle_ids=[1, 3, 2])
        rejected = call_mcp_tool(process, call, {"task": args}, 15)
        assert rejected["caveats"] == [
            "trajectory_block_cursor_requires_same_receipt_and_atom_mapping"
        ]
        block["particle_ids"] = [1, 2, 3]
        old_step = block["cursor"]["last_step"]
        block["cursor"]["last_step"] -= 2
        rejected = call_mcp_tool(process, call, {"task": args}, 16)
        assert rejected["caveats"] == ["trajectory_block_cursor_digest_mismatch"]
        block["cursor"]["last_step"] = old_step
        truncated = deepcopy(second)
        truncated["value"]["extxyz"] = "".join(
            second["value"]["extxyz"].splitlines(keepends=True)[:5]
        )
        block["page"] = truncated
        rejected = call_mcp_tool(process, call, {"task": args}, 18)
        assert rejected["caveats"] == ["trajectory_block_frame_count_mismatch"]
        block["page"] = second
        assert call_mcp_tool(process, call, {"task": args}, 17) == resumed

        block.update(
            page=_mlp_geometry_page(process, tmp_path, xyz[:4], trajectory_id="short"),
            selection=[0, 3],
            cursor=None,
        )
        complete_segment = call_mcp_tool(process, call, {"task": args}, 19)
        assert complete_segment["coverage"] == "complete_receipt_segment"
        assert complete_segment["complete_trajectory"] is False
        assert complete_segment["materialized"] is False
    finally:
        process.terminate()
        process.communicate(timeout=10)


@contextmanager
def _bridge_process():
    call = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=call, detail="full"),
            2,
        )
        assert listing["tools"][0]["inputSchema"]
        yield process
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_mlp_contact_statistics_resume_across_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    call = "chem_compute_campaign_plan_followups"
    args = kinetics_case("mlp-contact-statistics")
    request = args["snapshot_page"]["trajectory_block"]
    xyz = np.zeros((7, 3, 3))
    xyz[:, 1, 2] = [0.1, 0.5, 0.1, 0.1, 0.5, 0.5, 0.1]
    xyz[:, 2, 2] = [0.55, 0.15, 0.15, 0.55, 0.15, 0.15, 0.15]
    with _bridge_process() as producer:
        pages = _mlp_geometry_page(producer, tmp_path, xyz, page_limit=3)["pages"]
        request["page"] = pages[0]
        first = call_mcp_tool(producer, call, {"task": args}, 10)
        assert first["contact_statistics"]["coverage"] == "contiguous_receipt_prefix", first
        assert first["contact_statistics"]["joint_all_neighbors"]["time_fs"] == 0
        assert first["next_cursor"]["selected_count"] == 2
    with _bridge_process() as resumed:
        assert resumed.pid != producer.pid
        request["cursor"] = first["next_cursor"]
        repeated = call_mcp_tool(resumed, call, {"task": args}, 11)
        assert repeated["caveats"] == ["trajectory_block_duplicate_or_overlapping_page"]
        request.update(page=pages[2], selection=[6])
        missing = call_mcp_tool(resumed, call, {"task": args}, 12)
        assert missing["caveats"] == ["trajectory_block_missing_page"]
        invented = deepcopy(pages[1])
        invented["value"]["extxyz"] = invented["value"]["extxyz"].replace(
            "md_step=20", "md_step=22"
        )
        request.update(page=invented, selection=[4])
        gap = call_mcp_tool(resumed, call, {"task": args}, 13)
        assert gap["caveats"] == ["trajectory_block_missing_frame_or_changed_native_stride"]
        duplicate = deepcopy(pages[1])
        duplicate["value"]["extxyz"] = duplicate["value"]["extxyz"].replace(
            "md_step=18", "md_step=16"
        )
        request["page"] = duplicate
        rejected = call_mcp_tool(resumed, call, {"task": args}, 18)
        assert rejected["caveats"] == ["trajectory_block_duplicate_or_out_of_order_native_frame"]
        request["page"] = pages[1]
        original_cutoff = request["contact_statistics"]["cutoff_angstrom"]
        request["contact_statistics"]["cutoff_angstrom"] = 3.0
        changed = call_mcp_tool(resumed, call, {"task": args}, 14)
        assert changed["caveats"] == ["trajectory_block_contact_statistics_request_changed"]
        request["contact_statistics"]["cutoff_angstrom"] = original_cutoff
        second = call_mcp_tool(resumed, call, {"task": args}, 15)
        assert second["selection"][0]["series_selection_index"] == 2
        assert second["contact_statistics"]["joint_all_neighbors"]["time_fs"] == pytest.approx(2)
        request.update(page=pages[2], selection=[6], cursor=second["next_cursor"])
        last = call_mcp_tool(resumed, call, {"task": args}, 16)
        assert last["selection"][0]["series_selection_index"] == 3
        report = last["contact_statistics"]
        assert report["coverage"] == "complete_receipt_segment" and not last["complete_trajectory"]
        assert report["duration_fs"] == pytest.approx(12)
        assert report["observed_frames"] == 7 and report["uncertainty_status"] == "not_estimated"
        assert report["neighbors"]["2"]["frame_fraction"] == pytest.approx(4 / 7)
        assert report["neighbors"]["2"]["time_fraction"] == pytest.approx(3 / 6)
        assert report["neighbors"]["3"]["frame_fraction"] == pytest.approx(5 / 7)
        assert report["neighbors"]["3"]["time_fraction"] == pytest.approx(4 / 6)
        assert report["joint_all_neighbors"]["time_fraction"] == pytest.approx(1 / 6)

        one_page = _mlp_geometry_page(resumed, tmp_path, xyz)
        assert one_page["receipt"] == pages[0]["receipt"]
        request.update(page=one_page, selection=[0, 2, 4, 6], cursor=None)
        whole = call_mcp_tool(resumed, call, {"task": args}, 17)
        assert whole["contact_statistics"] == report

        # Single-frame pages cannot infer their own interval. The cursor must retain it.
        one_per_page = _mlp_geometry_page(resumed, tmp_path, xyz, page_limit=1)["pages"]
        for i, page in enumerate(one_per_page):
            request.update(page=page, selection=[i])
            viewed = call_mcp_tool(resumed, call, {"task": args}, 20 + i)
            assert viewed["status"] == "ok", viewed
            request["cursor"] = viewed["next_cursor"]
        assert viewed["contact_statistics"] == report


def test_spatial_inventory_trace_audit_across_processes(tmp_path, monkeypatch):
    from random import Random

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    call = "chem_compute_campaign_plan_followups"
    args = kinetics_case("spatial-inventory-audit")
    audit = args["snapshot_page"]["inventory_audit"]
    with _bridge_process() as first:
        verified = call_mcp_tool(first, call, {"task": args}, 10)
        assert verified["status"] == "verified", verified
        assert verified["scientific_qualification"] == "not_evaluated"
        assert verified["balance_residual_count"] == 0 and verified["minimum_count"] == 1
        assert verified["net_event_change_count"] == -1
    with _bridge_process() as second:
        assert second.pid != first.pid
        # Direct-method reference for two sites exchanging with a three-particle cell.
        rng = Random(7)
        occupied, time = 0, 0.0
        events = []
        horizon = 8.0
        while True:
            count = 3 - occupied
            consume = (2 - occupied) * count
            release = occupied / 2
            time += rng.expovariate(consume + release)
            if time > horizon:
                break
            consuming = rng.random() * (consume + release) < consume
            occupied += 1 if consuming else -1
            events.append(
                dict(
                    index=len(events),
                    time_s=time,
                    direction="consume" if consuming else "release",
                    before_count=count,
                    after_count=3 - occupied,
                    rate_per_assignment_s_inv=float(count) if consuming else 0.5,
                )
            )
        assert {event["direction"] for event in events} == {"consume", "release"}
        reference = audit | dict(
            events=events,
            event_count=len(events),
            end_time_s=horizon,
            final_count=3 - occupied,
            source_ref="independent two-site direct-method reference",
        )
        args["snapshot_page"]["inventory_audit"] = reference
        audited = call_mcp_tool(second, call, {"task": args}, 17)
        assert audited["status"] == "verified" and audited["final_count"] == 3 - occupied

        wrong = deepcopy(audit)
        wrong["events"][1]["rate_per_assignment_s_inv"] = 3.0
        args["snapshot_page"]["inventory_audit"] = wrong
        blocked = call_mcp_tool(second, call, {"task": args}, 11)
        assert blocked["caveats"] == ["inventory_trace_rate_inconsistent_with_pre_event_activity"]
        wrong["events"][1]["rate_per_assignment_s_inv"] = 2.0
        wrong["events"][1]["index"] = 0
        blocked = call_mcp_tool(second, call, {"task": args}, 12)
        assert blocked["caveats"] == ["inventory_trace_event_order_or_time_mismatch"]
        wrong["events"].pop()
        blocked = call_mcp_tool(second, call, {"task": args}, 13)
        assert blocked["caveats"] == ["inventory_trace_missing_or_extra_events"]
        args["snapshot_page"]["inventory_audit"] = deepcopy(audit)
        incomplete = args["snapshot_page"]["inventory_audit"]
        incomplete["events_complete"] = False
        assert call_mcp_tool(second, call, {"task": args}, 14)["status"] == "unknown"
        exhausted = deepcopy(audit)
        exhausted["initial_count"] = 0
        exhausted["events"][0]["before_count"] = 0
        args["snapshot_page"]["inventory_audit"] = exhausted
        blocked = call_mcp_tool(second, call, {"task": args}, 16)
        assert blocked["caveats"] == ["inventory_trace_discontinuous_or_negative_inventory"]
        args["snapshot_page"]["inventory_audit"] = audit
        assert call_mcp_tool(second, call, {"task": args}, 15) == verified


def _reduced_film_fixture(net):
    """One reactive marker, one observed spectator, two sinks from a shared precursor."""
    del net["species"]["NH3*"], net["species"]["NH3out"], net["initial"]["NH3*"]
    net["species"]["right_out"] = dict(net["species"]["COout"])
    adsorption, _, left, _ = net["steps"]
    left["ts"] = "left"
    right = dict(left, ts="right", products={"*": 1, "right_out": 1})
    net["steps"] = [adsorption, left, right]
    net["local_activity"]["products"] = ["COout", "right_out"]
    net["film_boundary"] = {
        "CO": dict(
            initial_activity=1.0,
            exchange_s_inv=1e-6,
            amount_per_site_per_activity=1.0,
            evidence="constructed well-mixed layer",
        )
    }
    return net


def test_closed_finite_film_from_recorded_mkm_across_processes(tmp_path, monkeypatch):
    from itertools import pairwise

    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    call = "chem_compute_campaign_plan_followups"
    args = kinetics_case("finite-film-reference")
    inspect = args["snapshot_page"]["inspect"]["finite_film"]
    scope = {key: val for key, val in args.items() if key not in {"since_token", "snapshot_page"}}
    with _bridge_process() as first:
        md = _md_receipt(first, tmp_path, aimd=True, mlp=True, mlp_segments=True)
        net = _reduced_film_fixture(coupled(md))
        mk = task("mean", net)
        published = call_mcp_tool(
            first, call, {"task": scope | dict(items=[mk], detail_ids=["mean"])}, 40
        )
        assert published["status"] == "ok", published
        parent = published["details"]["mean"]["required_followups"][0]
        assert parent["md_source"]["mlp_trajectory"]["sampled_frames"] == 132
        assert parent["film_boundary"]["CO"]["bulk_activity"] == pytest.approx(
            parent["reservoir_activities"]["CO"]
        )
        assert parent["uncertainty"]["status"] == "paired_delete_one_block"
        args["since_token"] = published["snapshot_token"]
    with _bridge_process() as second:
        assert second.pid != first.pid
        schema = call_mcp_tool(
            second, call, {"task": scope | {"snapshot_page": {"finite_film_schema": True}}}, 41
        )
        assert {"site_count", "components", "refill_protocols", "stop_time_s"} <= (
            schema["schema"]["properties"].keys()
        )
        inspect["product_barrier_covariance"] = {
            "steps": ["left", "right"],
            "covariance_ev2": [[0.0001, 0.00005], [0.00005, 0.0001]],
            "source_ref": "constructed same saddle reference",
        }
        result = call_mcp_tool(second, call, {"task": args}, 42)
        assert result["status"] == "ok", result.get("caveats")
        reference = result["finite_film"]
        assert reference["coupled_to_spatial_events"]
        assert reference["initial_count"] == 2
        assert (
            reference["rates_per_assignment_s_inv"]["adsorption_at_unit_activity"]
            == (parent["rates"][0]["forward_s_inv"])
        )
        ratio = reference["conditional_product_ratio"]
        assert ratio["values"] == {"COout": 0.5, "right_out": 0.5}
        from scipy.constants import Boltzmann, elementary_charge

        expected = (0.25 / (Boltzmann * 300 / elementary_charge)) ** 2 * 0.0001
        assert ratio["covariance"][0] == pytest.approx([expected, -expected])
        for replica in reference["replicas"]:
            assert (
                replica["final_count"]
                + replica["final_occupied_sites"]
                + sum(replica["product_counts"].values())
            ) == 2
            assert replica["inventory_audit"]["balance_residual_count"] == 0
        assert any(replica["final_count"] == 0 for replica in reference["replicas"])
        assert reference["omitted_exchange_evidence"]["paired_activity_status"] == "not_available"
        trace = reference["replicas"][0]["inventory_trace"]
        recorded_events = reference["replicas"][0]["spatial_events"]
        assert [event["index"] for event in recorded_events] == list(range(len(recorded_events)))
        assert all(
            left["time_s"] < right["time_s"] and left["after_count"] == right["before_count"]
            for left, right in pairwise(recorded_events)
        )
        audited = call_mcp_tool(
            second, call, {"task": scope | {"snapshot_page": {"inventory_audit": trace}}}, 43
        )
        assert audited == reference["replicas"][0]["inventory_audit"]
        stripped = deepcopy(args)
        stripped["snapshot_page"]["inspect"]["finite_film"]["trace_seeds"] = []
        small = call_mcp_tool(second, call, {"task": stripped}, 44)["finite_film"]
        assert "inventory_trace" not in small["replicas"][0]
        assert small["product_selectivity"] == reference["product_selectivity"]
        from json import dumps

        compact_bytes = len(dumps(small).encode())
        traced_bytes = len(dumps(reference).encode())
        print(f"finite film reference compact={compact_bytes} bytes traced={traced_bytes} bytes")
        assert compact_bytes < traced_bytes
        inspect["max_omitted_exchange_probability"] = 0.0
        zero_exchange = call_mcp_tool(second, call, {"task": args}, 45)
        assert zero_exchange["caveats"] == [
            "finite_film_bulk_exchange_probability_exceeds_tolerance"
        ]
        inspect["max_omitted_exchange_probability"] = 0.001
        inspect["require_paired_bulk_activity"] = True
        missing = call_mcp_tool(second, call, {"task": args}, 50)
        assert missing["caveats"] == ["finite_film_requires_paired_bulk_activity_evidence"]
        del inspect["require_paired_bulk_activity"]
        inspect["product_barrier_covariance"]["covariance_ev2"][0][1] *= 100
        denied = call_mcp_tool(second, call, {"task": args}, 46)
        assert denied["caveats"] == ["finite_film_product_barrier_covariance_must_be_symmetric_psd"]
        inspect["product_barrier_covariance"]["covariance_ev2"][0][1] = 0.00005
        assert call_mcp_tool(second, call, {"task": args}, 47)["finite_film"] == reference

        reversible = deepcopy(net)
        del reversible["md_analysis"], reversible["local_activity"]
        for key in ("NH3", "COout", "right_out"):
            del reversible["species"][key]
        reversible["species"]["CO"]["activity"] = 0.0
        reversible["steps"] = reversible["steps"][:1]
        reversible["time_s"] = 0.4
        one = call_mcp_tool(
            second, call, {"task": scope | dict(items=[task("mean", reversible)])}, 48
        )
        assert one["status"] == "ok", one
        args["since_token"] = one["snapshot_token"]
        del inspect["product_barrier_covariance"]
        inspect.update(product_steps=[], site_count=1, seeds=list(range(64)))
        endpoint = call_mcp_tool(second, call, {"task": args}, 49)
        assert endpoint["status"] == "ok", endpoint
        model = endpoint["finite_film"]
        rates = model["rates_per_assignment_s_inv"]
        forward, reverse = rates["adsorption_at_unit_activity"], rates["desorption"]
        from math import expm1

        exact = -expm1(-(forward + reverse) * reversible["time_s"]) * forward / (forward + reverse)
        assert model["reversible_exact_endpoint"]["expected_occupied_sites"] == pytest.approx(exact)
        sampled = np.mean([row["final_occupied_sites"] for row in model["replicas"]])
        assert sampled == pytest.approx(exact, abs=0.15)

        wrong_reference = deepcopy(reversible)
        for row in [*wrong_reference["species"].values(), *wrong_reference["steps"]]:
            row["reference_state"] = "fixture-1bar"
        changed = call_mcp_tool(
            second, call, {"task": scope | dict(items=[task("mean", wrong_reference)])}, 51
        )
        assert changed["status"] == "ok", changed
        args["since_token"] = changed["snapshot_token"]
        assert call_mcp_tool(second, call, {"task": args}, 52)["caveats"] == [
            "finite_film_requires_fixed_solution_1M_rates"
        ]
        args["since_token"] = one["snapshot_token"]
        assert call_mcp_tool(second, call, {"task": args}, 53)["finite_film"] == model

        open_net = deepcopy(net)
        open_net["film_boundary"]["CO"].update(initial_activity=0.0, exchange_s_inv=2.0)
        opened = call_mcp_tool(
            second, call, {"task": scope | dict(items=[task("mean", open_net)])}, 54
        )
        assert opened["status"] == "ok", opened
        args["since_token"] = opened["snapshot_token"]
        open_example = kinetics_case("finite-film-open-exchange")["snapshot_page"]["inspect"]
        inspect.update(
            open_example["finite_film"],
            product_steps=["left", "right"],
            site_count=2,
            seeds=[4, 8, 15, 16, 23, 42],
        )
        partial = call_mcp_tool(second, call, {"task": args}, 55)
        assert partial["status"] == "ok", partial.get("caveats")
        partial_model = partial["finite_film"]
        assert partial_model["status"] == "partial" and partial_model["product_selectivity"] is None
        trace = partial_model["replicas"][0]["inventory_trace"]
        assert trace["events"][0]["direction"] == "feed"
        assert trace["events"][0]["before_count"] == 0 and trace["events"][0]["after_count"] == 1
    with _bridge_process() as third:
        inspect.update(checkpoint=partial_model["checkpoint"], event_budget=256)
        resumed = call_mcp_tool(third, call, {"task": args}, 56)
        assert resumed["status"] == "ok", resumed.get("caveats")
        open_model = resumed["finite_film"]
        assert open_model["status"] == "ok"
        del inspect["checkpoint"]
        uninterrupted = call_mcp_tool(third, call, {"task": args}, 57)
        assert uninterrupted["finite_film"] == open_model
        assert open_model["omitted_exchange_evidence"] is None
        assert open_model["product_selectivity"]["denominator_per_site_s"] > 0
        for replica in open_model["replicas"]:
            audit = replica["inventory_audit"]
            assert audit["status"] == "verified"
            assert (
                replica["final_count"]
                + replica["final_occupied_sites"]
                + sum(replica["product_counts"].values())
            ) == audit["feed_count"] - audit["efflux_count"]
        inspect["volume_nm3"] *= 10
        assert call_mcp_tool(third, call, {"task": args}, 58)["caveats"] == [
            "finite_film_volume_disagrees_with_ideal_1M_capacity"
        ]
        inspect["volume_nm3"] /= 10

        steady = deepcopy(reversible)
        steady["film_boundary"]["CO"].update(initial_activity=0.0, exchange_s_inv=2.0)
        steady["species"]["CO"]["activity"] = 1.0
        steady["time_s"] = 100.0
        published = call_mcp_tool(
            third, call, {"task": scope | dict(items=[task("mean", steady)])}, 59
        )
        args["since_token"] = published["snapshot_token"]
        inspect.update(
            product_steps=[],
            site_count=1,
            seeds=list(range(64)),
            trace_seeds=[],
            volume_nm3=1 / 0.602214076,
            event_budget=1024,
        )
        endpoint = call_mcp_tool(third, call, {"task": args}, 60)
        assert endpoint["status"] == "ok", endpoint.get("caveats")
        reference = endpoint["finite_film"]
        assert reference["status"] == "ok"
        assert reference["open_reversible_equilibrium"]["expected_coverage"] == pytest.approx(0.5)
        assert any(row["inventory_audit"]["status"] == "unknown" for row in reference["replicas"])
        assert np.mean(
            [row["final_occupied_sites"] for row in reference["replicas"]]
        ) == pytest.approx(0.5, abs=0.15)
        assert np.mean([row["final_count"] for row in reference["replicas"]]) == pytest.approx(
            1.0, abs=0.35
        )

        sweep = deepcopy(steady)
        sweep["time_s"] = 4.0
        sweep["condition_sweep"] = {
            "reservoir_cases": [
                {"id": "no-feed", "activities": {"CO": 0.0}, "evidence": "closed feed valve"},
                {"id": "feed", "activities": {"CO": 1.0}, "evidence": "controlled 1 M condition"},
            ]
        }
        sweep["page"] = {"limit": 1, "detail": "full"}
        sweep_reply = call_mcp_tool(
            third,
            call,
            {"task": scope | dict(items=[task("mean", sweep)], detail_ids=["mean"])},
            61,
        )
        assert sweep_reply["status"] == "ok", sweep_reply
        grid = sweep_reply["details"]["mean"]["required_followups"][0]
        args["since_token"] = sweep_reply["snapshot_token"]
        inspect.update(
            seeds=[4, 8, 15, 16], sweep_condition={"grid_sha256": grid["grid_sha256"], "index": 0}
        )
        no_feed = call_mcp_tool(third, call, {"task": args}, 62)["finite_film"]
        assert no_feed["sweep_condition"]["reservoir"]["id"] == "no-feed"
        assert all(
            row["final_count"] == row["final_occupied_sites"] == 0 for row in no_feed["replicas"]
        )
        assert all(row["inventory_audit"]["event_count"] == 0 for row in no_feed["replicas"])
        inspect["sweep_condition"]["index"] = 1
        assert call_mcp_tool(third, call, {"task": args}, 63)["caveats"] == [
            "finite_film_requires_evaluated_full_sweep_condition"
        ]
        sweep["page"]["cursor"] = grid["next_cursor"]
        new_page = call_mcp_tool(
            third, call, {"task": scope | dict(items=[task("mean", sweep)])}, 64
        )
        args["since_token"] = new_page["snapshot_token"]
        fed = call_mcp_tool(third, call, {"task": args}, 65)["finite_film"]
        assert fed["sweep_condition"]["reservoir"]["id"] == "feed"
        assert any(row["inventory_audit"]["feed_count"] > 0 for row in fed["replicas"])


def test_multi_component_finite_film_uses_typed_site_and_reservoir_inventories():
    from math import expm1

    from chem_compute_campaign.bridge_finite_film import solve_finite_film

    prediction = {
        "type": "open_mass_action",
        "film_boundary": {
            "C": {
                "initial_activity": 1.0,
                "bulk_activity": 1.0,
                "exchange_s_inv": 0.0,
                "amount_per_site_per_activity": 1.0,
                "evidence": "constructed C reservoir",
            },
            "N": {
                "initial_activity": 1.0,
                "bulk_activity": 1.0,
                "exchange_s_inv": 0.0,
                "amount_per_site_per_activity": 0.5,
                "evidence": "constructed N reservoir",
            },
        },
        "rates": [
            {
                "ts": "ads-C",
                "reactants": {"vacant-top": 1, "C": 1},
                "products": {"C-top": 1},
                "forward_s_inv": 2.0,
                "reverse_s_inv": 1.0,
                "reference_state": "solution-1M",
                "temperature_k": 300.0,
            },
            {
                "ts": "ads-N",
                "reactants": {"vacant-bridge": 1, "N": 1},
                "products": {"N-bridge": 1},
                "forward_s_inv": 3.0,
                "reverse_s_inv": 2.0,
                "reference_state": "solution-1M",
                "temperature_k": 300.0,
            },
        ],
        "species": {
            "vacant-top": {"sites": {"top": 1}},
            "C-top": {"sites": {"top": 1}},
            "vacant-bridge": {"sites": {"bridge": 1}},
            "N-bridge": {"sites": {"bridge": 1}},
            "C": {"sites": {}},
            "N": {"sites": {}},
        },
        "pools": {"top": 1.0, "bridge": 0.5},
        "reservoir_activities": {"C": 1.0, "N": 1.0},
        "initial": {"vacant-top": 1.0, "C-top": 0.0,
                    "vacant-bridge": 0.5, "N-bridge": 0.0},
        "time_s": 2.0,
    }
    request = {
        "components": [
            {"reservoir": "C", "adsorption_step": "ads-C", "site_type": "top", "site_count": 2},
            {"reservoir": "N", "adsorption_step": "ads-N", "site_type": "bridge", "site_count": 1},
        ],
        "site_count": 3,
        "seeds": [2, 7],
        "max_omitted_exchange_probability": 0.5,
        "site_equivalence_ref": "constructed typed site populations",
        "trace_seeds": [2],
        "event_budget": 256,
    }
    result = solve_finite_film(prediction, request, "test:multi-component")
    assert result["status"] == "ok"
    assert result["model"] == "closed_multi_component_finite_film_reference"
    assert result["amount_per_activity"] == {"C": 2.0, "N": 1.0}
    exact_n = result["reversible_references"]["N"]
    assert exact_n["time_s"] == prediction["time_s"]
    assert exact_n["expected_occupied_sites"] == pytest.approx(-0.6 * expm1(-10))
    assert {row["site_type"] for row in result["components"]} == {"top", "bridge"}
    for row in result["replicas"]:
        assert row["inventory_audit"]["status"] == "verified"
        assert set(row["final_inventory"]) >= {"C", "N"}
        assert row["final_occupied_sites_by_type"]["top"] <= 2
        assert row["final_occupied_sites_by_type"]["bridge"] <= 1
    events = result["replicas"][0]["inventory_events"]
    carbon = [row for row in events if row["rule_id"] == "ads-C"
              and row["direction"] == "forward"]
    assert carbon
    for row in carbon:
        assert row["rate_per_assignment_s_inv"] == pytest.approx(row["before"]["C"])
    wrong_pool = deepcopy(prediction)
    wrong_pool["pools"]["bridge"] = 1.0
    with pytest.raises(ValueError, match="component_site_counts_disagree_with_MKM_pool_basis"):
        solve_finite_film(wrong_pool, request, "test:invalid-basis")

    opened = deepcopy(prediction)
    for layer in opened["film_boundary"].values():
        layer.update(initial_activity=0.0, bulk_activity=1.0, exchange_s_inv=2.0)
    with pytest.raises(ValueError, match="bulk_exchange_probability_exceeds_tolerance"):
        solve_finite_film(opened, request, "test:invalid-omission")
    open_result = solve_finite_film(
        opened,
        dict(request, exchange_model="immigration_death"),
        "test:multi-component-open",
    )
    assert open_result["status"] == "ok"
    assert open_result["exchange_s_inv"] == {"C": 2.0, "N": 2.0}
    assert open_result["reversible_references"]["C"]["expected_coverage"] == pytest.approx(2 / 3)
    assert any(
        event["rule_id"].startswith("film-bulk:0:feed")
        for row in open_result["replicas"]
        for event in row.get("inventory_events", [])
    )

    wrong_temperature = deepcopy(prediction)
    wrong_temperature["rates"][1]["temperature_k"] = 310.0
    with pytest.raises(ValueError, match="finite_film_components_require_common_temperature"):
        solve_finite_film(wrong_temperature, request, "test:invalid-temperature")


def _two_film_pools(net):
    net["species"]["vacant-bridge"] = dict(net["species"]["*"], sites={"bridge": 1})
    net["species"]["NH3*"]["sites"] = {"bridge": 1}
    net["initial"]["vacant-bridge"] = 1.0
    net["pools"]["bridge"] = 1.0
    net["time_s"] = 4.0
    net["film_boundary"] = {
        name: dict(initial_activity=0.0, exchange_s_inv=exchange,
                   amount_per_site_per_activity=1.0, evidence=f"controlled {name} film")
        for name, exchange in (("CO", 0.4), ("NH3", 0.5))
    }
    net["steps"][1]["reactants"] = {"vacant-bridge": 1, "NH3": 1}
    net["steps"][-1]["products"] = {"vacant-bridge": 1, "NH3out": 1}
    return net


def test_multi_component_finite_film_source_mcp_round_trip(tmp_path, monkeypatch):
    from json import dumps
    from time import perf_counter

    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    call = "chem_compute_campaign_plan_followups"
    args = kinetics_case("finite-film-scheduled-refill")
    scope = {key: val for key, val in args.items() if key not in {"since_token", "snapshot_page"}}
    inspect = args["snapshot_page"]["inspect"]["finite_film"]
    with _bridge_process() as process:
        md = _md_receipt(process, tmp_path, aimd=True, mlp=True, mlp_segments=True)
        net = _two_film_pools(coupled(md))
        published = call_mcp_tool(
            process,
            call,
            {"task": scope | {"items": [task("mean", net), observation("unrelated")],
                              "detail_ids": ["mean"]}},
            70,
        )
        assert published["status"] == "ok", published
        mean = published["details"]["mean"]["required_followups"][0]
        assert mean["md_source"]["mlp_trajectory"]["sampled_frames"] == 132
        assert mean["uncertainty"]["status"] == "paired_delete_one_block"
        assert mean["film_boundary"]["CO"]["bulk_activity"] == mean["reservoir_activities"]["CO"]
        args["since_token"] = published["snapshot_token"]
        invalid = deepcopy(args)
        invalid["snapshot_page"]["inspect"]["finite_film"]["refill_protocols"]["NH3"]["stages"][-1][
            "end_time_s"
        ] = 3.0
        assert call_mcp_tool(process, call, {"task": invalid}, 86)["caveats"] == [
            "finite_film_refill_end_times_must_cover_MKM_horizon"
        ]
        result = call_mcp_tool(process, call, {"task": args}, 71)
        assert result["status"] == "ok", result
        partial = result["finite_film"]
        assert partial["status"] == "partial" and partial["product_selectivity"] is None
        for replica in partial["replicas"]:
            assert replica["observation_time_s"] == 1.25
            balance = replica["inventory_audit"]["reservoirs"]
            assert balance["CO"]["final_amount"] == balance["CO"]["integrated_feed_amount"] == 0
            assert balance["NH3"]["integrated_feed_amount"] == pytest.approx(1.25)

    with _bridge_process() as restarted:
        assert restarted.pid != process.pid
        revised = observation("unrelated")
        revised["handoff"]["engine"] = "vasp"
        updated = call_mcp_tool(restarted, call, {"task": scope | {
            "since_token": args["since_token"], "changes": [revised],
        }}, 72)
        assert updated["status"] == "ok", updated
        assert updated["solver_invocations"] == 1 and updated["reused"] == 1
        assert updated["snapshot_token"] != args["since_token"]
        args["since_token"] = updated["snapshot_token"]
        inspect.pop("stop_time_s")
        inspect["checkpoint"] = partial["checkpoint"]
        damaged = deepcopy(args)
        damaged["snapshot_page"]["inspect"]["finite_film"]["checkpoint"]["replicas"][0][
            "time_s"
        ] += 0.25
        assert call_mcp_tool(restarted, call, {"task": damaged}, 73)["caveats"] == [
            "lattice_checkpoint_integrity_mismatch"
        ]
        changed = deepcopy(args)
        changed["snapshot_page"]["inspect"]["finite_film"]["refill_protocols"]["CO"]["stages"][0][
            "refill_rate_per_s"
        ] = 1.0
        assert call_mcp_tool(restarted, call, {"task": changed}, 74)["caveats"] == [
            "lattice_checkpoint_model_mismatch"
        ]
        start = perf_counter()
        resumed = call_mcp_tool(restarted, call, {"task": args}, 75)
        resume_seconds = perf_counter() - start
        assert resumed["status"] == "ok", resumed
        model = resumed["finite_film"]
        assert model["status"] == "ok"
        assert model["solver_input_sha256"] == partial["solver_input_sha256"]
        assert model["model"] == "immigration_death_multi_component_finite_film_reference"
        assert model["amount_per_activity"] == {"CO": 1.0, "NH3": 1.0}
        assert model["conditional_product_ratio"] is None
        for row in model["replicas"]:
            audit = row["inventory_audit"]
            assert audit["status"] == audit["cumulative_balance_status"] == "verified"
            for name, feed in (("CO", 4.125), ("NH3", 2.5)):
                balance = audit["reservoirs"][name]
                assert balance["integrated_feed_amount"] == pytest.approx(feed)
                assert balance["cumulative_feed_events"] == 0
                assert balance["total_particle_residual"] == pytest.approx(0.0)
        for event in model["replicas"][0]["inventory_events"]:
            if event["rule_id"] in {"tsC", "tsN"} and event["direction"] == "forward":
                reservoir = "CO" if event["rule_id"] == "tsC" else "NH3"
                ads = model["rates_per_assignment_s_inv"]["adsorption_at_unit_activity"][reservoir]
                assert event["rate_per_assignment_s_inv"] == pytest.approx(
                    ads * event["before"][reservoir] / model["amount_per_activity"][reservoir]
                )
        assert model["product_selectivity"]["denominator_per_site_s"] > 0
        selectivity = model["product_selectivity"]
        counts = np.array([[r["product_counts"][name] for name in selectivity["product_order"]]
                           for r in model["replicas"]])
        assert np.asarray(selectivity["sampling_covariance_per_site_s2"]) == pytest.approx(
            np.cov(counts.T, ddof=1) / len(counts) / 8**2
        )
        inspect.pop("checkpoint")
        start = perf_counter()
        direct = call_mcp_tool(restarted, call, {"task": args}, 76)["finite_film"]
        direct_seconds = perf_counter() - start
        assert direct == model
        inspect["trace_seeds"] = []
        compact = call_mcp_tool(restarted, call, {"task": args}, 77)["finite_film"]
        assert compact["product_selectivity"] == selectivity
        compact_bytes, trace_bytes = (len(dumps(row).encode()) for row in (compact, direct))
        assert compact_bytes < trace_bytes
        print(f"scheduled film resume={resume_seconds:.4f}s full={direct_seconds:.4f}s "
              f"compact={compact_bytes} bytes with trace={trace_bytes} bytes")

        # Use the real MKM sweep pages. Their solver condition is independent of view position.
        sweep = deepcopy(net)
        del sweep["md_analysis"], sweep["local_activity"]
        sweep["condition_sweep"] = {
            "reservoir_cases": [
                {"id": label, "activities": activities, "evidence": "controlled outer layer"}
                for label, activities in (
                    ("md-boundary", mean["reservoir_activities"]),
                    ("no-bulk", dict(CO=0.0, NH3=0.0)),
                )
            ]
        }
        for reservoir, activity in mean["reservoir_activities"].items():
            sweep["species"][reservoir]["activity"] = activity
        sweep["page"] = {"limit": 1, "detail": "full"}

        def publish_page(i):
            return call_mcp_tool(
                restarted, call, {"task": scope | {
                    "items": [task("mean", sweep)], "detail_ids": ["mean"],
                }}, i,
            )

        page_one = publish_page(78)
        assert page_one["status"] == "ok", page_one
        grid = page_one["details"]["mean"]["required_followups"][0]
        args["since_token"] = page_one["snapshot_token"]
        inspect["sweep_condition"] = {"grid_sha256": grid["grid_sha256"], "index": 0}
        inspect["stop_time_s"] = 1.25
        first_grid_run = call_mcp_tool(restarted, call, {"task": args}, 79)
        assert first_grid_run["status"] == "ok", first_grid_run
        paused_grid = first_grid_run["finite_film"]
        assert paused_grid["sweep_condition"]["reservoir"]["id"] == "md-boundary"
        inspect.pop("stop_time_s")
        inspect["checkpoint"] = paused_grid["checkpoint"]
        sweep["page"]["cursor"] = grid["next_cursor"]
        page_two = publish_page(80)
        assert page_two["status"] == "ok", page_two
        args["since_token"] = page_two["snapshot_token"]
        assert call_mcp_tool(restarted, call, {"task": args}, 81)["caveats"] == [
            "finite_film_requires_evaluated_full_sweep_condition"
        ]
        inspect["sweep_condition"]["index"] = 1
        assert call_mcp_tool(restarted, call, {"task": args}, 82)["caveats"] == [
            "lattice_checkpoint_model_mismatch"
        ]
        inspect.pop("checkpoint")
        next_condition = call_mcp_tool(restarted, call, {"task": args}, 83)["finite_film"]
        assert next_condition["sweep_condition"]["reservoir"]["id"] == "no-bulk"
        inspect["sweep_condition"]["grid_sha256"] = "0" * 64
        assert call_mcp_tool(restarted, call, {"task": args}, 84)["caveats"] == [
            "finite_film_requires_matching_sweep_grid_and_condition"
        ]
        args["since_token"] = page_one["snapshot_token"]
        inspect["sweep_condition"] = {"grid_sha256": grid["grid_sha256"], "index": 0}
        inspect["checkpoint"] = paused_grid["checkpoint"]
        repaired = call_mcp_tool(restarted, call, {"task": args}, 85)["finite_film"]
        assert repaired["status"] == "ok"
        assert repaired["solver_input_sha256"] == paused_grid["solver_input_sha256"]


def _spatial_task(predictor, frame):
    rates = [
        ("tsC", "*", "C*"),
        ("tsN", "*", "N*"),
        ("COout", "C*", "*"),
        ("NH3out", "N*", "*"),
        ("C_hop", "C*", "C_bridge*"),
    ]
    doc = dict(
        network=dict(site_type_pools={"top": "M"}, evidence_kind="synthetic"),
        lattice=dict(
            mode="explicit", source=frame, sites=[dict(id="L", site_type="top", initial="*")]
        ),
        site_types={"top": ["*", "C*", "N*", "C_bridge*"]},
        rules=[
            dict(
                id=ts,
                roles=[dict(site_type="top", before=left, after=right)],
                rate=dict(
                    mode="open_network",
                    ts=ts,
                    factor_per_assignment=1.0,
                    mapping_source="one site per assignment",
                ),
            )
            for ts, left, right in rates
        ],
        seeds=[1, 2, 3, 4],
        equilibration_s=2.0,
        end_time_s=20.0,
    )
    return task(
        "spatial",
        dict(model="lattice_kmc", document=doc, options=dict(event_budget=10000)),
        depends_on=[predictor],
        spatial_from_task=dict(
            task_id=predictor,
            frame_ref=frame,
            site_particle_ids={"L": 1},
            mapping_ref="fixture",
        ),
    )


def test_elapsed_joint_profile_matches_left_held_integral(tmp_path, monkeypatch):
    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        call = "chem_compute_campaign_plan_followups"
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                server="chem-compute",
                tool=call,
                detail="full",
            ),
            2,
        )["tools"][0]["inputSchema"]
        md = _md_receipt(process, tmp_path, irregular=True)
        network = coupled(md)
        network["local_activity"]["weighting"] = "elapsed_time"
        item = task("elapsed", network)
        response = call_mcp_tool(process, call, dict(task=item), 5)
        assert response["status"] == "ok", response
        out = response["required_followups"][0]["joint_exposure_observation"]
        assert out["occupied_fraction"] == pytest.approx(5 / 8)
        assert out["temporal_weighting"] == "elapsed_time"
        assert out["uncertainty"]["reason"] == "elapsed_blocks_share_samples"
        assert (
            response["required_followups"][0]["uncertainty"]["reason"]
            == "elapsed_blocks_share_samples"
        )
        network["local_activity"].pop("independent_blocks_ref")
        independent = call_mcp_tool(process, call, dict(task=item), 6)["required_followups"][0]
        assert (
            independent["joint_exposure_observation"]["uncertainty"]["status"]
            == "insufficient_evidence"
        )
        md["result"]["joint_blocks"]["elapsed"]["joint_occupied_time_fraction"][0] = 0.7
        rejected = call_mcp_tool(process, call, dict(task=item), 7)
        assert rejected["caveats"] == ["elapsed_joint_statistics_mismatch"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_common_elapsed_support_with_variable_cells(tmp_path, monkeypatch):
    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    call = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=call, detail="full"),
            2,
        )["tools"][0]["inputSchema"]
        md = _md_receipt(process, tmp_path, irregular=True, double=True, changing_cell=True)
        network = coupled(md)
        options = skill_example("chem-reaction-kinetics", call, case="common-md-support")
        local = network["local_activity"]
        local.update(options["task"]["handoff"]["local_activity"])
        arguments = dict(task=task("common-support", network))
        result = call_mcp_tool(process, call, arguments, 5)
        assert result["status"] == "ok", result
        solved = result["required_followups"][0]
        obs = solved["joint_exposure_observation"]
        first, second = obs["replicas"]
        assert obs["occupied_fraction"] == pytest.approx(0.45)
        assert first["occupied_fraction"] == pytest.approx(0.6)
        assert second["occupied_fraction"] == pytest.approx(0.3)
        expected_c = (2 / 6.25 + 1 / 5) / (5 * 0.602214076)
        assert [first["C_mean_mol_L"], second["C_mean_mol_L"]] == pytest.approx([expected_c] * 2)
        assert first["elapsed_evidence"]["residence"]["left_censored"]
        assert first["elapsed_evidence"]["residence"]["right_censored"]
        assert second["elapsed_evidence"]["residence"]["complete_events"] == 1
        assert first["elapsed_evidence"]["window_ps"] == [1.5, 6.5]
        assert first["elapsed_evidence"]["charge"]["status"] == "recomputed"
        assert solved["uncertainty"]["paired_observations"]["covariance"] is None
        support = local["support_window"]
        support["max_sample_gap_ps"] = 1.9
        assert call_mcp_tool(process, call, arguments, 6)["caveats"] == [
            "MD_window_contains_unresolved_gap"
        ]
        support.update(max_sample_gap_ps=2, time_ps=[1.5, 8.5])
        assert call_mcp_tool(process, call, arguments, 7)["caveats"] == [
            "MD_window_outside_replica_support"
        ]
        support["time_ps"] = [1.5, 6.5]
        assert call_mcp_tool(process, call, arguments, 8) == result
        translated = skill_example("chem-reaction-kinetics", call, case="md-clock-alignment")[
            "task"
        ]["handoff"]["local_activity"]["support_window"]
        support.update(translated)
        shifted = call_mcp_tool(process, call, arguments, 24)["required_followups"][0]
        left, right = shifted["joint_exposure_observation"]["replicas"]
        assert left["elapsed_evidence"]["native_window_ps"] == [1, 6]
        assert left["elapsed_evidence"]["residence"]["complete_events"] == 1
        assert not left["elapsed_evidence"]["residence"]["left_censored"]
        assert right["elapsed_evidence"]["native_window_ps"] == [2, 7]
        assert [left["occupied_fraction"], right["occupied_fraction"]] == pytest.approx([0.6, 0.2])
        support["time_ps"][0] = float(np.nextafter(1.0, 2.0))
        rounded = call_mcp_tool(process, call, arguments, 26)["required_followups"][0]
        rounded_left = rounded["joint_exposure_observation"]["replicas"][0]["elapsed_evidence"]
        assert rounded_left["native_window_ps"] == [1, 6]
        assert rounded_left["residence"] == left["elapsed_evidence"]["residence"]
        support["clock_offsets"].pop()
        assert call_mcp_tool(process, call, arguments, 25)["caveats"] == [
            "MD_clock_offsets_must_cover_each_replica_once"
        ]
        support.pop("clock_offsets")
        support["time_ps"] = [1.5, 6.5]
        marker_example = skill_example(
            "chem-reaction-kinetics",
            call,
            case="verify-marker-molecules",
        )
        local.update(marker_example["task"]["handoff"]["local_activity"])
        assert call_mcp_tool(process, call, arguments, 9)["caveats"] == [
            "MD_marker_molecule_composition_mismatch:C"
        ]
        for name, label in (("CO", "C"), ("NH3", "N")):
            for suffix in ("", "*", "out"):
                network["species"][name + suffix]["formula"] = label
        assert call_mcp_tool(process, call, arguments, 10)["caveats"] == [
            "MD_marker_molecule_charge_mismatch:C"
        ]
        for name, charge in (("CO", 1), ("NH3", -1)):
            for suffix in ("", "*", "out"):
                network["species"][name + suffix]["charge"] = charge
        matched = call_mcp_tool(process, call, arguments, 11)
        assert matched["status"] == "ok", matched
        checked = matched["required_followups"][0]
        assert checked["marker_molecule_identity"]["CO"][0] == dict(
            seed=1,
            formula="C",
            count=1,
            charge_source=md["charge_mapping"]["source_ref"],
        )
        assert checked["pool_totals"] == pytest.approx({"M": 1})
        network["species"]["COout"]["charge"] = 0
        assert call_mcp_tool(process, call, arguments, 12)["caveats"] == [
            "atom_or_charge_balance_failure:COout"
        ]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_common_window_classical_md_and_delayed_aimd(tmp_path, monkeypatch):
    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    call = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                server="chem-compute",
                tool=call,
                detail="full",
            ),
            2,
        )["tools"][0]["inputSchema"]
        md = _md_receipt(process, tmp_path, irregular=True)
        aimd = _md_receipt(process, tmp_path, aimd=True, delayed_aimd=True)
        members = []
        for key, source in (("md", md), ("aimd", aimd)):
            network = coupled(source)
            network["local_activity"].update(
                weighting="elapsed_time",
                support_window=dict(
                    time_ps=[1, 4],
                    max_sample_gap_ps=2,
                    evidence="synthetic matching observation clocks",
                ),
            )
            members.append(task(key, network, system_ref="fixture"))
        comparison = skill_example("chem-reaction-kinetics", call, case="compare-md-aimd")["task"]
        envelope = dict(
            task_family="bridge_batch",
            changes_only=True,
            batch_ref="trajectory-methods",
            project_id="isolated-example",
            source_ref="synthetic",
            detail_ids=["compare"],
        )
        baseline = call_mcp_tool(
            process, call, dict(task=dict(envelope, items=[*members, comparison])), 6
        )
        assert baseline["status"] == "ok", baseline
        out = baseline["details"]["compare"]["required_followups"][0]
        assert out["window_ps"] == [1, 4]
        assert out["conditions"]["reference"]["occupied_fraction"] == pytest.approx(1)
        assert out["conditions"]["comparison"]["occupied_fraction"] == pytest.approx(2 / 3)
        assert out["difference"]["activities"]["CO"] == pytest.approx(-1 / (3 * 6.25 * 0.602214076))
        assert out["difference_uncertainty"]["covariance"] is None
        assert out["difference_uncertainty"]["shared_trajectory_digests"] == []
        for row in out["conditions"].values():
            (native,) = row["native_trajectory_windows"]
            assert native["window_ps"] == [1, 4]
            assert native["trajectory_sha256"].items() <= row["source_sha256"].items()
        duplicate = dict(members[0], task_id="aimd")
        same = call_mcp_tool(
            process,
            call,
            dict(task=dict(envelope, since_token=baseline["snapshot_token"], changes=[duplicate])),
            13,
        )
        assert same["details"]["compare"]["caveats"] == [
            "MD_comparison_requires_distinct_source_evidence"
        ]
        mismatched_identity = deepcopy(members[1])
        mismatched_identity["handoff"]["local_activity"]["identity_ref"] = (
            "different marker mapping"
        )
        mismatch = call_mcp_tool(
            process,
            call,
            dict(
                task=dict(
                    envelope, since_token=baseline["snapshot_token"], changes=[mismatched_identity]
                )
            ),
            14,
        )
        assert mismatch["details"]["compare"]["caveats"] == [
            "MD_comparison_window_activity_model_or_network_mismatch"
        ]
        changed = deepcopy(members[1])
        changed["handoff"]["local_activity"]["support_window"]["time_ps"] = [1, 3]
        bad = call_mcp_tool(
            process,
            call,
            dict(
                task=dict(
                    envelope,
                    since_token=baseline["snapshot_token"],
                    changes=[changed],
                )
            ),
            7,
        )
        assert bad["details"]["compare"]["caveats"] == [
            "MD_comparison_window_activity_model_or_network_mismatch"
        ]
        withdrawn = call_mcp_tool(
            process,
            call,
            dict(
                task=dict(
                    envelope,
                    since_token=bad["snapshot_token"],
                    changes=[],
                    removed_ids=["aimd"],
                )
            ),
            8,
        )
        assert withdrawn["details"]["compare"]["caveats"] == [
            "dependency_failed_or_missing:['aimd']"
        ]
        restored = call_mcp_tool(
            process,
            call,
            dict(
                task=dict(
                    envelope,
                    since_token=withdrawn["snapshot_token"],
                    changes=[members[1]],
                )
            ),
            9,
        )
        assert restored["snapshot_token"] == baseline["snapshot_token"] and restored["reused"] == 1
        controls = [observation(f"static-{i}") for i in range(1079)]
        dense = call_mcp_tool(
            process,
            call,
            dict(task=dict(envelope, items=[*members, comparison, *controls], summary_limit=0)),
            10,
        )
        edited = call_mcp_tool(
            process,
            call,
            dict(task=dict(envelope, since_token=dense["snapshot_token"], changes=[changed])),
            11,
        )
        assert edited["reused"] == 1080 and edited["solver_invocations"] == 1
        assert edited["failed"] == 1 and edited["total"] == 1082
        assert edited["details"]["compare"] == bad["details"]["compare"]
        assert {row["task_id"] for row in edited["rows"]} == {"aimd", "compare"}
        reference = call_mcp_tool(
            process,
            call,
            dict(
                task=dict(
                    envelope, items=[members[0], changed, comparison, *controls], summary_limit=0
                )
            ),
            12,
        )
        assert reference["snapshot_token"] == edited["snapshot_token"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_paired_cross_source_md_uncertainty_uses_group_cross_terms(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.io import write
    from test_md_profile_handoff import coupled

    mdtraj = pytest.importorskip("mdtraj")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    campaign = "chem_compute_campaign_plan_followups"
    domain = dict(server="md-analysis", tool="md_analysis_interface")
    process = start_mcp_server("compute")
    charge = dict(charges_e=[0, 1, -1], source_ref="signed analytical charges")
    time_md = np.array([0, 1, 3, 4, 6, 8], np.float32)
    time_aimd = np.arange(2, 8)
    carbon = np.array([[0, 1, 0, 0, 1, 1], [1, 0, 1, 1, 0, 1], [0, 1, 1, 1, 0, 0]])
    nitrogen = np.array([[1, 1, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 1]])

    def source(name, base, is_aimd, *, charge_mapping=charge):
        specs, concentrations = [], []
        for i, (c, n) in enumerate(zip(carbon, nitrogen, strict=True)):
            coords = np.zeros((6, 3, 3), np.float32)
            masks = np.vstack((np.roll(c, 1) if is_aimd else c, n)).T
            coords[:, 1:, 2] = np.where(masks, 0.1, 0.4)
            coords[:, 1:, 0] = [0.1, 0.2]
            boxes = np.repeat((5 * np.eye(3, dtype=np.float32))[None], 6, axis=0)
            boxes[2, 0, 0] = 4.0
            path = tmp_path / f"{name}-{i}.{'extxyz' if is_aimd else 'xtc'}"
            if is_aimd:
                write(
                    path,
                    [
                        Atoms("PtCN", positions=xyz * 10, cell=box * 10, pbc=True)
                        for xyz, box in zip(coords, boxes, strict=True)
                    ],
                )
                grid, window = time_aimd, [2, 6]
            else:
                with mdtraj.open(str(path), "w") as stream:
                    stream.write(coords, time=time_md, step=np.arange(6, dtype=np.int32), box=boxes)
                grid, window = time_md, [1, 5]
            durations = np.maximum(
                0, np.minimum(grid[1:], window[1]) - np.maximum(grid[:-1], window[0])
            )
            concentration = (durations / (4 * 0.25 * boxes[:-1, 0, 0] * 5)) @ masks[:-1]
            concentrations.append(concentration)
            specs.append(dict(seed=base + i, paths=[str(path)]))
        topology = specs[0]["paths"][0] if is_aimd else str(tmp_path / "top.gro")
        args = dict(
            specs[0],
            topology=topology,
            replicas=specs[1:],
            discard_ps=0,
            stride=1,
            block_frames=2,
            extract=list(range(6)),
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=[0, 0.25, 0.5],
            joint_blocks=True,
            sampling_tick_ps=1.0,
            max_interval_ps=2.0,
            charge_profile=charge_mapping,
        )
        if is_aimd:
            args["aimd"] = dict(
                first_step=0, step_interval=1, first_time_ps=2, frame_interval_fs=1000
            )
        response = call_mcp_tool(
            process, "chem_compute_call_tool", dict(domain, arguments=args), 4 + base
        )
        assert response["result"]["status"] == "ok", response
        profile = dict(
            result=response["result"],
            paths=specs[0]["paths"],
            topology=topology,
            replica_paths=[spec["paths"] for spec in specs],
            independent_replicas_ref="fixture independence",
            sampling_ref="fixture traces",
            temperature_k=300,
            symbols=["Pt", "C", "N"],
            particle_ids=[1, 2, 3],
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            charge_mapping=charge_mapping,
        )
        network = coupled(profile)
        network["local_activity"].update(
            weighting="elapsed_time",
            retain_paired_replays=True,
            support_window=dict(
                time_ps=[1, 5],
                max_sample_gap_ps=2,
                evidence="fixture time origin",
                clock_offsets=[
                    dict(seed=spec["seed"], native_minus_common_ps=int(is_aimd), evidence="fixture")
                    for spec in specs
                ],
            ),
        )
        return task(name, network, system_ref="paired-interface"), np.asarray(concentrations)

    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                selections={"chem-compute": [campaign], "md-analysis": [domain["tool"]]},
            ),
            3,
        )
        assert all(row["inputSchema"] for row in listing["tools"])
        _md_receipt(process, tmp_path)
        reference, c = source("classical", 1, False)
        comparison, a = source("aimd", 11, True)
        reducer = skill_example("chem-reaction-kinetics", campaign, case="paired-md-aimd")["task"]
        batch = dict(
            task_family="bridge_batch",
            changes_only=True,
            project_id="pair-fixture",
            source_ref="local",
            batch_ref="paired",
            detail_ids=["compare"],
        )
        first = call_mcp_tool(
            process, campaign, dict(task=dict(batch, items=[reference, comparison, reducer])), 20
        )
        out = first["details"]["compare"]["required_followups"][0]
        paired = out["difference_uncertainty"]
        assert paired["status"] == "paired_delete_one_trajectory_pair"
        assert paired["charge_comparability"] == "matching_charge_mapping"
        selectivity = paired["fields"].index("selectivity:COout")
        density = paired["fields"].index("charge_density_e_nm3")

        def independent_omissions(values):
            omitted = (values.sum(0) - values) / 2
            return np.column_stack((omitted[:, 0] / omitted.sum(1), omitted[:, 0] - omitted[:, 1]))

        left, right = map(independent_omissions, (c, a))
        indices = np.ix_([selectivity, density], [selectivity, density])
        assert np.asarray(paired["covariance"])[indices] == pytest.approx(
            np.cov((right - left).T, ddof=0) * 2
        )
        expected_cross = (left - left.mean(0)).T @ (right - right.mean(0)) * 2 / 3
        assert np.asarray(paired["reference_comparison_cross_covariance"])[
            indices
        ] == pytest.approx(expected_cross)
        assert abs(expected_cross[0, 0]) > 1e-5
        different_charge, _ = source(
            "aimd",
            11,
            True,
            charge_mapping=dict(charges_e=[0, 2, -2], source_ref=charge["source_ref"]),
        )
        mismatch = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(batch, since_token=first["snapshot_token"], changes=[different_charge])),
            23,
        )
        guarded = mismatch["details"]["compare"]["required_followups"][0]["difference_uncertainty"]
        assert guarded["status"] == "paired_delete_one_trajectory_pair"
        assert guarded["charge_comparability"] == "incompatible_charge_mappings"
        keep = [i for i, name in enumerate(paired["fields"]) if name != "charge_density_e_nm3"]
        assert guarded["fields"] == [paired["fields"][i] for i in keep]
        np.testing.assert_allclose(
            guarded["covariance"], np.asarray(paired["covariance"])[np.ix_(keep, keep)]
        )
        recovered = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(batch, since_token=mismatch["snapshot_token"], changes=[comparison])),
            24,
        )
        assert recovered["details"] == first["details"]
        original = deepcopy(reducer)
        bad_spec = reducer["md_condition_comparison"]["pairing"]["pairs"]
        bad_spec[2]["comparison_seeds"] = bad_spec[1]["comparison_seeds"]
        invalid = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(batch, since_token=first["snapshot_token"], changes=[reducer])),
            21,
        )
        assert invalid["details"]["compare"]["caveats"] == [
            "paired_MD_requires_complete_unique_seed_partition"
        ]
        restored = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(batch, since_token=invalid["snapshot_token"], changes=[original])),
            22,
        )
        assert restored["snapshot_token"] == first["snapshot_token"]
        comparison["handoff"]["local_activity"]["retain_paired_replays"] = False
        missing = call_mcp_tool(
            process,
            campaign,
            dict(task=dict(batch, since_token=restored["snapshot_token"], changes=[comparison])),
            23,
        )
        missing_uncertainty = missing["details"]["compare"]["required_followups"][0][
            "difference_uncertainty"
        ]
        assert missing_uncertainty["status"] == "paired_MD_leave_one_out_unavailable"
        assert missing_uncertainty["covariance"] is None
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_revised_md_condition_snapshot_inspection_and_cost(tmp_path, monkeypatch):
    import os
    from contextlib import contextmanager

    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    lifecycle = "chem_compute_campaign_plan_followups"
    costs = "chem_compute_campaign_evidence_matrix"
    envelope = dict(
        task_family="bridge_batch",
        changes_only=True,
        batch_ref="md-inspection",
        project_id="isolated-example",
        source_ref="synthetic",
    )

    @contextmanager
    def server():
        process = start_mcp_server("compute")
        try:
            initialize_mcp(process)
            assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
            schema = call_mcp_tool(
                process,
                "chem_compute_list_tools",
                dict(
                    server="chem-compute",
                    tools=[lifecycle, costs],
                    detail="full",
                ),
                2,
            )
            assert all(row["inputSchema"] for row in schema["tools"])
            yield process
        finally:
            process.terminate()
            process.communicate(timeout=10)

    def review(key, md):
        handoff = coupled(md)
        handoff["local_activity"]["weighting"] = "elapsed_time"
        return task(key, handoff)

    def send(process, i, **options):
        return call_mcp_tool(process, lifecycle, dict(task=envelope | options), i)

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    with server() as process:
        md_a = _md_receipt(process, home_a, irregular=True, double=True)
        md_b = _md_receipt(process, home_b, irregular=True)
        a, b = review("condition-a", md_a), review("condition-b", md_b)
        dependent = dict(observation("review-a"), depends_on=["condition-a"])
        initial = send(process, 5, items=[a, b, dependent])
        assert initial["status"] == "ok" and initial["solver_invocations"] == 3
        fragment = skill_example(
            "chem-real-compute-orchestration", lifecycle, case="select-md-replica"
        )["task"]["handoff"]
        second = task("frame-2", request(md_a) | fragment, "md_interface")
        first_frame = task("frame-1", request(md_a) | {"replica_seed": 1}, "md_interface")
        reduced = []
        for index in (1, 2):
            model = coupled(md_a)
            del model["md_analysis"]
            model["local_activity"]["weighting"] = "elapsed_time"
            reduced.append(
                task(
                    f"mean-{index}",
                    model,
                    md_from_task_id=f"frame-{index}",
                    depends_on=[f"frame-{index}"],
                )
            )
        scopes = dict(batch_ref="replica-scope", detail_ids=["mean-1", "mean-2", "frame-2"])
        split = send(process, 30, items=[first_frame, second, *reduced], **scopes)
        assert split["status"] == "ok", split
        frame = split["details"]["frame-2"]["required_followups"][0]
        assert frame["md_source"]["selected_frame"]["seed"] == 2
        assert set(frame["md_source"]["input_sha256"]) == {
            md_a["topology"],
            str(home_a / "second.xtc"),
        }
        partial = _md_receipt(process, home_a, irregular=True, double=True, isolate_seed_two=True)
        replacement = dict(first_frame, handoff=dict(first_frame["handoff"], md_analysis=partial))
        with_partial = send(
            process,
            34,
            since_token=split["snapshot_token"],
            changes=[replacement],
            **scopes,
        )
        assert with_partial["status"] == "ok", with_partial
        assert with_partial["details"]["mean-1"] == split["details"]["mean-1"]
        unavailable = dict(replacement, handoff=dict(replacement["handoff"], replica_seed=2))
        blocked = send(
            process, 35, since_token=with_partial["snapshot_token"], changes=[unavailable], **scopes
        )
        assert blocked["failed"] == 2 and blocked["details"]["mean-1"]["status"] == "BLOCK"
        assert (
            send(
                process,
                36,
                since_token=blocked["snapshot_token"],
                changes=[first_frame],
                **scopes,
            )["snapshot_token"]
            == split["snapshot_token"]
        )
    token = initial["snapshot_token"]

    with server() as process:
        assert send(process, 6, since_token=token, changes=[])["solver_invocations"] == 0
        inspection = skill_example("chem-real-compute-orchestration", lifecycle, case="md-layer")
        inspection["task"]["since_token"] = token
        first = call_mcp_tool(process, lifecycle, inspection, 7)
        assert first["status"] == "ok", first
        project = first["md_elapsed"]
        assert project["rows"][0]["C_mean_mol_L"] > 0
        assert project["coordinates_verified"] and project["charge"]["status"] == "recomputed"
        assert project["paired_prediction"]["uncertainty"]["reason"].startswith("need_independence")
        assert project["next_offset"] == 1
        layer = inspection["task"]["snapshot_page"]["inspect"]["md_elapsed"]
        layer["layer_nm"] = [0, 0.125]
        assert call_mcp_tool(process, lifecycle, inspection, 8)["caveats"] == [
            "md_elapsed_projection_requires_exact_layer"
        ]
        layer.update(layer_nm=[0.25, 0.5], offset=1)
        other_layer = call_mcp_tool(process, lifecycle, inspection, 9)["md_elapsed"]
        assert other_layer["paired_prediction"] is None and other_layer["rows"][0]["index"] == 1
        layer.update(layer_nm=[0, 0.25], offset=1)
        old_middle = call_mcp_tool(process, lifecycle, inspection, 15)["md_elapsed"]["rows"][0]
        assert (old_middle["start_ps"], old_middle["end_ps"]) == pytest.approx((3, 6))
        trajectory = home_a / "second.xtc"
        previous_stat = trajectory.stat()
        revised_md = _md_receipt(process, home_a, irregular=True, double=True, revised=True)
        assert trajectory.stat().st_size == previous_stat.st_size
        os.utime(trajectory, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns))
        stale = send(process, 10, since_token=token, changes=[])
        assert {row["task_id"] for row in stale["rows"]} == {"condition-a", "review-a"}
        assert stale["failed"] == 2 and stale["solver_invocations"] == 0
        revision = review("condition-a", revised_md)
        baseline = stale["snapshot_token"]
        split_stale = send(process, 31, since_token=split["snapshot_token"], changes=[], **scopes)
        assert split_stale["failed"] == 2
        assert {row["task_id"] for row in split_stale["rows"]} == {"frame-2", "mean-2"}

    with server() as process:
        second["handoff"]["md_analysis"] = revised_md
        split_fixed = send(
            process, 32, since_token=split_stale["snapshot_token"], changes=[second], **scopes
        )
        assert split_fixed["status"] == "ok", split_fixed
        assert split_fixed["reused"] == 1
        assert split_fixed["details"]["mean-1"] == split["details"]["mean-1"]
        assert split_fixed["details"]["mean-2"] != split["details"]["mean-2"]
        path_view = send(
            process,
            33,
            batch_ref="replica-scope",
            since_token=split_fixed["snapshot_token"],
            snapshot_page={"md_source_path": str(trajectory)},
        )
        assert {row["task_id"] for row in path_view["rows"]} == {"frame-2", "mean-2"}
        restored = send(
            process,
            11,
            since_token=baseline,
            changes=[revision],
            detail_ids=["condition-a", "condition-b"],
        )
        assert restored["status"] == "ok" and restored["solver_invocations"] == 2, restored
        assert restored["reused"] == 1
        assert {row["task_id"] for row in restored["rows"]} == {"condition-a", "review-a"}
        old_layer = first["md_elapsed"]
        inspection["task"]["since_token"] = restored["snapshot_token"]
        layer.update(layer_nm=[0, 0.25], offset=0)
        updated_layer = call_mcp_tool(process, lifecycle, inspection, 12)["md_elapsed"]
        assert updated_layer["profile_sha256"] != old_layer["profile_sha256"]
        assert updated_layer["rows"][0] == old_layer["rows"][0]
        assert (
            updated_layer["paired_prediction"]["activities"]
            != old_layer["paired_prediction"]["activities"]
        )
        layer["offset"] = 1
        new_middle = call_mcp_tool(process, lifecycle, inspection, 16)["md_elapsed"]["rows"][0]
        assert new_middle["mean_volume_nm3"] == old_middle["mean_volume_nm3"]
        assert new_middle["C_mean_mol_L"] < old_middle["C_mean_mol_L"]
        assert new_middle["N_mean_mol_L"] == old_middle["N_mean_mol_L"]
        full = send(process, 13, items=[revision, b, dependent])
        assert restored["snapshot_token"] == full["snapshot_token"]
        query = skill_example(
            "chem-real-compute-orchestration", lifecycle, case="md-source-changes"
        )
        source_query = query["task"]
        source_query["since_token"] = restored["snapshot_token"]
        page = source_query["snapshot_page"]
        page.update(compare_to_token=token, md_source_path=str(trajectory))
        found = call_mcp_tool(process, lifecycle, query, 17)
        assert found["matching_row_count"] == 2 and found["solver_invocations"] == 0
        assert [row["task_id"] for row in found["rows"]] == ["condition-a"]
        page["cursor"] = found["next_cursor"]
        tail = call_mcp_tool(process, lifecycle, query, 18)
        assert [row["task_id"] for row in tail["rows"]] == ["review-a"]
        page["md_source_path"] = b["handoff"]["md_analysis"]["paths"][0]
        assert call_mcp_tool(process, lifecycle, query, 19)["caveats"] == [
            "snapshot_cursor_requires_original_tokens_and_view"
        ]
        page.pop("cursor")
        assert call_mcp_tool(process, lifecycle, query, 20)["matching_row_count"] == 0
        page["md_source_path"] = str(trajectory)
        withdrawn = send(
            process,
            21,
            since_token=restored["snapshot_token"],
            changes=[],
            removed_ids=["condition-a"],
        )
        source_query["since_token"] = withdrawn["snapshot_token"]
        page["compare_to_token"] = restored["snapshot_token"]
        impact = call_mcp_tool(process, lifecycle, query, 22)
        assert impact["removed_ids"] == ["condition-a"]
        assert impact["rows"][0]["task_id"] == "review-a"
        cost_report = call_mcp_tool(
            process,
            costs,
            dict(
                tasks=[
                    dict(system_id="condition-a", attempt=1, state="FAILED", mcp_s=2),
                    dict(system_id="condition-a", attempt=2, state="COLLECTED", mcp_s=3),
                    dict(system_id="condition-b", attempt=1, state="COLLECTED", mcp_s=9),
                ],
                efficiency={"focus_system_ids": [row["task_id"] for row in restored["rows"]]},
            ),
            14,
        )["efficiency"]["focused_attempts"]
        assert cost_report["condition-a"]["costs"]["mcp_s"]["sum"] == 5
        assert cost_report["review-a"]["cost_status"] == "missing_receipts"
        assert cost_report["review-a"]["costs"]["mcp_s"]["sum"] is None
        assert "condition-b" not in cost_report


def test_grouped_irregular_replicas_propagate_correlated_outputs(tmp_path, monkeypatch):
    from test_md_profile_handoff import coupled

    mdtraj = pytest.importorskip("mdtraj")
    dim = (
        ([0, 1, 3, 4, 6, 8], [0, 1, 1, 0, 1, 1], [1, 1, 1, 1, 1, 1]),
        ([0, 2, 4, 6, 7, 9], [1, 0, 1, 1, 0, 1], [1, 1, 0, 1, 1, 1]),
        ([0, 1, 2, 4, 5, 7], [1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 1, 1]),
        ([0, 2, 3, 5, 6, 7], [0, 1, 0, 1, 1, 0], [1, 0, 1, 1, 0, 1]),
    )
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        call = "chem_compute_campaign_plan_followups"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                server="chem-compute",
                tool=call,
                detail="full",
            ),
            2,
        )["tools"][0]["inputSchema"]
        profile = _md_receipt(process, tmp_path, irregular=True)
        charge_mapping = dict(charges_e=[0, 1, -1], source_ref="signed test charges")
        specs = []
        for seed, (times, carbon, nitrogen) in enumerate(dim, 1):
            file = tmp_path / f"run-{seed}.xtc"
            coordinates = np.zeros((len(times), 3, 3), np.float32)
            coordinates[:, 1, 2] = np.where(carbon, 0.1, 0.4)
            coordinates[:, 2, 2] = np.where(nitrogen, 0.1, 0.4)
            with mdtraj.open(str(file), "w") as stream:
                stream.write(
                    coordinates,
                    time=np.asarray(times, np.float32),
                    step=np.arange(6, dtype=np.int32),
                    box=np.repeat(
                        ((6 if seed == 4 else 5) * np.eye(3, dtype=np.float32))[None], 6, axis=0
                    ),
                )
            specs.append(dict(seed=seed, paths=[str(file)]))
        named = dict(server="md-analysis", tool="md_analysis_interface")
        result = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(
                named,
                arguments=dict(
                    **specs[0],
                    replicas=specs[1:],
                    topology=profile["topology"],
                    discard_ps=0,
                    stride=1,
                    block_frames=2,
                    extract=list(range(6)),
                    surface=[0],
                    carbon=[1],
                    nitrogen=[2],
                    edges_nm=[0.0, 0.25, 0.5],
                    joint_blocks=True,
                    sampling_tick_ps=1.0,
                    max_interval_ps=2.0,
                    charge_profile=charge_mapping,
                    molecules=[dict(bonds=[[1, 2]], masses_da=[12, 14])],
                ),
            ),
            5,
        )
        assert result["status"] == "ok", result
        profile.update(
            result=result["result"],
            paths=specs[0]["paths"],
            replica_paths=[spec["paths"] for spec in specs],
            charge_mapping=charge_mapping,
        )
        network = coupled(profile)
        cfg = network["local_activity"]
        cfg.pop("independent_blocks_ref")
        cfg.update(
            weighting="elapsed_time",
            replica_groups=[[1, 2], [3], [4]],
            independent_groups_ref="independent synthetic groups",
        )
        task_request = skill_example(
            "chem-real-compute-orchestration", call, case="paired-activity-scenarios"
        )
        example = task_request["task"]["handoff"]
        cfg.update(example["local_activity"])
        task_request["task"]["handoff"] = network | {"model": example["model"]}
        reply = call_mcp_tool(process, call, task_request, 6)
        assert reply["status"] == "ok", reply
        prediction = reply["required_followups"][0]
        pairs = np.asarray([[5 / 8, 1], [5 / 9, 7 / 9], [4 / 7, 5 / 7], [3 / 7, 5 / 7]])
        grouped = np.vstack((pairs[:2].mean(0), pairs[2:]))
        group_mean = grouped.mean(0)
        concentrations = grouped / np.array([6.25, 6.25, 9.0])[:, None]
        mean_concentrations = concentrations.mean(0)
        expected_joint = ((5 / 8 + 3 / 9) / 2 + 3 / 7 + 1 / 7) / 3
        assert prediction["joint_exposure_observation"]["occupied_fraction"] == pytest.approx(
            expected_joint
        )
        paired_occupation = np.array([(5 / 8 + 3 / 9) / 2, 3 / 7, 1 / 7])
        conditional_density = np.dot(paired_occupation, 1 / np.array([6.25, 6.25, 9]))
        conditional_density /= paired_occupation.sum() * 0.602214076
        assert prediction["joint_exposure_observation"]["conditional_concentration_mol_L"] == (
            pytest.approx(dict(C=conditional_density, N=conditional_density))
        )
        assert prediction["selectivity"]["COout"] == pytest.approx(
            mean_concentrations[0] / mean_concentrations.sum(), rel=1e-8
        )
        error = prediction["uncertainty"]
        assert error["status"] == "paired_delete_one_group"
        removed = concentrations.sum(0) - concentrations
        leave_one = removed[:, 0] / removed.sum(1)
        variance = 2 * leave_one.var()
        assert error["selectivity_covariance"] == pytest.approx(
            np.array([[variance, -variance], [-variance, variance]])
        )
        assert error["production_covariance_per_site_s_squared"][0][0] == pytest.approx(
            error["production_sem"]["COout"] ** 2
        )
        fields = error["paired_observations"]["covariance_fields"]
        c = fields.index("activity:" + cfg["markers"]["C"])
        n = fields.index("activity:" + cfg["markers"]["N"])
        flux = fields.index("step_net_flux_per_site_s:tsC")
        charge = fields.index("charge_density_e_nm3")
        assert error["paired_observations"]["covariance"][c][n] == pytest.approx(
            np.cov(concentrations.T)[0, 1] / (3 * 0.602214076**2)
        )
        assert error["paired_observations"]["covariance"][flux][flux] > 0
        charge_per_group = concentrations[:, 0] - concentrations[:, 1]
        assert error["paired_observations"]["covariance"][charge][c] == pytest.approx(
            np.cov(charge_per_group, concentrations[:, 0])[0, 1] / (3 * 0.602214076)
        )
        scenarios = prediction["activity_scenarios"]
        carbon = scenarios["predictions"]["carbon"]
        offset = scenarios["covariance_fields"]
        product = carbon["selectivity"]["COout"]
        cmean, nmean = mean_concentrations
        assert product == pytest.approx(2 * cmean / (2 * cmean + nmean), rel=1e-8)
        left = offset.index(["carbon", "selectivity", "COout"])
        right = offset.index(["nitrogen", "selectivity", "COout"])
        paired_selectivity = np.column_stack(
            (
                2 * removed[:, 0] / (2 * removed[:, 0] + removed[:, 1]),
                removed[:, 0] / (removed[:, 0] + 2 * removed[:, 1]),
            )
        )
        assert scenarios["covariance"][left][right] == pytest.approx(
            2 * np.cov(paired_selectivity.T, ddof=0)[0, 1]
        )
        paired = error["paired_observations"]
        np.testing.assert_allclose(paired["means"][:2], group_mean)
        assert paired["means"][2:] == pytest.approx(
            [(6.25 * 2 + 9) / 3, expected_joint, *group_mean, charge_per_group.mean()]
        )
        covariance = np.asarray(paired["covariance"])
        assert covariance[0, 1] == pytest.approx(np.cov(grouped.T)[0, 1] / 3)
        assert covariance[2, 2] == pytest.approx(np.var([6.25, 6.25, 9], ddof=1) / 3)
        np.testing.assert_allclose(covariance[-2:, -2:], error["selectivity_covariance"])
        cfg.pop("independent_groups_ref")
        no_evidence = call_mcp_tool(process, call, task_request, 7)["required_followups"][0]
        assert no_evidence["uncertainty"]["status"] == "insufficient_evidence"
        assert no_evidence["activity_scenarios"]["covariance"] is None
        scenario = cfg["activity_scenarios"]["carbon"]["C"]
        original = scenario["range_mol_L"]
        scenario["range_mol_L"] = [0, 0.001]
        rejection = call_mcp_tool(process, call, task_request, 18)
        assert rejection["caveats"] == ["outside_activity_coefficient_range:C"]
        scenario["range_mol_L"] = original
        assert call_mcp_tool(process, call, task_request, 19)["status"] == "ok"
        assert no_evidence["uncertainty"]["paired_observations"]["covariance"] is None
        assert "selectivity_covariance" not in no_evidence["uncertainty"]
        aligned_example = skill_example("chem-reaction-kinetics", call, case="common-md-support")
        cfg.update(
            aligned_example["task"]["handoff"]["local_activity"],
            independent_groups_ref="independent synthetic groups",
        )
        aligned = call_mcp_tool(process, call, task_request, 23)["required_followups"][0]
        # Independently sum the occupied half-open intervals on [1.5, 6.5] ps.
        counts = np.array([[3, 4], [2, 4], [2.5, 3.5]]) / 5
        mapped = counts / np.array([6.25, 6.25, 9])[:, None] / 0.602214076
        error = aligned["uncertainty"]
        assert error["status"] == "paired_delete_one_group"
        np.testing.assert_allclose(error["mean_covariance_mol2_L2"], np.cov(mapped.T) / 3)
        dropped = mapped.sum(0) - mapped
        fractions = dropped[:, 0] / dropped.sum(1)
        assert error["selectivity_covariance"][0][0] == pytest.approx(2 * fractions.var())
        open_args = kinetics_case("finite-film-scheduled-refill")
        open_scope = {k: v for k, v in open_args.items() if k not in {"since_token", "snapshot_page"}}
        open_network = _two_film_pools(deepcopy(network))
        open_cfg = open_args["snapshot_page"]["inspect"]["finite_film"]
        del open_cfg["refill_protocols"], open_cfg["stop_time_s"]
        open_snapshot = call_mcp_tool(
            process, call, {"task": open_scope | {"items": [task("mean", open_network)]}}, 28
        )
        assert open_snapshot["status"] == "ok", open_snapshot
        open_args["since_token"] = open_snapshot["snapshot_token"]
        opened = call_mcp_tool(process, call, {"task": open_args}, 29)
        assert opened["status"] == "ok", opened
        feed = opened["finite_film"]["bulk_feed_evidence"]
        assert feed["status"] == "paired_activity_covariance_transformed_to_feed_intensity"
        assert feed["reservoir_order"] == ["CO", "NH3"]
        feed_samples = mapped * [0.4, 0.5]
        assert list(feed["feed_intensity_particles_per_s"].values()) == pytest.approx(
            feed_samples.mean(0)
        )
        assert np.asarray(feed["covariance_particles2_per_s2"]) == pytest.approx(
            np.cov(feed_samples.T) / 3
        )
        open_network["local_activity"].pop("independent_groups_ref")
        unpaired_snapshot = call_mcp_tool(process, call, {"task": open_scope | {
            "since_token": open_args["since_token"], "changes": [task("mean", open_network)],
        }}, 30)
        open_args["since_token"] = unpaired_snapshot["snapshot_token"]
        unpaired = call_mcp_tool(process, call, {"task": open_args}, 31)
        assert unpaired["status"] == "ok", unpaired
        unresolved = unpaired["finite_film"]["bulk_feed_evidence"]
        assert unresolved["status"] == "missing_paired_bulk_activity_covariance"
        assert unresolved["covariance_particles2_per_s2"] is None

        finite = _reduced_film_fixture(deepcopy(network))
        finite["local_activity"]["retain_paired_replays"] = True
        finite_args = kinetics_case("finite-film-reference")
        finite_read = finite_args["snapshot_page"]["inspect"]["finite_film"]
        finite_read["require_paired_bulk_activity"] = True
        scope = {k: v for k, v in finite_args.items() if k not in {"since_token", "snapshot_page"}}
        batch = call_mcp_tool(
            process, call, {"task": scope | dict(items=[task("mean", finite)])}, 25
        )
        assert batch["status"] == "ok", batch
        finite_args["since_token"] = batch["snapshot_token"]
        with _bridge_process() as reader:
            finite_result = call_mcp_tool(reader, call, {"task": finite_args}, 26)
            assert finite_result["status"] == "ok", finite_result.get("caveats")
            envelope = finite_result["finite_film"]["omitted_exchange_evidence"]
            from math import expm1

            expected_bounds = [
                -expm1(-1e-6 * (2 * activity + 2) * finite["time_s"])
                for activity in dropped[:, 0] / 2
            ]
            assert envelope["paired_activity_envelope"] == pytest.approx(
                [min(expected_bounds), max(expected_bounds)]
            )
            assert envelope["checked_upper_bound"] == pytest.approx(max(expected_bounds))
            assert envelope["omitted_seeds"] == [[1, 2], [3], [4]]
            finite_read["max_omitted_exchange_probability"] = (
                envelope["checked_upper_bound"] + envelope["point_upper_bound"]
            ) / 2
            rejected = call_mcp_tool(reader, call, {"task": finite_args}, 27)
            assert rejected["caveats"] == [
                "finite_film_bulk_exchange_probability_exceeds_tolerance"
            ]
        cfg["replica_groups"] = [[1, 2], [2], [4]]
        assert call_mcp_tool(process, call, task_request, 8)["caveats"] == [
            "replica_groups_must_partition_seeds"
        ]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_energy_parents_withhold_conflicting_evidence(multi, tmp_path, monkeypatch):
    from _mcp_router_helpers import load_mcp_module
    from test_campaign_molecular_kinetics import model
    from test_campaign_periodic_handoff import rendered

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    select = request(multi)
    vasp = rendered(select)
    select["vasp_result"] = assessment(vasp)
    md = task("frame", select, "md_interface")
    reference = task(
        "reference",
        dict(
            energy_kind="e_0_energy",
            energy_unit="eV",
            energy_ev=-11.0,
            artifact_sha256="d" * 64,
            method_profile="test",
            method_version="1",
            system_ref="paired system",
        ),
        "periodic_review",
    )
    network = linked(multi, vasp)
    del network["md_analysis"]
    bound = network["periodic_state"]
    for key in ("selection", "assessment", "reference_evidence", "reference_static_ev"):
        del bound[key]
    bound["system_ref"] = "paired system"
    molecule = model()
    for row in molecule["molecular"]["conformers"]:
        row["standard_shift_hartree"] = 0.0
    molecule["molecular"]["conditions"].update(target="1M", reference="1M")
    molecular = task("molecular", molecule)
    # The kinetic identifier matches the molecular receipt; the chemical identity is independent.
    network["species"]["A"] = network["species"].pop("Cout")
    network["steps"][2]["products"] = {"A": 1, "*": 1}
    network["local_activity"]["products"][0] = "A"
    del network["species"]["A"]["g_ev"]
    network["molecular_thermal"] = dict(
        species="A",
        sha256="0" * 64,
        method_profile="test",
        formula="C",
        alignment_ref="fixture",
        aligned_electronic_ev=0.0,
    )
    child = task(
        "mean",
        network,
        depends_on=["frame", "reference", "molecular"],
        md_from_task_id="frame",
        molecular_from_task_id="molecular",
        reference_from_task_id="reference",
    )
    call = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    cfg = dict(
        task_family="bridge_batch",
        batch_ref="energy",
        source_ref="fixtures",
        project_id="fixture",
        changes_only=True,
        detail_ids=["mean"],
    )

    def evaluate(**options):
        return call(dict(task=cfg | options))

    first = evaluate(items=[child, reference, molecular, md])
    assert first["status"] == "ok", first["details"]["mean"].get("caveats")
    out = first["details"]["mean"]["required_followups"][0]
    assert out["molecular_thermal"]["sha256"] == "0" * 64
    assert out["periodic_state"]["free_energy"]["rows"][0]["delta_static_ev"] == 0
    warm = evaluate(since_token=first["snapshot_token"], changes=[])
    assert warm["details"] == first["details"]
    changed = deepcopy(reference)
    changed["handoff"].update(original_species_metric_eligible=False, retain_original_label=False)
    observed = evaluate(since_token=warm["snapshot_token"], changes=[changed])
    assert observed["details"]["mean"]["caveats"] == ["periodic_reference_species_changed_or_unverified"]
    wrong = deepcopy(reference)
    wrong["handoff"]["system_ref"] = "different"
    blocked = evaluate(since_token=warm["snapshot_token"], changes=[wrong])
    assert blocked["details"]["mean"]["caveats"] == [
        "periodic_reference_dependency_system_or_method_mismatch"
    ]
    repaired = evaluate(since_token=blocked["snapshot_token"], changes=[reference])
    assert repaired["details"] == first["details"]
    wrong = deepcopy(child)
    wrong["handoff"]["periodic_state"]["reference_applied_corrections"] = ["vibration"]
    blocked = evaluate(since_token=repaired["snapshot_token"], changes=[wrong])
    assert blocked["details"]["mean"]["caveats"] == [
        "periodic_reference_requires_uncorrected_electronic_energy"
    ]


def test_mlp_replica_lineage_from_source_mcp(tmp_path, monkeypatch):
    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    call = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=call, detail="full"),
            2,
        )["tools"][0]["inputSchema"]
        md = _md_receipt(process, tmp_path, aimd=True, mlp=True)
        other = tmp_path / "other.extxyz"
        xyz = np.array([row["xyz_nm"] for row in md["result"]["snapshots"]])
        xyz[:, 1, 2] = 0.4
        page = _mlp_geometry_page(process, tmp_path, xyz, trajectory_id="second-md")
        other.write_bytes(page["value"]["extxyz"].encode())
        producer = dict(server="md-analysis", tool="md_analysis_interface")
        result = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            dict(
                producer,
                arguments=dict(
                    paths=md["paths"],
                    topology=md["topology"],
                    seed=1,
                    replicas=[dict(seed=2, paths=[str(other)])],
                    discard_ps=0,
                    stride=1,
                    block_frames=2,
                    extract=list(range(6)),
                    surface=md["surface"],
                    carbon=md["carbon"],
                    nitrogen=md["nitrogen"],
                    edges_nm=md["result"]["edges_nm"],
                    joint_blocks=True,
                    aimd=md["result"]["declared_time_grid"],
                ),
            ),
            80,
        )
        assert result["status"] == "ok", result["error"]
        pages = [
            dict(seed=2, trajectory=page),
            dict(seed=1, trajectory=md["mlp_trajectory"]),
        ]
        md.update(
            result=result["result"],
            replica_paths=[md["paths"], [str(other)]],
            mlp_trajectory={"replicas": pages},
        )
        case = coupled(md)
        first = call_mcp_tool(process, call, dict(task=task("ensemble", case)), 81)
        assert first["status"] == "ok", first["caveats"]
        prediction = first["required_followups"][0]
        lineage = prediction["md_source"]["mlp_trajectory"]["replicas"]
        assert [(row["seed"], row["trajectory_id"]) for row in lineage] == [
            (1, "controlled-md"),
            (2, "second-md"),
        ]
        assert prediction["joint_exposure_observation"]["occupied_fraction"] == pytest.approx(1 / 3)
        pages[0]["seed"] = 1
        blocked = call_mcp_tool(process, call, dict(task=task("ensemble", case)), 82)
        assert blocked["caveats"] == ["MLP_trajectory_sources_must_match_replica_seeds"]
        pages[0]["seed"] = 2
        assert call_mcp_tool(process, call, dict(task=task("ensemble", case)), 83) == first
    finally:
        process.terminate()
        process.communicate(timeout=10)


@pytest.mark.parametrize("mode", ["xtc", "aimd", "mlp", "mlp_segments", "double_irregular"])
def test_source_joint_MD_to_mean_field_and_spatial(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    call = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                server="chem-compute",
                tool=call,
            ),
            2,
        )["tools"]
        double = mode == "double_irregular"
        md = _md_receipt(
            process,
            tmp_path,
            mode in {"aimd", "mlp", "mlp_segments"},
            irregular=double,
            double=double,
            two_surface_sites=mode == "xtc",
            mlp=mode in {"mlp", "mlp_segments"},
            mlp_segments=mode == "mlp_segments",
        )
        parent = task("frame", request(md), "md_interface")
        view = call_mcp_tool(process, call, dict(task=parent), 5)
        assert view["status"] == "ok", view["caveats"]
        vasp = view["required_followups"][0]["vasp"]
        parent["handoff"]["vasp_result"] = assessment(vasp)
        net = linked(md, vasp)
        if double:
            net["local_activity"]["weighting"] = "elapsed_time"
        molecule = _rotor_molecular_parent(net)
        report = neb_receipt()
        net["species"]["C_bridge*"] = dict(net["species"]["C*"], g_ev=0.21)
        net["initial"]["C_bridge*"] = 0.0
        hop = dict(
            net["steps"][0],
            ts="C_hop",
            connectivity_evidence=report["qualification_id"],
            reactants={"C*": 1},
            products={"C_bridge*": 1},
            neb=dict(
                report=report,
                method_version="1",
                reference_state="solution-1M",
                tolerance_ev=1e-5,
                initial="C*",
                final="C_bridge*",
            ),
        )
        del hop["forward_barrier_ev"]
        net["steps"].append(hop)
        net["sample_times_s"] = [2.0]
        del net["md_analysis"]
        del net["periodic_state"]["selection"], net["periodic_state"]["assessment"]
        mean = task(
            "mean",
            net,
            depends_on=["frame", "molecule"],
            md_from_task_id="frame",
            molecular_from_task_id="molecule",
        )
        spatial = _spatial_task("mean", vasp["frame_ref"])
        system_ref = "controlled-Pt-interface"
        for member in (spatial, mean, parent, molecule):
            member["system_ref"] = system_ref
        options = dict(
            task_family="bridge_batch",
            items=[spatial, mean, parent, molecule],
            detail_ids=["mean", "spatial"],
            system_ref=system_ref,
        )
        result = call_mcp_tool(process, call, dict(task=options), 6)
        assert result["status"] == "ok", result["details"]["spatial"].get("caveats")
        compared = result["details"]["spatial"]["required_followups"][0]["mean_field_comparison"]
        assert compared["window_s"] == [2.0, 20.0]
        assert set(compared["kmc_flux_per_site_s"]) == {"Cout", "Nout"}
        assert compared["difference_uncertainty"]["status"] == "joint_covariance_unavailable"
        if mode in {"mlp", "mlp_segments"}:
            identity = compared["mlp_trajectory"]
            assert identity["trajectory_id"] == "controlled-md"
            assert (
                identity["sampled_frames"] == (132 if mode == "mlp_segments" else 6)
                and identity["evidence_kind"] == "unlabeled_geometry"
            )
            if mode == "mlp_segments":
                assert [segment["offset"] for segment in identity["segments"]] == [0, 129]
                assert [segment["page_count"] for segment in identity["segments"]] == [2, 1]
                left, right = (segment["dynamics_run"] for segment in identity["segments"])
                assert left["run_sha256"] == right["run_sha256"]
                assert left["end_step"] == right["start_step"] == 266
            else:
                assert identity["source_receipt"] == md["mlp_trajectory"]["receipt"]
            changed = deepcopy(options)
            parent_page = changed["items"][2]["handoff"]["md_analysis"]["mlp_trajectory"]
            if mode == "mlp_segments":
                parent_page["segments"][0]["pages"].reverse()
            else:
                parent_page["value"]["extxyz"] += "\n"
            blocked = call_mcp_tool(process, call, dict(task=changed), 77)
            assert blocked["details"]["mean"]["caveats"] == [
                "dependency_failed_or_missing:['frame']"
            ]
            expected_reason = (
                "MLP_requires_complete_trajectory_page_and_receipt_identity"
                if mode == "mlp_segments"
                else "MLP_trajectory_page_digest_mismatch"
            )
            assert (
                next(row["reason"] for row in blocked["rows"] if row["task_id"] == "frame")
                == expected_reason
            )
            if mode == "mlp_segments":
                parent_page["segments"][0]["pages"].reverse()
                first, second = parent_page["segments"]
                summary = second["summary"]
                second["summary"] = first["summary"]
                mismatched = call_mcp_tool(process, call, dict(task=changed), 80)
                assert (
                    next(row["reason"] for row in mismatched["rows"] if row["task_id"] == "frame")
                    == "MLP_segment_requires_matching_summary_receipt"
                )
                second["summary"] = summary
                run = summary["value"]["run_sha256"]
                summary["value"]["run_sha256"] = "0" * 64
                mismatched = call_mcp_tool(process, call, dict(task=changed), 81)
                assert (
                    next(row["reason"] for row in mismatched["rows"] if row["task_id"] == "frame")
                    == "MLP_segment_run_or_checkpoint_boundary_mismatch"
                )
                summary["value"]["run_sha256"] = run
            else:
                parent_page["value"]["extxyz"] = md["mlp_trajectory"]["value"]["extxyz"]
                parent_page["value"]["next_offset"] = 6
                truncated = call_mcp_tool(process, call, dict(task=changed), 79)
                assert next(
                    row["reason"] for row in truncated["rows"] if row["task_id"] == "frame"
                ) == ("MLP_trajectory_segment_next_offset_mismatch")
                parent_page["value"]["next_offset"] = None
            assert (
                call_mcp_tool(process, call, dict(task=changed), 78)["details"] == result["details"]
            )
        if mode == "xtc":
            short = deepcopy(options)
            short_spatial, short_mean = short["items"][:2]
            short_mean["handoff"].update(time_s=2e-12, sample_times_s=[])
            short_spatial["handoff"]["document"].update(equilibration_s=0, end_time_s=2.5e-12)
            blocked = call_mcp_tool(process, call, dict(task=short), 70)
            assert blocked["details"]["mean"]["status"] == "ok"
            assert blocked["details"]["spatial"]["caveats"] == [
                "spatial_bridge_requires_matching_time_window"
            ]
            short_spatial["handoff"]["document"]["end_time_s"] = 2e-12
            recovered = call_mcp_tool(process, call, dict(task=short), 71)
            assert recovered["status"] == "ok", recovered["details"]["spatial"]
        expected_occupied = (5 / 8 + 3 / 9) / 2 if double else 2 / 3
        assert compared["joint_exposure"]["occupied_fraction"] == pytest.approx(expected_occupied)
        joint_error = compared["joint_exposure"]["uncertainty"]
        window_error = compared["mean_field_sampling_uncertainty"]
        if double:
            assert joint_error["status"] == "insufficient_evidence"
            assert window_error is None
            assert all(
                replica["elapsed_evidence"]["charge"]["status"] == "recomputed"
                for replica in compared["joint_exposure"]["replicas"]
            )
        else:
            assert joint_error["status"] == "paired_delete_one_block"
            block_occupations = np.tile([0.5, 0.5, 1.0], 22 if mode == "mlp_segments" else 1)
            assert joint_error["occupied_fraction_sem"] == pytest.approx(
                np.std(block_occupations, ddof=1) / np.sqrt(len(block_occupations))
            )
            assert joint_error["covariance_mol_L2"] == pytest.approx(0.0, abs=1e-12)
            assert window_error["start_s"] == 2.0 and window_error["end_s"] == 20.0
            assert window_error["production_sem"]["Cout"] > 0.0
        assert compared["neb_qualifications"] == {"C_hop": report["qualification_id"]}
        solved = result["details"]["mean"]["required_followups"][0]
        assert solved["molecular_thermal"]["components_ev"]["rotor"] != 0.0
        assert solved["molecular_thermal"]["molecular_formula_verified"]
        # The stationary correction includes the rotor replacement once.
        from scipy.constants import elementary_charge, physical_constants

        hartree_ev = physical_constants["Hartree energy"][0] / elementary_charge
        conformer = molecule["handoff"]["molecular"]["conformers"][0]
        expected_correction = (
            conformer["g_hartree"] - conformer["electronic_hartree"]
        ) * hartree_ev
        assert solved["molecular_thermal"]["correction_ev"] == pytest.approx(expected_correction)
        thermal = solved["molecular_thermal"]
        assert thermal["conditions"]["environment"] == "gas"
        assert thermal["standard_entropy_ev_per_k"] > 0
        assert thermal["standard_enthalpy_ev"] - 300 * thermal[
            "standard_entropy_ev_per_k"
        ] == pytest.approx(thermal["standard_gibbs_ev"])
        assert thermal["thermal_sources"][0]["sha256"] == conformer["sha256"]
        corrected = solved["periodic_state"]["free_energy"]["rows"][0]
        assert corrected["delta_static_ev"] == pytest.approx(0)
        assert corrected["delta_frequency_ev"] == pytest.approx(0.01)
        mapped_rate = next(row for row in solved["rates"] if row["ts"] == "C_hop")
        assert mapped_rate["neb_evidence"]["qualification_id"] == report["qualification_id"]
        by_rule = {
            row["rule_id"]: row
            for row in result["details"]["spatial"]["required_followups"][0]["rates"]
        }
        assert by_rule["C_hop"]["forward_s_inv"] == pytest.approx(mapped_rate["forward_s_inv"])
        if mode == "xtc":
            _check_calibrated_spatial_chain(process, call, options, solved)
            _check_film_spatial_chain(process, call, options, solved)
        start = next(row for row in solved["history"] if row["time_s"] == 2.0)
        rates = [
            (solved["yield_per_site"][name] - start["yield_per_site"][name]) / 18
            for name in ("Cout", "Nout")
        ]
        selection = compared["mean_field_window_selectivity"]
        assert selection["denominator_per_site_s"] == pytest.approx(sum(rates))
        assert selection["values"]["Cout"] == pytest.approx(rates[0] / sum(rates))
        if double:
            _check_elapsed_ensemble_and_aimd(process, call, options, md, vasp, tmp_path)
            assert compared["joint_exposure"]["conditional_concentration_mol_L"] == (
                pytest.approx(dict.fromkeys(("C", "N"), 1 / (6.25 * 0.602214076)))
            )
            assert solved["uncertainty"]["paired_observations"]["covariance"] is None
            assert solved["md_source"]["joint_blocks"][0]["residence"][0]["right_censored"]
            precorrected = deepcopy(options)
            precorrected["items"][1]["handoff"]["molecular_thermal"]["applied_corrections"] = [
                "rotor"
            ]
            denied = call_mcp_tool(process, call, dict(task=precorrected), 51)
            assert denied["details"]["mean"]["caveats"] == [
                "molecular_reference_or_species_mismatch"
            ]
            assert denied["details"]["spatial"]["caveats"] == [
                "dependency_failed_or_missing:['mean']"
            ]
            misaligned = deepcopy(options)
            misaligned["items"][1]["handoff"]["periodic_state"]["state"]["temperature_k"] += 5.0
            denied = call_mcp_tool(process, call, dict(task=misaligned), 52)
            assert denied["details"]["mean"]["status"] == "BLOCK", denied["details"]["mean"]
            conflicting = deepcopy(options)
            conflicting_parent = conflicting["items"][3]["handoff"]
            h = conflicting_parent["enthalpy_evidence"][conformer["sha256"]]["0"]
            h["reference_state"] = "1atm"
            conflict = call_mcp_tool(process, call, dict(task=conflicting), 53)
            assert conflict["failed"] == 3
            assert any(
                row["reason"] == "enthalpy_source_temperature_or_standard_state_mismatch"
                for row in conflict["rows"]
                if row["task_id"] == "molecule"
            )
            environment = deepcopy(options)
            binding = environment["items"][1]["handoff"]["molecular_thermal"]
            binding["required_environment"] = "PCM(water)"
            denied = call_mcp_tool(process, call, dict(task=environment), 54)
            assert denied["details"]["mean"]["caveats"] == [
                "molecular_environment_missing_or_mismatched"
            ]
            assert denied["details"]["spatial"]["caveats"] == [
                "dependency_failed_or_missing:['mean']"
            ]
            binding["required_environment"] = "gas"
            recovered = call_mcp_tool(process, call, dict(task=environment), 55)
            assert recovered["status"] == "ok", recovered["rows"]
            assert recovered["details"]["mean"]["required_followups"][0] == solved
            assert denied["details"]["spatial"]["caveats"] == [
                "dependency_failed_or_missing:['mean']"
            ]
        missing = deepcopy(options)
        missing["items"][0]["spatial_from_task"]["site_particle_ids"]["L"] = 2
        blocked = call_mcp_tool(process, call, dict(task=missing), 7)
        assert blocked["details"]["spatial"]["caveats"] == [
            "spatial_site_particle_mapping_mismatch"
        ]
        changed_window = deepcopy(options)
        changed_window["items"][0]["handoff"]["document"]["equilibration_s"] = 3.0
        mismatch = call_mcp_tool(process, call, dict(task=changed_window), 8)
        assert mismatch["details"]["spatial"]["caveats"] == [
            "spatial_bridge_requires_MKM_sample_at_window_start"
        ]
        changed_window["items"][1]["handoff"]["sample_times_s"] = [3.0]
        matched = call_mcp_tool(process, call, dict(task=changed_window), 9)
        assert matched["status"] == "ok", matched["details"]["spatial"].get("caveats")

        durable = dict(
            options, batch_ref="spatial", project_id="fixture", source_ref="XTC", changes_only=True
        )
        short = deepcopy(spatial)
        short["handoff"]["options"]["event_budget"] = 1
        controls = (
            [dict(observation(f"resume-unrelated-{i}"), system_ref=system_ref) for i in range(1079)]
            if mode == "xtc"
            else []
        )
        durable.update(items=[short, mean, parent, molecule, *controls], summary_limit=8)
        paused = call_mcp_tool(process, call, dict(task=durable), 10)
        assert paused["pending"] == 1 and paused["failed"] == 0
        token = paused["snapshot_token"]
        del durable["items"]
        resumed = call_mcp_tool(
            process,
            call,
            dict(task=dict(durable, since_token=token, changes=[spatial], resume_ids=["spatial"])),
            11,
        )
        assert resumed["status"] == "ok", resumed["details"]["spatial"].get("caveats")
        assert resumed["reused"] >= len(controls)
        assert resumed["solver_invocations"] <= 3
        assert (
            resumed["details"]["spatial"]["required_followups"][0]["mean_field_comparison"]
            == compared
        )
        first = md["result"]["replicas"][0] if double else md["result"]
        first["joint_blocks"]["blocks"][0]["last_step"] += 1
        broken = call_mcp_tool(process, call, dict(task=options), 12)
        assert broken["failed"] == 3
    finally:
        process.terminate()
        process.communicate(timeout=10)


def _check_film_spatial_chain(process, call, options, fixed):
    film = deepcopy(options)
    spatial, mean = film["items"][:2]
    bound = mean["handoff"]
    bound["film_boundary"] = {
        "C": dict(
            initial_activity=0.0,
            exchange_s_inv=0.005,
            amount_per_site_per_activity=0.1,
            evidence="controlled finite inventory",
        )
    }
    initial = call_mcp_tool(process, call, dict(task=film), 101)
    assert initial["details"]["spatial"]["caveats"] == [
        "dynamic_interactions_or_film_require_explicit_downstream_rate_model"
    ]
    finite = initial["details"]["mean"]["required_followups"][0]
    layer = finite["film_boundary"]["C"]
    assert finite["yield_per_site"]["Cout"] < fixed["yield_per_site"]["Cout"]
    assert abs(layer["inventory_balance_error_per_site"]) < 1e-10
    settings = kinetics_case("film-activity-replay")["spatial_from_task"]
    replay = settings["film_replay"]
    surface = {name: row["g_ev"] for name, row in finite["species"].items() if row["sites"]}
    saddles = {
        row["ts"]: row["forward_barrier_ev"]
        + sum(n * finite["species"][name]["g_ev"] for name, n in row["reactants"].items())
        for row in finite["rates"]
    }
    step = finite["rates"][0]
    replay["potential_response"] = dict(
        model="linear_grand_free_energy_interpolation",
        potential_v=0.0,
        reference_potential_v=0.0,
        potential_scale="fixture",
        temperature_k=step["temperature_k"],
        reference_state=step["reference_state"],
        method_profile=step["method_profile"],
        points=[
            dict(potential_v=v, surface_ev=surface, transition_ev=saddles, evidence="control")
            for v in (0.0, 0.1)
        ],
    )
    spatial["spatial_from_task"].update(settings)
    spatial["handoff"]["options"].update(
        diagnostics=dict(
            competition=dict(
                channels={
                    "carbon": dict(rule_id="tsC", direction="forward"),
                    "nitrogen": dict(rule_id="tsN", direction="forward"),
                }
            )
        )
    )
    replay["stage_end_times_s"][0] = 3.0
    blocked = call_mcp_tool(process, call, dict(task=film), 102)
    assert blocked["details"]["spatial"]["caveats"] == [
        "spatial_film_replay_requires_recorded_stage_boundaries"
    ]
    replay["stage_end_times_s"][0] = 2.0
    replay["max_sampled_activity_error"] = 1e-12
    blocked = call_mcp_tool(process, call, dict(task=film), 103)
    assert blocked["details"]["spatial"]["caveats"] == [
        "spatial_film_replay_sampled_activity_error_exceeded"
    ]
    replay["max_sampled_activity_error"] = 0.1
    replay["require_inventory_feedback"] = True
    blocked = call_mcp_tool(process, call, dict(task=film), 105)
    assert blocked["details"]["mean"]["status"] == "ok"
    assert blocked["details"]["spatial"]["status"] == "BLOCK"
    assert blocked["details"]["spatial"]["required_followups"] == []
    assert blocked["details"]["spatial"]["caveats"] == [
        "spatial_film_inventory_feedback_blocked_requires_event_coupled_solver"
    ]
    replay["require_inventory_feedback"] = False
    passed = call_mcp_tool(process, call, dict(task=film), 104)
    assert passed["status"] == "ok", passed["details"]["spatial"]["caveats"]
    result = passed["details"]["spatial"]["required_followups"][0]
    comparison = result["mean_field_comparison"]
    assert comparison["film_replay"]["coupled_to_spatial_events"] is False
    assert comparison["film_replay"]["approximation"]["spatial_feedback_error_bound"] is None
    assert comparison["film_replay"]["spatial_inventory"] == dict(
        status="unknown",
        reason="spatial_events_do_not_update_prescribed_film",
        amount_per_site=None,
        balance_error_per_site=None,
    )
    audit = kinetics_case("spatial-inventory-audit")
    audit["snapshot_page"]["inventory_audit"] = comparison["film_replay"]
    unknown = call_mcp_tool(process, call, dict(task=audit), 106)
    assert unknown == dict(
        status="unknown",
        reason="prescribed_activity_contains_no_event_inventory",
        can_promote_to_success=False,
    )
    assert comparison["film_replay"]["stage_start_activity"] == [
        {"C": 0.0},
        finite["history"][0]["film_activities"],
    ]
    first, later = result["potential_protocol"]["stages"]
    for stage, activity in ((first, 0), (later, finite["history"][0]["film_activities"]["C"])):
        adsorption = next(row for row in stage["rates"] if row["rule_id"] == "tsC")
        source = next(row for row in finite["rates"] if row["ts"] == "tsC")
        assert adsorption["forward_s_inv"] == pytest.approx(source["forward_s_inv"] * activity)
        assert adsorption["reverse_s_inv"] == pytest.approx(source["reverse_s_inv"])
    assert set(row["id"] for row in comparison["kmc_competition"]["channels"]) == {
        "carbon",
        "nitrogen",
    }
    flux = {name: row["mean"] for name, row in comparison["kmc_flux_per_site_s"].items()}
    total_flux = sum(flux.values())
    assert total_flux > 0 and min(flux.values()) >= 0
    selection = comparison["kmc_window_selectivity"]
    assert selection["denominator_per_site_s"] == pytest.approx(total_flux)
    assert selection["values"] == pytest.approx(
        {name: value / total_flux for name, value in flux.items()}
    )
    assert comparison["difference_uncertainty"]["status"] == "joint_covariance_unavailable"
    assert (
        comparison["mean_field_window_selectivity"]["values"]["Cout"]
        < (fixed["selectivity"]["Cout"])
    )


def _check_elapsed_ensemble_and_aimd(process, call, options, md, vasp, workdir):
    double = md["result"]["joint_elapsed"]["joint_occupied_time_fraction"]
    assert double["mean"][0] == pytest.approx((5 / 8 + 3 / 9) / 2)
    assert double["replica_sem"][0] == pytest.approx((5 / 8 - 3 / 9) / 2)
    for mode, reason in (
        ("sem", "inconsistent_elapsed_replica_statistics"),
        ("occupancy", "inconsistent_joint_elapsed_replica_statistics"),
        ("censor", "joint_residence_censoring_mismatch"),
        ("missing", "joint_block_context_mismatch"),
        ("charge-sign", "elapsed_charge_integration_mismatch"),
        ("charge-order", "elapsed_charge_coordinate_mismatch"),
        ("neutrality", "elapsed_charge_neutrality_mismatch"),
        ("covariance", "elapsed_joint_statistics_mismatch"),
        ("entry", "elapsed_block_recomputation_mismatch:joint_residence_censored_entries"),
        ("window", "elapsed_block_window_mismatch"),
        ("volume", "elapsed_block_recomputation_mismatch:mean_volume_nm3"),
        ("label", "elapsed_charge_source_edges_or_normal_mismatch"),
    ):
        damaged = deepcopy(options)
        profile = damaged["items"][2]["handoff"]["md_analysis"]["result"]
        if mode == "sem":
            profile["ensemble"]["C"]["time_replica_sem_mol_L"][0] += 0.1
        elif mode == "occupancy":
            profile["joint_elapsed"]["joint_occupied_time_fraction"]["mean"][0] += 0.1
        elif mode == "censor":
            layer = profile["replicas"][0]["joint_blocks"]["elapsed"]["joint_residence"][0]
            layer["right_censored"] = not layer["right_censored"]
        elif mode == "missing":
            profile["replicas"][1]["joint_blocks"]["blocks"].pop()
        elif mode == "charge-order":
            damaged["items"][2]["handoff"]["md_analysis"]["charge_mapping"]["charges_e"] = [
                0,
                -1,
                1,
            ]
        else:
            elapsed = profile["replicas"][1]["joint_blocks"]["elapsed"]
            block = elapsed["blocks"][0]
            if mode == "charge-sign":
                block["charge_density_e_nm3"][0] += 1
            elif mode == "neutrality":
                profile["replicas"][1]["charge_profile"]["cell_neutral"] = False
            elif mode == "covariance":
                elapsed["CN_covariance_mol_L2"][0] += 0.01
            elif mode == "entry":
                block["joint_residence_censored_entries"][0] += 1
            elif mode == "window":
                block["end_ps"] += 0.001
            elif mode == "volume":
                block["mean_volume_nm3"][0] *= 2
            elif mode == "label":
                elapsed["charge_source_ref"] = "wrong charge table"
        denied = call_mcp_tool(process, call, dict(task=damaged), 21)
        assert denied["failed"] == 3
        assert denied["rows"] and reason in next(
            row["reason"] for row in denied["rows"] if row["task_id"] == "frame"
        ), denied
    first = md["result"]["replicas"][0]["joint_blocks"]["elapsed"]["blocks"]
    assert [row["start_ps"] for row in first] == pytest.approx([0, 8 / 3, 16 / 3])
    # One complete joint episode enters at 1 ps and exits at 4 ps.
    assert [row["joint_residence_completed_entries"][0] for row in first] == [1, 0, 0]
    assert [row["joint_residence_completed_duration_ps"][0] for row in first] == [3, 0, 0]
    assert [row["joint_residence_censored_entries"][0] for row in first] == [0, 0, 1]
    assert first[0]["charge_density_e_nm3"][0] == pytest.approx(-1 / (6.25 * (8 / 3)))

    from test_md_profile_handoff import coupled

    partial = deepcopy(md)
    partial["result"]["replicas"][1]["snapshots"] = partial["result"]["replicas"][1]["snapshots"][
        :2
    ]
    partial_network = coupled(partial)
    partial_task = dict(task=task("partial-elapsed", partial_network))
    reviewed = call_mcp_tool(process, call, partial_task, 41)
    assert reviewed["status"] == "ok", reviewed
    prediction = reviewed["required_followups"][0]
    replica = prediction["md_source"]["joint_blocks"][1]
    assert replica["coordinates_verified"] is False
    assert (
        replica["elapsed"]["verification"]
        == replica["elapsed"]["charge"]["status"]
        == ("summary_consistent")
    )
    assert prediction["uncertainty"]["reason"] == "elapsed_coordinates_incomplete"
    assert prediction["joint_exposure_observation"]["uncertainty"]["reason"] == (
        "elapsed_coordinates_incomplete"
    )
    partial_network["local_activity"]["weighting"] = "elapsed_time"
    assert call_mcp_tool(process, call, partial_task, 42)["caveats"] == [
        "elapsed_joint_blocks_require_complete_coordinates"
    ]
    incomplete = deepcopy(md)
    incomplete["result"]["replicas"].pop()
    assert call_mcp_tool(
        process, call, dict(task=task("missing-replica", coupled(incomplete))), 43
    )["caveats"] == ["invalid_replica_result"]
    missing_charge = deepcopy(md)
    missing_charge.pop("charge_mapping")
    for run in missing_charge["result"]["replicas"]:
        run.pop("charge_profile")
        elapsed = run["joint_blocks"]["elapsed"]
        elapsed.pop("charge_source_ref")
        for block in elapsed["blocks"]:
            for key in (
                "charge_density_e_nm3",
                "cumulative_charge_e_nm2",
                "mean_charge_in_range_e",
            ):
                block.pop(key)
    fallback = coupled(missing_charge)
    fallback["local_activity"]["weighting"] = "elapsed_time"
    absent = call_mcp_tool(process, call, dict(task=task("missing-charge", fallback)), 44)
    assert absent["status"] == "ok", absent
    absent = absent["required_followups"][0]
    assert all(
        row["elapsed_evidence"]["charge"] == {"status": "missing"}
        for row in absent["joint_exposure_observation"]["replicas"]
    )

    aimd_task = task("aimd", request(md, "aimd"), "md_interface")
    rendered = call_mcp_tool(process, call, dict(task=aimd_task), 22)
    assert rendered["status"] == "ok", rendered
    aimd = rendered["required_followups"][0]["vasp"]
    assert aimd["frame_ref"] == vasp["frame_ref"]
    assert aimd["input_sha256"]["POSCAR"] == vasp["input_sha256"]["POSCAR"]
    contents = {
        row["relative_path"]: row["content"]
        for row in aimd["render"]["render_receipt"]["rendered_files"]
    }
    scratch = workdir / "aimd-observation"
    scratch.mkdir()
    (scratch / "INCAR").write_text(contents["INCAR"])
    (scratch / "OSZICAR").write_text("1 T= 300. E= -11.0\n2 T= 304. E= -10.9\n")
    header = contents["POSCAR"].splitlines()
    xyz = [" ".join(line.split()[:3]) for line in header[9 : 9 + len(aimd["particle_ids"])]]
    trajectory = [*header[:7], "Direct configuration= 1", *xyz, "Direct configuration= 2", *xyz]
    xdatcar = scratch / "XDATCAR"
    xdatcar.write_text("\n".join(trajectory) + "\n")
    target = dict(server="vasp", tool="vasp_parse_aimd")
    schemas = call_mcp_tool(process, "chem_compute_list_tools", dict(target, detail="full"), 23)
    assert schemas["tools"][0]["inputSchema"]
    parsed = call_mcp_tool(
        process, "chem_compute_call_tool", dict(target, arguments={"workdir": str(scratch)}), 24
    )["result"]
    assert parsed["status"] == "ok", parsed
    aimd_task["handoff"]["vasp_result"] = dict(
        parsed,
        input_sha256=aimd["input_sha256"],
        frame_ref=aimd["frame_ref"],
    )
    accepted = call_mcp_tool(process, call, dict(task=aimd_task), 25)
    aimd_observation = accepted["required_followups"][0]["vasp"]["observation"]
    assert aimd_observation["temperature_last_k"] == 304
    assert aimd_observation["trajectory_segment_parameters"] == dict(
        format="vasp_xdatcar",
        first_native_step=1,
        step_interval=1,
        timestep_fs=1,
        xdatcar_step_scale=1,
        expected_last_step=2,
    )
    aimd_task["handoff"]["vasp_result"]["trajectory_segment_parameters"]["step_interval"] = 2
    assert call_mcp_tool(process, call, dict(task=aimd_task), 26)["caveats"] == [
        "aimd_trajectory_segment_does_not_match_render"
    ]
    aimd_task["handoff"]["vasp_result"]["trajectory_segment_parameters"]["step_interval"] = 1
    aimd_task["handoff"]["vasp_result"]["frame_ref"] = "alien frame"
    assert call_mcp_tool(process, call, dict(task=aimd_task), 27)["status"] == "BLOCK"

    linked_batch = deepcopy(options)
    mean = next(row for row in linked_batch["items"] if row["task_id"] == "mean")
    mean["aimd_from_task_id"] = aimd_task["task_id"]
    mean["depends_on"].append(aimd_task["task_id"])
    aimd_task["system_ref"] = options["system_ref"]
    stable = observation("independent")
    stable["system_ref"] = options["system_ref"]
    linked_batch["items"].extend((aimd_task, stable))
    linked_batch.update(
        batch_ref="associated-aimd",
        project_id="fixture",
        source_ref="dual-XTC",
        changes_only=True,
    )
    blocked = call_mcp_tool(process, call, dict(task=linked_batch), 28)
    assert blocked["status"] == "partial" and blocked["failed"] == 3
    aimd_task["handoff"]["vasp_result"]["frame_ref"] = aimd["frame_ref"]
    linked_batch.pop("items")
    recovered = call_mcp_tool(
        process,
        call,
        dict(
            task=dict(
                linked_batch,
                since_token=blocked["snapshot_token"],
                changes=[aimd_task],
                retry_ids=["aimd"],
            )
        ),
        29,
    )
    assert recovered["status"] == "ok", recovered["rows"]
    assert {row["task_id"] for row in recovered["rows"]} == {"aimd", "mean", "spatial"}
    comparison = recovered["details"]["spatial"]["required_followups"][0]["mean_field_comparison"]
    assert comparison["aimd_evidence"]["observation"]["frame_ref"] == vasp["frame_ref"]
    warm = call_mcp_tool(
        process,
        call,
        dict(task=dict(linked_batch, since_token=recovered["snapshot_token"], changes=[])),
        32,
    )
    assert warm["details"] == recovered["details"] and warm["rows"] == []
    assert warm["solver_invocations"] == 2 and warm["reused"] == 4


def _rotor_molecular_parent(network):
    from chem_compute_core.molecular_thermochemistry import classical_rotor
    from scipy.constants import Avogadro, physical_constants
    from test_campaign_molecular_kinetics import model

    molecule = model()
    report = molecule["molecular"]
    molecule["initial"] = {"Cout": 1.0, "B": 0.0}
    report["conditions"].update(target="1M", reference="1M", rrho_confirmed=True)
    row = report["conformers"][0]
    row.update(
        species="Cout", frequencies_cm1=[100.0], scan_max_step_deg=15.0, scan_closure_kj_mol=0.0
    )
    rotor = dict(
        mode_index=0,
        frequency_cm1=100.0,
        stationary_sha256=row["sha256"],
        segment_index=0,
        temperature_k=300.0,
        scan_path="synthetic.csv",
        scan_sha256="e" * 64,
        method="HF",
        basis="fixture",
        environment="gas",
        moment_amu_angstrom2=12.0,
        symmetry_number=1,
        separate_conformer_wells=False,
    )
    flat_scan = np.column_stack((np.arange(0, 361, 15), np.zeros(25)))
    rotor.update(classical_rotor(flat_scan, 100.0, 300.0, rotor))
    row["integrated_rotor"] = rotor
    row["g_hartree"] += rotor["replacement_minus_rrho_hartree"]
    ensemble = report["ensembles"].pop("A")
    report["ensembles"]["Cout"] = dict(ensemble, g_hartree=row["g_hartree"])
    reaction = report["reactions"][0]
    reaction["reactants"] = {"Cout": 1}
    for key in ("forward_barrier_kj_mol", "delta_g_kj_mol"):
        reaction[key] -= rotor["replacement_minus_rrho_kj_mol"]
    report["conformers"][-1]["irc"]["atomnos"] = [6, 8, 1, 1, 1, 1]
    factor = physical_constants["Hartree energy"][0] * Avogadro / 1000
    molecule["enthalpy_evidence"] = {}
    molecule["gibbs_entropy_evidence"] = {}
    for conformer in report["conformers"]:
        digest = conformer["sha256"]
        record = dict(temperature_k=300, reference_state="1M", source_sha256=digest)
        g = conformer["g_hartree"] * factor
        molecule["enthalpy_evidence"][digest] = {
            "0": dict(
                record,
                kind="standard_enthalpy",
                unit="kJ/mol",
                value=g + 5,
                evidence_ref="independent fixture enthalpy",
            )
        }
        molecule["gibbs_entropy_evidence"][digest] = {
            "0": {
                "gibbs": dict(
                    record,
                    kind="standard_gibbs",
                    unit="kJ/mol",
                    value=g,
                    evidence_ref="independent fixture Gibbs",
                ),
                "entropy": dict(
                    record,
                    kind="standard_entropy",
                    unit="J/mol/K",
                    value=5000 / 300,
                    evidence_ref="independent fixture entropy",
                ),
            }
        }
    product = network["species"]["Cout"]
    for species, formula in (("H2", "H2"), ("O", "O")):
        network["species"][species] = dict(product, formula=formula, activity=1.0)
    product["formula"] = "CH4O"
    del product["g_ev"]
    network["steps"][2]["reactants"].update(H2=2, O=1)
    network["molecular_thermal"] = dict(
        species="Cout",
        sha256=row["sha256"],
        method_profile="test",
        formula="CH4O",
        alignment_ref="synthetic shared electronic zero",
        aligned_electronic_ev=0.0,
    )
    return task("molecule", molecule)


def _check_calibrated_spatial_chain(process, call, options, solved):
    from chem_compute_campaign.open_kinetics import resolved_open_network
    from scipy.linalg import expm

    baseline = resolved_open_network(solved)
    training = deepcopy(baseline)
    training["initial"].update({"*": 0.5, "C*": 0.5})
    names = list(baseline["initial"])
    matrix = np.zeros((len(names), len(names)))
    for step in solved["rates"]:
        for source, dest, rate in (
            ("reactants", "products", "forward_s_inv"),
            ("products", "reactants", "reverse_s_inv"),
        ):
            left, right = step[source], step[dest]
            i = next(names.index(key) for key in left if key in names)
            j = next(names.index(key) for key in right if key in names)
            value = step[rate] * np.prod(
                [
                    solved["reservoir_activities"][key] ** count
                    for key, count in left.items()
                    if key not in names
                ]
            )
            matrix[i, i] -= value
            matrix[j, i] += value

    def condition(label, partition, network):
        time = 2.0
        coverage = expm(matrix * time) @ np.array(list(network["initial"].values()))
        return dict(
            id=label,
            group=label,
            partition=partition,
            source=dict(kind="synthetic", ref="independent matrix exponential"),
            observations=[
                dict(
                    id="coverage",
                    observable=dict(
                        kind="coverage", species="C*", unit="amount_per_reference_site"
                    ),
                    time=dict(mode="instantaneous", end_s=time),
                    value=float(coverage[names.index("C*")]),
                    noise=dict(model="gaussian", sigma=0.0001),
                )
            ],
        )

    fit = task(
        "fit",
        dict(
            model="fit_kinetics",
            max_forward_solves=2000,
            document=dict(
                parameters=[
                    dict(
                        id="C_shift",
                        kind="transition_state_shift",
                        targets=["tsC"],
                        lower_ev=-0.05,
                        upper_ev=0.05,
                        initial_ev=0.005,
                    )
                ],
                conditions=[
                    dict(condition("train", "training", training), network=training),
                    condition("source", "holdout", baseline),
                ],
                settings=dict(starts=1, bootstrap_replicates=12),
            ),
        ),
        depends_on=["mean"],
        condition_network_from={"source": "mean"},
    )
    predicted = task(
        "fitted",
        dict(model="open"),
        depends_on=["fit"],
        fit_from_task=dict(
            task_id="fit",
            condition_id="source",
            max_validation_weighted_rmse=1e-4,
            propagate_bootstrap=True,
        ),
    )
    for member in (fit, predicted):
        member["system_ref"] = options["system_ref"]
    spatial = deepcopy(options["items"][0])
    spatial["depends_on"] = ["fitted"]
    spatial["spatial_from_task"]["task_id"] = "fitted"
    request = dict(
        options,
        items=[spatial, *options["items"][1:], fit, predicted],
        detail_ids=["fit", "fitted", "spatial"],
    )
    out = call_mcp_tool(process, call, dict(task=request), 60)
    assert out["status"] == "ok", {k: v.get("caveats") for k, v in out["details"].items()}
    comparison = out["details"]["spatial"]["required_followups"][0]["mean_field_comparison"]
    assert comparison["mean_field_fit_evidence"]["parameters_ev"]["C_shift"] == pytest.approx(
        0.0, abs=1e-7
    )
    assert comparison["fit_reference_neb_qualifications"] == {"C_hop": "neb"}
    assert comparison["mean_field_sampling_uncertainty"] is None
    fit_uncertainty = comparison["mean_field_fit_window_uncertainty"]
    assert fit_uncertainty["window_s"] == [2, 20]
    assert fit_uncertainty["selectivity"]["status"] == "estimated"
    intervals = fit_uncertainty["selectivity"]["intervals"]
    assert intervals["Cout"] == pytest.approx([1 - x for x in intervals["Nout"][::-1]])
    assert comparison["difference_uncertainty"]["status"] == "joint_covariance_unavailable"
    assert set(comparison["marginal_interval_comparison"]) == {"Cout", "Nout"}
    bootstrap = out["details"]["fit"]["required_followups"][0]["uncertainty"]["replicates"]
    indices = [row["index"] for row in bootstrap if row["estimate"]["status"] == "converged"][:3]
    paired_tasks, spatial_tasks = [], []
    for index in indices:
        forward = deepcopy(predicted)
        forward["task_id"] = f"forward-{index}"
        del forward["fit_from_task"]["propagate_bootstrap"]
        forward["fit_from_task"]["bootstrap_index"] = index
        spatial_draw = deepcopy(spatial)
        spatial_draw.update(task_id=f"spatial-{index}", depends_on=[forward["task_id"]])
        spatial_draw["spatial_from_task"]["task_id"] = forward["task_id"]
        spatial_draw["handoff"]["document"]["seeds"] = [
            10000 + index * 10 + replica for replica in range(4)
        ]
        spatial_draw["handoff"]["document"]["track_exposure"] = ["C_hop"]
        spatial_draw["handoff"]["options"]["detail"] = "replicas"
        spatial_draw["handoff"]["options"]["diagnostics"] = dict(
            competition=dict(
                origin="window",
                channels={
                    "forward_hop": dict(rule_id="C_hop", direction="forward"),
                    "reverse_hop": dict(rule_id="C_hop", direction="reverse"),
                },
            )
        )
        spatial_tasks.append(spatial_draw)
        paired_tasks.extend((forward, spatial_draw))
    reducer = task(
        "paired",
        dict(model="lattice_kmc"),
        system_ref=options["system_ref"],
        spatial_bootstrap=True,
        depends_on=[row["task_id"] for row in spatial_tasks],
    )
    target = spatial_tasks[0]
    target["handoff"]["options"]["event_budget"] = 1
    envelope = dict(
        task_family="bridge_batch",
        batch_ref="paired-fit",
        project_id="fixture",
        source_ref="controlled-point-estimate",
        changes_only=True,
        system_ref=options["system_ref"],
        detail_ids=["paired", *reducer["depends_on"]],
    )
    paused = call_mcp_tool(
        process,
        call,
        dict(
            task=dict(
                envelope,
                items=[reducer, *paired_tasks, *options["items"][1:], fit],
            )
        ),
        61,
    )
    assert paused["pending"] == 1 and paused["failed"] == 1, paused["rows"]
    target["handoff"]["options"]["event_budget"] = 10000
    resumed = call_mcp_tool(
        process,
        call,
        dict(
            task=dict(
                envelope,
                since_token=paused["snapshot_token"],
                changes=[target],
                resume_ids=[target["task_id"]],
            )
        ),
        62,
    )
    assert resumed["status"] == "ok", resumed["rows"]
    result = resumed["details"]["paired"]["required_followups"][0]["conditions"]["source"]
    assert result["draw_indices"] == indices
    paired = [
        resumed["details"][key]["required_followups"][0]["mean_field_comparison"]
        for key in reducer["depends_on"]
    ]
    mkm = np.array(
        [[row["mean_field_flux_per_site_s"][name] for name in result["products"]] for row in paired]
    )
    kmc = np.array(
        [
            [row["kmc_flux_per_site_s"][name]["mean"] for name in result["products"]]
            for row in paired
        ]
    )
    np.testing.assert_allclose(result["difference_mean_per_site_s"], (kmc - mkm).mean(0))
    np.testing.assert_allclose(
        result["difference_between_draw_variance"], (kmc - mkm).var(0, ddof=1)
    )
    assert result["kmc_selectivity"]["values"]["Cout"] == pytest.approx(kmc[:, 0].sum() / kmc.sum())
    projected = deepcopy(reducer)
    example = skill_example("chem-reaction-kinetics", call, case="spatial-bootstrap-exposure")
    projected["spatial_bootstrap"] = example["task"]["spatial_bootstrap"]
    larger = []
    for model in spatial_tasks:
        sibling = deepcopy(model)
        sibling["task_id"] += "-2-sites"
        doc = sibling["handoff"]["document"]
        doc["seeds"] = [seed + 10_000 for seed in doc["seeds"]]
        doc["lattice"]["sites"].append(dict(id="R", site_type="top", initial="*"))
        sibling["spatial_from_task"]["site_particle_ids"]["R"] = 4
        larger.append(sibling)
        projected["depends_on"].append(sibling["task_id"])
    projected_result = call_mcp_tool(
        process,
        call,
        dict(
            task=dict(
                envelope,
                since_token=resumed["snapshot_token"],
                changes=[projected, *larger],
                detail_ids=["paired", *(row["task_id"] for row in larger), *reducer["depends_on"]],
            )
        ),
        64,
    )
    assert projected_result["status"] == "ok", projected_result
    output = projected_result["details"]["paired"]["required_followups"][0]
    by_design = output["conditions"]["source"]
    assert {row["site_count"] for row in by_design.values()} == {1, 2}
    design = next(row for row in by_design.values() if row["site_count"] == 1)
    (contrast,) = output["design_contrasts"]["source"]
    values = []
    for digest in contrast["designs"]:
        values.append(
            np.array(
                [
                    [
                        projected_result["details"][key]["required_followups"][0][
                            "mean_field_comparison"
                        ]["kmc_flux_per_site_s"][name]["mean"]
                        for name in contrast["products"]
                    ]
                    for key in by_design[digest]["spatial_task_ids"]
                ]
            )
        )
    np.testing.assert_allclose(contrast["mean_delta_per_site_s"], (values[1] - values[0]).mean(0))
    joint_contrast = contrast["joint_variance"]
    source_covariances = [
        by_design[digest]["joint_variance"]["conditional_simulation_covariance_per_site_s2"]
        for digest in contrast["designs"]
    ]
    np.testing.assert_allclose(
        joint_contrast["conditional_simulation_covariance_per_site_s2"],
        np.sum(source_covariances, axis=0),
    )
    np.testing.assert_allclose(
        np.diag(joint_contrast["conditional_simulation_covariance_per_site_s2"]),
        contrast["mean_conditional_simulation_variance_per_site_s2"],
    )
    assert design["draw_indices"] == indices
    for row, source in zip(design["first_passage_by_draw"], paired, strict=True):
        exposure = row["rules"]["C_hop"]
        assert exposure == source["kmc_event_exposure"][0]
        assert exposure["first_passage"]["completed_replicas"] == 4
        assert exposure["window_event_probability"]["ci95"] is not None
    for row, source in zip(design["competition_by_draw"], paired, strict=True):
        diag = source["kmc_competition"]
        assert row["risk_set_at_start"] == 4 and sum(row["outcomes"].values()) == 4
        assert set(row["channels"]) == {"forward_hop", "reverse_hop"}
        assert row["channels"]["reverse_hop"]["paths"][0]["direction"] == "reverse"
        assert sum(entry["observed_events"] for entry in row["channels"].values()) == sum(
            entry["observed_events"] for entry in diag["channels"]
        )
    replica_covariances = []
    for key in reducer["depends_on"]:
        rows = resumed["details"][key]["required_followups"][0]["replicas"]
        fluxes = [
            {
                prod["reservoir"]: prod["tof_per_site_s"]["mean"]
                for prod in row["windows"]["production"]["reservoir_fluxes"]
            }
            for row in rows
        ]
        matrix = np.asarray([[row[name] for name in design["products"]] for row in fluxes])
        replica_covariances.append(np.cov(matrix.T, ddof=1) / len(matrix))
    joint = design["joint_variance"]
    np.testing.assert_allclose(
        joint["conditional_simulation_covariance_per_site_s2"],
        np.mean(replica_covariances, axis=0),
    )
    if joint["status"] == "estimated":
        np.testing.assert_allclose(
            joint["estimated_parameter_covariance_per_site_s2"],
            np.cov((kmc - mkm).T, ddof=1) - np.mean(replica_covariances, axis=0),
        )
    else:
        assert joint["estimated_parameter_covariance_per_site_s2"] is None
    ratio = joint["selectivity"]
    if all(row["status"] == "bounded" for row in design["paired_flux_uncertainty"]):
        product_c, product_n = kmc.mean(axis=0)
        numerator_gradient = np.array([product_n, -product_c]) / (product_c + product_n) ** 2
        noise = np.mean(replica_covariances, axis=0)
        expected = float(numerator_gradient @ noise @ numerator_gradient)
        assert ratio["status"] == "first_order_at_mean_product_flux"
        assert ratio["conditional_simulation_covariance"] == pytest.approx(
            np.array([[expected, -expected], [-expected, expected]])
        )
    else:
        assert ratio["status"] == "unresolved_selectivity_denominator"
    projected["spatial_bootstrap"]["first_passage_rules"] = ["missing"]
    denied_projection = call_mcp_tool(
        process,
        call,
        dict(
            task=dict(envelope, since_token=projected_result["snapshot_token"], changes=[projected])
        ),
        65,
    )
    assert denied_projection["details"]["paired"]["caveats"] == [
        "paired_spatial_first_passage_requires_tracked_rules"
    ]
    mismatched = deepcopy(spatial_tasks[-1])
    mismatched["handoff"]["document"]["seeds"] = target["handoff"]["document"]["seeds"]
    denied = call_mcp_tool(
        process,
        call,
        dict(
            task=dict(
                envelope,
                since_token=resumed["snapshot_token"],
                changes=[mismatched],
            )
        ),
        63,
    )
    assert denied["details"]["paired"]["caveats"] == [
        "paired_spatial_draw_condition_design_index_or_seed_mismatch"
    ]


def test_spatial_joint_covariance_requires_paired_replica_fluxes():
    from chem_compute_campaign.bridge_spatial import compare_bootstrap_conditions, compare_spatial

    def report(centers, *, missing_replica=False):
        parents = {}
        for index, center in enumerate(centers):
            replicas = []
            for j, flux in enumerate((center - 0.5, center + 0.5)):
                replica = dict(
                    seed=2 * index + j + 1,
                    windows={
                        "production": {
                            "reservoir_fluxes": [
                                dict(reservoir="P", tof_per_site_s=dict(mean=flux)),
                            ],
                        },
                    },
                )
                if missing_replica and index == j == 0:
                    del replica["windows"]
                replicas.append(replica)
            outcome = dict(
                replicas=replicas,
                windows={
                    "production": dict(
                        replica_count=2,
                        reservoir_fluxes=[
                            dict(
                                reservoir="P", tof_per_site_s=dict(mean=center, standard_error=0.5)
                            )
                        ],
                    )
                },
            )
            outcome["mean_field_comparison"] = compare_spatial(
                outcome,
                dict(
                    products=["P"],
                    mean_field_flux_per_site_s={"P": 0.25},
                    mean_field_fit_evidence=dict(
                        bootstrap_index=index,
                        condition_id="one",
                        problem_sha256="held-fixed",
                        task_id="fit",
                    ),
                    frame_ref="frame",
                    particle_ids={"site": 1},
                    mapping_ref="fixture",
                    spatial_design_sha256="held-fixed",
                    site_count=1,
                    window_s=[0.0, 1.0],
                ),
            )
            parents[str(index)] = outcome
        return compare_bootstrap_conditions(parents, {"joint_simulation_covariance": True})[
            "conditions"
        ]["one"]["joint_variance"]

    resolved = report([1.0, 2.0, 3.0])
    assert resolved["status"] == "estimated"
    assert resolved["estimated_parameter_covariance_per_site_s2"] == [[0.75]]
    assert resolved["selectivity"]["status"] == "unresolved_selectivity_denominator"
    single = report([101.0, 102.0, 103.0])
    assert single["selectivity"]["conditional_simulation_covariance"] == [[0.0]]
    assert single["selectivity"]["parameter_covariance"] == [[0.0]]
    unresolved = report([1.0, 1.0, 1.0])
    assert unresolved["status"] == "unresolved_below_simulation_noise"
    assert unresolved["estimated_parameter_covariance_per_site_s2"] is None
    assert report([1.0, 2.0, 3.0], missing_replica=True) == {
        "status": "requires_paired_replica_fluxes"
    }


def test_spatial_single_window_selectivity_exposes_sparse_denominator():
    from chem_compute_campaign.bridge_spatial import compare_spatial

    def reservoir(flux):
        return [
            dict(reservoir=name, tof_per_site_s=dict(mean=value))
            for name, value in zip(("P", "Q"), flux, strict=True)
        ]

    def comparison(samples):
        result = dict(
            replicas=[
                dict(windows=dict(production=dict(reservoir_fluxes=reservoir(row))))
                for row in samples
            ],
            windows=dict(
                production=dict(
                    replica_count=len(samples), reservoir_fluxes=reservoir(np.mean(samples, axis=0))
                )
            ),
        )
        return compare_spatial(
            result, dict(products=["P", "Q"], mean_field_flux_per_site_s={"P": 0.25, "Q": 0.75})
        )

    sparse = comparison([[0, 0], [0, 0], [1, 3]])
    selectivity = sparse["kmc_window_selectivity"]
    assert selectivity["values"] == pytest.approx({"P": 0.25, "Q": 0.75})
    assert selectivity["conditional_simulation_ratio_evidence"]["P"]["status"] == (
        "denominator_unresolved"
    )
    defined = comparison([[1, 3], [2, 2], [3, 1]])
    paired = defined["kmc_window_selectivity"]["conditional_simulation_ratio_evidence"]
    assert paired["P"]["status"] == "bounded"
    assert paired["P"]["paired_standard_error"] == pytest.approx(1 / (4 * np.sqrt(3)))
    np.testing.assert_allclose(
        defined["kmc_window_selectivity"]["conditional_simulation_covariance"],
        np.array([[1, -1], [-1, 1]]) / 48,
    )
    assert selectivity["conditional_simulation_covariance"] is None
    assert defined["difference_uncertainty"]["status"] == "joint_covariance_unavailable"


def test_spatial_selectivity_covariance_uses_product_row_jacobian():
    import numpy as np
    from chem_compute_campaign.bridge_spatial import _selectivity_covariance

    selection = {
        "values": {"P": 0.25, "Q": 0.75},
        "denominator_per_site_s": 4.0,
    }
    covariance = [[4.0, 0.0], [0.0, 4.0]]
    report = _selectivity_covariance(
        selection,
        [{"status": "bounded"}] * 2,
        covariance,
        covariance,
    )
    expected = [[0.15625, -0.15625], [-0.15625, 0.15625]]
    assert report["status"] == "first_order_at_mean_product_flux"
    np.testing.assert_allclose(report["conditional_simulation_covariance"], expected)
    np.testing.assert_allclose(report["parameter_covariance"], expected)


def test_spatial_design_selectivity_contrast_preserves_draw_pairing():
    from chem_compute_campaign.bridge_spatial import _contrast_selectivity

    before = np.array([[1, 3], [2, 2], [3, 1]], dtype=float)
    after = before[:, ::-1] + [1, 0]
    variance = np.array([[1, -1], [-1, 1]]) / 100
    contrast = _contrast_selectivity(before, after, ["P", "Q"], variance, variance)
    assert contrast["difference"] == pytest.approx({"P": 0.1, "Q": -0.1})
    signed = np.array([[1, -1], [-1, 1]])
    np.testing.assert_allclose(contrast["observed_covariance"], signed * (1 / 4 + 1 / 5) ** 2)
    noise = (1 / 4**2 + 1 / 5**2) / 100
    np.testing.assert_allclose(contrast["conditional_simulation_covariance"], signed * noise)
    np.testing.assert_allclose(
        contrast["estimated_parameter_covariance"], signed * ((1 / 4 + 1 / 5) ** 2 - noise)
    )
    assert _contrast_selectivity(
        before, np.array([[0, 0], [0, 0], [2, 2]]), ["P", "Q"], variance, variance
    ) == {"status": "unresolved_selectivity_denominator"}
