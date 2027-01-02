import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from chem_compute_campaign.paired_screening import evaluate_pairs
from chem_compute_campaign.result_cost import evaluate_efficiency
from chem_compute_ml.dft_validation import screening, validate_predictions


def test_same_frame_map_and_near_zero():
    geometry = dict(
        species=["N", "O"],
        cell_angstrom=[[3, 0, 0], [1, 3, 0], [0, 0, 9]],
        pbc=[True, True, False],
        positions_angstrom=[[0, 0, 0], [1, 0, 0]],
    )
    ref = dict(
        geometry=geometry,
        active_mask=[[1] * 3] * 2,
        force_basis="raw",
        forces_ev_per_angstrom=[[0, 0, 0], [0, 0, 1]],
    )
    pred = dict(
        ref,
        geometry=dict(geometry, species=["O", "N"], positions_angstrom=[[2, 3, 0], [0, 0, 0]]),
        forces_ev_per_angstrom=[[0, 0, -1], [0, 0, 0]],
    )
    row = dict(
        candidate_id="x",
        dft=ref,
        ml=pred,
        atom_map=[1, 0],
        normal=[0, 0, 1],
        geometry_tolerance_angstrom=1e-8,
        near_zero_ev_per_angstrom=1e-6,
    )

    def check(**kwargs):
        return validate_predictions({"frames": [dict(row, **kwargs)]})["frames"][0]

    g = check()["groups"]["all"]
    assert g["near_zero_count"] == 1 and g["mean_cosine"] == -1
    assert g["component_mae"] == pytest.approx(1 / 3)
    assert g["component_rmse"] == pytest.approx((4 / 6) ** 0.5)
    assert check(atom_map=[0, 1])["status"] == "not_evaluated"
    assert check(ml=dict(pred, active_mask=[[0] * 3] * 2))["status"] == "not_evaluated"
    pred["geometry"]["positions_angstrom"][0][2] = 0.4
    assert check()["reason"] == "geometry_mismatch"
    endpoint = check(
        endpoint=True,
        stable_substrate=[0],
        ml=dict(pred, site="top", dft_single_point_ev=-5, dft_settings_hash="a"),
        dft=dict(ref, independent_label=True, site="top", energy_ev=-7, settings_hash="a"),
    )
    assert endpoint["rmsd_angstrom"]["all"] == pytest.approx(0.4 / 2**0.5)
    assert endpoint["site_correct"] and endpoint["dft_relaxation_drop_ev"] == 2

    aligned = dict(row, endpoint=True, stable_substrate=[0],
                   ml=dict(pred, site="top", dissociated=True, charge=0, magnetic_state="AFM",
                           dft_single_point_ev=-5, dft_settings_hash="a"),
                   dft=dict(ref, independent_label=True, site="top", dissociated=True, observation_id="final",
                            valid=False, converged=True, energy_ev=-7, settings_hash="a",
                            charge=0, magnetic_state="AFM"))
    invalid = [
        dict(aligned, **{side: dict(aligned[side], **changes)})
        for side, changes in (
            ("dft", {"converged": False}), ("ml", {"charge": 1}),
            ("ml", {"magnetic_state": "FM"}), ("ml", {"status": "failed"}),
            ("dft", {"status": "failed"}), ("dft", {"label_scope": "observation"}),
            ("dft", {"settings_hash": " "}), ("ml", {"dft_settings_hash": "other"}),
        )
    ]
    result = validate_predictions({"frames": [*invalid, aligned]})
    for frame in result["frames"][:-1]:
        assert frame["status"] == "geometry_only" and frame["reason"]
        assert frame["rmsd_angstrom"] == endpoint["rmsd_angstrom"]
        assert frame["site_correct"] is frame["dissociated_correct"] is None
        assert frame["dft_relaxation_drop_ev"] is None
    assert result["frames"][-1]["dft_relaxation_drop_ev"] == 2
    assert result["independent_endpoints"]["dissociated_correct"] == {"n": 1, "accuracy": 1}


def test_selection_bias_and_ties():
    rows = [
        dict(candidate_id=str(i), valid=True, kept=i < 2, ml_ev=i, dft_ev=4 - i) for i in range(5)
    ]
    config = dict(
        k=1,
        degeneracy_ev=1,
        validity_rule="intact",
        composition="CuN",
        model_version="m",
        dft_settings_hash="s",
        candidates=rows,
    )
    result = screening(config)
    assert result["top_k_recall"] == 0 and result["target_ids"] == ["3", "4"]
    assert result["false_elimination_rate"] == 0.6 and result["spearman"] == pytest.approx(-1)
    for r in rows[2:]:
        r.pop("valid")
    assert screening(config)["false_elimination_rate"] is None
    rows[2].update(valid=True, inclusion_probability=2 / 3)
    rows[3].update(valid=False, inclusion_probability=2 / 3)
    estimate = screening(dict(config, sampling="stratified_srswor"))
    assert estimate["false_elimination_rate"] == pytest.approx(1.5 / 3.5)
    assert estimate["standard_error"] > 0 and estimate["top_k_recall"] is None
    for r in rows[2:]:
        r.pop("valid", None)
        r.pop("inclusion_probability", None)
        r["stratum"] = "bridge"
    design = dict(config, sampling="stratified_srswor", draw=dict(seed=41, rejected_per_stratum=2))
    draw = screening(design)["draw"]
    assert draw == screening(dict(design, candidates=rows[::-1]))["draw"]
    assert len(draw) == 2 and {x["inclusion_probability"] for x in draw} == {2/3}
    for i, item in enumerate(draw):
        rows[int(item["candidate_id"])]["valid"] = bool(i)
    assert screening(design)["false_elimination_rate"] == pytest.approx(1.5 / 3.5)
    next(r for r in rows if "valid" not in r)["valid"] = True
    rows[int(draw[0]["candidate_id"])].pop("valid")
    assert screening(design)["status"] == "insufficient_evidence"


def test_held_out_error_and_queue_history():
    validation = load_mcp_module("chem_compute_ml.dft_validation")
    r = dict(
        metal="Ag",
        model_version="v",
        adsorbate="O",
        parent_id="1",
        force_spread=0.2,
        dft={"independent_label": True, "observation_id": "frame-1"},
    )
    frame = {"groups": {"adsorbate": {"component_rmse": 0.125}}}
    config = dict(edges=[0.1, 0.2], holdout_metals=["Ag"], group="adsorbate")
    report = validation._calibration([r, r], [frame, frame], config)
    assert report["records"][0]["parents"] == 1
    assert report["records"][0]["mean_rmse"] == 0.125
    with pytest.raises(ValueError, match="leakage"):
        validation._calibration([r, dict(r, metal="Au")], [frame, frame], config)
    with pytest.raises(ValueError, match="leakage"):
        validation._calibration([r, dict(parent_id="1", metal="Au")], [frame, frame], config)
    rule = dict(config, max_component_rmse=0.1, min_parents=2, rule_id="Ag-O-test")
    assert validation._calibration([r, r], [frame, frame], rule)["records"][0]["advice"] is None
    other = dict(r, parent_id="2", dft=dict(r["dft"], observation_id="frame-2"))
    grouped = validation._calibration([r, other], [frame, frame], rule)["records"][0]
    assert grouped["advice"]["action"] == "retain_alternatives_for_dft"
    assert grouped["advice"]["reweighting_withheld_reason"] == "insufficient_independent_holdout_metals"
    assert grouped["decision_weight"] is None
    assert grouped["advice"]["rule_id"] == "Ag-O-test"
    task = dict(
        system_id="a",
        attempt=1,
        engine="vasp",
        allocated_cpus=32,
        elapsed_s=900,
        state="running",
        queue_episodes=[
            dict(episode_id="a", queued_s=1, started_s=9),
            dict(episode_id="b", queued_s=10, observed_s=12),
        ],
    )
    outcome = evaluate_efficiency([task], {})
    assert outcome["queue_per_system"]["queue_count"]["mean"] == 2
    assert outcome["queue_per_system"]["queue_s"]["mean"] == 8
    assert outcome["observations"]["open_wait_s"]["mean"] == 2
    assert outcome["pending_costs"]["dft_core_hours"]["sum"] == 8


def test_cost_censoring_and_retry():
    a = dict(
        system_id="a",
        attempt=1,
        state="failed",
        submitted=True,
        scheduler_accepted=True,
        accepted=False,
        dft_core_hours=3,
        invalid_cost=True,
        queue_count=1,
    )
    b = dict(
        a,
        attempt=2,
        state="done",
        accepted=True,
        dft_core_hours=2,
        invalid_cost=False,
        result_id="r",
    )
    c = dict(a, system_id="c", state="PENDING", accepted=False, dft_core_hours=None)
    opts = dict(
        closed=True,
        events=[dict(event_id="e", kind="disk", prediction=True, review=False)] * 2,
        intervals=[dict(start_s=0, end_s=3), dict(start_s=2, end_s=4)],
        repairs=[dict(fault_id="e", followup_complete=False)],
        reuse=[dict(demand_id="x", eligible=True, verified=True, replaced=True)],
    )
    result = evaluate_efficiency([a, b, a, c, dict(a, preview=True)], opts)
    assert result["first_scientific_acceptance"]["bounds"] == [0, 0.5]
    assert result["dft_core_hours_per_valid"] is None
    assert result["diagnostics"]["disk"]["fp"] == 1 and result["diagnostics"]["disk"]["fnr"] is None
    assert result["timeline"]["busy_union_s"] == 4 and result["timeline"]["cumulative_s"] == 5
    assert result["repairs"]["pending"] == 1 and result["reuse"]["yes"] == 1
    assert evaluate_efficiency([a], opts)["dft_core_hours_per_valid"] is None
    result = evaluate_efficiency([a, b, dict(a, system_id="z", state="cancelled")], opts)
    assert result["dft_core_hours_per_valid"] == 8
    assert result["invalid_core_fraction"] == 0.75
    assert result["first_scientific_acceptance"]["final_rate"] == 0


def test_evidence_matrix_ingests_matched_receipts_without_assuming_acceptance():
    health = dict(complete_steps=1, latest_frame_confirmed=True, segments=[
        dict(total_scf_iterations=8, frames=[dict(ionic_iteration=1, scf_converged=True,
                                                 active_max_force_ev_per_ang=0.7)])
    ])
    analysis = dict(task_id="relax", engine="vasp", status="ok", output_parsed=True,
                    output_identity={"OUTCAR": {"sha256": "a" * 64}}, parse_seconds=1.2,
                    analysis_result=dict(trajectory_health=health, outcar_summary=dict(completed=True)))
    scheduler = dict(JobId="11", WorkDir="/run/a", AllocCPUS="16", ElapsedRaw="900",
                     JobState="COMPLETED", steps=[dict(ElapsedRaw="900")])
    task = dict(system_id="ads", attempt=1, task_id="relax", job_id=11, remote_workdir="/run/a",
                analysis_receipt=analysis, scheduler_receipt=scheduler)
    out = evaluate_efficiency([task], {"closed": True})
    assert out["costs"]["dft_core_hours"]["sum"] == 4
    assert out["costs"]["parse_s"]["sum"] == 1.2
    assert out["observations"]["scf_iterations"]["mean"] == 8
    assert out["observations"]["first_force"]["mean"] == .7
    assert out["pending_outcomes"] == 1 and out["unique_valid"] == 0
    health["latest_frame_confirmed"] = False
    assert evaluate_efficiency([task], {})["observations"]["ionic_steps"]["sum"] is None
    for change in (dict(job_id=12), dict(remote_workdir="/run/b"), dict(task_id="other"),
                   dict(artifact_hash="b"*64), dict(dft_core_hours=1)):
        with pytest.raises(ValueError, match="receipt"):
            evaluate_efficiency([dict(task, **change)], {})


def test_paired_holdout_and_failure():
    a = dict(
        pair_id="x",
        parent_id="p",
        initial_hash="sha",
        metal="Cu",
        facet="111",
        adsorbate="NO3",
        dft_settings_hash="s",
        acceptance_rule="stable",
        environment="cpu",
    )
    config = dict(
        origins=[a],
        holdout_metals=["Cu"],
        runs=[dict(a, arm="A", accepted=True), dict(a, arm="B", accepted=False)],
    )
    out = evaluate_pairs(config)
    assert out["missing"] == [["x", "C"]]
    assert out["comparisons"][0]["metrics"]["accepted"]["delta"] == -1
    assert out["comparisons"][0]["decision"] == "insufficient_evidence"
    with pytest.raises(ValueError, match="leakage"):
        evaluate_pairs(dict(config, origins=[a, dict(a, pair_id="y", metal="Ag")]))
    with pytest.raises(ValueError, match="unmatched"):
        evaluate_pairs(dict(config, runs=[dict(a, arm="B", environment="gpu")]))
    result = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix(
        {"paired": config, "validation": {}, "efficiency": {}}
    )
    assert result["paired"] == out and result["can_promote_to_success"] is False

    origins = [a, dict(a, pair_id="y", parent_id="q", initial_hash="other")]
    plan = dict(
        origins=origins,
        holdout_metals=["Cu"],
        limits=dict(min_recall=1, max_false_elimination=0, max_acceptance_loss=0, max_identity_loss=0),
        runs=[
            dict(origin, arm=arm, accepted=False, identity_retained=True, top_k_recall=1,
                 false_elimination_rate=0, dft_core_hours=cost)
            for origin in origins for arm, cost in [("A", 5), ("C", 2)]
        ],
    )
    assert evaluate_pairs(plan)["comparisons"][1]["decision"] == "insufficient_evidence"
    for run in plan["runs"]:
        run.update(accepted=True)
    assert evaluate_pairs(plan)["comparisons"][1]["decision"] == "insufficient_evidence"
    for run in plan["runs"]:
        run.update(result_id=run["pair_id"])
    pending = evaluate_pairs(plan)["comparisons"][1]
    assert pending["decision"] == "insufficient_evidence"
    assert "missing_hardware_receipts" in pending["decision_reasons"]
    for run in plan["runs"]:
        run.update(hardware="fixture-cpu")
    assert evaluate_pairs(plan)["comparisons"][1]["decision"] == "prioritize_preoptimization_test"
    for run in plan["runs"]:
        run["result_id"] = run["pair_id"] if run["arm"] == "A" else "duplicate"
        if run["arm"] == "C":
            run["dft_core_hours"] = 4
    comparison = evaluate_pairs(plan)["comparisons"][1]
    assert comparison["arm_summary"]["C"]["dft_core_hours_per_unique_valid"] == 8
    assert comparison["arm_summary"]["A"]["dft_core_hours_per_unique_valid"] == 5
    assert comparison["decision"] == "retain_direct_control"
    plan["runs"][-1].pop("accepted")
    treatment = evaluate_pairs(plan)["comparisons"][1]["arm_summary"]["C"]
    assert treatment["acceptance"]["pending"] == 1
    assert treatment["dft_core_hours_per_unique_valid"] is None


def test_fault_retries_charge_once_and_follow_last_attempt_window():
    earlier = dict(fault_id="disk", attempt=1, core_hours=4, followup_complete=True,
                   accepted=False, recurred=True)
    later = dict(fault_id="disk", attempt=2, core_hours=2, accepted=True,
                 followup_until_s=40, observed_s=39, followup_complete=True, recurred=False)
    plan = dict(closed=True, repairs=[later, earlier, earlier])
    report = evaluate_efficiency([], plan)["repairs"]
    assert report["attempts"] == 2 and report["core_hours"]["sum"] == 6
    assert report["scientific_success"]["n"] == 1 and report["pending"] == 1
    assert report["scientific_success"]["final_rate"] is None
    later["observed_s"] = 40
    report = evaluate_efficiency([], plan)["repairs"]
    assert report["scientific_success"]["final_rate"] == 1
    assert report["same_failure"]["final_rate"] == 1
    assert report["faults"][0]["core_hours"] == 6
    plan["repairs"].append(dict(later, core_hours=5))
    with pytest.raises(ValueError, match="conflicting_receipts"):
        evaluate_efficiency([], plan)


def test_open_window_does_not_finalize_small_strata_or_repair_followup():
    row = dict(system_id="a", attempt=1, state="done", accepted=True, submitted=True,
               duplicate=False, metal="Cu", result_id="r")
    options = dict(repairs=[dict(fault_id="a", followup_complete=True, accepted=True),
                            dict(fault_id="b", followup_complete=False)])
    result = evaluate_efficiency([row], options)
    assert result["by"]["metal"]["Cu"]["accepted"]["final_rate"] is None
    assert result["duplicate_submission"]["final_rate"] is None
    result = evaluate_efficiency([row], dict(options, closed=True))
    assert result["by"]["metal"]["Cu"]["accepted"]["final_rate"] == 1
    repair = result["repairs"]["scientific_success"]
    assert repair["known_rate"] == 1 and repair["final_rate"] is None
    assert repair["bounds"] == [0.5, 1]


def test_bernoulli_requires_draws_on_both_sides_stdio(tmp_path):
    def screen(kept_draw, rejected_draw):
        return dict(
            composition="CuNO", model_version="m", dft_settings_hash="settings",
            validity_rule="intact", k=1, degeneracy_ev=0, sampling="independent_bernoulli",
            candidates=[
                dict(candidate_id=key, kept=kept, sampled=draw, inclusion_probability=0.5,
                     valid=True if draw else None)
                for key, kept, draw in (("a", True, kept_draw), ("b", False, rejected_draw),
                                        ("c", False, False))
            ],
        )

    screens = [screen(True, False), screen(False, True), screen(True, True)]
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as p:
        initialize_mcp(p)
        response = call_mcp_tool(p, "chem_compute_campaign_evidence_matrix", {
            "tasks": [], "validation": {"screens": screens},
        }, 2)
    kept_only, rejected_only, both = response["validation"]["screens"]
    for partial in (kept_only, rejected_only):
        assert partial["status"] == "insufficient_evidence"
        assert partial["false_elimination_rate"] is partial["top_k_recall"] is None
        assert "unsampled_selection_group" in partial["limitations"]
        assert partial["false_elimination_interval"]["upper"] > 0
    assert kept_only["pool_counts"]["rejected_validated"] == 0
    assert both["status"] == "bernoulli_estimate"
    assert both["false_elimination_rate"] == 0.5
    assert not both["generalization_verified"]
