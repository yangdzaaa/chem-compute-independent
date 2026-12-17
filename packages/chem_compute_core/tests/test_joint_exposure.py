import pytest
from chem_compute_campaign.bridge_md_elapsed import MDClockOffset, native_boundaries
from pydantic import ValidationError
from test_campaign_handoffs import plan
from test_md_profile_handoff import coupled
from test_md_replica_handoff import multi as multi


def example(multi):
    data = coupled(multi)
    for step in data["steps"]:
        step["forward_barrier_ev"] = 0.08
    data["time_s"] = 3e-12
    data["local_activity"].update(
        max_mol_L=2.0,
        exposure=dict(
            site_particle_ids=[91],
            radius_nm=1.5,
            boundaries_ps=[0.0, 1.0, 3.0],
            interpolation="left_hold",
            sampling_ref="common-clock",
        ),
    )
    return data


def test_joint(multi):
    out = plan(example(multi), "microkinetics")
    assert out["status"] == "ok", out
    r = out["required_followups"][0]
    assert len(r["strata"]) == 2
    row = r["strata"][1]
    assert row["joint_fraction"] == pytest.approx(2 / 3)
    assert row["selectivity_sem"]["COout"] > 0
    assert row["flux_sem_per_site_s"]["tsC"] > 0
    assert sum(row["selectivity"].values()) == pytest.approx(1)
    assert row["duration_s"] == pytest.approx(2e-12, abs=1e-22)
    assert row["concentration_sem_mol_L"]["C"] > 0
    assert row["uncertainty"] == "paired_delete_one_group"


def test_cluster(multi):
    data = example(multi)
    del multi["independent_replicas_ref"]
    data["local_activity"]["exposure"].update(groups=[[1, 2], [3]], independent_groups_ref="design")
    row = plan(data, "microkinetics")["required_followups"][0]["strata"][0]
    assert row["uncertainty"] == "insufficient_evidence" and "selectivity_sem" not in row
    assert row["joint_fraction"] == pytest.approx(0.75)


def test_exposure_film_carries_inventory_and_covariance_across_windows(multi):
    data = example(multi)
    data["local_activity"]["exposure"]["paired_covariance"] = True
    fixed = plan(data, "microkinetics")["required_followups"][0]
    data["film_boundary"] = {
        "CO": dict(
            initial_activity=0.0,
            exchange_s_inv=1e11,
            amount_per_site_per_activity=0.4,
            evidence="synthetic well-mixed layer",
        )
    }
    result = plan(data, "microkinetics")
    assert result["status"] == "ok", result["caveats"]
    early, late = result["required_followups"][0]["strata"]
    left, right = (row["film_boundary"]["CO"] for row in (early, late))
    assert left["end_activity"] > 0
    assert right["initial_activity"] == pytest.approx(left["end_activity"])
    for layer in (left, right):
        assert 0.4 * (layer["end_activity"] - layer["initial_activity"]) == pytest.approx(
            layer["integrated_bulk_influx_per_site"]
            + layer["integrated_reaction_exchange_per_site"],
            abs=1e-10,
        )
        assert abs(layer["inventory_balance_error_per_site"]) < 1e-10
    assert late["yield_per_site"]["COout"] < fixed["strata"][1]["yield_per_site"]["COout"]
    paired = late["paired_window_uncertainty"]
    index = paired["fields"].index("film_end_activity:CO")
    assert paired["covariance"][index][index] > 0


@pytest.mark.parametrize("field", ["clock", "range", "missing", "sites", "groups", "standard"])
def test_block(multi, field):
    data = example(multi)
    cfg = data["local_activity"]
    if field == "clock":
        cfg["exposure"]["boundaries_ps"][-1] = 4.0
    if field == "range":
        cfg["max_mol_L"] = 0.5
    if field == "missing":
        del data["steps"][0]["forward_barrier_ev"]
    if field == "sites":
        cfg["exposure"]["site_particle_ids"] = [2]
    if field == "groups":
        cfg["exposure"]["groups"] = [[1, 2], [2, 3]]
    if field == "standard":
        cfg["standard_mol_L"] = 2.0
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def chain(md):
    from test_campaign_periodic_handoff import linked, rendered, request
    from test_periodic_neb_handoff import receipt

    data = linked(md, rendered(request(md)))
    simple = example(md)
    data["time_s"] = simple["time_s"]
    data["local_activity"].update(max_mol_L=2.0, exposure=simple["local_activity"]["exposure"])
    for step in data["steps"]:
        step["forward_barrier_ev"] = 0.08
    data["species"]["C_bridge"] = dict(data["species"]["C*"], g_ev=0.21)
    data["initial"]["C_bridge"] = 0.0
    step = dict(
        data["steps"][0],
        reactants={"C*": 1},
        products={"C_bridge": 1},
        ts="C_diffusion",
        connectivity_evidence="neb",
    )
    del step["forward_barrier_ev"]
    step["neb"] = dict(
        report=receipt(),
        method_version="1",
        reference_state="solution-1M",
        tolerance_ev=1e-5,
        initial="C*",
        final="C_bridge",
    )
    data["steps"].append(step)
    return data


def test_join(multi):
    data = chain(multi)
    r = plan(data, "microkinetics")
    assert r["status"] == "ok", r
    out = r["required_followups"][0]
    assert out["rates"][-1]["neb_evidence"]["status"] == "review"
    assert out["periodic_state"]["free_energy"]["rows"][0]["delta_g_ev"] == 0.01
    assert out["rates"][-1]["horizon_over_forward_time"] < 1e-10
    assert out["strata"][1]["flux_per_site_s"]["C_diffusion"] > 0
    data["steps"][-1]["neb"]["report"]["endpoint_comparison"]["status"] = "blocked"
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_partition(multi):
    data = example(multi)
    rows = plan(data, "microkinetics")["required_followups"][0]["strata"]
    data["local_activity"]["exposure"]["boundaries_ps"] = [0.0, 3.0]
    full = plan(data, "microkinetics")["required_followups"][0]["strata"][0]
    assert full["coverage"] == pytest.approx(rows[-1]["coverage"])
    for k, y in full["yield_per_site"].items():
        assert y == pytest.approx(sum(r["yield_per_site"][k] for r in rows))


def test_clock_and_dependence():
    from test_md_profile_handoff import profile

    md = profile.__wrapped__()
    data = example(md)
    data["local_activity"]["exposure"]["boundaries_ps"] = [0.0, 7.0]
    data["time_s"] = 7e-12
    r = plan(data, "microkinetics")["required_followups"][0]
    assert r["clocks"][0]["correlation"]["joint"]["effective_spacing_s"] >= 1e-12
    assert r["strata"][0]["uncertainty"] == "insufficient_evidence"
    assert r["strata"][0]["joint_fraction"] == pytest.approx(5 / 7)


def test_clock_offsets_reject_nonfinite_or_collapsed_windows():
    with pytest.raises(ValidationError):
        MDClockOffset(seed=1, native_minus_common_ps=float("nan"), evidence="clock")
    offset = MDClockOffset(seed=1, native_minus_common_ps=1e308, evidence="clock")
    with pytest.raises(ValueError, match="MD_native_time_boundaries_must_be_finite"):
        native_boundaries([0.0, 1.0], [1], [offset])
    with pytest.raises(
        ValueError, match="MD_common_time_boundaries_must_be_finite_and_strictly_increasing"
    ):
        native_boundaries([0.0, 0.0], [1], [])
    with pytest.raises(ValueError, match="MD_replica_seeds_must_be_unique"):
        native_boundaries([0.0, 1.0], [1, 1], [])
    coarse = MDClockOffset(seed=1, native_minus_common_ps=1e16, evidence="coarse clock")
    with pytest.raises(ValueError, match="MD_native_clock_cannot_resolve_common_window_duration"):
        native_boundaries([0.0, 3.0], [1], [coarse])


def test_sites_and_periodic_images():
    from test_md_profile_handoff import profile

    md = profile.__wrapped__()
    md["particle_ids"].append(92)
    md["symbols"].append("Pt")
    md["surface"].append(3)
    for f in md["result"]["snapshots"]:
        f["xyz_nm"].append([2.0, 2.0, 0.0])
        f["xyz_nm"][1][0] = 3.99
    data = example(md)
    data["local_activity"]["exposure"]["site_particle_ids"] = [91, 92]
    rows = plan(data, "microkinetics")["required_followups"][0]["strata"]
    assert [r["site_particle_id"] for r in rows] == [91, 91, 92, 92]
    assert rows[0]["joint_fraction"] == 1.0
    assert rows[-1]["joint_fraction"] == 0.0 and rows[-1]["selectivity"] is None


def test_clipped_exposure_windows_covariance_and_gap_stdio(tmp_path, monkeypatch):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_bridge_workflows import _md_receipt, task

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
        md = _md_receipt(process, tmp_path, irregular=True, double=True)
        data = example(md)
        fragment = skill_example("chem-reaction-kinetics", call, case="local-exposure-gaps")
        exposure = fragment["task"]["handoff"]["local_activity"]["exposure"]
        data["local_activity"]["exposure"] = exposure
        data["time_s"] = 5e-12
        args = {"task": task("windows", data)}
        result = call_mcp_tool(process, call, args, 6)
        assert result["status"] == "ok", result
        report = result["required_followups"][0]
        assert report["temporal_weighting"] == "elapsed_time_left_hold"
        assert (
            report["solver_integrations"] == 9
        )  # Ten clipped spans, one pair with equal activity.
        first, second = report["strata"]
        assert first["duration_s"] == pytest.approx(2e-12, abs=1e-22)
        assert second["duration_s"] == pytest.approx(3e-12, abs=1e-22)
        assert first["joint_fraction"] == pytest.approx(0.625)
        assert first["paired_window_uncertainty"]["covariance"] is None
        assert first["paired_window_uncertainty"]["reason"] == "too_few_groups"
        assert first["activity"] == first["concentration_mol_L"]
        assert (
            report["clocks"][0]["correlation"]["C"]["status"]
            == "irregular_grid_correlation_unassessed"
        )
        exposure["max_sample_gap_ps"] = 1.5
        assert call_mcp_tool(process, call, args, 7)["caveats"] == [
            "local_exposure_window_contains_unresolved_gap"
        ]
        exposure["max_sample_gap_ps"] = 2
        assert call_mcp_tool(process, call, args, 8) == result
        shifted = skill_example("chem-reaction-kinetics", call, case="local-exposure-clocks")
        patch = shifted["task"]["handoff"]["local_activity"]["exposure"]
        exposure.update(patch)
        shifted_result = call_mcp_tool(process, call, args, 13)
        assert shifted_result["status"] == "ok", shifted_result
        observed = shifted_result["required_followups"][0]["strata"][0]
        assert observed["joint_fraction"] == pytest.approx(0.5)
        left, right = observed["replica_observations"]
        assert left["native_window_ps"] == [1.5, 3.5]
        assert left["residence"]["left_censored"] and left["residence"]["right_censored"]
        assert left["charge_density_e_nm3"] == pytest.approx(0)
        assert right["native_window_ps"] == [2.0, 4.0]
        assert right["residence"]["observed_entries"] == 0
        assert right["charge_density_e_nm3"] == pytest.approx(
            -1 / (3.141592653589793 * 1.5**2 * 0.25)
        )
        assert right["charge_source_ref"] == md["charge_mapping"]["source_ref"]
        offsets = exposure["clock_offsets"]
        exposure["clock_offsets"] = offsets[:1]
        assert call_mcp_tool(process, call, args, 14)["caveats"] == [
            "MD_clock_offsets_must_cover_each_replica_once"
        ]
        exposure["clock_offsets"] = offsets
        for entry in offsets:
            entry["native_minus_common_ps"] = 1e16
        assert call_mcp_tool(process, call, args, 19)["caveats"] == [
            "MD_native_clock_cannot_resolve_common_window_duration"
        ]
        offsets[0]["native_minus_common_ps"] = 0.0
        offsets[1]["native_minus_common_ps"] = 4.0
        assert call_mcp_tool(process, call, args, 18)["caveats"] == [
            "local_exposure_window_outside_replica_support"
        ]
        offsets[1]["native_minus_common_ps"] = 0.5
        assert call_mcp_tool(process, call, args, 15) == shifted_result
        for name in patch:
            exposure.pop(name)
        boundary_case = skill_example(
            "chem-reaction-kinetics", call, case="local-exposure-endpoint"
        )
        boundary = boundary_case["task"]["handoff"]["local_activity"]["exposure"]
        old_exposure = exposure.copy()
        exposure.update(boundary)
        exact = call_mcp_tool(process, call, args, 16)["required_followups"][0]["strata"][0]
        residence = exact["replica_observations"][0]["residence"]
        assert residence["observed_entries"] == residence["complete_events"] == 1
        assert residence["mean_complete_residence_ps"] == pytest.approx(3.0)
        assert residence["right_censored"] is False
        inspection = skill_example(
            "chem-real-compute-orchestration", call, case="inspect-local-exposure"
        )["task"]
        envelope = {
            k: v for k, v in inspection.items() if k not in {"snapshot_page", "since_token"}
        }
        stored = call_mcp_tool(process, call, {"task": dict(envelope, items=[args["task"]])}, 17)
        inspection["since_token"] = stored["snapshot_token"]
        reader = start_mcp_server("compute")
        try:
            initialize_mcp(reader)
            assert call_mcp_tool(reader, "chem_compute_list_servers", {}, 1)["status"] == "ok"
            assert call_mcp_tool(
                reader,
                "chem_compute_list_tools",
                dict(server="chem-compute", tool=call, detail="full"),
                2,
            )["tools"][0]["inputSchema"]
            selected = call_mcp_tool(reader, call, {"task": inspection}, 3)
            assert selected["status"] == "ok", selected
            point = selected["local_exposure"]
            assert selected["solver_invocations"] == selected["snapshot_io"]["written_bytes"] == 0
            assert point["replica_observations"] == exact["replica_observations"]
            assert point["paired_window_uncertainty"] == exact["paired_window_uncertainty"]
            assert len(point["source_profiles"]) == 2
            query = inspection["snapshot_page"]["inspect"]["local_exposure"]
            query["window_ps"][0] += 0.125
            blocked = call_mcp_tool(reader, call, {"task": inspection}, 4)
            assert blocked["caveats"] == [
                "local_exposure_inspection_requires_exact_site_and_window"
            ]
            query["window_ps"][0] -= 0.125
            assert call_mcp_tool(reader, call, {"task": inspection}, 5) == selected
        finally:
            reader.terminate()
            reader.communicate(timeout=10)
        exposure.clear()
        exposure.update(old_exposure)
        activity = data["local_activity"]
        activity["weighting"] = "elapsed_time"
        explicit = call_mcp_tool(process, call, args, 11)["required_followups"][0]
        assert explicit["strata"] == report["strata"]
        md["stream_request"] = {"detail": "density"}
        assert call_mcp_tool(process, call, args, 12)["caveats"] == [
            "exposure_windows_require_complete_coordinates"
        ]
        md.pop("stream_request")
        activity["weighting"] = "sampled_frames"
        data["local_activity"].pop("exposure")
        data["local_activity"]["standard_mol_L"] = 2.0
        assert call_mcp_tool(process, call, args, 9)["caveats"] == [
            "MD_molar_activity_requires_matching_concentration_standard"
        ]
        data["local_activity"]["standard_mol_L"] = 1.0
        assert call_mcp_tool(process, call, args, 10)["status"] == "ok"
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_exposure_covariance_has_signed_selectivity_cross_terms(multi):
    import numpy as np
    from chem_compute_campaign.joint_exposure import inspect_exposure

    data = example(multi)
    exposure = data["local_activity"]["exposure"]
    exposure["paired_covariance"] = True
    result = plan(data, "microkinetics")["required_followups"][0]
    row = result["strata"][-1]
    report = row["paired_window_uncertainty"]
    covariance = np.asarray(report["covariance"])
    i, j = [report["fields"].index(f"selectivity:{k}") for k in ("COout", "NH3out")]
    expected = row["selectivity_sem"]["COout"] ** 2
    assert expected > 0
    np.testing.assert_allclose(
        covariance[np.ix_([i, j], [i, j])], [[expected, -expected], [-expected, expected]]
    )
    flux = report["fields"].index("net_flux_per_site_s:tsC")
    assert covariance[flux, flux] == pytest.approx(row["flux_sem_per_site_s"]["tsC"] ** 2)
    projected = inspect_exposure(
        result,
        dict(
            site_particle_id=row["site_particle_id"],
            window_ps=row["window_ps"],
            paired_fields=[report["fields"][k] for k in [j, flux, i]],
        ),
    )["paired_window_uncertainty"]
    np.testing.assert_allclose(
        projected["covariance"], covariance[np.ix_([j, flux, i], [j, flux, i])]
    )

    for step in data["steps"]:
        step["forward_barrier_ev"] = 0.65
    slow = plan(data, "microkinetics")["required_followups"][0]["strata"][-1]
    evidence = slow["selectivity_evidence"]
    assert evidence["status"] == "unresolved_denominator"
    assert 0 < evidence["denominator_per_site_s"] < sum(evidence["resolution_per_site_s"].values())
    assert not slow["paired_window_uncertainty"]["selectivity_included"]
    assert "selectivity_sem" not in slow


def test_multiple_boundaries_in_one_saved_interval():
    import numpy as np
    from chem_compute_campaign.joint_exposure import _window_intervals

    times = np.asarray([0, 1, 3, 5, 8])
    first, last, windows = _window_intervals(times, [1.5, 1.75, 2.5, 4, 7], 3)
    assert (first, last) == (1, 4)
    assert [interval for interval, _ in windows] == [
        slice(0, 1),
        slice(0, 1),
        slice(0, 2),
        slice(1, 3),
    ]
    for (_, spans), expected in zip(windows, ([0.25], [0.75], [0.5, 1], [1, 2]), strict=True):
        assert spans * 1e12 == pytest.approx(expected)


def test_activity_span_merging_preserves_a_short_activity_excursion():
    import numpy as np
    from chem_compute_campaign.joint_exposure import _constant_activity_spans

    activities = np.asarray([[1, 4]] * 2000 + [[1, 3]] + [[1, 4]] * 3000)
    durations = np.full(len(activities), 1e-12)
    durations[2000] = 5e-13
    merged, spans = _constant_activity_spans(activities, durations)
    np.testing.assert_array_equal(merged, [[1, 4], [1, 3], [1, 4]])
    assert spans == pytest.approx([2e-9, 5e-13, 3e-9], abs=1e-22)
