from pathlib import Path

import pytest
from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement


def test_parent_balanced_dft_check():
    args = inputs()
    for i, row in enumerate(args["dft_rows"]):
        row.update(metal="Si", species_label="bulk", parent_id=str(i // 2))
    result = mlip_compare_model_agreement(args)["comparisons"][0]["dft_check"]
    record = result["models"]["B"]["strata"][0]
    assert record["parents"] == 2 and record["candidates"] == 3
    assert record["parent_mean_absolute_error_ev"] == pytest.approx(1.5)
    assert record["force_parents"] == 2
    args["result_rows"][0]["dft_settings_hash"] = "mismatch"
    assert mlip_compare_model_agreement(args)["status"] == "partial"


def inputs():
    refs = []
    rows = []
    for i in range(3):
        common = dict(
            comparison_group="Si polymorphs",
            candidate_id=str(i),
            geometry_sha256=str(i) * 64,
            constraints_sha256="a" * 64,
            geometry={"species": ["Si"]},
            force_basis="raw",
            status="ok",
        )
        refs.append(
            dict(
                **common,
                energy_ev=i,
                settings_hash="DFT-PBE",
                converged=True,
                forces_ev_per_angstrom=[[1, 0, 0]],
            )
        )
        for model, energy in [("A", i), ("B", 100 - i)]:
            rows.append(
                dict(
                    **common,
                    model=model,
                    model_ref=model + "-v1",
                    energy_ev=energy,
                    forces_ev_per_angstrom=[[0, 0, 0]],
                    supported_elements=["Si"],
                )
            )
    return dict(result_rows=rows, dft_rows=refs, top_k=1)


def test_reference_offset_invariance(monkeypatch):
    args = inputs()
    result = mlip_compare_model_agreement(args)
    check = result["comparisons"][0]["dft_check"]
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    response = load_chem_mcp_server().chem_compute_call_tool(
        dict(
            server="mlip",
            tool="mlip_compare_model_agreement",
            arguments=args,
            execution_mode="assist",
        )
    )
    assert response["result_status"] == "ok", response
    assert response["result"]["comparisons"][0]["dft_check"] == check
    assert check["models"]["A"]["relative_mae_ev"] == 0
    assert check["models"]["B"]["top_k_recall"] == 0
    assert check["models"]["B"]["missed_dft_top_k"] == ["0"]
    assert check["models"]["A"]["force_vector_rmse_ev_per_angstrom"] == 1
    assert check["relative_energy_span_ev"]["0"] == 2
    for r in args["result_rows"]:
        if r["model"] == "B":
            r["energy_ev"] += 10000
    assert mlip_compare_model_agreement(args)["comparisons"][0]["dft_check"] == check


@pytest.mark.parametrize(
    "key,value",
    [
        ("geometry_sha256", "f" * 64),
        ("settings_hash", "other"),
        ("converged", False),
        ("energy_ev", float("nan")),
    ],
)
def test_bad_reference(key, value):
    args = inputs()
    args["dft_rows"][0][key] = value
    result = mlip_compare_model_agreement(args)
    assert result["status"] == "partial"
    assert result["comparisons"][0]["dft_check"]["status"] == "not_evaluated"


def test_unsupported_and_incomplete():
    args = inputs()
    args["result_rows"][0]["supported_elements"] = ["O"]
    result = mlip_compare_model_agreement(args)
    assert result["comparisons"][0]["dft_check"]["status"] == "not_evaluated"
    assert result["issues"][0]["reason"] == "unsupported_elements"


@pytest.mark.parametrize(
    "change",
    [
        dict(energy_ev=-1000000.0001),
        dict(geometry_sha256="c" * 64),
        dict(constraints_sha256="b" * 64),
        dict(weights_sha256="a" * 64),
        dict(forces_ev_per_angstrom=[[0, 0, 1]]),
    ],
)
def test_conflicting_duplicates_do_not_leave_an_empty_rank(change):
    rows = inputs()["result_rows"][::2]
    rows[0]["energy_ev"] = -1000000
    result = mlip_compare_model_agreement(
        dict(result_rows=[*rows, rows[0] | change, rows[0]])
    )
    assert result["status"] == "partial"
    assert result["issues"][0]["reason"] == "conflicting_duplicate_model_result"
    assert result["comparisons"][0]["candidate_count"] == 2
    assert [r["candidate_id"] for r in result["comparisons"][0]["candidates"]] == ["1", "2"]


def test_mixed_digests_do_not_invalidate_independent_model_rankings():
    args = inputs()
    for row in args["result_rows"]:
        row["weights_sha256"] = "c" * 64
    args["result_rows"][0]["weights_sha256"] = "d" * 64
    result = mlip_compare_model_agreement(args)
    assert result["status"] == "partial"
    assert result["issues"][0]["reason"] == "mixed_weight_versions_for_one_model"
    comparison = result["comparisons"][0]
    assert comparison["expected_models"] == ["B"]
    assert comparison["dft_check"]["status"] == "not_evaluated"
    assert not result["physical_agreement"]


def test_invalid_forces_preserve_energy_rankings_and_other_diagnostics():
    rows = inputs()["result_rows"]
    rows[0]["forces_ev_per_angstrom"] = [[1, 2]]
    result = mlip_compare_model_agreement(dict(result_rows=rows))
    assert result["status"] == "partial"
    assert result["issues"][0]["reason"] == "invalid_physical_comparison"
    assert result["comparisons"][0]["candidate_count"] == 3
    assert [r["candidate_id"] for r in result["physical_agreement"]] == ["1", "2"]


@pytest.mark.parametrize("changed", ["dft_rows", "result_rows"])
def test_species_order_contradiction_invalidates_stale_digest(changed):
    args = inputs()
    for row in [*args["result_rows"], *args["dft_rows"]]:
        row.update(geometry={"species": ["Si", "H"]}, supported_elements=["Si", "H"])
        row["forces_ev_per_angstrom"].append([0, 1, 0])
    args[changed][0]["geometry"]["species"].reverse()
    result = mlip_compare_model_agreement(args)
    assert result["status"] == "partial"
    assert result["comparisons"][0]["dft_check"]["status"] == "not_evaluated"
    if changed == "result_rows":
        assert result["issues"][0]["detail"] == "ordered_species_mismatch"
        assert [r["candidate_id"] for r in result["physical_agreement"]] == ["1", "2"]
    else:
        assert result["issues"][0]["reason"] == "ordered_species_mismatch"


def test_identical_weight_aliases_across_score_sources():
    rows = inputs()["result_rows"]
    duplicate = dict(rows[0])
    duplicate["weight_ref"] = duplicate.pop("model_ref")
    rows[2]["weight_ref"] = rows[2].pop("model_ref")
    result = mlip_compare_model_agreement(dict(result_rows=[*rows, duplicate]))
    assert result["status"] == "ok", result["issues"]
    assert result["comparisons"][0]["expected_models"] == ["A", "B"]


@pytest.mark.parametrize("geometry", [None, ["Si"], {"species": ["Si", None]}])
def test_malformed_geometry_is_local_to_one_row(geometry):
    rows = inputs()["result_rows"]
    rows[0].pop("supported_elements")
    rows[0]["geometry"] = geometry
    result = mlip_compare_model_agreement(dict(result_rows=rows))
    assert result["status"] == "partial"
    assert result["issues"][0]["reason"] == "invalid_geometry"
    assert result["comparisons"][0]["candidates"][0]["missing_models"] == ["A"]


def test_conflict_recovery_through_source_mcp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    request = skill_example(
        "chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="score_conflict"
    )
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert "mlip" in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        catalog = call_mcp_tool(process, "chem_compute_list_tools", dict(
            server=request["server"], tool=request["tool"]
        ), 3)
        assert "result_rows" in catalog["tools"][0]["inputSchema"]["required"]
        excluded = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert excluded["status"] == "partial"
        assert excluded["comparisons"][0]["candidate_count"] == 2
        rows = request["arguments"]["result_rows"]
        rows.pop()
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 5)["result"]["status"] == "ok"
        for i, row in enumerate(rows):
            row["weights_sha256"] = str(i) * 64
        rejected = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert rejected["status"] == "blocked"
        assert rejected["issues"][0]["reason"] == "mixed_weight_versions_for_one_model"
        full = inputs()
        request["arguments"] = full
        full["dft_rows"][0]["geometry"] = {"species": ["H"]}
        stale = call_mcp_tool(process, "chem_compute_call_tool", request, 7)["result"]
        assert stale["issues"][0]["reason"] == "ordered_species_mismatch"
        full["dft_rows"][0]["geometry"] = {"species": ["Si"]}
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 8)["result"]["status"] == "ok"
    finally:
        process.terminate()
        process.communicate(timeout=10)
