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
