"""Bounded text keeps observations distinct from validated transport or stability."""

import json

from _mcp_router_helpers import load_mcp_module
from test_mcp_router_protocol_limits import CALL
from test_mcp_router_protocol_limits import client as client


def test_msd_fit_text_keeps_descriptive_scope(client):
    args = dict(time=[0.02, 0.04, 0.06], msd=[0.0001, 0.0004, 0.0009], dimensions=3,
                time_unit="ps", msd_unit="nm^2", fit_start=0.02, fit_end=0.06)
    full, text = client(CALL, dict(server="md-analysis", tool="md_analysis_diffusion_from_msd",
                                   arguments=args), with_text=True)
    assert full["status"] == text["status"] == "ok"
    assert text["result"]["estimate_only"] and not text["result"]["units_validated"]
    assert text["result"]["warnings"] == full["result"]["warnings"]
    fit = text["result"]["msd_fit_diagnostics"]
    assert fit["fit_count"] == 3 and fit["actual_fit_window"] == [0.02, 0.06]
    assert fit["slope_unit"] == "nm^2/ps" and fit["qualification"] == "not_evaluated"
    assert abs(fit["log_log_exponent"] - 2) < 1e-8 and fit["limitations"]
    assert "residual_points" not in fit and full["result"]["msd_fit_diagnostics"]["residual_points"]


def test_short_series_and_sampling_survive_large_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    for observation in (
        dict(detail="alignment", time_ps=[0.4, 0.42],
             aligned=dict(indices=[0, 1, 2], rmsd_nm=[0, 0.001], image_policy="bond_graph")),
        dict(detail="msd", pending_frames=1, msd_sampling=dict(selected_time_range_ps=[0.4, 0.6]),
             block_msd=dict(lag_ps=[0.02], lab_msd_nm2=[0.001], diffusion_status="unassessed")),
    ):
        body = dict(observation, status="ok", scientific_qualification_passed=False, limitations="diagnostic")
        envelope = dict(canonical_tool="md_analysis_interface", status="ok", result=dict(body, resume_state="x"*30000))
        reply = delivery.bounded_reply(results.mcp_success_call_result(envelope))
        for data in reply.structuredContent, json.loads(reply.content[0].text):
            assert data["result"] == body and data["delivery"]["retrievable"]
