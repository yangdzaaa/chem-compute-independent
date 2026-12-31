"""Read many declared catalysts once; pooling page IDs is not pooling independent models."""

import json
from copy import deepcopy

from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example
from test_che_candidate_replay import components, item, network


def test_snapshot_candidate_grid_size_and_identity(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "data"))
    free = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy
    execute = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    scope = dict(task_family="bridge_batch", project_id="kinetics", batch_ref="candidates",
                 source_ref="synthetic", changes_only=True)
    jobs = []
    for i, catalyst in enumerate(["alpha", "beta", "gamma"]):
        source = components()
        state = source["states"][0]
        state["system_ref"] = catalyst
        points = state["static_sources"]
        for j, role in enumerate(["adsorbed", "support"]):
            points[role]["system_ref"] = catalyst
            points[role]["artifact_sha256"] = state["evidence"][j] = str(i * 2 + j + 1) * 64
        points["adsorbed"]["energy_ev"] += i * .01
        state["delta_static_ev"] += i * .01
        receipt = free(source)
        assert receipt["status"] == "ok", receipt
        jobs.append(item(catalyst, receipt))
        model = network(receipt)
        del model["periodic_state"]["free_energy"], model["steady_review"]
        model["periodic_state"]["system_ref"] = catalyst
        model["condition_sweep"]["potentials_v"] = [-.08, 0., .08, .4]
        if catalyst == "beta":
            model["condition_sweep"]["potentials_v"].reverse()
        if catalyst == "gamma":
            model["species"]["C2H4"]["activity"] = .5
        for start in ([0, 4] if i == 0 else [0]):
            task = item(f"{catalyst}-{start}", dict(model, page=dict(offset=start, limit=4 if i == 0 else 8)),
                        "microkinetics", [catalyst])
            jobs.append(dict(task, reference_from_task_id=catalyst))
    broken = deepcopy(jobs[-1])
    broken["task_id"] = "missing-barrier"
    del broken["handoff"]["steps"][0]["forward_barrier_ev"]
    saved = execute(dict(task=dict(scope, items=[*jobs, broken])))
    assert saved["failed"] == 1, saved.get("rows")
    scope["since_token"] = saved["snapshot_token"]
    selection = dict(axis="potential_v", potential_scale="RHE", metric="net_product_selectivity",
                     products=["H2", "C2H6"], species="H2")

    def read(name, **opts):
        inspect = dict(task_id=name, kinetic_sweep=dict(selection, **opts))
        result = execute(dict(task=dict(scope, snapshot_page=dict(inspect=inspect))))
        assert result["status"] == "ok", result.get("caveats")
        assert result["solver_invocations"] == result["snapshot_io"]["written_bytes"] == 0
        return result

    pages = {"alpha-0": ["alpha-4"], "beta-0": [], "gamma-0": []}
    single = {k: read(k, page_ids=v, include_table=True) for k, v in pages.items()}
    assert read("alpha-0", page_ids=["beta-0"])["kinetic_sweep"]["excluded_pages"] == {
        "beta-0": "different_grid_or_reference",
    }
    template = skill_example("chem-reaction-kinetics", "chem_compute_campaign_plan_followups",
                             case="recorded-candidate-pages")
    template["task"]["since_token"] = scope["since_token"]
    joined = execute(template)
    assert joined["solver_invocations"] == joined["snapshot_io"]["written_bytes"] == 0

    def size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())

    before = sum(size(v) for v in single.values())
    print(f"single pages: {before} bytes, combined: {size(joined)} bytes")
    assert size(joined) < before
    report = joined["kinetic_sweep"]
    assert len(report["conditions"]) == 8 and len(report["contexts"]) == 2
    assert report["status"] == "partial"
    for key, original in single.items():
        ref = original["kinetic_sweep"]
        candidate = report["candidates"][key]
        assert candidate["system_ref"] == key.split("-")[0]
        assert candidate["grid_sha256"] == ref["grid_sha256"]
        assert candidate["source_sha256"] == ref["condition_context"]["source_sha256"]
        assert candidate["source_ranges"] == ref["source_ranges"]
        assert candidate["failed_indices"] == ref["failed_indices"]
        assert candidate["parent_digests"] == original["parent_digests"]
        context = report["contexts"][candidate["context"]]
        assert context["reservoirs"]["C2H4"]["activity"] == (.5 if key == "gamma-0" else 1)
        for values, full in zip(candidate["rows"], ref["table"], strict=True):
            row = dict(zip(report["columns"], values, strict=True))
            controls = report["conditions"][row["condition"]]
            for field in ("temperature_k", "ph", "native_potential_v", "potential_v", "potential_scale"):
                assert controls[field] == full[field]
            for field in ("value", "index", "reason", "status", "steady_window"):
                assert row[field] == full.get(field)
            for field in ("leader", "lead_status", "denominator_per_site_s", "sampled_endpoints_support"):
                assert row[field] == full.get("split", {}).get(field)
    bad = read("alpha-0", page_ids=["alpha-4"], candidate_pages={"missing-barrier": []})["kinetic_sweep"]
    assert bad["candidates"]["alpha-0"] == report["candidates"]["alpha-0"]
    assert bad["candidates"]["missing-barrier"]["status"] == "unavailable"
    coverage = read("alpha-0", metric="coverage", products=None, species="H*",
                    candidate_pages={"beta-0": []})["kinetic_sweep"]
    assert coverage["contexts"][0]["surface_species"] == dict(formula="H", sites={"M": 1}, charge=0)
    assert coverage["candidates"]["alpha-0"]["missing_ranges"] == [[4, 7]]
