"""Source stdio checks for method evidence, reaction profiles and QC lineage."""

import json
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server


@pytest.fixture(scope="module")
def invoke(tmp_path_factory):
    root = str(tmp_path_factory.getbasetemp())
    p = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": root,
    })
    try:
        initialize_mcp(p)
        ids = count(5)

        def call(name, data):
            return call_mcp_tool(p, name, data, next(ids))

        servers = ["qc-workflow", "method-advisor", "reaction-profile"]
        assert set(servers) <= set(call("chem_compute_list_servers", {"compact": True})["servers"])
        tools = {}
        for server in servers:
            for tool in call("chem_compute_list_tools", {"server": server, "detail": "full"})["tools"]:
                tools[tool["name"]] = server, tool["inputSchema"]

        def request(name, **args):
            server, schema = tools[name]
            assert set(schema.get("required", ())) <= args.keys()
            response = call("chem_compute_call_tool", {
                "server": server, "tool": name, "arguments": args,
            })
            assert response["handler_executed"] and response["call_status"] == "ok", response
            result = response["result"]
            assert result.get("can_promote_to_success") is not True
            return result

        yield request
    finally:
        p.terminate()
        p.wait(timeout=10)


def test_route_profiles_and_method_heuristics_are_advisory(invoke):
    for prefix, size in (("reaction_profile", 6), ("method_advisor", 5), ("qc_workflow", 5)):
        profile = invoke(prefix + "_profile")
        assert profile["status"] == "ok" and len(set(profile["tools"])) == size
    risk = invoke("method_advisor_recommend_basis", elements=["H", "Pt"])
    assert risk["elements_outside_common_list"] == ["Pt"]
    assert not risk["recommendations"] and not risk["method_suitability_verified"]
    audit = invoke("method_advisor_audit_gaussian_route", route="#p HF/def2-SVP Opt Freq")
    assert audit["status"] == "PASS" and "recommendation only" in audit["advisor_boundary"]
    estimate = "method_advisor_resource_risk"
    assert invoke(estimate, atom_count=16, memory_gb=0)["status"] == "BLOCK"
    score = invoke(estimate, atom_count=16, method="MP2", basis="def2TZVP", memory_gb=8)
    assert score["risk"] == "HIGH" and score["cost_score"] == 256
    assert not score["memory_estimated"] and not score["runtime_estimated"]


def test_advisor_distinguishes_not_specified_missing_and_present(invoke):
    tool = "method_advisor_missing_evidence"
    assert invoke(tool)["status"] == "REVIEW"
    assert invoke(tool, evidence_refs=[" "], required_refs=[" "])["status"] == "BLOCK"
    required = ["geometry", "frequencies"]
    result = invoke(tool, required_refs=required, evidence_refs=required[:1])
    assert result["status"] == "BLOCK" and result["missing"] == required[1:]
    restored = invoke(tool, required_refs=required, evidence_refs=required)
    assert restored["status"] == "PASS" and not restored["missing"]
    assert restored["scientific_gate_status"] == "unknown"


def test_profile_controls_require_nonblank_evidence_and_typed_reference(invoke):
    tool = "reaction_profile_missing_nodes"
    ref = dict(method="HF", charge=0, multiplicity=1, energy_kind="electronic", geometry_hash="hash")
    hyp = dict(name="path", required_labels=["R", "P"], references=["ref"], barriers=["TS"],
               controls=["C"], solvation=["S"])
    args = dict(hypotheses=[hyp], reference_requirements={"ref": ref})
    nodes = [dict(ref, label=key, verified=True, evidence_ref=key + ".log")
             for key in ("R", "P", "TS", "S", "C", "ref")]
    gap = invoke(tool, nodes=nodes[:-1], **args)
    assert gap["status"] == "BLOCK" and gap["missing"] == ["ref"]
    for change in ({"charge": False}, {"multiplicity": True}, {"scientific_gate_status": " BLOCK "}):
        blocked = invoke(tool, nodes=[*nodes[:-1], nodes[-1] | change], **args)
        assert blocked["status"] == "BLOCK" and blocked["missing"] == ["ref"]
    for invalid in (" ", True, []):
        partial = invoke(tool, nodes=[*nodes[:4], nodes[4] | {"evidence_ref": invalid}, nodes[5]], **args)
        assert partial["status"] == "REVIEW"
        assert partial["unverified_evidence"] == {"C": ["path"]}
    complete = invoke(tool, nodes=nodes, **args)
    assert complete["status"] == "PASS" and complete["mechanism_evidence"] == "ready_for_review"
    assert complete["mechanism"] == "not_evaluated"


def test_empty_labels_and_incomplete_thermal_references(invoke):
    tool = "reaction_profile_missing_nodes"
    assert invoke(tool, required_labels=[" "], nodes=[{"label": " "}])["status"] == "BLOCK"
    ref = dict(method="HF", energy_kind="G", multiplicity=1, geometry_hash="g", charge=0)
    for override in (None, {}, ref, ref | {"temperature_k": True}, ref | {"temperature_k": -30}):
        node = dict(override or {}, label="r")
        result = invoke(tool, nodes=[node], reference_requirements={"r": override})
        assert result["status"] == "BLOCK" and result["missing"] == ["r"]
    thermal = dict(ref, temperature_k=300)
    for change in ({"multiplicity": 0}, {"method": ""}, {"geometry_hash": " "}):
        invalid = thermal | change
        result = invoke(tool, nodes=[dict(invalid, label="r")], reference_requirements={"r": invalid})
        assert result["status"] == "BLOCK" and result["missing"] == ["r"]
    assert invoke(tool, nodes=[dict(thermal, label="r")],
                  reference_requirements={"r": thermal})["status"] == "PASS"


def test_unphysical_temperature_and_unrepresentable_energy_are_blocked(invoke):
    for changes in ({"temperature_k": -300}, {"temperature_k": True}, {"energy_hartree": "1.00"}):
        entry = {"label": "TS", "energy_hartree": 0.0} | changes
        assert invoke("reaction_profile_energy_table", nodes=[entry])["status"] == "BLOCK"
    nodes = [{"label": "R", "energy_hartree": -1e308}, {"label": "TS", "energy_hartree": 1e308}]
    result = invoke("reaction_profile_energy_table", nodes=nodes)
    assert result["status"] == "BLOCK" and not result["table"]


def test_gate_readback_rejects_ambiguous_identity_and_missing_thermal_state(invoke):
    tool = "reaction_profile_from_gaussian_gates"
    r = dict(label="R", parsed={"last_scf_energy_hartree": -2}, scientific_gate_status="PASS")
    p = dict(r, label="P", parsed={"last_scf_energy_hartree": -2.01})
    for change in ({"identity_valid": 0}, {"verified": "false"}, {"label": ""}):
        assert invoke(tool, nodes=[r, p | change])["status"] == "BLOCK", change
    result = invoke(tool, nodes=[r, p])
    assert result["table"][0]["relative_kj_mol"] == pytest.approx(26.2549962)
    thermal = dict(label="G", energy_kind="G", energy_hartree=-2)
    assert invoke(tool, nodes=[thermal])["status"] == "BLOCK"
    assert invoke(tool, nodes=[thermal | {"temperature_k": 300}])["status"] == "ok"


def test_energies_are_complete_before_export_and_do_not_overwrite(invoke, tmp_path):
    tool = "reaction_profile_plot_data"
    path = tmp_path / "profile.json"
    r = {"label": "R", "energy_hartree": 0}
    ts = {"label": "TS", "energy_hartree": 0.01}
    for nodes in (
        [r], [r, r, ts], [r, {"label": "TS"}], [r, ts | {"energy_hartree": True}],
        [r, ts | {"energy_hartree": "NaN"}], [r, ts | {"scientific_gate_status": "blocked"}],
        [r | {"method": "HF"}, ts | {"method": "MP2"}],
    ):
        result = invoke(tool, nodes=nodes, required_labels=["R", "TS"], output_path=str(path))
        assert result["status"] == "BLOCK" and result["blockers"], nodes
        assert not path.exists()
    args = dict(nodes=[r, ts], required_labels=["R", "TS"], output_path=str(path))
    result = invoke(tool, **args)
    assert result["status"] == "ok", result.get("blockers")
    saved = json.loads(path.read_text())["points"]
    assert saved == result["points"] and saved[1]["y"] == pytest.approx(26.2549962)
    assert invoke(tool, **args)["status"] == "BLOCK"
    assert json.loads(path.read_text())["points"] == saved


def test_malformed_layers_do_not_fall_back_to_scf_or_promote_it_to_thermal_energy(invoke):
    tool = "reaction_profile_energy_table"
    node = dict(label="R", energy_hartree=-2)
    for parsed in (
        ["invalid"],
        {"family_evidence": True},
        {"printed_electronic": {"correlated_total_hartree": 1}},
        {"family_evidence": {"oniom_layers_complete": "false", "oniom_extrapolated_energy_hartree": -2}},
        {"family_evidence": {"counterpoise_corrected_energy_hartree": -3, "bsse_energy_hartree": False}},
    ):
        result = invoke(tool, nodes=[dict(node, parsed=parsed)])
        assert result["status"] == "BLOCK" and not result["table"]
    for kind in ("G", "H"):
        thermal = dict(label="P", parsed={"last_scf_energy_hartree": -2},
                       energy_kind=kind, temperature_k=300)
        assert invoke(tool, nodes=[thermal])["status"] == "BLOCK"
        explicit = invoke(tool, nodes=[dict(thermal, energy_hartree=-1.99)])
        assert explicit["table"][0]["energy_hartree"] == -1.99
    assert invoke(tool, nodes=[node | {"energy_hartree": 10**400}])["status"] == "BLOCK"


def test_empty_qc_template_never_produces_a_runnable_task(invoke, tmp_path):
    path = str(tmp_path / "empty.json")
    created = invoke("qc_workflow_manifest_create", manifest_path=path, tasks=[])
    assert created["status"] == "ok" and created["task_count"] == 0
    assert invoke("qc_workflow_manifest_validate", manifest_path=path)["task_count"] == 0
    assert invoke("qc_workflow_next_batch", manifest_path=path)["tasks"] == []


@pytest.mark.parametrize("tasks", [
    [{"task_id": "a", "workdir": "d", "status": False}],
    [{"task_id": "a", "workdir": "d", "metadata": True}],
    [1], [{"task_id": "a", "workdir": " "}],
    [{"task_id": "a", "workdir": "d", "parents": "a"}],
    [{"task_id": "a", "workdir": "d", "parents": ["missing"]}],
    [{"task_id": "a", "workdir": "d", "parents": ["a"]}],
    [{"task_id": "a", "workdir": "d"}, {"task_id": "a", "workdir": "e"}],
    [{"task_id": "a", "workdir": "d", "parents": ["b"]},
     {"task_id": "b", "workdir": "e", "parents": ["a"]}],
])
def test_bad_qc_dependency_graph_does_not_unlock_batch_or_write_edges(invoke, tmp_path, tasks):
    path = tmp_path / "input.json"
    edges = tmp_path / "edges.json"
    path.write_text(json.dumps({"tasks": tasks}))
    for name, extra in (("manifest_validate", {}), ("next_batch", {}),
                        ("lineage_export", {"output_path": str(edges)})):
        result = invoke("qc_workflow_" + name, manifest_path=str(path), **extra)
        assert result["status"] == "BLOCK" and result["blockers"] and not result.get("tasks")
    assert not edges.exists()


def test_qc_batch_and_edges_round_trip(invoke, tmp_path):
    parent = {"task_id": "opt", "workdir": "opt"}
    child = {"task_id": "freq", "workdir": "freq", "parents": ["opt"]}
    path = str(tmp_path / "workflow.json")
    bad = invoke("qc_workflow_manifest_create", manifest_path=path, tasks=[child])
    assert bad["status"] == "BLOCK" and not (tmp_path / "workflow.json").exists()
    assert invoke("qc_workflow_manifest_create", manifest_path=path, tasks=[parent, child])["status"] == "ok"
    assert invoke("qc_workflow_manifest_validate", manifest_path=path)["status"] == "PASS"
    for size in (0, -1):
        assert invoke("qc_workflow_next_batch", manifest_path=path, batch_size=size)["status"] == "BLOCK"
    batch = invoke("qc_workflow_next_batch", manifest_path=path)
    assert [r["task_id"] for r in batch["tasks"]] == ["opt"]
    updated = str(tmp_path / "updated.json")
    invoke("qc_workflow_manifest_create", manifest_path=updated, tasks=[parent | {"status": "completed"}, child])
    batch = invoke("qc_workflow_next_batch", manifest_path=updated)
    assert [r["task_id"] for r in batch["tasks"]] == ["freq"]
    edges = tmp_path / "edges.json"
    report = invoke("qc_workflow_lineage_export", manifest_path=updated, output_path=str(edges))
    assert report.get("edge_count") == 1, report.get("blockers")
    assert json.loads(edges.read_text())["edges"] == [{"parent": "opt", "child": "freq"}]


def test_missing_and_ill_formed_manifest_returns_recoverable_block(invoke, tmp_path):
    path = tmp_path / "bad.json"
    for content, blocker in (
        (None, "manifest_unreadable"), ("{", "manifest_unreadable"),
        ("{}", "tasks_not_list"), ('{"tasks":[{"workdir":"x"}]}', "task_0_missing_task_id"),
    ):
        if content is not None:
            path.write_text(content)
        check = invoke("qc_workflow_manifest_validate", manifest_path=str(path))
        assert check["status"] == "BLOCK" and blocker in check["blockers"]
