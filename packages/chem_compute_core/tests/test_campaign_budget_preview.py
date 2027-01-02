"""Offline budget contract and original observed-cost boundaries."""
from copy import deepcopy
from hashlib import sha256

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_campaign.result_cost import evaluate_efficiency

TOOL = "chem_compute_campaign_evidence_matrix"
STAGES = ["optimization", "single_point", "vibration"]


def roster(candidates=6, references=3):
    return dict(
        defaults=dict(engine="orca", version="6.0", method="PBE0/def2-SVP",
                      environment="gas", constraints="none", charge=0, multiplicity=1),
        items=[
            dict(id=f"{role}-{i}", structure_sha256=sha256(f"{role}-{i}".encode()).hexdigest(),
                 role=role, stages=STAGES[:length])
            for role, count, length in [("candidate", candidates, 3), ("reference", references, 2)]
            for i in range(count)
        ],
    )


def preview(spec):
    return evaluate_efficiency([], dict(budget=spec))["budget"]


def test_no_submit_counts_and_medium_change():
    old = roster()
    new = roster(10, 4)
    spec = dict(**new, previous=old, rates=dict(
        currency="CNY", source_ref="fixture", minor_per_stage=dict(zip(STAGES, (100, 20, 300), strict=True))
    ))
    untouched = deepcopy(spec)
    plan = preview(spec)
    assert spec == untouched
    assert plan == preview(spec)
    assert plan["submitted"] is False
    assert list(plan["previous"].values()) == [9, 9, 6]
    assert list(plan["unique"].values()) == [14, 14, 10]
    assert list(plan["added"].values()) == [5, 5, 4]
    assert sum(plan["removed"].values()) == 0
    assert plan["estimated_fee_minor"]["added"] == 1800
    assert plan["estimated_fee_minor"]["required"] == 4680
    spec["defaults"]["environment"] = "CPCM(water)"
    changed = preview(spec)
    assert changed["added"] == plan["unique"]
    assert changed["removed"] == plan["previous"]
    assert not any(changed["retained"].values())
    assert changed["estimated_fee_minor"]["added"] == 4680
    assert changed["estimated_fee_minor"]["net_change"] == 1800
    assert all(item["required_fee_minor"] in {100, 20, 300} for item in changed["details"])
    assert not {d["key"] for d in changed["removed_details"]} & {d["key"] for d in changed["details"]}
    assert changed["next_removed_offset"] == 20
    assert len(preview(dict(spec, offset=20))["removed_details"]) == 4
    spec["previous"] = new
    same = preview(spec)
    assert same["estimated_fee_minor"]["net_change"] == 0 and not sum(same["added"].values())


def review(row):
    return dict(key=row["key"], structure_sha256=row["structure_sha256"], source_ref="test",
                result_id="review1", artifact_sha256="a"*64, observed_sha256="a"*64,
                accepted=True, integrity_passed=True)


@pytest.mark.parametrize(("field", "value"), [
    ("method", "PBE0/def2-TZVP"), ("constraints", "fixed:1"), ("engine", "gaussian"),
    ("version", "6.1"), ("environment", "SMD:water"), ("multiplicity", 3), ("charge", -1),
    ("structure_sha256", "d"*64), ("input_sha256", "9"*64),
    ("boundary", "periodic:a"), ("reference_state", "solution:1M"),
])
def test_shared_reference_is_not_an_accepted_result(field, value):
    spec = roster(0, 1)
    original = spec["items"][0]
    spec["items"].append(dict(original, id="second"))
    shared = preview(spec)
    assert shared["demands"] == 4 and sum(shared["shared_references"].values()) == 2
    assert sum(shared["required"].values()) == 2
    spec["items"][1][field] = value
    split = preview(spec)
    assert sum(split["required"].values()) == 4
    assert not any(split["shared_references"].values())
    assert split["estimated_fee_minor"] is None
    proof = review(shared["details"][0])
    reused = preview(dict(spec, receipts=[proof, proof]))
    assert sum(reused["required"].values()) == 3
    assert sum(reused["verified_reuse"].values()) == 1


@pytest.mark.parametrize("update", [
    dict(accepted=False), dict(integrity_passed=False), dict(acceptance_withdrawn=True),
    dict(accepted=1), dict(observed_sha256="0"*64), dict(structure_sha256="0"*64),
    dict(source_ref=" "), dict(key="0"*64), dict(source_ref="\u200b"),
    dict(result_id="\ufeff\u2060"),
])
def test_bad_reviews_do_not_save_money(update):
    spec = roster(1, 0)
    proof = review(preview(spec)["details"][0])
    spec["receipts"] = [dict(proof, **update)]
    assert sum(preview(spec)["required"].values()) == 3
    spec["receipts"].append(proof)
    assert sum(preview(spec)["required"].values()) == 3


@pytest.mark.parametrize("reverse", [False, True])
def test_malformed_withdrawal_blocks_only_the_identified_result(reverse):
    spec = roster(1, 0)
    first, second, _ = preview(spec)["details"]
    proof = review(first)
    other = dict(review(second), result_id="review2")
    spec["receipts"] = [proof, dict(proof, key=None, acceptance_withdrawn=True), other]
    if reverse:
        spec["receipts"].reverse()
    plan = preview(spec)
    assert plan["status"] == "partial"
    assert [row["result_id"] for row in plan["details"]] == [None, "review2", None]
    assert sum(plan["required"].values()) == 2


def test_extra_identity_cannot_be_erased_or_reuse_legacy_review():
    spec = roster(1, 0)
    original = preview(spec)["details"][0]
    assert original["key"] == "b1922ba8194e9807cf98ad7386b2b0b5e624e736b212a80e9317359eb48c94a5"
    spec["receipts"] = [review(original)]
    spec["defaults"].update(input_sha256="f"*64, boundary="isolated", reference_state="gas:1bar")
    assert sum(preview(spec)["verified_reuse"].values()) == 0
    for key, value in (("input_sha256", None), ("boundary", ""), ("reference_state", "\u200d")):
        invalid = deepcopy(spec)
        invalid["items"][0][key] = value
        result = preview(invalid)
        assert result["status"] == "partial" and not any(result["unique"].values())


@pytest.mark.parametrize("reverse", [False, True])
def test_malformed_duplicate_cannot_request_a_discount_for_ambiguous_consumer(reverse):
    spec = roster(1, 1)
    original = next(row for row in preview(spec)["details"] if not row["reference_count"])
    spec["receipts"] = [review(original)]
    spec["items"].append(dict(spec["items"][0], multiplicity=False))
    if reverse:
        spec["items"].reverse()
    report = preview(spec)
    assert report["status"] == "partial" and not any(report["verified_reuse"].values())
    assert [row["ids"] for row in report["details"]] == [["reference-0"]] * 2
    assert any(e["reason"] == "conflicting_request_id" for e in report["errors"])


def test_partial_price_missing_inputs_duplicate_conflicts_and_pages():
    spec = roster(1, 1)
    spec.update(detail_limit=2, rates=dict(currency="CNY", source_ref="test",
                                         minor_per_stage={"optimization": 0}))
    first = preview(spec)
    assert first["estimated_fee_minor"]["unique"] is None
    assert first["estimated_fee_minor"]["removed"] == 0
    second = preview(dict(spec, offset=first["next_offset"]))
    third = preview(dict(spec, offset=second["next_offset"]))
    assert third["next_offset"] is None
    assert len({d["key"] for page in (first, second, third) for d in page["details"]}) == 5
    item = spec["items"][0]
    bad = preview(dict(spec, items=[*spec["items"], dict(item, charge=1), dict(item, charge=True), None]))
    assert bad["status"] == "partial" and bad["error_count"] == 3
    assert bad["next_error_offset"] == 2
    assert sum(bad["unique"].values()) == 2
    assert bad["added"] is None and bad["estimated_fee_minor"]["required"] is None
    with pytest.raises(ValueError, match="invalid_budget"):
        preview(dict(spec, rates=dict(spec["rates"], minor_per_stage={"single_point": False})))


def test_budget_skill_stdio(tmp_path):
    from jsonschema import validate
    schema = load_mcp_module("mcp_campaign_tools").campaign_budget_schema()
    args = skill_example("chem-real-compute-orchestration", TOOL, reference="workflows.md",
                         case="budget-shared")
    budget = args["efficiency"]["budget"]
    validate(budget, schema)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        live = call_mcp_tool(server, "chem_compute_list_tools",
                             dict(server="compute", tool=TOOL, detail="full"), 2)
        advertised = live["tools"][0]["inputSchema"]["properties"]["efficiency"]["properties"]
        defaults = advertised["budget"]["properties"]["defaults"]["properties"]
        for name in ("input_sha256", "boundary", "reference_state"):
            assert defaults[name]["type"] == "string" and "default" not in defaults[name]
        assert advertised["budget"]["required"] == schema["required"]
        assert set(advertised["budget"]["properties"]) == set(schema["properties"])
        validate(args, live["tools"][0]["inputSchema"])
        response = call_mcp_tool(server, TOOL, args, 3)
        assert response["status"] == "ok" and response["can_promote_to_success"] is False
        plan = response["efficiency"]["budget"]
        assert plan["estimated_fee_minor"]["required"] == 440
        assert plan["shared_references"]["single_point"] == 1
        assert plan["submitted"] is False and plan["demands"] == 5
        ref = next(d for d in plan["details"] if d["reference_count"])
        budget["receipts"] = [review(ref)]
        saving = call_mcp_tool(server, TOOL, args, 4)["efficiency"]["budget"]
        assert saving["estimated_fee_minor"]["required"] == 420
        for i, (field, different) in enumerate([
            ("reference_state", "solution:1M"), ("boundary", "periodic:a"), ("input_sha256", "d"*64),
        ], start=21):
            revised = deepcopy(args)
            revised["efficiency"]["budget"]["items"][-1][field] = different
            split = call_mcp_tool(server, TOOL, revised, i)["efficiency"]["budget"]
            assert split["submitted"] is False and split["unique"]["single_point"] == 3
            assert split["estimated_fee_minor"]["required"] == 440
        budget["items"].append({"id":"missing-frame"})
        partial = call_mcp_tool(server, TOOL, args, 5)
        assert partial["status"] == "partial"
        assert partial["efficiency"]["budget"]["unique"] == plan["unique"]
        budget["items"].pop()
        budget["receipts"][0]["acceptance_withdrawn"] = True
        args["tasks"] = [dict(system_id="system", attempt=1, dft_core_hours=5)]
        measured = call_mcp_tool(server, TOOL, args, 6)["efficiency"]
        assert measured["budget"]["estimated_fee_minor"]["required"] == 440
        assert measured["costs"]["dft_core_hours"]["sum"] == 5


def test_cost_retry_follows_effective_identity_stdio(tmp_path):
    from jsonschema import validate
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    guard = "chem_compute_campaign_idempotency_check"
    lineage = "chem_compute_campaign_record_recovery_lineage"
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        live = call_mcp_tool(server, "chem_compute_list_tools",
                             dict(server="compute", tools=[guard, lineage], detail="full"), 2)
        schemas = {item["name"]: item["inputSchema"] for item in live["tools"]}
        pending = skill_example("chem-real-compute-orchestration", guard, reference="workflows.md",
                                case="budget-pending")
        validate(pending, schemas[guard])
        assert call_mcp_tool(server, guard, pending, 3)["can_submit"] is False
        pending["ledger_tasks"][0]["submission_uncertain"] = False
        assert call_mcp_tool(server, guard, pending, 4)["status"] == "clear"
        for index, job in enumerate([
            dict(remote_workdir="/batch/A/", state="RUNNING"),
            dict(task_id="calc-A", JobState="COMPLETED", state="RUNNING"),
            dict(task_id="calc-A", JobState="COMPLETED", scheduler_identity_verified=False),
        ], 5):
            result = call_mcp_tool(server, guard, dict(pending, active_jobs=[job]), index)
            assert result["can_submit"] is False
        recovery = skill_example("chem-real-compute-orchestration", lineage, reference="workflows.md",
                                 case="budget-medium")
        validate(recovery, schemas[lineage])
        updated = call_mcp_tool(server, lineage, recovery, 8)
        assert updated["scientific_system_changed"] and not updated["lineage"]["same_workdir"]
        recovery["changed_parameters"] = {"walltime": 3600}
        assert not call_mcp_tool(server, lineage, recovery, 9)["scientific_system_changed"]
        recovery["parent_task"]["multiplicity"] = 1
        recovery["recovery_task"]["multiplicity"] = 3
        assert call_mcp_tool(server, lineage, recovery, 10)["scientific_system_changed"]
        parent = {"task_id": "A", "remote_workdir": "/p/", "target": "s", "settings": {"charge": 0}}
        child = {"task_id": "B", "workdir": "/p", "target": "s", "settings": {"charge": 0}}
        args = {"parent_task": parent, "recovery_task": child}
        for index, patch in enumerate((
            {"settings": {"method": "PBE0", "solvent": "water"}},
            {"incar": {"ISPIN": 2, "MAGMOM": [1, 0]}},
            {"method_profile": "new"}, {"settings.kpoints": [2, 2, 1]},
        ), 11):
            update = call_mcp_tool(server, lineage, dict(args, changed_parameters=patch), index)
            assert update["scientific_system_changed"] and update["lineage"]["same_workdir"]
        child.update(target="t", settings={"charge": 1})
        update = call_mcp_tool(server, lineage, args, 20)
        assert update["scientific_system_changed"] and not update["lineage"]["same_workdir"]
        child["settings"] = {"charge": 0}
        assert not call_mcp_tool(server, lineage, dict(args, changed_parameters={"resources": {"ntasks": 4}}),
                                 21)["scientific_system_changed"]
        for index, invalid in enumerate(({}, {"task_id": " "}, {"task_id": "A"}), 22):
            reply = call_mcp_tool(server, lineage, dict(args, recovery_task=invalid), index)
            assert reply["status"] == "BLOCK" and not reply.get("lineage")


def test_cost_node_units_and_active_ranges_stdio(tmp_path):
    from jsonschema import validate
    tool = "chem_compute_campaign_evaluate_resource_policy"
    args = skill_example("chem-real-compute-orchestration", tool, reference="workflows.md",
                         case="budget-capacity")
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        live = call_mcp_tool(server, "chem_compute_list_tools",
                             dict(server="compute", tool=tool, detail="full"), 2)
        validate(args, live["tools"][0]["inputSchema"])
        args["nodes"].append({"node":"bad", "state":"idle", "cpus":"unknown"})
        selected = call_mcp_tool(server, tool, args, 3)
        assert selected["status"] == "ok", selected
        assert len(selected["rejected_nodes"]) == 4
        node, = selected["eligible_nodes"]
        assert node["node"] == "cpu04" and node["node_class"] == 24
        assert node["effective_cpus"] == node["schedulable_idle_cpus"] == 20
        args["nodes"][-2]["schedulable_idle_cpus"] = 5
        assert not call_mcp_tool(server, tool, args, 4)["eligible_nodes"]
        args["policy"]["require_full_node_eligible"] = False
        assert call_mcp_tool(server, tool, args, 5)["eligible_nodes"][0]["node"] == "cpu04"
        for i, hosts in enumerate(("cpu[1-99999999]", "cpu[", ""), 6):
            args["active_jobs"][0]["NodeList"] = hosts
            assert call_mcp_tool(server, tool, args, i)["status"] == "BLOCK"


def test_unbound_children_are_not_initial_frame_jobs_or_savings():
    from chem_compute_core.recovery_receipts import build_completion_output_receipt

    tools = load_mcp_module("mcp_campaign_tools")
    initial = sha256(b"2\nsynthetic\nH 0 0 0\nH 0 0 0.90\n").hexdigest()
    relaxed = sha256(b"2\nsynthetic\nH 0 0 0\nH 0 0 0.74\n").hexdigest()
    parent = dict(task_id="opt", run_id="run", attempt_id="one", state="RUNNING")
    children = [dict(task_id=k, state="STAGED", deps=["opt"]) for k in ("freq", "sp")]

    def dag():
        return tools.chem_compute_campaign_plan_dag(dict(tasks=[parent, *children]))

    spec = roster(0, 0)
    spec["items"] = [
        dict(id="opt", structure_sha256=initial, stages=["optimization"]),
        dict(id="sp", stages=["single_point"]), dict(id="freq", stages=["vibration"]),
    ]
    waiting = preview(spec)
    assert waiting["status"] == "partial" and waiting["demands"] == 1
    assert waiting["unbound_geometry_demands"] == dict(optimization=0, single_point=1, vibration=1)
    assert {e["id"] for e in waiting["errors"]} == set(dag()["dependency_blockers"]) == {"freq", "sp"}
    opt, = waiting["details"]
    assert opt["structure_sha256"] == initial and opt["ids"] == ["opt"]
    assert not dag()["ready_task_ids"]
    parent.update(state="COMPLETED", gate_status="PENDING", completion_receipt=build_completion_output_receipt(
        task_id="opt", run_id="run", attempt_id="one", output_refs=["synthetic/relaxed.xyz"],
    ).model_dump(mode="json"))
    assert not dag()["ready_task_ids"]
    parent["gate_status"] = "PASS"
    ready = dag()["ready_task_ids"]
    assert set(ready) == {"freq", "sp"}
    spec["receipts"] = [review(opt)]
    # The DAG releases dependencies; the caller still supplies an independently reviewed final frame.
    assert preview(spec)["unbound_geometry_demands"] == waiting["unbound_geometry_demands"]
    for item in spec["items"]:
        if item["id"] in ready:
            item["structure_sha256"] = relaxed
    bound = preview(spec)
    assert bound["status"] == "ok" and not any(bound["unbound_geometry_demands"].values())
    assert bound["required"] == dict(optimization=0, single_point=1, vibration=1)
    assert {r["structure_sha256"] for r in bound["details"] if not r["result_id"]} == {relaxed}
    freq = next(r for r in bound["details"] if r["stage"] == "vibration")
    spec["receipts"].append(dict(review(freq), result_id="review2"))
    assert preview(spec)["required"] == dict(optimization=0, single_point=1, vibration=0)


def test_only_unambiguous_missing_geometry_counts_across_error_pages():
    spec = roster(0, 0)
    row = dict(id="duplicate", stages=["vibration"])
    spec.update(detail_limit=2, items=[
        dict(stages=["vibration"]), row, row, dict(row, id="bad-hash", structure_sha256="bad"),
        dict(row, id="missing-state", charge=None), dict(row, id="bad-stage", stages=["other"]),
        dict(row, id="duplicate-stage", stages=["vibration"] * 2),
        dict(row, id="unassigned", stages=["single_point", "vibration"]),
    ], previous=dict(defaults=spec["defaults"], items=[dict(row, id="old")]))
    first = preview(spec)
    assert first["errors"][0]["index"] == 0 and "id" in first["errors"][0]["fields"]
    assert first["unbound_geometry_demands"] == dict(optimization=0, single_point=1, vibration=1)
    assert first["demands"] == 0 and first["added"] is None and not first["submitted"]
    errors = [e for i in range(0, first["error_count"], 2) for e in preview(dict(spec, offset=i))["errors"]]
    assert [(e["id"], e["stages"]) for e in errors if "stages" in e] == [
        ("unassigned", ["single_point", "vibration"])
    ]


def test_unbound_budget_repair_by_unique_id_stdio(tmp_path):
    """A row can be repaired without guessing which other tasks share its missing fields."""
    template = roster(0, 0)["defaults"]
    missing = ["charge", "multiplicity", "structure_sha256", "version"]
    defaults = {k: v for k, v in template.items() if k not in missing}
    rows = [dict(id=f"分支-{i}", stages=["vibration"]) for i in range(22)]
    rows[-1]["id"] = rows[0]["id"]
    budget = dict(defaults=defaults, items=rows, detail_limit=10,
                  rates=dict(currency="CNY", source_ref="fixture", minor_per_stage={"vibration": 300}))
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)

        def report(message, offset):
            args = dict(tasks=[], efficiency=dict(budget=dict(budget, offset=offset)))
            result = call_mcp_tool(server, TOOL, args, message)
            assert result["status"] == "partial" and result["can_promote_to_success"] is False
            plan = result["efficiency"]["budget"]
            assert plan["estimated_fee_minor"]["required"] is None and not plan["submitted"]
            assert not any(plan["verified_reuse"].values()) and not any(plan["unbound_geometry_demands"].values())
            return plan

        first = report(2, 0)
        second = report(3, first["next_error_offset"])
        last = report(4, second["next_error_offset"])
        errors = first["errors"] + second["errors"] + last["errors"]
        assert first["demands"] == 0 and last["next_error_offset"] is None
        assert [e["index"] for e in errors] == list(range(22))
        assert all(e["fields"] == e["missing_fields"] == missing and "stages" not in e for e in errors)
        assert all(e["duplicate_id"] and "id" not in e for e in (errors[0], errors[-1]))
        assert [e["id"] for e in errors[1:-1]] == [r["id"] for r in rows[1:-1]]
        target = next(e for e in errors if e.get("id") == "分支-11")
        rows[target["index"]].update(charge=0, multiplicity=1, version="6.0", structure_sha256="a"*64)
        repaired = report(5, 0)
        assert repaired["demands"] == 1 and repaired["error_count"] == 21
        detail, = repaired["details"]
        assert detail["ids"] == ["分支-11"] and detail["required_fee_minor"] == 300
        assert report(6, 10)["errors"] == errors[10:11] + errors[12:21]


def test_invalid_budget_diagnostics_omit_unsafe_labels_and_extra_keys():
    spec = roster(0, 0)
    spec["items"] = [
        {"id": "/synthetic/private", "/synthetic/metadata": "hidden", "charge": None},
        dict(id="bad\nlabel", stages=["vibration"]), dict(id=True),
        dict(id="bad-state", charge=False, stages=["vibration"]),
        dict(id="/synthetic/private", structure_sha256="c"*64, stages=["vibration"]),
    ]
    spec["previous"] = dict(defaults=spec["defaults"], items=[dict(id="bad-state", stages=["single_point"])])
    report = preview(spec)
    errors = report["errors"]
    assert not any("id" in e for e in errors[:3])
    assert "synthetic" not in str(errors) and "hidden" not in str(errors)
    assert "extra_field" in errors[0]["fields"] and "id" in errors[2]["fields"]
    assert errors[3]["fields"] == ["charge", "structure_sha256"]
    assert errors[3]["missing_fields"] == ["structure_sha256"]
    assert errors[4]["duplicate_id"] and errors[4]["index"] == 4 and "id" not in errors[4]
    assert [(e["section"], e["index"], e["id"]) for e in errors if "id" in e] == [
        ("items", 3, "bad-state"), ("previous", 0, "bad-state"),
    ]


def test_single_point_medium_partial_scope_and_dag_reopen_stdio(tmp_path):
    """Synthetic H2: change only the SP, not the optimizer or the gas H reference."""
    from chem_compute_core.recovery_receipts import build_completion_output_receipt

    old = roster(0, 0)
    old["items"] = [
        dict(id="opt", stages=["optimization"], structure_sha256=sha256(
            b"2\nsynthetic\nH 0 0 0\nH 0 0 0.90\n").hexdigest()),
        dict(id="sp", stages=["single_point"], structure_sha256=sha256(
            b"2\nsynthetic\nH 0 0 0\nH 0 0 0.74\n").hexdigest()),
        dict(id="gas-H", stages=["single_point"], role="reference", multiplicity=2,
             structure_sha256=sha256(b"1\nsynthetic\nH 0 0 0\n").hexdigest()),
        dict(id="unbound-freq", stages=["vibration"]),
    ]
    budget = deepcopy(old)
    budget["previous"] = old
    budget["items"][1]["environment"] = "CPCM(water)"
    budget["items"].reverse()
    budget["rates"] = dict(currency="CNY", source_ref="fixture", minor_per_stage={"single_point": 20})
    parent = dict(task_id="opt", run_id="run", attempt_id="one", state="COMPLETED",
                  gate_status="PENDING", completion_receipt=build_completion_output_receipt(
                      task_id="opt", run_id="run", attempt_id="one", output_refs=["synthetic/final.xyz"]
                  ).model_dump(mode="json"))
    child = dict(task_id="sp", state="STAGED", deps=["opt"])
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)

        def plan(spec, message):
            args = dict(tasks=[], efficiency=dict(budget=spec))
            return call_mcp_tool(server, TOOL, args, message)["efficiency"]["budget"]

        def dag(message):
            return call_mcp_tool(server, "chem_compute_campaign_plan_dag", dict(tasks=[parent, child]), message)

        budget["receipts"] = []
        for row in plan(old, 2)["details"]:
            digest = sha256(f"synthetic-{row['ids'][0]}".encode()).hexdigest()
            budget["receipts"].append(dict(review(row), result_id=row["ids"][0],
                                            artifact_sha256=digest, observed_sha256=digest))
        assert not dag(3)["ready_task_ids"]
        result = plan(budget, 4)
        parent["gate_status"] = "PASS"
        assert dag(5)["ready_task_ids"] == ["sp"]
        assert plan(budget, 6) == result
        assert result["required"] == dict(optimization=0, single_point=1, vibration=0)
        assert result["verified_reuse"] == dict(optimization=1, single_point=1, vibration=0)
        assert result["estimated_fee_minor"]["required"] is None and result["added"] is None
        assert result["status"] == "partial" and not result["submitted"]
        assert result["errors"][0]["id"] == "unbound-freq"
        comparison = result["bound_stage_comparison"]
        assert comparison["compared_demands"] == 3 and comparison["changed_demands"] == 1
        assert comparison["changed_required_unique"] == result["required"]
        changed, = comparison["changes"]
        assert (changed["index"], changed["previous_index"]) == (2, 1)
        assert changed["changed_fields"] == ["environment"]
        assert changed["key"] == next(r["key"] for r in result["details"] if r["ids"] == ["sp"])


def test_partial_changes_compare_only_unique_bound_pairs_and_deduplicate_shared_keys():
    old = roster(0, 0)
    row = dict(id="first", stages=["single_point"], structure_sha256="c"*64)
    old["items"] = [row, dict(row, id="second"), dict(row, id="duplicate"), dict(row, id="duplicate"),
                    dict(row, id="later"), dict(id="unbound", stages=["vibration"])]
    current = deepcopy(old)
    current["items"].pop(3)
    current["items"].pop(3)
    current["defaults"]["environment"] = "water"
    current.update(previous=old, detail_limit=1)
    first = preview(current)
    comparison = first["bound_stage_comparison"]
    assert comparison["compared_demands"] == comparison["changed_demands"] == 2
    assert comparison["changed_required_unique"]["single_point"] == 1
    assert comparison["changes"][0]["index"] == 0
    second = preview(dict(current, offset=comparison["next_offset"]))["bound_stage_comparison"]
    assert second["changes"][0]["index"] == 1 and second["next_offset"] is None
    reused = preview(dict(current, receipts=[review(first["details"][0])]))["bound_stage_comparison"]
    assert reused["changed_demands"] == 2 and not any(reused["changed_required_unique"].values())
    assert reused["changes"][0]["verified_reuse"]


def test_medium_receipt_aliases_are_not_independent_results_stdio(tmp_path):
    spec = roster(1, 0)
    spec["items"].append(dict(spec["items"][0], id="water", environment="CPCM(water)", stages=["single_point"]))
    spec["rates"] = dict(currency="CNY", source_ref="fixture", minor_per_stage=dict(zip(STAGES, (100, 20, 300), strict=True)))
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)

        def plan(i, receipts):
            args = dict(tasks=[], efficiency=dict(budget=dict(spec, receipts=receipts)))
            return call_mcp_tool(server, TOOL, args, i)["efficiency"]["budget"]

        jobs = plan(1, [])["details"]
        # Separate stage reviews of a combined output are not two claims for the same stage.
        joint = [dict(review(r), result_id=r["stage"]) for r in jobs if r["stage"] != "single_point"]
        gas, water = [dict(review(r), result_id=r["ids"][0], source_ref=r["ids"][0])
                      for r in sorted(jobs, key=lambda r: r["ids"]) if r["stage"] == "single_point"]
        duplicate = plan(2, [*joint, gas, dict(water, result_id=gas["result_id"])])
        assert duplicate["errors"][0]["reason"] == "conflicting_receipt"
        assert duplicate["verified_reuse"]["single_point"] == 0
        for i, claims in enumerate(([gas, water], [water, gas]), 3):
            conflict = plan(i, [*claims, *joint])
            assert conflict["status"] == "partial" and not conflict["submitted"]
            assert conflict["errors"] == [dict(
                section="receipts", index=1, stage="single_point", conflicting_index=0,
                reason="same_stage_artifact_conflict", next_action="verify_separate_artifacts_or_extracted_segments_before_rerun",
            )]
            assert conflict["verified_reuse"] == dict(optimization=1, single_point=0, vibration=1)
            assert conflict["estimated_fee_minor"]["required"] == 40
            assert all(not r["result_id"] for r in conflict["details"] if r["stage"] == "single_point")
        # Segments extracted and reviewed separately from the same source have distinct digests.
        segment = dict(water, source_ref=gas["source_ref"], artifact_sha256="b"*64, observed_sha256="b"*64)
        independent = plan(5, [*joint, gas, gas, segment])
        assert independent["status"] == "ok" and independent["estimated_fee_minor"]["required"] == 0


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_conditional_budget_reopens_molecular_children_stdio(tmp_path, engine):
    """Synthetic Gaussian and ORCA reviews; the molecular reader, not the budget, reopens files."""
    from test_molecular_thermal_handoff import _example, _outputs

    root = tmp_path / "project"
    root.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(root), CHEM_COMPUTE_EVIDENCE_ROOT=str(evidence))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = iter(range(2, 50))

        def molecular(**args):
            req = dict(server="visualization", tool="visualization_molecular_analysis",
                       arguments=dict(args, project_root=str(root)))
            receipt = call_mcp_tool(server, "chem_compute_call_tool", req, next(ids))
            assert receipt["call_status"] == "ok", receipt
            return receipt["result"].get("result", receipt["result"])

        (root / "oh.xyz").write_text("2\nOH\nO 0 0 0\nH 0.94 0 0\n2\nOH\nO 0 0 0\nH 1.04 0 0\n")
        req = _example(engine, "optimized_inputs")
        params = req["parameters"]
        opts = dict(smiles=params["smiles"], charge=0, multiplicity=2, rmsd_angstrom=0.001)
        if engine == "orca":
            opts.update(keywords="HF def2-SVP Opt", nprocs=params["nprocs"], maxcore_mb=params["maxcore_mb"])
        else:
            opts.update(route="#p HF/def2-SVP Opt", nprocshared=params["nprocshared"], memory=params["memory"])
        base = dict(operation="conformer_inputs", engine=engine, source_path="oh.xyz", output_stem="oh")
        opts["selection"] = molecular(**base, parameters=dict(opts, review_only=True))["selection"]
        seeds = molecular(**base, parameters=opts)["candidates"]
        policy = {k: params[k] for k in ("electronic_model", "single_point_model", "spin_tolerance")}
        policy.update(sources=[], geometry_review=dict(rmsd_angstrom=0.001))
        for i, seed in enumerate(seeds):
            path = f"opt-{i}.out"
            text = _outputs(engine, seed["candidate_id"])[0][0]
            (root / path).write_text(text.replace("0.97", "1.04") if i else text)
            policy["sources"].append(dict(engine=engine, path=path, candidate_id=seed["candidate_id"], level="SCF" if engine == "gaussian" else "FINAL"))

        def audit():
            return molecular(**base, parameters=dict(opts, review_only=True, workload_review=policy))["workload"]

        items, sources = [], []
        for i, parent in enumerate(audit()["candidates"]):
            params["optimization_source"] = parent["optimization_source"]
            child, = molecular(**req)["candidates"]
            if not i and engine == "orca":
                water = deepcopy(req)
                water["output_stem"] = "water"
                water["parameters"].update(
                    single_point_model=dict(params["single_point_model"], environment="Water", solvation_model="CPCM"),
                    single_point_approximation="solvent_on_gas_geometry", charge=0, multiplicity=2,
                    followup_kind="single_point",
                )
                aqueous, = molecular(**water)["candidates"]
            for role in ("frequency", "single_point"):
                stage = "vibration" if role == "frequency" else role
                model = policy["electronic_model" if role == "frequency" else "single_point_model"]
                deck = child["artifacts"][role]
                items.append(dict(id=f"{i}-{role}", structure_sha256=child["candidate_id"], stages=[stage],
                                  method=model["method"] + "/" + model["basis"], environment=model["environment"],
                                  input_sha256=deck["sha256"], charge=child["charge"], multiplicity=child["multiplicity"]))
                if not i or role == "frequency":  # Second SP has only an input.
                    path = f"{i}-{role}.out"
                    output = _outputs(engine, child["candidate_id"])[0][1 if role == "frequency" else 2]
                    if engine == "orca":
                        output = output.replace("def2-SVP Freq", "def2-SVP Freq NoAutoStart")
                        output = output.replace("def2-TZVP SP", "def2-TZVP SP NoAutoStart")
                    (root / path).write_text(output.replace("0.97", "1.04") if i else output)
                    sources.append(dict(child["review_sources"][role], input_path=deck["path"], path=path))
        policy["child_review"] = dict(sources=sources[::-1], max_rmsd_angstrom=0.001)

        def budget(receipts):
            return dict(defaults=dict(engine=engine, version="16" if engine == "gaussian" else "6.0", constraints="none"),
                        items=items[::-1], receipts=receipts)

        def plan(receipts):
            args = dict(tasks=[], efficiency=dict(budget=budget(receipts)))
            result = call_mcp_tool(server, TOOL, args, next(ids))
            assert not result["can_promote_to_success"]
            return result["efficiency"]["budget"]

        jobs = plan([])["details"]

        def budget_key(row):
            assert row["observed_input_sha256"] == row["expected_input_sha256"]
            stage = "vibration" if row["role"] == "frequency" else row["role"]
            job, = [j for j in jobs if j["stage"] == stage and j["structure_sha256"] == row["candidate_id"]
                    and j["input_sha256"] == row["expected_input_sha256"]]
            return job["key"]

        approved = []
        for row in audit()["child_inventory"]:
            assert row["status"] == "retained"
            pin = row["source"]
            # Explicit fixture decision for this exact key + output; retained alone is not acceptance.
            approved.append(dict(key=budget_key(row), structure_sha256=row["candidate_id"], source_ref=pin["path"],
                                 result_id=pin["expected_sha256"], artifact_sha256=pin["expected_sha256"],
                                 observed_sha256=pin["expected_sha256"], accepted=True, integrity_passed=True))
        before = plan(approved)
        assert before["required"] == dict(optimization=0, vibration=0, single_point=1)
        for job in before["details"]:
            if job["result_id"]:
                assert approved[job["receipt_index"]]["key"] == job["key"]
        # A retained log without its prior review cannot create acceptance.
        policy["budget"] = budget([])
        assert audit()["budget_handoff"]["receipts"] == []
        policy["budget"] = budget(approved[::-1])
        handoff = audit()["budget_handoff"]
        assert sorted(c["status"] for c in handoff["checks"]) == ["matched"] * 3 + ["missing"]
        assert not handoff["acceptance_independently_verified"]
        assert plan(handoff["receipts"])["required"] == before["required"]

        policy["child_review"]["sources"].append(dict(sources[0]))
        ambiguous = audit()["budget_handoff"]
        assert sorted(c["status"] for c in ambiguous["checks"]) == ["ambiguous", "matched", "matched", "missing"]
        assert len(ambiguous["receipts"]) == 2
        policy["child_review"]["sources"].pop()

        if engine == "orca":
            sp = root / "0-single_point.out"
            gas = sp.read_text()
            water_text = gas.replace("def2-TZVP SP", "def2-TZVP CPCM(Water) SP")
            sp.write_text(gas + water_text)
            source = next(r for r in sources if r["path"] == sp.name)
            source["segment_index"] = 0
            multi = audit()
            pin = next(r["source"] for r in multi["child_inventory"] if r["path"] == sp.name)
            assert pin["expected_segment_sha256"] == sha256(gas.encode()).hexdigest() != pin["expected_sha256"]
            assert plan(multi["budget_handoff"]["receipts"])["required"]["single_point"] == 2
            source.pop("segment_index")
            sp.write_text(gas)
            other = root / "other.out"
            other.write_text(water_text)
            policy["child_review"]["sources"].append(dict(
                aqueous["review_sources"]["single_point"], path=other.name,
                input_path=aqueous["artifacts"]["single_point"]["path"],
            ))
            mixed = audit()
            assert mixed["child_inventory"][-1]["reason"] == "followup_input_revision_mismatch"
            assert plan(mixed["budget_handoff"]["receipts"])["required"] == before["required"]
            policy["child_review"]["sources"].pop()

        path = root / "0-frequency.out"
        path.write_text(path.read_text().replace("0.97", "1.15"))
        assert plan(approved) == before  # Offline replay cannot see the edit.
        assert not before["reuse_basis"]["artifacts_reopened"]
        assert not before["reuse_basis"]["acceptance_independently_verified"]
        current = audit()
        assert current["reusable_child_counts"] == dict(frequency=1, single_point=1)
        failed, = [r for r in current["child_inventory"] if r["status"] != "retained"]
        assert failed["reason"] == "optimization_frequency_geometry_mismatch"
        handoff = current["budget_handoff"]
        assert sorted(c["status"] for c in handoff["checks"]) == ["changed", "matched", "matched", "missing"]
        revised = plan(handoff["receipts"])
        assert revised["errors"][0]["reason"] == "identity_mismatch"
        assert revised["unique"] == dict(optimization=0, single_point=2, vibration=2)
        assert revised["required"] == dict(optimization=0, single_point=1, vibration=1)


def test_budget_handoff_does_not_rebind_review_to_another_deck_source_or_version():
    from chem_compute_campaign.budget import molecular_budget_handoff

    spec = roster(1, 0)
    item, = spec["items"]
    item.update(input_sha256="c"*64, stages=["single_point"])
    job, = preview(spec)["details"]
    spec["receipts"] = [review(job)]
    settings = dict(charge=0, multiplicity=1, workload_review=dict(
        budget=spec, single_point_model=dict(method="PBE0", basis="def2-SVP", environment="gas")))
    child = dict(candidate_id=job["structure_sha256"], role="single_point", status="retained",
                 expected_input_sha256="c"*64, observed_input_sha256="c"*64,
                 source=dict(candidate_id=job["structure_sha256"], path="test",
                             expected_sha256="a"*64, expected_segment_sha256="a"*64))

    def check(expected):
        result = molecular_budget_handoff(settings, "orca", [child])
        assert not result["receipts"]
        assert {row["status"] for row in result["checks"]} == {expected}

    unknown = dict(child, status="unresolved", reason="missing_followup_input")
    del unknown["observed_input_sha256"]
    mixed = molecular_budget_handoff(settings, "orca", [child, unknown])
    assert not mixed["receipts"] and mixed["checks"][0]["status"] == "ambiguous"

    child["source"]["path"] = "other"
    check("mismatch")
    child["source"]["path"] = "test"
    child["observed_input_sha256"] = "b"*64
    check("mismatch")
    child["observed_input_sha256"] = "c"*64
    spec["items"].append(dict(item, id="second", version="6.1"))
    check("ambiguous")
    spec["items"].pop()
    spec["receipts"][0]["acceptance_withdrawn"] = True
    check("unreviewed")
