"""Slurm releases differ in whether sinfo -O appends requested suffixes."""

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate


def _row(*, sep="", name="node4", gres="gpu:a100:4", reason="none"):
    values = (name, "idle", "64", "0/64/0/64", "batch", gres, "gpu:a100:1(IDX:2)", reason)
    widths = (64, 16, 12, 48, 64, 256, 512, 128)
    return sep.join(value.ljust(width) for value, width in zip(values, widths, strict=True))


@pytest.mark.parametrize("separator", ["", "|"])
def test_gpu_rows_keep_usage_and_reason_in_single_observation(monkeypatch, separator):
    remote = load_mcp_module("servers.remote_cluster")
    calls = []

    def observe(args, command, **kwargs):
        calls.append(command)
        row = _row(sep=separator, reason="test | maintenance")
        return row + "\n", {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(remote, "remote_text_or_fixture", observe)
    result = remote.remote_node_status({"include_gpu": True})
    assert result["parse_status"] == "valid"
    assert len(calls) == 1 and "GresUsed:512|" in calls[0]
    node, = result["nodes"]
    assert node["node"] == "node4" and node["partitions"] == ["batch"]
    assert node["reason"] == "test | maintenance"
    assert node["gres"] == "gpu:a100:4" and node["gres_used"] == "gpu:a100:1(IDX:2)"
    assert node["eligible_for_full_node_submit"] and not result["can_promote_to_success"]


@pytest.mark.parametrize(("state", "allocation", "data", "capacity", "idle"), [
    ("mix", 20, "CoreSpecCount=4 CPUSpecList=0-3 ThreadsPerCore=1", 20, 0),
    ("mix", 16, "CPUEfctv=20 CoreSpecCount=4 CPUSpecList=0-3", 20, 4),
    ("mix", 19, "CPUSpecList=0-1,4,6 ThreadsPerCore=1", 20, 1),
    ("idle", 0, "CPUEfctv=20", 20, 20),
    ("mix", 8, "CoreSpecCount=4 ThreadsPerCore=2", 16, 8),
    ("drain", 0, "CPUEfctv=20", 20, 0),
    ("mix", 20, "CoreSpecCount=4 CPUSpecList=0-3 CPUEfctv=24", None, None),
    ("mix", 20, "CoreSpecCount=4 CPUSpecList=0-1 ThreadsPerCore=1", None, None),
    ("mix", 20, "CPUSpecList=0-2,2-3 ThreadsPerCore=1", None, None),
    ("mix", 20, "CPUEfctv=16", None, None),
    ("mix", 20, "CPUEfctv=unknown", None, None),
    ("mix", 20, "", None, None),
])
def test_effective_capacity_uses_one_specialization_source(state, allocation, data, capacity, idle):
    remote = load_mcp_module("servers.remote_cluster")
    cpu_state = f"{allocation}/{24-allocation}/0/24"
    info = f"node4|{state}|24|{cpu_state}|batch|none"
    control = f"NodeName=node4 CPUAlloc={allocation} CPUTot=24 {data}"
    result = remote.remote_node_status({"fixture_stdout": info + "\n__CHEM_NODE_CPU__\n" + control})
    node, = result["nodes"]
    assert node["cpu_state"] == cpu_state and node["cpus"] == "24"
    assert node["effective_cpus"] == capacity and node["schedulable_idle_cpus"] == idle
    assert result["parse_status"] == "valid"


@pytest.mark.parametrize("bad", ["missing", "changed", "duplicate", "truncated"])
def test_cpu_evidence_does_not_mask_a_partial_or_changed_snapshot(monkeypatch, bad):
    remote = load_mcp_module("servers.remote_cluster")

    def read(args, command, **kwargs):
        assert "sinfo " in command and "scontrol show node" in command
        info = "node4|mix|24|20/4/0/24|batch|none"
        row = "NodeName=node4 CPUAlloc=20 CPUTot=24 CPUEfctv=20"
        control = {"missing": "", "changed": row.replace("Alloc=20", "Alloc=19"),
                   "duplicate": row + "\n" + row, "truncated": row}[bad]
        return info + "\n__CHEM_NODE_CPU__\n" + control, {
            "status": "completed", "exit_code": 0, "stdout_truncated": bad == "truncated",
        }

    monkeypatch.setattr(remote, "remote_text_or_fixture", read)
    node, = remote.remote_node_status({})["nodes"]
    assert node["cpu_state"] == "20/4/0/24" and node["schedulable_idle_cpus"] is None


def test_slurm_configured_memory_is_independent_of_free_ram_and_cpu_specialization():
    remote = load_mcp_module("servers.remote_cluster")
    control = ("NodeName=old RealMemory=1 FreeMem=160000\n"
               "NodeName=full RealMemory=191200 FreeMem=210\n"
               "NodeName=bad RealMemory=N/A\n"
               "NodeName=dup RealMemory=2000\nNodeName=dup RealMemory=1000")
    info = "\n".join(f"{name}|idle|4|0/4/0/4|batch|none" for name in ("old", "full", "bad", "dup"))
    nodes = remote.remote_node_status({"fixture_stdout": info + "\n__CHEM_NODE_CPU__\n" + control})["nodes"]
    assert [n["slurm_real_memory_mib"] for n in nodes] == [1, 191200, None, None]
    assert all(n["effective_cpus"] is None for n in nodes)


def test_memory_policy_requires_a_positive_integer_and_verified_capacity(tmp_path):
    tool = "chem_compute_campaign_evaluate_resource_policy"
    args = skill_example("chem-real-compute-orchestration", tool, case="memory-capacity",
                         reference="workflows.md")
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as p:
        initialize_mcp(p)
        response = call_mcp_tool(p, tool, args, 2)
        assert [node["node"] for node in response["eligible_nodes"]] == ["big"]
        assert [r["reasons"] for r in response["rejected_nodes"]] == [
            ["node_memory_request_exceeds_real_memory"], ["node_real_memory_unknown"],
        ]
        args["policy"]["minimum_real_memory_mib"] = True
        assert call_mcp_tool(p, tool, args, 3)["status"] == "BLOCK"
        args["policy"].pop("minimum_real_memory_mib")
        assert len(call_mcp_tool(p, tool, args, 4)["eligible_nodes"]) == 3


def test_fixed_width_requires_exact_padding_and_complete_cpu_fields():
    remote = load_mcp_module("servers.remote_cluster")
    damaged = [_row()[:-1], _row() + "x", _row().replace("0/64/0/64", "0/64/x/64"), _row(name="x"*64)]
    nodes, failures = remote.parse_sinfo_rows_with_diagnostics("\n".join(damaged), columns=8)
    assert nodes == [] and failures == damaged
    nodes, failures = remote.parse_sinfo_rows_with_diagnostics(_row(gres="g"*256), columns=8)
    assert nodes[0]["gres"] is None and nodes[0]["gres_used"] is None
    assert failures == ["incomplete GRES fields: node4"]


def test_gpu_skill_fixed_width_with_partial_recovery(tmp_path):
    args = skill_example("chem-real-compute-orchestration", "remote_node_status")
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(process)
        assert args["server"] in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        query = dict(server=args["server"], tool=args["tool"], detail="full")
        schema = call_mcp_tool(process, "chem_compute_list_tools", query, 3)["tools"][0]
        args["arguments"]["fixture_stdout"] = _row() + "\n" + _row(name="node5")[:-40]
        validate(args["arguments"], schema["inputSchema"])
        partial = call_mcp_tool(process, "chem_compute_call_tool", args, 4)["result"]
        assert partial["parse_status"] == "partial" and partial["query"]["parse_failure_count"] == 1
        args["arguments"].update(nodes=[partial["nodes"][0]["node"]], fixture_stdout=(
            _row() + "\n__CHEM_NODE_CPU__\nNodeName=node4 CPUAlloc=0 CPUTot=64 CPUEfctv=60 CoreSpecCount=4"
        ))
        result = call_mcp_tool(process, "chem_compute_call_tool", args, 5)["result"]
        assert result["parse_status"] == "valid" and result["nodes"][0]["gres_used"] == "gpu:a100:1(IDX:2)"
        assert result["nodes"][0]["schedulable_idle_cpus"] == 60
        assert not result["can_promote_to_success"]
    finally:
        process.terminate()
        process.wait(timeout=10)
