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
        args["arguments"].update(nodes=[partial["nodes"][0]["node"]], fixture_stdout=_row())
        result = call_mcp_tool(process, "chem_compute_call_tool", args, 5)["result"]
        assert result["parse_status"] == "valid" and result["nodes"][0]["gres_used"] == "gpu:a100:1(IDX:2)"
        assert not result["can_promote_to_success"]
    finally:
        process.terminate()
        process.wait(timeout=10)
