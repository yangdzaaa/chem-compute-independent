"""Discovery should return just the requested schemas without loading unrelated engines."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from errno import ENOSPC, EROFS
from hashlib import sha256
from itertools import count
from threading import Barrier

import jsonschema
import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    instrumented_router,
    mcp_request,
    router_stdio_parameters,
    skill_example,
    start_mcp_server,
)


def test_inline_msd_reuses_execution_and_keeps_current_receipts(tmp_path, monkeypatch):
    request = skill_example(
        "chem-real-compute-orchestration",
        "md_analysis_diffusion_from_msd",
        case="reusable-inline-msd",
    )
    env = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
    )
    with ExitStack() as stack:
        clients = []
        original_version = None
        for _ in range(2):
            proc = stack.enter_context(start_mcp_server("compute", env_overrides=env))
            stack.callback(proc.terminate)
            original_version = initialize_mcp(proc)["result"]["serverInfo"]["version"]
            assert (
                request["server"]
                in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            )
            found = call_mcp_tool(
                proc,
                "chem_compute_list_tools",
                dict(
                    detail="full",
                    selections={
                        "compute": ["chem_compute_call_tool"],
                        request["server"]: [request["tool"]],
                    },
                ),
                3,
            )
            router, tool = found["tools"]
            assert tool["execution_reuse_available"] and tool["local_batch"]
            jsonschema.validate(request, router["inputSchema"])
            for row in request["batch"]:
                jsonschema.validate(request["arguments"] | row["arguments"], tool["inputSchema"])
            clients.append(proc)

        def call(proc, args, rid=4):
            reply = mcp_request(
                proc,
                dict(
                    jsonrpc="2.0",
                    method="tools/call",
                    id=rid,
                    params={
                        "name": "chem_compute_call_tool",
                        "arguments": args,
                    },
                ),
            )["result"]
            return json.loads(reply["content"][0]["text"]), reply["structuredContent"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(call, proc, request) for proc in clients]
            pairs = [future.result(timeout=15) for future in futures]
        assert all(text == data for text, data in pairs)
        rows = [row for _, data in pairs for row in data["result"]["items"]]
        assert sum(row["handler_executed"] for row in rows) == 1
        assert sum(row.get("execution_reused", False) for row in rows) == 3
        assert len({row["run_id"] for row in rows}) == 4
        assert all(row["result"] == rows[0]["result"] for row in rows)
        fit = rows[0]["result"]["msd_fit_diagnostics"]
        assert fit["candidate_diffusion_cm2_s"] == pytest.approx(1e-4 / 6)
        assert fit["qualification"] == "not_evaluated"
        pins = {row["id"]: row["result_version"] for row in rows}
        bad = dict(id="bad", arguments={"msd": [0, 1]})
        changed = dict(request, batch=[request["batch"][0], bad], known_result_versions=pins)
        text, partial = call(clients[1], dict(changed, text_mode="summary"), 5)
        retained, rejected = partial["result"]["items"]
        assert (
            retained["result_reused"]
            and retained["execution_reused"]
            and retained["result"] is None
        )
        assert rejected["result_status"] == "failed"
        assert text["unsuccessful_items"] == [rejected]
        assert text["execution_reused_count"] == 1
        _, repeated_failure = call(clients[1], changed, 6)
        assert repeated_failure["result"]["items"][1]["handler_executed"]
        _, projected = call(clients[1], dict(request, fields=["analysis_kind"]), 7)
        assert all(row["execution_reused"] for row in projected["result"]["items"])
        assert "msd_fit_diagnostics" not in projected["result"]["items"][0]["result"]
        _, restored = call(clients[1], request, 8)
        assert restored["result"]["items"][0]["result"] == rows[0]["result"]
        _, controlled = call(clients[1], dict(request, execution_mode="controlled"), 9)
        assert controlled["result_status"] == "failed"
        assert all(not row.get("execution_reused") for row in controlled["result"]["items"])

        (slot,) = (tmp_path / "mcp-inline-reads").glob("*.json")
        slot.write_text("truncated")
        _, repaired = call(clients[1], request, 10)
        assert sum(row["handler_executed"] for row in repaired["result"]["items"]) == 1
        assert repaired["result"]["items"][0]["result"] == rows[0]["result"]
        _, updated = call(
            clients[1],
            dict(
                request,
                known_result_versions=pins,
                batch=[dict(id="first", arguments={"msd": [0, 2, 4, 6, 8]}), request["batch"][1]],
            ),
            11,
        )
        first, second = updated["result"]["items"]
        assert first["handler_executed"] and first["result_version"] != pins["first"]
        assert first["result"]["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] == pytest.approx(
            2e-4 / 6
        )
        assert second["execution_reused"] and second["result_reused"]

        another_project = tmp_path / "another-project"
        another_project.mkdir()
        isolated_cases = [
            dict(env, CHEM_COMPUTE_PROJECT_ROOT=str(another_project)),
            dict(env, CHEM_COMPUTE_SOURCE_COMMIT="another-version"),
        ]
        portable_root = os.environ.get("CHEM_COMPUTE_TEST_PORTABLE_ROOT")
        portable_override = None
        if portable_root:
            from tools.mcp import install_portable_mcp as installer

            portable_override = installer.install(tmp_path / "another-version-release")
            changed = portable_override / "tools/mcp/servers/services.py"
            updated = changed.read_bytes() + b"\n# second installed runtime\n"
            changed.write_bytes(updated)
            manifest_path = portable_override / "install-manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            manifest["files"]["tools/mcp/servers/services.py"] = {
                "sha256": sha256(updated).hexdigest(),
                "bytes": len(updated),
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        for isolated in isolated_cases:
            if isolated.get("CHEM_COMPUTE_SOURCE_COMMIT") and portable_override:
                with monkeypatch.context() as context:
                    context.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(portable_override))
                    proc = stack.enter_context(start_mcp_server("compute", env_overrides=isolated))
            else:
                proc = stack.enter_context(start_mcp_server("compute", env_overrides=isolated))
            stack.callback(proc.terminate)
            version = initialize_mcp(proc)["result"]["serverInfo"]["version"]
            if isolated.get("CHEM_COMPUTE_SOURCE_COMMIT"):
                assert version != original_version
            assert (
                request["server"]
                in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            )
            found = call_mcp_tool(
                proc,
                "chem_compute_list_tools",
                dict(
                    server=request["server"],
                    tool=request["tool"],
                    detail="full",
                ),
                3,
            )
            jsonschema.validate(
                request["arguments"] | request["batch"][0]["arguments"],
                found["tools"][0]["inputSchema"],
            )
            _, response = call(proc, request)
            assert sum(row["handler_executed"] for row in response["result"]["items"]) == 1
            assert response["result"]["items"][0]["result"] == rows[0]["result"]


def test_stdio_initializes_then_retries_a_failed_registration(tmp_path):
    import os
    import subprocess
    import sys

    from _mcp_test_helpers import ROOT

    env = dict(
        os.environ,
        CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        PYTHONPATH=os.pathsep.join(
            map(str, [ROOT / "tools/mcp", *sorted((ROOT / "packages").glob("*/src"))])
        ),
    )
    script = """
import os, runpy
from pathlib import Path
import mcp_sdk_requests
dispatch = mcp_sdk_requests.dispatch_tools
marker = Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]) / "catalog-attempts"
def checked(server, build):
    if server == "compute":
        attempts = marker.read_text() if marker.exists() else ""
        marker.write_text(attempts + "x")
        if not attempts:
            raise ModuleNotFoundError("fixture registration dependency unavailable")
    return dispatch(server, build)
mcp_sdk_requests.dispatch_tools = checked
runpy.run_path("tools/mcp/chem_mcp_server.py", run_name="__main__")
"""
    with ExitStack() as stack:
        proc = stack.enter_context(
            subprocess.Popen(
                [sys.executable, "-B", "-c", script],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )
        stack.callback(proc.terminate)
        initialize_mcp(proc)
        attempts = tmp_path / "catalog-attempts"
        assert not attempts.exists()
        req = dict(jsonrpc="2.0", method="tools/list", params={})
        assert "error" in mcp_request(proc, dict(req, id=2))
        res = mcp_request(proc, dict(req, id=3))
        names = {tool["name"] for tool in res["result"]["tools"]}
        assert {"chem_compute_list_tools", "chem_compute_call_tool"} <= names
        assert attempts.read_text() == "xx"
        servers = call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 4)
        assert "vasp" in servers["servers"]
        found = call_mcp_tool(
            proc,
            "chem_compute_list_tools",
            dict(
                server="vasp",
                tool="vasp_kpoints_plan",
                detail="full",
            ),
            5,
        )
        assert found["tools"][0]["execution_reuse_available"]
        assert attempts.read_text() == "xx"


def test_skill_spectrum_batch_delta_details_and_recovery(tmp_path):
    args = skill_example(
        "chem-real-compute-orchestration", "spectroscopy_broaden_ir", case="inline-infrared-batch"
    )
    env = dict(
        CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path),
    )
    with ExitStack() as stack:

        def session():
            proc = stack.enter_context(start_mcp_server("compute", env_overrides=env))
            stack.callback(proc.terminate)
            initialize_mcp(proc)
            servers = call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)
            assert "spectroscopy" in servers["servers"]
            selections = {
                "compute": ["chem_compute_call_tool"],
                "spectroscopy": ["spectroscopy_broaden_ir", "spectroscopy_export_xy"],
                "vasp": ["vasp_kpoints_plan"],
                "md-analysis": ["md_analysis_diffusion_from_msd"],
            }
            schemas = call_mcp_tool(
                proc,
                "chem_compute_list_tools",
                dict(selections=selections, detail="full"),
                3,
            )["tools"]
            router, spectrum, output, *_ = schemas
            assert len(schemas) == 5 and spectrum["execution_reuse_available"]
            assert not output.get("execution_reuse_available") and not output.get("local_batch")
            jsonschema.validate(args, router["inputSchema"])
            for row in args["batch"]:
                jsonschema.validate(args["arguments"] | row["arguments"], spectrum["inputSchema"])
            return proc

        def call(proc, arguments, request_id):
            reply = mcp_request(
                proc,
                dict(
                    jsonrpc="2.0",
                    method="tools/call",
                    id=request_id,
                    params=dict(name="chem_compute_call_tool", arguments=arguments),
                ),
            )["result"]
            return json.loads(reply["content"][0]["text"]), reply["structuredContent"]

        first = session()
        second = session()
        _, original = call(first, args, 4)
        items = original["result"]["items"]
        assert [row["result"]["point_count"] for row in items] == [41, 21]
        pins = {row["id"]: row["result_version"] for row in items}
        failed_args = dict(
            args,
            known_result_versions=pins,
            batch=[
                args["batch"][0],
                dict(id="coarse", arguments={"step": 0}),
            ],
        )
        summary, failed = call(second, failed_args, 4)
        fine, coarse = failed["result"]["items"]
        assert fine["execution_reused"] and fine["result_reused"]
        assert coarse["result"]["blockers"] == ["invalid_spectrum_grid"]
        assert summary["unsuccessful_items"] == [coarse]
        replay = dict(args, batch=args["batch"][1:], text_mode="full")
        replay.pop("fields")
        serialized, detailed = call(second, replay, 5)
        assert serialized == detailed
        (detail,) = detailed["result"]["items"]
        assert detail["execution_reused"]
        assert detail["result"]["xy"][10] == [1000, 2]
        assert not detailed["stage_response"]["scientific_qualification_passed"]
        _, denied = call(second, dict(args, tool="spectroscopy_export_xy"), 6)
        assert not denied["handler_executed"]


def _local_router(project):
    return router_stdio_parameters(
        project, CHEM_COMPUTE_AUTHORITY_DB="", CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
        PYTHONDONTWRITEBYTECODE="1",
    )


def test_inline_cache_recovers_if_stdio_writer_is_killed(tmp_path):
    from time import monotonic, sleep

    from _mcp_test_helpers import mcp_notification

    request = skill_example(
        "chem-real-compute-orchestration",
        "md_analysis_diffusion_from_msd",
        case="reusable-inline-msd",
    )
    params = _local_router(tmp_path)
    with ExitStack() as stack:
        writer = stack.enter_context(
            instrumented_router(
                params,
                """
import os
from pathlib import Path
from time import sleep
import mcp_read_cache
save = mcp_read_cache._write
def paused(path, key, result):
    path.with_suffix(".tmp").write_bytes(b"unfinished")
    (Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]) / "writing").touch()
    sleep(20)
    save(path, key, result)
mcp_read_cache._write = paused
""",
            )
        )
        stack.callback(writer.kill)
        reader = stack.enter_context(start_mcp_server("compute", env_overrides=params.env))
        stack.callback(reader.terminate)
        versions = []
        for proc in (writer, reader):
            initialize_mcp(proc)
            servers = call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)
            assert request["server"] in servers["servers"]
            found = call_mcp_tool(
                proc,
                "chem_compute_list_tools",
                dict(
                    server=request["server"],
                    tool=request["tool"],
                    detail="full",
                ),
                3,
            )
            jsonschema.validate(
                request["arguments"] | request["batch"][0]["arguments"],
                found["tools"][0]["inputSchema"],
            )
            versions.append(found["tools"][0]["schema_version"])
        assert versions[0] == versions[1]
        payload = dict(name="chem_compute_call_tool", arguments=request)
        mcp_notification(writer, dict(jsonrpc="2.0", method="tools/call", id=4, params=payload))
        gate = tmp_path / "writing"
        deadline = monotonic() + 10
        while not gate.exists() and monotonic() < deadline:
            sleep(0.01)
        assert gate.exists()
        mcp_notification(reader, dict(jsonrpc="2.0", method="tools/call", id=4, params=payload))
        writer.kill()
        writer.wait(timeout=5)
        assert reader.stdout is not None
        reply = json.loads(reader.stdout.readline())["result"]["structuredContent"]
        rows = reply["result"]["items"]
        assert sum(row["handler_executed"] for row in rows) == 1
        assert sum(row.get("execution_reused", False) for row in rows) == 1
        assert not list((tmp_path / "mcp-inline-reads").glob("*.tmp"))


@pytest.mark.parametrize("saturate", [False, True], ids=["one-cancellation", "saturated"])
def test_cancelled_local_batch_drops_remaining_work(tmp_path, saturate):
    import os
    import subprocess
    import sys
    from select import select
    from time import monotonic, sleep

    from _mcp_test_helpers import ROOT, mcp_notification

    env = dict(
        os.environ,
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
        PYTHONPATH=os.pathsep.join(
            map(str, [ROOT / "tools/mcp", *sorted((ROOT / "packages").glob("*/src"))])
        ),
    )
    with subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            """
import os, runpy
from pathlib import Path
from time import monotonic, sleep
import mcp_router_call
root = Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"])
dispatch = mcp_router_call._dispatch_domain_call
def pause(args, **kwargs):
    mesh = args["arguments"].get("mesh")
    if mesh and mesh[0] >= 7:
        (root / f"item-{mesh[0]}").touch()
    if mesh == [7, 7, 1]:
        until = monotonic() + 10
        while not (root / "release").exists() and monotonic() < until:
            sleep(0.01)
    return dispatch(args, **kwargs)
mcp_router_call._dispatch_domain_call = pause
runpy.run_path("tools/mcp/chem_mcp_server.py", run_name="__main__")
""",
        ],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            initialize_mcp(proc)
            assert (
                "vasp"
                in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            )
            schema = call_mcp_tool(
                proc,
                "chem_compute_list_tools",
                dict(
                    server="vasp",
                    tool="vasp_kpoints_plan",
                    detail="full",
                ),
                3,
            )["tools"][0]["inputSchema"]
            arguments = dict(strategy="gamma", mesh=[7, 7, 1])
            jsonschema.validate(arguments, schema)
            batch = dict(
                server="vasp",
                tool="vasp_kpoints_plan",
                arguments={"strategy": "gamma"},
                batch=[dict(id=str(n), arguments=dict(mesh=[n, n, 1])) for n in range(7, 20)],
            )
            mcp_notification(
                proc,
                dict(
                    jsonrpc="2.0",
                    id=4,
                    method="tools/call",
                    params=dict(
                        name="chem_compute_call_tool",
                        arguments=batch,
                    ),
                ),
            )
            gate = tmp_path / "item-7"
            deadline = monotonic() + 5
            while not gate.exists() and monotonic() < deadline:
                sleep(0.01)
            assert gate.exists()
            ids = [4]
            if saturate:
                for rid in range(6, 14):
                    ids.append(rid)
                    mcp_notification(
                        proc,
                        dict(
                            jsonrpc="2.0",
                            method="tools/call",
                            id=rid,
                            params=dict(name="chem_compute_call_tool", arguments=batch),
                        ),
                    )
                assert proc.stdout is not None and select([proc.stdout], [], [], 5)[0]
                overflow = json.loads(proc.stdout.readline())
                ids.remove(overflow["id"])
                body = overflow["result"]["structuredContent"]
                assert not body["handler_executed"]
                assert body["error"]["code"] == "local_batch_busy"
                assert body["error"]["retryable"]
                assert mcp_request(proc, dict(jsonrpc="2.0", method="ping", id=14))["id"] == 14
            for rid in sorted(ids, reverse=True):
                mcp_notification(
                    proc,
                    dict(
                        jsonrpc="2.0",
                        method="notifications/cancelled",
                        params={"requestId": rid},
                    ),
                )
                assert proc.stdout is not None and select([proc.stdout], [], [], 5)[0]
                cancelled = json.loads(proc.stdout.readline())
                assert (
                    cancelled["id"] == rid and cancelled["error"]["message"] == "Request cancelled"
                )
            if saturate:
                (tmp_path / "release").touch()
            other = dict(batch, batch=[dict(id="other", arguments={"mesh": [2, 2, 1]})])
            received = call_mcp_tool(proc, "chem_compute_call_tool", other, 5)
            assert received["result"]["items"][0]["result"]["mesh"] == [2, 2, 1]
            (tmp_path / "release").touch()
            assert proc.stdin is not None
            proc.stdin.close()
            proc.wait(timeout=10)
            assert [path.name for path in tmp_path.glob("item-*")] == ["item-7"]
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def test_named_schema_survives_restart_and_cache_damage(tmp_path):
    selection = {
        "selections": {"vasp": ["vasp_kpoints_plan"], "compute": ["chem_compute_project_status"]}
    }

    def session(*requests):
        process = start_mcp_server(
            "compute",
            env_overrides={
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            },
        )
        try:
            initialize_mcp(process)
            return [
                call_mcp_tool(process, "chem_compute_list_tools", query, i)
                for i, query in enumerate(requests, 2)
            ]
        finally:
            process.kill()
            process.wait()

    (first,) = session(selection)
    assert first["tool_count"] == 2
    conditional = dict(selection, if_schema_version=first["schema_version"])
    same, full, forced, controlled = session(
        conditional,
        selection,
        dict(conditional, refresh=True),
        dict(selection, execution_mode="controlled"),
    )
    assert same["schema_reused"] and same["not_modified"] and same["tools"] == []
    assert full["schema_reused"] and full["tools"] == first["tools"]
    assert not forced.get("schema_reused") and forced["tools"] == first["tools"]
    assert not controlled.get("schema_reused")
    slots = sorted((tmp_path / "mcp-schemas").glob("*.json"))
    assert len(slots) == 2
    slots[0].write_bytes(slots[0].read_bytes()[:127])
    (recovered,) = session(selection)
    assert recovered["schema_cache_hits"] == 1 and recovered["tools"] == first["tools"]
    (reread,) = session(selection)
    assert reread["schema_cache_hits"] == 2 and reread["tools"] == first["tools"]


def test_batch_uses_one_domain_registry_and_recovers_after_provider_failure(monkeypatch):
    router = load_mcp_module("mcp_router_call")
    dispatch = router.dispatch_tools
    looked_up = []
    unavailable = True
    args = dict(
        server="vasp",
        tool="vasp_kpoints_plan",
        arguments={"strategy": "gamma"},
        batch=[dict(id=str(n), arguments={"mesh": [n, n, 1]}) for n in range(1, 5)],
        max_workers=2,
    )

    def register(server, builder):
        looked_up.append(server)
        if unavailable:
            raise ModuleNotFoundError("fixture optional provider missing")
        return dispatch(server, builder)

    monkeypatch.setattr(router, "dispatch_tools", register)
    partial = router.chem_compute_call_tool(args)
    assert looked_up == ["vasp"]
    assert partial["result_status"] == "failed"
    for item in partial["result"]["items"]:
        assert item["handler_executed"] is False
        assert item["error"]["code"] == "domain_catalog_unavailable"
        assert item["error"]["details"]["next_call"]["arguments"]["tool"] == args["tool"]
    unavailable = False
    resumed = router.chem_compute_call_tool(args)
    assert looked_up == ["vasp", "vasp"]
    assert [item["result"]["mesh"][0] for item in resumed["result"]["items"]] == [1, 2, 3, 4]


def test_skill_grouped_schema_and_client_versions_over_two_stdio_processes(tmp_path):
    example = skill_example(
        "chem-real-compute-orchestration",
        "chem_compute_list_tools",
        case="grouped-schema-reuse",
    )
    environment = {
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
    }

    with ExitStack() as stack:

        def start():
            proc = stack.enter_context(start_mcp_server("compute", env_overrides=environment))
            stack.callback(proc.terminate)
            initialize_mcp(proc)
            assert (
                "vasp"
                in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            )
            return proc

        first_process = start()
        original = call_mcp_tool(first_process, "chem_compute_list_tools", example, 3)
        assert original["status"] == "ok" and original["tool_count"] == 2
        assert all(
            {"inputSchema", "outputSchema", "defaults", "schema_version"} <= row.keys()
            for row in original["tools"]
        )
        direct = "chem_compute_project_status"
        known = {row["server"]: {row["name"]: row["schema_version"]} for row in original["tools"]}
        known["vasp"]["vasp_validate_input_set"] = "0" * 64
        edited = {
            "selections": {
                "vasp": ["vasp_kpoints_plan", "vasp_validate_input_set"],
                "compute": [direct],
            },
            "detail": "full",
        }
        second_process = start()
        registration = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            {
                "server": "chem-compute",
                "tool": "chem_compute_list_tools",
            },
            3,
        )["tools"][0]
        assert "known_tool_versions" in registration["inputSchema"]["properties"]
        assert "reused_tools" in registration["outputSchema"]["properties"]
        request = dict(edited, known_tool_versions=known)
        jsonschema.validate(request, registration["inputSchema"])
        partial = call_mcp_tool(second_process, "chem_compute_list_tools", request, 4)
        jsonschema.validate(partial, registration["outputSchema"])
        assert partial["invalidated_tools"] == [
            dict(server="vasp", name="vasp_validate_input_set", reason="version_mismatch")
        ]
        assert partial["schema_cache_hits"] == 2 and partial["tool_count"] == 1
        assert [row["position"] for row in partial["reused_tools"]] == [0, 2]
        retained = {
            (row["server"], row["name"], row["schema_version"]): row for row in original["tools"]
        }
        merged = partial["tools"].copy()
        for hit in partial["reused_tools"]:
            merged.insert(
                hit["position"], retained[hit["server"], hit["name"], hit["schema_version"]]
            )
        full = call_mcp_tool(second_process, "chem_compute_list_tools", edited, 5)
        assert full["tools"] == merged and full["schema_version"] == partial["schema_version"]
        alias_request = dict(
            request,
            selections={
                "chem-vasp": ["mcp__chem_vasp__vasp_kpoints_plan"],
                "chem-compute": [direct],
            },
        )
        aliased = call_mcp_tool(second_process, "chem_compute_list_tools", alias_request, 11)
        assert aliased["tool_count"] == 0 and aliased["schema_cache_hits"] == 2
        assert [
            (row["server"], row["name"], row["position"]) for row in aliased["reused_tools"]
        ] == [
            ("vasp", "vasp_kpoints_plan", 0),
            ("compute", direct, 1),
        ]
        conditional = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            dict(
                edited,
                if_schema_version=full["schema_version"],
            ),
            6,
        )
        assert conditional["not_modified"] and not conditional["tools"]
        invalid = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            dict(
                request,
                if_schema_version=full["schema_version"],
            ),
            7,
        )
        assert invalid["error"]["code"] == "invalid_tool_versions"
        unavailable = call_mcp_tool(
            second_process,
            "chem_compute_list_tools",
            dict(
                request,
                selections={"vasp": ["vasp_kpoints_pln"]},
            ),
            8,
        )
        assert unavailable["error"]["code"] == "unknown_tool" and not unavailable["tools"]
        recovery = call_mcp_tool(
            second_process,
            **{
                "name": unavailable["next_call"]["tool"],
                "arguments": unavailable["next_call"]["arguments"],
                "request_id": 9,
            },
        )
        assert recovery["tools"][0]["schema_version"] == known["vasp"]["vasp_kpoints_plan"]
        rebuilt = call_mcp_tool(
            second_process, "chem_compute_list_tools", dict(request, refresh=True), 10
        )
        assert rebuilt["tools"] == merged and rebuilt["reused_tools"] == []


def test_skill_catalog_pages_exact_recovery_and_detail_binding(tmp_path):
    request = skill_example(
        "chem-real-compute-orchestration", "chem_compute_list_tools", case="paged-capability-search"
    )
    environment = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path)
    )
    with ExitStack() as stack:

        def call_from(root):
            process = stack.enter_context(
                start_mcp_server(
                    "compute",
                    env_overrides=environment
                    | {
                        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root),
                    },
                )
            )
            stack.callback(process.terminate)
            initialize_mcp(process)
            ids = iter(range(2, 100))
            assert (
                "vasp"
                in call_mcp_tool(
                    process, "chem_compute_list_servers", {"compact": True}, next(ids)
                )["servers"]
            )
            return lambda args: call_mcp_tool(process, "chem_compute_list_tools", args, next(ids))

        call = call_from(tmp_path)
        first = call(request)
        assert first["tool_count"] == 2 and first["match_count"] > 2
        assert all("inputSchema" not in row for row in first["tools"])
        pages = first["tools"].copy()
        next_call = first["next_call"]
        while next_call:
            page = call(next_call["arguments"])
            assert page["catalog_version"] == first["catalog_version"]
            pages.extend(page["tools"])
            next_call = page.get("next_call")
        expected = []
        for server in ("compute", "vasp"):
            index = call(dict(server=server, stage="prepare", detail="index"))
            expected.extend((server, row["name"]) for row in index["tools"])
        assert [(row["server"], row["name"]) for row in pages] == expected
        restarted = call_from(tmp_path)
        cursor = first["next_call"]["arguments"]
        original_page = call(cursor)
        known_page = {}
        for item in original_page["tools"][:1]:
            known_page.setdefault(item["server"], {})[item["name"]] = item["schema_version"]
        read_delta = dict(cursor, known_tool_versions=known_page)
        delta = restarted(read_delta)
        assert delta == restarted(read_delta)
        assert delta["reused_tools"][0]["position"] == 0
        assert [original_page["tools"][0], *delta["tools"]] == original_page["tools"]

        remaining = original_page["tools"][0]
        known_pages = {}
        for item in (pages[0], remaining):
            known_pages.setdefault(item["server"], {})[item["name"]] = item["schema_version"]
        known_pages["compute"]["retired_fixture_tool"] = "0" * 64
        initial = call(dict(request, known_tool_versions=known_pages))
        assert [row["name"] for row in initial["reused_tools"]] == [pages[0]["name"]]
        assert initial["invalidated_tools"] == [
            dict(server="compute", name="retired_fixture_tool", reason="unavailable")
        ]
        follow = initial["next_call"]["arguments"]
        assert follow["known_tool_versions"] == known_page
        assert restarted(follow) == delta
        row = pages[0]
        exact = dict(server=row["server"], tool=row["name"], detail="full")
        summary = call(dict(exact, detail="summary"))["tools"][0]
        inputs = call(dict(exact, detail="input"))["tools"][0]
        contract = call(dict(exact, detail="contract"))["tools"][0]
        assert "outputSchema" in contract and "examples" not in contract
        for partial in (row, summary, inputs, contract):
            known = {row["server"]: {row["name"]: partial["schema_version"]}}
            changed = call(dict(exact, known_tool_versions=known))
            assert changed["invalidated_tools"][0]["reason"] == "version_mismatch"
            assert changed["tools"][0]["inputSchema"] == inputs["inputSchema"]
            assert "outputSchema" in changed["tools"][0] and changed["reused_tools"] == []
            assert changed["tools"][0]["outputSchema"] == contract["outputSchema"]
        full = changed["tools"][0]
        isolated = call_from(tmp_path / "other")
        pin = {row["server"]: {row["name"]: full["schema_version"]}}
        updated = isolated(dict(exact, known_tool_versions=pin))
        assert updated["reused_tools"] == [] and "schema_cache_hits" not in updated
        assert updated["tools"][0]["inputSchema"] == full["inputSchema"]
        restart = isolated(first["next_call"]["arguments"])
        assert restart["error"]["code"] == "catalog_version_mismatch"
        assert isolated(restart["next_call"]["arguments"])["offset"] == 0
        bad = call(
            dict(search_servers=["chem-compute", "vasp"], query="chem_compute_project_statuus")
        )
        assert bad["empty_reason"] == "query_matches_no_tools"
        corrected = call(bad["next_call"]["arguments"])
        assert corrected["tools"][0]["name"] == "chem_compute_project_status"
        corrections = call(
            dict(
                selections={
                    "vasp": ["vasp_kpoints_pln"],
                    "gaussian": ["gaussian_parse_log_summry"],
                },
                detail="input",
            )
        )
        assert corrections["error"]["code"] == "unknown_tool"
        repaired = call(corrections["correction_call"]["arguments"])
        assert [row["name"] for row in repaired["tools"]] == [
            "vasp_kpoints_plan",
            "gaussian_parse_log_summary",
        ]


def test_cross_process_cache_recovery_and_project_scope(tmp_path):
    request = {"server": "vasp", "tool": "vasp_kpoints_plan", "detail": "full"}
    cache_directory = tmp_path / "mcp-schemas"
    root = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    project = str(tmp_path / "first")

    def run(process, query, rid=2):
        return call_mcp_tool(process, "chem_compute_list_tools", query, rid)

    with ExitStack() as stack:

        def start(project_root, extra=None):
            process = stack.enter_context(
                start_mcp_server(
                    "compute",
                    env_overrides={
                        **root,
                        "CHEM_COMPUTE_PROJECT_ROOT": project_root,
                        **(extra or {}),
                    },
                )
            )
            stack.callback(process.terminate)
            initialize_mcp(process)
            return process

        writers = [start(project), start(project)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(run, process, dict(request, refresh=True)) for process in writers
            ]
            original, parallel = [future.result(timeout=15) for future in futures]
        assert original == parallel
        (slot,) = cache_directory.glob("*.json")
        assert list(cache_directory.iterdir()) == [slot]
        same = run(start(project), request)
        assert same["schema_cache_hits"] == 1 and same["tools"] == original["tools"]
        known = {"vasp": {"vasp_kpoints_plan": same["tools"][0]["schema_version"]}}
        different = run(start(str(tmp_path / "second")), dict(request, known_tool_versions=known))
        assert not different.get("schema_reused") and different["reused_tools"] == []
        assert different["tools"][0]["inputSchema"] == same["tools"][0]["inputSchema"]
        assert different["schema_version"] != same["schema_version"]
        returned = run(start(project), dict(request, known_tool_versions=known))
        assert returned["schema_cache_hits"] == 1 and returned["tool_count"] == 0
        assert returned["reused_tools"][0]["call_with"] == "chem_compute_call_tool"
        wrong_mode = run(
            start(project), dict(request, known_tool_versions=known, execution_mode="controlled")
        )
        assert wrong_mode["execution_mode"] == "controlled" and wrong_mode["reused_tools"] == []
        cache_directory.chmod(0o755)
        refused = run(start(project), request)
        assert not refused.get("schema_reused") and refused["tools"] == original["tools"]
        assert cache_directory.stat().st_mode & 0o777 == 0o755


def test_compact_discovery_over_stdio(tmp_path):
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        },
    )
    try:
        initialize_mcp(process)
        legacy = call_mcp_tool(process, "chem_compute_list_servers", {}, 2)
        brief = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 3)
        assert brief["servers"] == legacy["servers"]
        assert len(json.dumps(brief)) < len(json.dumps(legacy)) / 3
        for server in brief["servers"]:
            assert brief["shared_metadata"] == legacy["server_metadata"][server]
        selections = {
            "vasp": ["vasp_kpoints_plan", "vasp_validate_input_set"],
            "remote": ["remote_slurm_queue"],
            "chem-compute": ["chem_compute_project_status"],
        }
        args = {"selections": selections}
        result = call_mcp_tool(process, "chem_compute_list_tools", args, 4)
        assert result["detail"] == "input" and result["tool_count"] == 4
        assert [r["server"] for r in result["tools"]] == [
            "vasp",
            "vasp",
            "remote-cluster",
            "compute",
        ]
        for idx, row in enumerate(result["tools"]):
            server = row["server"]
            assert row["call_with"] == (
                "direct" if server == "compute" else "chem_compute_call_tool"
            )
            query = {"server": server, "tool": row["name"], "detail": "full"}
            old = call_mcp_tool(process, "chem_compute_list_tools", query, 5 + idx)
            assert row["inputSchema"] == old["tools"][0]["inputSchema"]
            assert "examples" not in row and "outputSchema" not in row
    finally:
        process.kill()
        process.wait()


def test_exact_selection_scopes_cache_and_refresh(monkeypatch):
    server = load_chem_mcp_server()
    router = load_mcp_module("mcp_router_catalog")
    calls = []

    def catalog(name):
        calls.append(name)
        return {
            "example": server.ToolSpec(
                name="example",
                description="Example helper",
                handler=lambda _: None,
                input_schema=server.object_schema({"f": {"type": "string"}}),
            )
        }

    monkeypatch.setattr(router, "build_tools", catalog)
    args = {"selections": {"vasp": ["example"], "gaussian": ["example"]}}
    discover = server.chem_compute_list_tools
    result = discover(args)
    assert calls == ["vasp", "gaussian"]
    result["tools"][0]["inputSchema"].clear()
    assert "properties" in discover(args)["tools"][0]["inputSchema"]
    conditional = dict(args, if_schema_version=result["schema_version"])
    unchanged = discover(conditional)
    assert unchanged["not_modified"] and unchanged["tools"] == []
    for change in (
        {"detail": "full"},
        {"execution_mode": "controlled"},
        {"selections": {"gaussian": ["example"], "vasp": ["example"]}},
    ):
        assert not discover(conditional | change)["not_modified"]
    assert calls == ["vasp", "gaussian"]
    assert not discover(dict(conditional, refresh=True))["not_modified"]
    assert calls == ["vasp", "gaussian"] * 2


def test_refresh_revalidates_only_selected_domain_and_its_other_schema_details():
    discovery = load_mcp_module("mcp_discovery")
    server = load_chem_mcp_server()
    calls = []
    vasp_default = "initial"

    def catalog(name):
        calls.append(name)
        default = vasp_default if name == "vasp" else "unchanged"
        return {
            "example": server.ToolSpec(
                name="example",
                description=default,
                handler=lambda _: None,
                input_schema=server.object_schema(
                    {"choice": {"type": "string", "default": default}}
                ),
            ),
        }

    gaussian = dict(server="gaussian", tool="example", detail="full")
    vasp = dict(gaussian, server="vasp")
    call = discovery.chem_compute_list_tools
    before = call(gaussian, catalog=catalog)
    old_vasp = call(vasp, catalog=catalog)["tools"][0]
    vasp_default = "updated"
    refreshed = call(dict(vasp, detail="index", refresh=True), catalog=catalog)
    assert refreshed["tools"][0]["description"] == "updated"
    pinned = {"vasp": {"example": old_vasp["schema_version"]}}
    updated = call(dict(vasp, known_tool_versions=pinned), catalog=catalog)
    assert updated["tools"][0]["inputSchema"]["properties"]["choice"]["default"] == "updated"
    assert updated["invalidated_tools"] == [
        dict(server="vasp", name="example", reason="version_mismatch")
    ]
    unchanged = call(dict(gaussian, if_schema_version=before["schema_version"]), catalog=catalog)
    assert unchanged["not_modified"]
    assert calls == ["gaussian", "vasp", "vasp"]


def test_ambiguous_discovery_cannot_trigger_catalog_loads():
    discover = load_mcp_module("mcp_discovery").chem_compute_list_tools
    schemas = load_mcp_module("mcp_schemas")
    selection = {"selections": {"vasp": ["a"]}}
    for query in (
        {"selections": {}},
        {"selections": {"vasp": ["a"], "unknown": ["x"]}},
        {"selections": {"vasp": ["a"] * 33}},
        {"selections": {"vasp": "x"}},
        {"selections": {"remote": ["x"], "remote-cluster": ["b"]}},
        selection | {"tool": "abc"},
        selection | {"server": "vasp"},
        selection | {"query": "a"},
        selection | {"stage": "prepare"},
        {"server": "vasp", "query": " "},
        {"server": "vasp", "query": "a", "tools": ["x"]},
        selection | {"known_tool_versions": {"vasp": {"a": "incomplete"}}},
        selection
        | {"known_tool_versions": {"vasp": {"a": "0" * 64}, "chem-vasp": {"b": "0" * 64}}},
        {"server": "vasp", "known_tool_versions": {"vasp": {"a": "0" * 64}}},
    ):
        result = discover(query, catalog=lambda _: 1 / 0)
        assert result["status"] == "error"
        jsonschema.validate(result, schemas.mcp_discovery_output_schema())


def test_catalog_keyword_filter_is_case_insensitive_and_combines_with_stage():
    discover = load_chem_mcp_server().chem_compute_list_tools
    args = {"server": "vasp", "query": "InPuT validate", "stage": "prepare"}
    result = discover(args)
    assert {row["name"] for row in result["tools"]} == {
        "vasp_input_restore",
        "vasp_validate_input_set",
    }
    assert result["tool_count"] < result["available_tool_count"]
    assert discover(dict(args, if_schema_version=result["schema_version"]))["not_modified"]
    assert discover(dict(args, query="nonexistent"))["empty_reason"] == "query_matches_no_tools"
    assert discover(dict(args, detail="input"))["tools"][0]["inputSchema"]["properties"]
    bad = discover({"selections": {"vasp": ["vasp_kpoints_pln"]}})
    assert bad["status"] == "error"
    assert "vasp_kpoints_plan" in bad["error"]["details"]["suggestions"]


def test_discovery_script_digits_preserve_signed_species():
    discovery = load_mcp_module("mcp_discovery")
    cards = {key: f"电极面积与产物分电流 {symbol}" for key, symbol in
             (("neutral", "O2"), ("oxide", "O²⁻"), ("superoxide", "O₂⁻"))}
    original = cards.copy()
    inputs = dict.fromkeys(cards, frozenset())
    for symbol, expected in (("O₂", "neutral"), ("O²⁻", "oxide"), ("O₂⁻", "superoxide")):
        question = f"电极面积与 {symbol} 产物分电流如何比较?"
        hits = discovery._matching_descriptions(cards, inputs, question, None)
        assert [name for name, _ in hits] == [expected]
    assert cards == original


def test_electrolysis_sample_revision_discovery_stdio(tmp_path):
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def search(query):
            return call_mcp_tool(process, "chem_compute_list_tools", {"query": query, "detail": "full"}, next(ids))["tools"]

        flow = "chem_compute_campaign_plan_followups"
        for q in ("我改了一行取样量\uff0c前面的图和哪些时段结论要更新\uff1f", "取样浓度修订后哪些时段的 FE 变了\uff1f"):
            first = search(q)[0]
            assert first["name"] == flow
            assert "workflows.md#verify-sample-plot" in first["description"]
        for q in ("我改了一行数据\uff0c哪些时段的图要重画\uff1f", "请重画分段图"):
            assert flow not in {row["name"] for row in search(q)}


def test_chinese_question_discovery_stdio(tmp_path):
    question = "我想从这条轨迹提取离一个离子最近的完整水分子做量化\uff0c应该怎么接"
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def search(**arguments):
            return call_mcp_tool(process, "chem_compute_list_tools", arguments, next(ids))

        def names(query, **scope):
            return [row["name"] for row in search(query=query, **scope)["tools"]]

        query = "电极面积不同,CO 和 H₂ 哪种产物贡献的电流差更大?"
        assert names(query) == names(query.replace("₂", "2")) == names(query.replace(" ", "")) == [
            "chem_compute_campaign_plan_followups"
        ]
        assert names(query.replace("H₂", "H₂⁺")) == names(query + "unknown_parameter") == []
        xyz = "我有一个 xyz\uff0c帮我算这个结构的气相单点能"
        for wording in (xyz, xyz.replace(" ", ""), "这个 XYZ 结构做真空单点要先核对什么电荷和多重度"):
            assert names(wording)[0] == "structure_check_connectivity"
        model = "水分子的 XYZ\uff0c中性单重态\uff0c气相用 PBE/STO-3G 看能量"
        assert names(model)[0] == names(model.replace("用 PBE/STO-3G ", ""))[0] == "structure_check_connectivity"
        assert names(model + "unknown_parameter") == []
        assert names(xyz + "unknown_parameter") == names("请帮我找出这个 xyz 文件是谁创建的") == []
        flow = "chem_compute_campaign_plan_followups"
        assert names("我有电流和取补液记录\uff0c想看哪一段甲酸根生成得最快")[0] == flow
        assert names("从水轨迹挑四个相邻的水分子\uff0c算个气相单点")[0] == "md_analysis_interface"
        assert names("md_interface")[0] == flow
        handoff = search(server="compute", tool=flow, detail="full")["tools"][0]["description"]
        assert "split_sample_s='all'" in handoff and "shell.water_cluster" in handoff
        for q in ("前10分钟和后10分钟目标产物的 FE 是否相同\uff1f", "前 7 分钟与后 7 分钟产物的 FE 一样吗\uff1f",
                  "前15分钟和后15分钟的法拉第效率一样吗\uff1f", "比较不同面积电极的单位面积产率",
                  "几何面积和 ECSA 归一的产物速率能直接比较吗\uff1f"):
            assert names(q)[0] == flow
        for q in ("前10分钟和后10分钟跑步速度一样吗\uff1f", "不同面积农田的单位面积产量一样吗\uff1f",
                  "不同面积房间怎么比较\uff1f", "前10分钟和后10分钟的 Fe 氧化态相同吗\uff1f",
                  "前10分钟和后10分钟目标产物的 FE 是否相同\uff1funknown_parameter", "第10号原子的目标产物 FE 多少\uff1f"):
            assert flow not in names(q)
        interface = ["md_analysis_interface"]
        assert names(question) == names("轨迹 离子 水分子 量化") == interface
        assert names("我想知道结构优化为什么卡住了\uff1f") == ["vasp_recovery_advice"]
        assert names("能按吸附物查看投影态密度吗\uff1f") == ["vasp_parse_dos"]
        assert "ml_train_rank_candidates" in names("怎么用已有分数和预算做候选排序\uff1f")
        for unrelated in ("请查看今天是否会下雨\uff1f", "我想提取一个完整的水印", "离子离子"):
            assert names(unrelated) == []
        assert names(question, server="md-analysis", stage="analyze", detail="input") == interface
        assert names(question, stage="prepare") == []
        assert names(question, search_servers=["vasp"]) == []
        assert names("轨迹 equilibrated_after_ps") == interface
        assert names("MD_ANALYSIS_INTERFACE", server="md-analysis") == interface
        assert names("轨迹 离子 未知字段") == names(question + "unknown_parameter") == []

        # A modal or unrelated context cannot supply a second topic.
        for unrelated in ("电影取消了能不能退票\uff1f", "室温下怎么修红外遥控器\uff1f",
                          "这次为什么不能取消电影票\uff1f", "室温下怎样调红外空调"):
            assert names(unrelated) == []
        assert names("室温下怎么比较构象占比") == ["chem_compute_research_orchestrate"]
        for wording in ("水里会改变两个构象的稳定顺序吗?", "这两种构象放到水里,稳定顺序还一样吗?",
                        "水中和气相相比两个构象的稳定顺序变了吗?"):
            assert names(wording)[0] == "chem_compute_research_orchestrate"
        assert names("两个构象的指纹峰有强度,如何展宽?")[0] == "spectroscopy_broaden_ir"
        assert "chem_compute_research_orchestrate" not in names("这个文件夹里的顺序会改变吗?")

        assert "md_analysis_energy_table" in names("这段能当室温平衡轨迹吗\uff1f")
        assert names("这些作业占了几个节点\uff0c什么时候能还\uff1f") == ["chem_compute_project_status"]

        # Rank across servers before pagination; leave weaker candidates accessible.
        energy = "金属表面的吸附能缺值要怎么补算\uff1f"
        water = "选出进入指定水层的分子并导出结构"
        for text, leading in (
            (energy, "ml_train_evaluate_predictions"),
            ("我要补算几项吸附能\uff0c怎么选金属\uff1f", "ml_train_evaluate_predictions"),
            (water, "md_analysis_interface"),
            ("导出轨迹里进入薄层的水分子结构", "md_analysis_interface"),
            ("吸附位点变化后能不能比较吸附能\uff1f", "vasp_real_adsorption_qualify"),
        ):
            assert names(text)[0] == leading
        assert names(energy, server="ml-train") == ["ml_train_evaluate_predictions"]
        assert names(water, server="md-analysis", detail="input") == interface
        args = dict(query=energy, search_servers=["vasp", "ml-train"], detail="index")
        first = search(**args, limit=1)
        ordered = first["tools"][:]
        page = first
        while page.get("next_call"):
            page = search(**page["next_call"]["arguments"])
            assert page["catalog_version"] == first["catalog_version"] and len(page["tools"]) == 1
            ordered += page["tools"]
            assert len(ordered) <= first["match_count"]
        assert ordered == search(**args)["tools"]
        ranked = [t["name"] for t in ordered]
        assert ranked[:2] == ["ml_train_evaluate_predictions", "vasp_real_adsorption_qualify"]
        assert "vasp_parse_dos" not in ranked
        assert len(ranked) == len(set(ranked)) == first["match_count"]

        imports = "昨天导进来的那几个 VASP 任务,有哪些能拿来比吸附能,哪些要补文件"
        assert names(imports)[0] == "chem_compute_project_tasks"
        ask_minimum = "只给一个甲醇的结构 SMILES: CO,能不能验证优化后是不是极小值,再看到振动峰?"
        assert names(ask_minimum)[0] == "chem_compute_research_orchestrate"
        assert names(ask_minimum + "unknown_parameter") == []

        # Search compact cards, then reopen only the selected public schemas.
        # A related parser is not the tool for building a new surface.
        surface = {
            "structure_build_defect": ("builder_receipt", {"structure_path", "defect_type", "site_index"}),
            "structure_build_adsorption_sites": ("placement.vacancy_source", {"slab_path", "adsorbate_path", "placement"}),
        }
        for question_text, routes in [
            ("想知道换成水溶剂后哪些构象要重算", {
                "visualization_molecular_analysis": ("review_only", {"operation", "parameters", "source_path"}),
            }),
            ("这几项只是还没收齐\uff0c怎么接着收", {
                "chem_compute_project_tasks": ("next_call", {"view", "fields", "job_ids"}),
                "chem_compute_project_collect": ("原范围", {"task_id", "execute"}),
            }),
            ("我要把表面的氧去掉再放个吸附物", surface),
            ("我想把一个分子放在刚挖掉的氧空位上", surface),
            ("两份输出里氘代后哪一个峰对应原来的O-H", {
                "spectroscopy_broaden_ir": ("同一几何", {"peaks", "stretch_comparison"}),
            }),
        ]:
            page = search(query=question_text, detail="index")
            assert page["match_count"] <= 3
            if routes is surface:
                assert page["tools"][0]["name"] in surface
            cards = {row["name"]: row for row in page["tools"]}
            for tool, (hint, fields) in routes.items():
                card = cards[tool]
                assert hint in card["description"]
                assert card["call_with"] == ("direct" if card["server"] == "compute" else "chem_compute_call_tool")
                full, = search(server=card["server"], tool=tool, detail="full")["tools"]
                assert hint in full["description"]
                props = full["inputSchema"]["properties"]
                assert fields <= props.keys()
                if tool == "structure_build_adsorption_sites":
                    source = props["placement"]["properties"]["vacancy_source"]
                    assert set(source["required"]) == {"parent_path", "builder_receipt"}

        args = dict(query="怎样设置截断能的收敛测试\uff1f", search_servers=["vasp", "remote-cluster"])
        first = search(**args, limit=1)
        assert first["match_count"] == 2
        second = search(**first["next_call"]["arguments"])
        assert first["catalog_version"] == second["catalog_version"]
        assert first["tools"] + second["tools"] == search(**args)["tools"]
        assert [first["tools"][0]["server"], second["tools"][0]["server"]] == args["search_servers"]


def test_inline_smiles_ir_discovery_preserves_original_question_stdio(tmp_path):
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = iter(range(2, 20))

        def names(query):
            page = call_mcp_tool(process, "chem_compute_list_tools", dict(query=query, detail="index"), next(ids))
            return [row["name"] for row in page["tools"]]

        tool = "chem_compute_research_orchestrate"
        for smiles, question in (
            ("CCO", "用乙醇 SMILES: CCO 算一支红外吸收峰\uff0c还缺什么\uff1f"),
            ("Oc1ccccc1", "只有 SMILES: Oc1ccccc1 想获得 O-H 红外峰,如何开始?"),
        ):
            assert names(question)[0] == tool
            plan = call_mcp_tool(process, tool, dict(
                research_question=question, available_resources={"backend": "local"}, project_root=str(tmp_path),
            ), next(ids))
            assert not plan["side_effects_executed"]
            assert plan["analysis_handoff"]["search_template"]["arguments"]["smiles"] == smiles
        for suffix in ("CO", "和 CCC", "电荷为正", "温度 320 K"):
            plan = call_mcp_tool(process, tool, dict(
                research_question=f"SMILES: CCO {suffix} 想看红外峰?",
                available_resources={"backend": "local"}, project_root=str(tmp_path),
            ), next(ids))
            assert "analysis_handoff" not in plan
        assert names("SMILES=CC(=O)O,怎么计算 IR 峰?")[0] == tool
        assert names("SMILES: CO,能看红外峰吗?")[0] == tool
        assert names("已有 Gaussian 日志,怎样看红外吸收峰?")[0] == tool
        assert names("帮我把两种构象的理论红外和我测的光谱放一张图,我想知道峰有没有重叠")[0] == "spectroscopy_compare_experiment"
        assert names(question + "unknown_parameter") == []
        assert names("SMILES: CCO 如何修红外遥控器?") == []
        assert names("红外吸收峰 unknown_parameter") == []


def test_schema_versions_detect_defaults_names_and_stage_changes(monkeypatch, tmp_path):
    module = load_mcp_module("mcp_discovery")
    server = load_chem_mcp_server()
    setting = tmp_path / "schema-config.json"
    setting.write_text("old", encoding="utf-8")
    monkeypatch.setenv("CHEM_COMPUTE_STRUCTURE_REVIEW_CONFIG", str(setting))
    mode = {"threshold": 1, "third": "legacy"}

    def catalog(_):
        return {
            name: server.ToolSpec(
                name=name,
                description=name,
                handler=lambda _: None,
                input_schema=server.object_schema(
                    {"threshold": {"type": "integer", "default": default}}
                ),
            )
            for name, default in (("first", mode["threshold"]), ("second", 9), (mode["third"], 7))
        }

    def discover(query):
        return module.chem_compute_list_tools(query, catalog=catalog)

    args = {"server": "vasp", "tools": ["first", "second"], "detail": "full"}
    initial = discover(args)
    versions = {"vasp": {row["name"]: row["schema_version"] for row in initial["tools"]}}
    # Simulate a new registry for a source revision with one changed default and one renamed tool.
    mode.update(threshold=2, third="new_name")
    with module._MCP_DISCOVERY_CACHE_LOCK:
        module._clear_discovery_caches()
    delta = discover(dict(args, known_tool_versions=versions))
    assert delta["schema_version"] != initial["schema_version"]
    assert [row["name"] for row in delta["tools"]] == ["first"]
    assert delta["tools"][0]["defaults"]["threshold"] == 2
    assert [row["name"] for row in delta["reused_tools"]] == ["second"]
    versions["vasp"]["legacy"] = "0" * 64
    removed = discover(dict(args, tools=["second", "legacy"], known_tool_versions=versions))
    assert removed["invalidated_tools"] == [
        dict(server="vasp", name="legacy", reason="unavailable")
    ]
    assert removed["error"]["details"]["missing_tools"][0]["canonical_tool"] == "legacy"
    recovered = discover(removed["next_call"]["arguments"])
    assert recovered["reused_tools"][0]["name"] == "second" and not recovered["tools"]
    assert discover({"server": "vasp", "tool": "legacy"})["error"]["code"] == "unknown_tool"
    assert discover({"server": "vasp", "tool": "new_name"})["tool_count"] == 1
    before = discover(dict(args, stage="prepare"))
    index = dict(server="vasp", stage="prepare", detail="index")
    initial_index = discover(index)
    assert before["empty_reason"] == "stage_filter_matches_no_tools"
    monkeypatch.setitem(module.MCP_DISCOVERY_STAGE_TOOLS, "prepare", {"second"})
    after = discover(dict(args, stage="prepare", if_schema_version=before["schema_version"]))
    assert not after["not_modified"] and [row["name"] for row in after["tools"]] == ["second"]
    assert (
        discover(dict(index, if_schema_version=initial_index["schema_version"]))["tool_count"] == 1
    )
    retained = {"vasp": {row["name"]: row["schema_version"] for row in discover(args)["tools"]}}
    setting.chmod(0o400)
    changed = discover(dict(args, known_tool_versions=retained))
    assert changed["tool_count"] == 2 and changed["reused_tools"] == []


def test_discovery_without_posix_ownership_uses_memory_only(monkeypatch, tmp_path):
    module = load_mcp_module("mcp_discovery")
    registry = load_mcp_module("mcp_tool_registry")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.delattr(module.os, "geteuid", raising=False)
    result = module.chem_compute_list_tools(
        {"server": "vasp", "tool": "vasp_kpoints_plan"}, catalog=registry.build_tools
    )
    assert result["tools"][0]["inputSchema"]
    assert not (tmp_path / "mcp-schemas").exists()


def test_catalog_indexes_keep_reserved_slots_under_schema_pressure(tmp_path, monkeypatch):
    module = load_mcp_module("mcp_discovery")
    modes = (module.ExecutionMode.ASSIST, module.ExecutionMode.REPRODUCIBLE)
    count = len(module.SERVER_CHOICES) * len(modes)
    monkeypatch.setattr(module, "_SCHEMA_SLOT_COUNT", count + 1)
    indexes = {
        module._schema_slot(tmp_path, server, "", mode, "catalog-index", "local")[0]
        for mode in modes
        for server in module.SERVER_CHOICES
    }
    assert len(indexes) == count
    for mode in modes:
        path, key = module._schema_slot(tmp_path, "compute", "", mode, "catalog-index", "local")
        other, other_key = module._schema_slot(tmp_path, "compute", "", mode, "catalog-index", "other")
        assert other == path and key != other_key
        for detail in ("full", "input", "summary"):
            named, _ = module._schema_slot(
                tmp_path, "compute", "chem_compute_list_tools", mode, detail, "local"
            )
            assert named not in indexes
            assert int(named.stem, 16) < module._SCHEMA_SLOT_COUNT


def test_schema_cache_capacity_and_record_size(tmp_path, monkeypatch):
    module = load_mcp_module("mcp_discovery")
    first = dict(
        server="vasp",
        name="vasp_kpoints_plan",
        mode=module.ExecutionMode.ASSIST,
        detail="full",
        scope="first",
    )
    second = dict(first, name="vasp_validate_input_set", scope="second")
    monkeypatch.setattr(module, "_SCHEMA_SLOT_COUNT", 1)
    first_slot = module._schema_slot(tmp_path, **first)
    second_slot = module._schema_slot(tmp_path, **second)
    assert first_slot[0] == second_slot[0] and first_slot[1] != second_slot[1]
    for slot, name in ((first_slot, first["name"]), (second_slot, second["name"])):
        item = module._NamedTool(name, (name,), json.dumps({"name": name}), "1" * 64)
        module._save_schemas(*slot, item)
        assert module._read_schemas(*slot).name == name
    assert module._read_schemas(*first_slot) is None
    monkeypatch.setattr(module, "_MAX_SCHEMA_BYTES", second_slot[0].stat().st_size + 16)
    item = module._NamedTool(
        first["name"], (first["name"],), '{"padding":"' + "x" * 300 + '"}', "2" * 64
    )
    module._save_schemas(*first_slot, item)
    assert module._read_schemas(*first_slot) is None
    assert module._read_schemas(*second_slot).name == second["name"]
    assert len(list(tmp_path.iterdir())) == 1


def test_named_cache_rebuilds_invalid_row_with_intact_checksum(tmp_path, monkeypatch):
    discovery = load_mcp_module("mcp_discovery")
    registry = load_mcp_module("mcp_tool_registry")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    request = dict(server="vasp", tool="vasp_kpoints_plan", detail="full")
    original = discovery.chem_compute_list_tools(request, catalog=registry.build_tools)
    scope = discovery._schema_scope()
    root = tmp_path / "mcp-schemas"
    path, key = discovery._schema_slot(
        root, "vasp", "vasp_kpoints_plan", discovery.ExecutionMode.ASSIST, "full", scope
    )
    _, header, _ = path.read_bytes().split(b"\n", 2)
    body = header + b"\n{truncated:}"
    path.write_bytes(sha256(key.encode() + body).hexdigest().encode() + b"\n" + body)
    with discovery._MCP_DISCOVERY_CACHE_LOCK:
        discovery._clear_discovery_caches()
    fresh = discovery.chem_compute_list_tools(request, catalog=registry.build_tools)
    assert fresh["tools"] == original["tools"] and "schema_cache_hits" not in fresh


def test_structured_discovery_skill_keeps_full_schemas_across_stdio_processes(tmp_path):
    example = skill_example(
        "chem-real-compute-orchestration", "chem_compute_list_tools", case="structured-schema-reuse"
    )
    environment = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path)
    )
    with ExitStack() as stack:

        def start():
            process = stack.enter_context(start_mcp_server("compute", env_overrides=environment))
            stack.callback(process.terminate)
            initialize_mcp(process)
            assert (
                "vasp"
                in call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)[
                    "servers"
                ]
            )
            return process

        def call(process, arguments, request_id):
            reply = mcp_request(
                process,
                dict(
                    jsonrpc="2.0",
                    id=request_id,
                    method="tools/call",
                    params=dict(name="chem_compute_list_tools", arguments=arguments),
                ),
            )
            return reply["result"]

        first = start()
        published = call_mcp_tool(
            first,
            "chem_compute_list_tools",
            {
                "server": "compute",
                "tool": "chem_compute_list_tools",
                "detail": "full",
            },
            3,
        )["tools"][0]
        jsonschema.validate(example, published["inputSchema"])
        compact = call(first, example, 4)
        complete = call(first, dict(example, text_mode="full"), 5)
        structured = compact["structuredContent"]
        text = json.loads(compact["content"][0]["text"])
        assert text["full_result"] == "structuredContent" and text["tool_count"] == 2
        assert (
            structured
            == complete["structuredContent"]
            == json.loads(complete["content"][0]["text"])
        )
        jsonschema.validate(structured, published["outputSchema"])
        search = dict(search_servers=["compute", "vasp", "md-analysis"], stage="analyze", limit=4)
        short_page = call(first, dict(search, text_mode="summary"), 6)
        first_page = short_page["structuredContent"]
        page_cursor = json.loads(short_page["content"][0]["text"])["next_call"]
        assert page_cursor == first_page["next_call"]
        second = start()
        second_page = call(second, search, 3)["structuredContent"]
        assert second_page["catalog_cache_hits"] == 3
        assert second_page["tools"] == first_page["tools"]
        continued = call(second, page_cursor["arguments"], 20)["structuredContent"]
        assert continued["offset"] == len(first_page["tools"])
        assert continued["catalog_version"] == first_page["catalog_version"]
        engine_stages = call(
            second,
            {
                "search_servers": [
                    "electronic-post",
                    "md-analysis",
                    "reaction-profile",
                    "spectroscopy",
                ],
                "stage": "analyze",
                "limit": 32,
            },
            14,
        )["structuredContent"]
        assert {
            "sumo_band_dos_render",
            "md_analysis_aimd",
            "reaction_profile_energy_table",
            "spectroscopy_broaden_ir",
        } <= {item["name"] for item in engine_stages["tools"]}
        aliased_spec = dict(
            search_servers=["md", "vasp"], stage="analyze", query="diffusion", limit=1
        )
        aliased = call(second, aliased_spec, 16)["structuredContent"]
        row = aliased["tools"][0]
        assert row["server"] == "md-analysis"
        alias_pin = {"md": {row["name"]: row["schema_version"]}}
        alias_delta = call(second, dict(aliased_spec, known_tool_versions=alias_pin), 17)[
            "structuredContent"
        ]
        assert [row["server"] for row in alias_delta["reused_tools"]] == ["md-analysis"]
        collision = call(second, dict(aliased_spec, search_servers=["md", "md-analysis"]), 18)[
            "structuredContent"
        ]
        assert collision["error"]["code"] == "invalid_catalog_search"
        args = dict(example, selections={"vasp": ["vasp_kpoints_pln"]})
        failed_reply = call(second, args, 4)
        failure = failed_reply["structuredContent"]
        assert failure["error"]["code"] == "unknown_tool"
        assert json.loads(failed_reply["content"][0]["text"])["next_call"] == failure["next_call"]
        full = call(second, failure["next_call"]["arguments"], 5)["structuredContent"]
        vasp = next(row for row in structured["tools"] if row["server"] == "vasp")
        (tool,) = full["tools"]
        assert tool["name"] == vasp["name"] and tool["inputSchema"] == vasp["inputSchema"]
        partial_args = skill_example(
            "chem-real-compute-orchestration",
            "chem_compute_list_tools",
            case="partial-named-selection",
        )
        jsonschema.validate(partial_args, published["inputSchema"])
        partial_reply = call(second, partial_args, 21)
        partial = partial_reply["structuredContent"]
        jsonschema.validate(partial, published["outputSchema"])
        assert partial["status"] == "partial"
        assert [row["name"] for row in partial["tools"]] == ["vasp_kpoints_plan"]
        assert partial["error"]["code"] == "unknown_tool"
        follow = json.loads(partial_reply["content"][0]["text"])["next_call"]
        corrected = call(second, follow["arguments"], 22)["structuredContent"]
        assert [row["name"] for row in corrected["tools"]] == ["spectroscopy_broaden_ir"]
        held = {"vasp": {"vasp_kpoints_plan": partial["tools"][0]["schema_version"]}}
        delta = call(second, dict(partial_args, known_tool_versions=held), 23)["structuredContent"]
        assert delta["tools"] == [] and delta["reused_tools"][0]["position"] == 0
        gamma = {"strategy": "gamma"}
        jsonschema.validate(gamma, tool["inputSchema"])
        planned = call_mcp_tool(
            second,
            "chem_compute_call_tool",
            dict(
                server="vasp",
                tool=tool["name"],
                arguments=gamma,
            ),
            15,
        )
        assert planned["handler_executed"] and planned["result_status"] == "ok"
        assert planned["result"]["mesh"] == [1, 1, 1]
        assert planned["stage_response"]["scientific_qualification_passed"] is False
        pins = {row["server"]: {row["name"]: row["schema_version"]} for row in structured["tools"]}
        delta = call(second, dict(example, known_tool_versions=pins), 6)["structuredContent"]
        assert delta["tool_count"] == 0 and len(delta["reused_tools"]) == 2


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (ModuleNotFoundError, "optional_dependency_unavailable"),
        (FileNotFoundError, "catalog_files_unavailable"),
    ],
)
def test_discovery_isolates_failed_optional_catalog_and_retries(failure, reason):
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()
    calls = []
    broken = {"md-analysis"}

    def catalog(server):
        calls.append(server)
        if server in broken:
            raise failure("fixture missing catalog dependency")
        return {
            "example": router.ToolSpec(
                name="example",
                description="discover me",
                input_schema=router.object_schema({}),
                handler=lambda _: None,
            )
        }

    def call(args):
        return discovery.chem_compute_list_tools(args, catalog=catalog)

    found = call(dict(search_servers=["md-analysis", "vasp"], query="find nothing"))
    assert found["status"] == "partial"
    assert found["unavailable_servers"] == [dict(server="md-analysis", reason=reason)]
    searched = call(dict(search_servers=["md-analysis", "vasp"], query="discover"))
    assert searched["status"] == "partial" and searched["tools"][0]["server"] == "vasp"
    assert searched["retry_call"]["arguments"]["search_servers"] == ["md-analysis"]
    global_page = call({"query": "discover"})
    assert global_page["status"] == "partial"
    assert global_page["retry_call"]["arguments"]["search_servers"] == ["md-analysis"]
    assert all(row["server"] != "md-analysis" for row in global_page["tools"])
    group = dict(selections={"md-analysis": ["example"], "vasp": ["example"]})
    response = call(group)
    assert response["status"] == "partial" and response["tool_count"] == 1
    assert response["tools"][0]["server"] == "vasp"
    assert calls.count("vasp") == 1
    broken.clear()
    retry = call(response["next_call"]["arguments"])
    assert retry["status"] == "ok" and retry["tools"][0]["server"] == "md-analysis"
    search_retry = call(searched["retry_call"]["arguments"])
    assert search_retry["status"] == "ok" and search_retry["tools"][0]["server"] == "md-analysis"
    ambiguous = call(dict(search_servers=["md-analysis", "vasp"], query="exmple"))
    proposed = ambiguous["next_call"]["arguments"]
    assert proposed["selections"] == {"md-analysis": ["example"], "vasp": ["example"]}
    assert [row["server"] for row in call(proposed)["tools"]] == ["md-analysis", "vasp"]


@pytest.mark.parametrize("detail", ["index", "full"])
def test_catalog_recovers_after_definition_changes_with_same_tool_names(detail):
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()
    descriptions = {"one": "initial", "two": "unchanged"}
    default = 1

    def catalog(_):
        return {
            name: router.ToolSpec(
                name=name,
                description=description,
                input_schema=router.object_schema(
                    {"count": {"type": "integer", "default": default}}
                ),
                handler=lambda _: None,
            )
            for name, description in descriptions.items()
        }

    def call(args):
        return discovery.chem_compute_list_tools(args, catalog=catalog)

    args = dict(search_servers=["vasp"], limit=1, detail=detail, refresh=True)
    first = call(args)
    cursor = first["next_call"]["arguments"]
    assert call(cursor)["tools"][0]["name"] == "two"
    if detail == "index":
        descriptions["one"] = "updated description"
    else:
        default = 2
    changed = call(dict(cursor, refresh=True))
    assert changed["error"]["code"] == "catalog_version_mismatch"
    recovered = call(changed["next_call"]["arguments"])
    assert recovered["tools"][0]["description"] == descriptions["one"]
    if detail == "full":
        assert recovered["tools"][0]["defaults"]["count"] == 2
    assert call(dict(args, offset=3))["empty_reason"] == "catalog_offset_exhausted"


def test_paged_schema_load_failure_keeps_that_domains_held_versions(monkeypatch):
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()

    def catalog(_):
        return {
            "example": router.ToolSpec(
                name="example",
                description="index remains available",
                input_schema=router.object_schema({}),
                handler=lambda _: {},
            )
        }

    args = dict(search_servers=["vasp", "md-analysis"], detail="full", limit=2)
    original = discovery.chem_compute_list_tools(args, catalog=catalog)
    held = {row["server"]: {row["name"]: row["schema_version"]} for row in original["tools"]}
    held["md-analysis"]["removed_tool"] = "0" * 64
    named_tool = discovery._named_tool

    def unavailable(server, *args):
        if server == "md-analysis":
            raise ModuleNotFoundError("domain unavailable after its index was read")
        return named_tool(server, *args)

    with monkeypatch.context() as inject:
        inject.setattr(discovery, "_named_tool", unavailable)
        partial = discovery.chem_compute_list_tools(
            dict(args, known_tool_versions=held), catalog=catalog
        )
    assert partial["status"] == "partial"
    assert [row["server"] for row in partial["reused_tools"]] == ["vasp"]
    assert "invalidated_tools" not in partial
    retry = partial["retry_call"]["arguments"]
    assert retry["known_tool_versions"] == {"md-analysis": held["md-analysis"]}
    restored = discovery.chem_compute_list_tools(retry, catalog=catalog)
    assert restored["tools"] == [original["tools"][1]]
    assert restored["invalidated_tools"] == [
        dict(server="md-analysis", name="removed_tool", reason="unavailable")
    ]


def test_two_concurrent_first_reads_build_only_selected_schema(monkeypatch, tmp_path):
    discovery = load_mcp_module("mcp_discovery")
    router = load_chem_mcp_server()
    original = discovery.mcp_tool_discovery_row
    registrations, definitions = [], []
    barrier = Barrier(2)

    def describe(server, tool, **options):
        definitions.append((server, tool.name))
        return original(server, tool, **options)

    def catalog(server):
        registrations.append(server)
        return {
            name: router.ToolSpec(
                name=name,
                description=name,
                input_schema=router.object_schema({}),
                handler=lambda _: None,
            )
            for name in ("chosen", "other")
        }

    def lookup(_):
        barrier.wait(timeout=5)
        return discovery.chem_compute_list_tools(
            {"server": "vasp", "tool": "chosen"}, catalog=catalog
        )

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(discovery, "mcp_tool_discovery_row", describe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lookup, [1, 2])
    assert first == second
    assert registrations == ["vasp"] and definitions == [("vasp", "chosen")]


@pytest.mark.parametrize("problem", [ENOSPC, EROFS])
def test_catalog_cache_disk_write_failure_leaves_discovery_usable(tmp_path, monkeypatch, problem):
    discovery = load_mcp_module("mcp_discovery")
    catalog = load_mcp_module("mcp_tool_registry").build_tools
    with monkeypatch.context() as always_failing:
        always_failing.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
        request = dict(search_servers=["vasp"], query="kpoints", limit=2)
        baseline = discovery.chem_compute_list_tools(dict(request, refresh=True), catalog=catalog)
        assert baseline["tools"]
        before = {path.name: path.read_bytes() for path in (tmp_path / "mcp-schemas").iterdir()}

        def fail(*args, **kwargs):
            raise OSError(problem, "fixture cache write failed")

        always_failing.setattr(discovery, "NamedTemporaryFile", fail)
        forced = discovery.chem_compute_list_tools(dict(request, refresh=True), catalog=catalog)
        assert forced["tools"] == baseline["tools"]
        assert before == {
            path.name: path.read_bytes() for path in (tmp_path / "mcp-schemas").iterdir()
        }


def test_versioned_read_batch_skill_across_sdk_and_text_clients(tmp_path):
    import anyio
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession

    example = skill_example(
        "chem-real-compute-orchestration",
        "vasp_kpoints_plan",
        case="versioned-local-read-batch",
    )
    server = _local_router(tmp_path)

    async def first_session():
        async with (
            stdio_client(server) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
            assert "vasp" in servers.structuredContent["servers"]
            catalog = (
                await client.call_tool(
                    "chem_compute_list_tools",
                    {
                        "selections": {
                            "compute": ["chem_compute_call_tool"],
                            "vasp": ["vasp_kpoints_plan"],
                        },
                        "detail": "full",
                        "text_mode": "summary",
                    },
                )
            ).structuredContent
            router, tool = catalog["tools"]
            jsonschema.validate(example, router["inputSchema"])
            jsonschema.validate(
                dict(example["arguments"], **example["batch"][0]["arguments"]), tool["inputSchema"]
            )
            result = await client.call_tool("chem_compute_call_tool", example)
            assert not result.isError
            data = result.structuredContent
            jsonschema.validate(data, router["outputSchema"])
            assert json.loads(result.content[0].text)["item_count"] == 2
            assert len(result.content[0].text.encode()) < len(json.dumps(data).encode()) // 2
            return catalog, data

    catalog, baseline = anyio.run(first_session)
    old_items = baseline["result"]["items"]
    assert [row["result"]["mesh"] for row in old_items] == [[2, 2, 1], [4, 4, 1]]
    assert baseline["can_promote_to_success"] is False
    known = {row["id"]: row["result_version"] for row in old_items}
    second = start_mcp_server("compute", env_overrides=server.env)
    try:
        initialize_mcp(second)

        def wire(arguments, rid, tool="chem_compute_call_tool"):
            reply = mcp_request(
                second,
                dict(
                    jsonrpc="2.0",
                    id=rid,
                    method="tools/call",
                    params=dict(name=tool, arguments=arguments),
                ),
            )["result"]
            return json.loads(reply["content"][0]["text"]), reply["structuredContent"]

        def legacy(arguments, rid, tool="chem_compute_call_tool"):
            text, structured = wire(arguments, rid, tool)
            assert text == structured
            return text

        assert "vasp" in legacy({"compact": True}, 2, "chem_compute_list_servers")["servers"]
        versions = {row["server"]: {row["name"]: row["schema_version"]} for row in catalog["tools"]}
        resumed = legacy(
            dict(
                selections={
                    "vasp": ["vasp_kpoints_plan", "vasp_validate_input_set"],
                    "compute": ["chem_compute_call_tool"],
                },
                detail="full",
                known_tool_versions=versions,
            ),
            3,
            "chem_compute_list_tools",
        )
        assert [row["name"] for row in resumed["tools"]] == ["vasp_validate_input_set"]
        assert [row["position"] for row in resumed["reused_tools"]] == [0, 2]
        full = dict(example, text_mode="full")
        changed = dict(
            full,
            server="chem-vasp",
            known_result_versions=known,
            batch=[
                {"id": "large", "arguments": {"mesh": [6, 6, 1]}},
                example["batch"][0],
                {"id": "bad", "arguments": {"mesh": [0, 1, 1]}},
            ],
        )
        summary, delta = wire(dict(changed, text_mode="summary"), 4)
        assert delta["status"] == "partial" and delta["result"]["unsuccessful_ids"] == ["bad"]
        large, small, bad = delta["result"]["items"]
        assert [large["id"], small["id"], bad["id"]] == ["large", "small", "bad"]
        assert large["result"]["mesh"] == [6, 6, 1] and large["result_version"] != known["large"]
        assert small["result"] is None and small["result_reused"]
        assert small["handler_executed"] and small["run_id"] != old_items[0]["run_id"]
        assert "result_version" not in bad
        assert summary["unsuccessful_items"] == [bad]
        assert summary["item_count"] == 3 and summary["reused_count"] == 1
        assert summary["full_result"] == "structuredContent" and "result" not in summary
        recovery = legacy(full, 5)
        assert [row["result"] for row in recovery["result"]["items"]] == [
            row["result"] for row in old_items
        ]
        for rid, option in enumerate(({"fields": ["mesh"]}, {"execution_mode": "reproducible"}), 6):
            fresh = legacy(dict(full, known_result_versions=known, **option), rid)
            assert all("result_reused" not in row for row in fresh["result"]["items"])
        refused = legacy(dict(full, batch=[dict(id=str(i), arguments={}) for i in range(101)]), 8)
        assert refused["handler_executed"] is False
        for rid, override in enumerate(
            ({"arguments": {"execute": True}}, {"tool": "vasp_input_publish"}), 9
        ):
            refused = legacy(dict(full, **override), rid)
            assert refused["handler_executed"] is False
    finally:
        second.terminate()
        second.wait(timeout=10)


def test_exact_index_uses_persisted_catalog_without_rebuilding_registry(tmp_path, monkeypatch):
    discovery = load_mcp_module("mcp_discovery")
    catalog = load_mcp_module("mcp_tool_registry").build_tools
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    request = dict(search_servers=["vasp"], query="vasp_kpoints_plan", limit=4)
    (listed,) = discovery.chem_compute_list_tools(request, catalog=catalog)["tools"]
    with discovery._MCP_DISCOVERY_CACHE_LOCK:
        discovery._clear_discovery_caches()

    def must_not_build(*_):
        pytest.fail("exact index tried to load the domain registry")

    monkeypatch.setattr(discovery, "_mcp_discovery_catalog", must_not_build)
    pinned = {"vasp": {listed["name"]: listed["schema_version"]}}
    exact = discovery.chem_compute_list_tools(
        dict(
            selections={"chem-vasp": ["mcp__chem_vasp__vasp_kpoints_plan"]},
            detail="index",
            known_tool_versions=pinned,
        ),
        catalog=catalog,
    )
    assert exact["schema_cache_hits"] == 1 and exact["tool_count"] == 0
    assert exact["reused_tools"][0]["name"] == listed["name"]


@pytest.mark.parametrize("disconnect", [False, True], ids=["cancel", "disconnect"])
def test_stdio_interrupted_local_read_cleans_up_and_recovers(tmp_path, disconnect):
    from select import select
    from time import monotonic, sleep

    from _mcp_test_helpers import mcp_notification

    params = _local_router(tmp_path)
    script = """
import os
from pathlib import Path
from time import monotonic, sleep
import mcp_sdk_requests as adapter
root = Path(os.environ['CHEM_COMPUTE_EVIDENCE_ROOT'])
invoke, render = adapter.invoke_mcp_tool, adapter.mcp_success_call_result
def tracked(server, name, tools, arguments, **extra):
    outcome = invoke(server, name, tools, arguments, **extra)
    if name == 'chem_compute_call_tool' and arguments.get('arguments', {}).get('mesh') == [7, 7, 1]:
        (root / 'started').touch()
        until = monotonic() + 5
        while not (root / 'release').is_file() and monotonic() < until:
            sleep(0.01)
        (root / 'finished').touch()
    return outcome
def rendering(payload, **options):
    result = payload.get('result') or {}
    first = next(iter(result.get('items', [])), {})
    if payload.get('canonical_tool') == 'vasp_kpoints_plan' and (first.get('result') or {}).get('mesh') == [7, 7, 1]:
        (root / 'abandoned-response').touch()
    return render(payload, **options)
adapter.invoke_mcp_tool, adapter.mcp_success_call_result = tracked, rendering
"""
    proc = instrumented_router(params, script)

    def reached(name):
        deadline = monotonic() + 5
        while not (tmp_path / name).exists() and monotonic() < deadline:
            sleep(0.01)
        assert (tmp_path / name).exists()

    try:
        initialize_mcp(proc)
        assert (
            "vasp"
            in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        )
        catalog = call_mcp_tool(
            proc,
            "chem_compute_list_tools",
            {
                "server": "vasp",
                "tool": "vasp_kpoints_plan",
                "detail": "full",
            },
            3,
        )
        args = dict(
            server="vasp",
            tool="vasp_kpoints_plan",
            arguments={"strategy": "gamma", "mesh": [7, 7, 1]},
        )
        jsonschema.validate(args["arguments"], catalog["tools"][0]["inputSchema"])
        batch = dict(
            args,
            batch=[dict(id="first", arguments={}), dict(id="second", arguments={})],
            max_workers=2,
        )
        mcp_notification(
            proc,
            dict(
                jsonrpc="2.0",
                id=4,
                method="tools/call",
                params=dict(name="chem_compute_call_tool", arguments=batch),
            ),
        )
        reached("started")
        resume_arguments = dict(args, arguments={"strategy": "gamma", "mesh": [2, 2, 1]})
        if disconnect:
            assert proc.stdin is not None
            proc.stdin.close()
            (tmp_path / "release").touch()
            proc.wait(timeout=10)
            reached("finished")
            with ExitStack() as stack:
                resumed_process = stack.enter_context(
                    start_mcp_server("compute", env_overrides=params.env)
                )
                stack.callback(resumed_process.terminate)
                initialize_mcp(resumed_process)
                servers = call_mcp_tool(
                    resumed_process, "chem_compute_list_servers", {"compact": True}, 2
                )
                assert "vasp" in servers["servers"]
                restored = call_mcp_tool(
                    resumed_process,
                    "chem_compute_list_tools",
                    dict(server="vasp", tool="vasp_kpoints_plan", detail="full"),
                    3,
                )
                assert restored["tools"] == catalog["tools"]
                assert restored["schema_cache_hits"] == 1
                jsonschema.validate(
                    resume_arguments["arguments"], restored["tools"][0]["inputSchema"]
                )
                resumed = call_mcp_tool(
                    resumed_process, "chem_compute_call_tool", resume_arguments, 4
                )
                assert resumed["result"]["mesh"] == [2, 2, 1]
            return
        mcp_notification(
            proc,
            dict(
                jsonrpc="2.0",
                method="notifications/cancelled",
                params={"requestId": 4, "reason": "fixture client deadline"},
            ),
        )
        # SDK 1.28 acknowledges cancellation with an error for the cancelled ID.
        assert proc.stdout is not None
        assert select([proc.stdout], [], [], 5)[0]
        cancelled = json.loads(proc.stdout.readline())
        assert cancelled["id"] == 4
        assert cancelled["error"]["message"] == "Request cancelled"
        reply = mcp_request(proc, dict(jsonrpc="2.0", id=5, method="ping"))
        assert reply["id"] == 5
        (tmp_path / "release").touch()
        reached("finished")
        resumed = call_mcp_tool(
            proc,
            "chem_compute_call_tool",
            resume_arguments,
            6,
        )
        assert resumed["result"]["mesh"] == [2, 2, 1]
        assert not (tmp_path / "abandoned-response").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_stdio_read_batch_revalidates_current_file_and_excludes_persistent_cursor(tmp_path):
    from _mcp_test_helpers import mcp_notification

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    profile = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORITY_DB": "",
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    discovery = dict(server="vasp", tool="vasp_parse_oszicar", detail="full")
    path = tmp_path / "OSZICAR"
    path.write_text(" 1 F= -1.0 E0= -1.0 d E = 0.0\n")
    request = dict(
        server="vasp",
        tool="vasp_parse_oszicar",
        arguments={"path": str(path)},
        batch=[dict(id="ionic", arguments={})],
        result_versions=True,
        reuse_execution=False,
    )

    def run(root, requests):
        proc = start_mcp_server(
            "compute", env_overrides=dict(profile, CHEM_COMPUTE_EVIDENCE_ROOT=str(root))
        )
        try:
            initialized = mcp_request(
                proc,
                dict(
                    jsonrpc="2.0",
                    id=1,
                    method="initialize",
                    params={
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "text-only", "version": "1"},
                    },
                ),
            )
            assert initialized["result"]["protocolVersion"] == "2024-11-05"
            mcp_notification(proc, dict(jsonrpc="2.0", method="notifications/initialized"))
            assert (
                "vasp"
                in call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
            )
            schema = call_mcp_tool(proc, "chem_compute_list_tools", discovery, 3)["tools"][0][
                "inputSchema"
            ]
            replies = []
            for rid, args in enumerate(requests, 4):
                jsonschema.validate(args["arguments"], schema)
                reply = mcp_request(
                    proc,
                    dict(
                        jsonrpc="2.0",
                        id=rid,
                        method="tools/call",
                        params={
                            "name": "chem_compute_call_tool",
                            "arguments": args,
                        },
                    ),
                )["result"]
                body = json.loads(reply["content"][0]["text"])
                assert body == reply["structuredContent"]
                replies.append(body)
            return replies
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    (original,) = run(evidence, [request])
    assert "execution_cache_available" not in original["result"]
    item = original["result"]["items"][0]
    pin = dict(request, known_result_versions={"ionic": item["result_version"]})
    (isolated,) = run(tmp_path / "other-evidence", [pin])
    separate = isolated["result"]["items"][0]
    assert separate["result"]["ionic_steps"] == item["result"]["ionic_steps"]
    assert separate["result_version"] != item["result_version"]
    assert not separate.get("result_reused")

    path.write_text(" 1 F= -2.0 E0= -2.0 d E = 0.0\n")
    blocked = dict(
        pin,
        arguments=dict(pin["arguments"], incremental=True),
        batch=[
            dict(id="ionic", arguments={"persistent_cursor": True}),
        ],
    )
    safe = dict(blocked, batch=[dict(id="ionic", arguments={"persistent_cursor": False})])
    timeout = dict(
        safe,
        batch=[
            dict(id="deadline", arguments={"parse_timeout_seconds": 1e-12}),
            *safe["batch"],
        ],
        max_workers=2,
    )
    persistent = {
        k: v for k, v in blocked.items() if k not in {"known_result_versions", "result_versions"}
    }
    changed, refused, partial, recovered, live = run(
        evidence, [pin, blocked, timeout, safe, persistent]
    )
    reread = changed["result"]["items"][0]
    assert item["result"]["last_free_energy"] == -1.0
    assert reread["result"]["last_free_energy"] == -2.0
    assert reread["result_version"] != item["result_version"]
    assert reread["handler_executed"] and not reread.get("execution_reused")
    assert refused["handler_executed"] is False
    assert refused["error"]["code"] == "invalid_local_batch"
    assert "if_observation_version" in refused["error"]["message"]
    assert live["result_status"] == "ok"
    assert live["result"]["items"][0]["result"]["last_free_energy"] == -2.0
    assert "result_version" not in live["result"]["items"][0]
    assert partial["result_status"] == "partial"
    expired, unaffected = partial["result"]["items"]
    assert expired["result"]["blockers"] == ["incremental_parser_timeout"]
    assert "result_version" not in expired
    assert unaffected["result"]["last_free_energy"] == -2.0
    assert recovered["result_status"] == "ok"


def test_stdio_local_retrieval_without_qdrant(tmp_path):
    import os
    import subprocess
    import sys

    from _mcp_test_helpers import ROOT

    project = tmp_path / "project"
    project.mkdir()
    (project / "report.md").write_text("Copper adsorption fixture, not a measured energy.\n")
    config = tmp_path / "absent-config.json"
    marker = tmp_path / "qdrant-import"
    env = dict(
        os.environ,
        CHEM_COMPUTE_PROJECT_ROOT=str(project),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "evidence"),
        CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
        PYTHONPATH=os.pathsep.join(
            map(str, [ROOT / "tools/mcp", *sorted((ROOT / "packages").glob("*/src"))])
        ),
    )
    script = """
import runpy, sys
from importlib.abc import MetaPathFinder
from pathlib import Path

marker = Path(sys.argv.pop())

class MissingQdrant(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "qdrant_client":
            marker.touch()
            raise ModuleNotFoundError("fixture without Qdrant", name=fullname)

sys.meta_path.insert(0, MissingQdrant())
runpy.run_path("tools/mcp/chem_mcp_server.py", run_name="__main__")
"""
    with ExitStack() as stack:
        proc = stack.enter_context(
            subprocess.Popen(
                [sys.executable, "-B", "-c", script, str(marker)],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )
        stack.callback(proc.terminate)
        initialize_mcp(proc)
        available = call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)
        assert "services" in available["servers"]
        names = [
            "services_search_query",
            "services_search_import",
            "services_connect",
            "services_configure",
        ]
        definitions = call_mcp_tool(
            proc,
            "chem_compute_list_tools",
            dict(server="services", tools=names, detail="full"),
            3,
        )
        schemas = {row["name"]: row["inputSchema"] for row in definitions["tools"]}
        query = dict(
            skill_example(
                "chem-real-compute-orchestration",
                "services_search_query",
                case="local-without-qdrant",
            ),
            project_root=str(project),
            config_path=str(config),
        )
        imported = dict(
            project_root=str(project),
            config_path=str(config),
            source="report.md",
            format="documents",
            activate=True,
        )

        def routed(tool, args, request_id):
            jsonschema.validate(args, schemas[tool])
            return call_mcp_tool(
                proc,
                "chem_compute_call_tool",
                dict(
                    server="services",
                    tool=tool,
                    arguments=args,
                ),
                request_id,
            )["result"]

        missing = routed("services_search_query", query, 4)
        assert missing["status"] == "error"
        saved = routed("services_search_import", imported, 5)
        assert saved["activated"] and not saved["qdrant_verified"]
        result = routed("services_search_query", query, 6)
        assert result["backend"] == "local"
        assert result["results"][0]["source_ref"] == "report.md"
        assert not marker.exists()

        scope = dict(project_root=str(project), config_path=str(config))
        connected = routed(
            "services_connect",
            dict(scope, service="qdrant", connection={"endpoint": "http://127.0.0.1:6333"}),
            7,
        )
        assert connected["status"] == "ok"
        selected = routed("services_configure", dict(scope, settings={"retrieval": "qdrant"}), 8)
        assert selected["status"] == "ok" and not marker.exists()
        blocked = routed("services_search_import", imported, 9)
        assert blocked["status"] == "error" and blocked["error_type"] == "ModuleNotFoundError"
        assert marker.exists()
        restored = routed("services_configure", dict(scope, settings={"retrieval": "local"}), 10)
        assert restored["status"] == "ok"
        after = routed("services_search_query", query, 11)
        assert after["results"] == result["results"]


def test_stdio_mixed_domain_reads_without_torch_or_sklearn(tmp_path):
    import os
    import subprocess
    import sys

    from _mcp_test_helpers import ROOT

    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            map(str, [ROOT / "tools/mcp", *sorted((ROOT / "packages").glob("*/src"))])
        ),
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_AUTHORITY_DB="",
        CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            """
import runpy
import sys
from importlib.abc import MetaPathFinder
class MissingOptionalBackends(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"torch", "sklearn"}:
            raise ModuleNotFoundError(f"unavailable in this fixture: {fullname}", name=fullname)
sys.meta_path.insert(0, MissingOptionalBackends())
runpy.run_path("tools/mcp/chem_mcp_server.py", run_name="__main__")
""",
        ],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    requests = {
        "vasp": [
            "vasp_kpoints_plan",
            dict(strategy="gamma", mesh=[2, 2, 1]),
        ],
        "ml-train": [
            "ml_train_evaluate_predictions",
            dict(
                project_root=str(tmp_path),
                request=dict(
                    operation="grouped_regression_v1",
                    folds=2,
                    seed=5,
                    features=[dict(name="volume", unit="A^3", source="fixture")],
                    target=dict(name="bulk_modulus", unit="GPa", source="fixture"),
                    rows=[
                        dict(
                            sample_id=str(i),
                            material_id=str(i),
                            parent_id=str(i),
                            values=[i],
                            label=10 + i,
                        )
                        for i in range(8)
                    ],
                ),
            ),
        ],
        "md-analysis": [
            "md_analysis_diffusion_from_msd",
            dict(
                time=[0, 1, 2, 3, 4],
                msd=[0, 1, 2, 3, 4],
                dimensions=3,
                time_unit="ps",
                msd_unit="angstrom^2",
                fit_start=0,
                fit_end=4,
            ),
        ],
    }
    try:
        initialize_mcp(proc)
        assert set(requests) <= set(
            call_mcp_tool(proc, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        )
        found = call_mcp_tool(
            proc,
            "chem_compute_list_tools",
            dict(
                detail="full", selections={server: [tool] for server, (tool, _) in requests.items()}
            ),
            3,
        )
        assert found["status"] == "ok"
        assert [row["server"] for row in found["tools"]] == list(requests)
        results = {}
        for rid, row in enumerate(found["tools"], 4):
            server = row["server"]
            tool, arguments = requests[server]
            assert row["name"] == tool
            jsonschema.validate(arguments, row["inputSchema"])
            results[server] = call_mcp_tool(
                proc,
                "chem_compute_call_tool",
                dict(server=server, tool=tool, arguments=arguments),
                rid,
            )
        assert results["vasp"]["result"]["mesh"] == [2, 2, 1]
        assert results["ml-train"]["result"]["blockers"] == ["regression_dependency_missing"]
        assert results["md-analysis"]["result_status"] == "ok"
        diagnostic = results["md-analysis"]["result"]["msd_fit_diagnostics"]
        assert diagnostic["candidate_diffusion_cm2_s"] == pytest.approx(1e-4 / 6)
        assert diagnostic["unit_conversion"]["output_unit"] == "cm^2/s"
        assert results["md-analysis"]["stage_response"]["scientific_qualification_passed"] is False

        md_tool, md_arguments = requests["md-analysis"]
        batch = dict(
            server="md-analysis",
            tool=md_tool,
            arguments=md_arguments,
            batch=[dict(id="fixture", arguments={})],
            result_versions=True,
        )
        current = call_mcp_tool(proc, "chem_compute_call_tool", batch, 7)["result"]["items"][0]
        controlled = call_mcp_tool(
            proc,
            "chem_compute_call_tool",
            dict(
                batch,
                execution_mode="controlled",
                known_result_versions={"fixture": current["result_version"]},
            ),
            8,
        )
        assert controlled["result_status"] != "ok"
        denied = controlled["result"]["items"][0]
        assert "result_reused" not in denied
        assert denied["result"]["readiness"]["blockers"] == ["md_analysis_readiness_refs_missing"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_stdio_rejects_reuse_for_non_deterministic_local_batch(tmp_path):
    path = tmp_path / "OSZICAR"
    path.write_text(" 1 F= -1.0 E0= -1.0 d E = 0.0\n")
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_AUTHORITY_DB": "",
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    proc = start_mcp_server("compute", env_overrides=env)
    try:
        initialized = initialize_mcp(proc)
        assert initialized["result"]["protocolVersion"]
        discovery = call_mcp_tool(
            proc,
            "chem_compute_list_tools",
            {"selections": {"vasp": ["vasp_parse_oszicar"]}, "detail": "full"},
            2,
        )
        tool = discovery["tools"][0]
        assert tool["local_batch"] is True
        assert "execution_reuse_available" not in tool
        request = {
            "server": "vasp",
            "tool": "vasp_parse_oszicar",
            "arguments": {"path": str(path)},
            "batch": [{"id": "ionic", "arguments": {}}],
            "reuse_execution": True,
        }
        reply = call_mcp_tool(proc, "chem_compute_call_tool", request, 3)
        assert reply["status"] == "error"
        assert reply["call_status"] == "error"
        assert reply["result_status"] == "failed"
        assert reply["handler_executed"] is False
        assert reply["error"]["code"] == "execution_reuse_unavailable"
        assert reply["error"]["details"]["retry_with"] == {"reuse_execution": False}
        retry = call_mcp_tool(
            proc,
            "chem_compute_call_tool",
            {**request, "reuse_execution": False},
            4,
        )
        assert retry["status"] == "ok"
        assert retry["result"]["items"][0]["handler_executed"] is True
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_named_submission_lookup_lists_same_name_tasks_without_selecting_one(tmp_path, monkeypatch):
    from chem_compute_ops.project_task_store import save_task_event

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)
    server = load_chem_mcp_server()
    discover = server.chem_compute_list_tools
    query = dict(query="昨天的Cu111_表面单点交上去了没有\uff1f", detail="index")
    name = "chem_compute_project_tasks"
    unscoped = discover(query)
    assert [item["name"] for item in unscoped["tools"]] == [name]
    assert "next_call" not in unscoped
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    for text in (query["query"], "任务 Cu111_static 提交成功了吗?", "Ni211-弛豫提交了没"):
        lookup = discover(dict(query, query=text))
        assert [item["name"] for item in lookup["tools"]] == [name]
        call = lookup["next_call"]
        assert call["tool"] == name and call["arguments"]["project_root"] == str(root)
        assert set(call["arguments"]) == {"project_root", "view", "execution_mode", "fields"}
    for text in ("我的报告 Cu111 交上去了没有?", "报告 report_static 提交了吗?", "Cu111_单点登录提交了吗?",
                 query["query"] + "unknown_parameter"):
        result = discover(dict(query, query=text))
        assert name not in {item["name"] for item in result["tools"]}
    assert not discover(dict(query, server="vasp"))["tools"]

    common = dict(project_root=str(root), engine="vasp", backend="remote", display_name="Cu111_表面单点",
                  remote_name="Cu111_static", task_family="static", target="fixture.invalid")
    save_task_event(dict(common, task_id="current", remote_workdir="/fixture/new"), action="submit",
                    result=dict(status="uncertain", submission_uncertain=True))
    save_task_event(dict(common, task_id="prior", remote_workdir="/fixture/old"), action="status",
                    result=dict(status="completed", job_ids=["1901"], scheduler_terminal_confirmed=True))
    tools = server.build_tools("compute")
    response = server.invoke_mcp_tool("compute", name, tools, discover(query)["next_call"]["arguments"])
    rows = {r["task_id"]: r for r in response["payload"]["tasks"]}
    assert len(rows) == 2 and all(row["context"]["display_name"] == common["display_name"] for row in rows.values())
    assert rows["prior"]["job_ids"] == ["1901"]
    assert not rows["current"]["job_ids"] and rows["current"]["submission_uncertain"]


def test_vasp_copy_review_suggests_only_scoped_local_hash_checks(tmp_path, monkeypatch):
    discover = load_chem_mcp_server().chem_compute_list_tools
    name = "chem_compute_project_tasks"
    question = "请确认收回的 VASP 优化结果有没有被替换\uff0c先别重投"
    query = dict(query=question, detail="index")
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)
    unscoped = discover(query)
    assert unscoped["tools"][0]["name"] == name and "next_call" not in unscoped
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    expected = dict(project_root=str(tmp_path), execution_mode="assist", engine="vasp",
                    view="results", fields=["collection_repair", "collection_repair.local_files"])
    relaxed = dict(expected, review_filter={"task_family": ["relax", "adsorption", "cell_relax"]})
    for text in (question, "上次收回来的VASP弛豫文件和当时一样吗\uff1f"):
        assert discover(dict(query, query=text))["next_call"] == dict(tool=name, arguments=relaxed)
    general = discover(dict(query, query="核对一下已取回的 vasp 作业输出, 哪些改过了?"))
    assert general["next_call"] == dict(tool=name, arguments=expected)
    for scope in ("只看昨天", "指定标签", "不要读文件", "别访问磁盘"):
        assert discover(dict(query, query=scope + question)).get("next_call", {}).get("tool") != name
    by_job = discover(dict(query, query="收回的VASP作业号00150结果是不是被换了\uff1f"))
    assert by_job["next_call"] == dict(tool=name, arguments=dict(expected, job_ids=["00150"]))
    for extra in ("和QE", " /tmp/test", " unknown_parameter", " 500", " ENCUT=500", "参数", "路径"):
        assert discover(dict(query, query=question + extra)).get("next_call", {}).get("tool") != name
    assert not discover(dict(query, server="vasp"))["tools"]
