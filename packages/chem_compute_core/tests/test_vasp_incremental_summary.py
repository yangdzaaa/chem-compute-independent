"""Incremental observations must stay distinct from full, verified parsing."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from _mcp_router_helpers import load_chem_mcp_server


def probe(kind, path, **kwargs):
    server = load_chem_mcp_server()
    result = server.chem_compute_call_tool({
        "server": "vasp", "tool": f"vasp_parse_{kind}",
        "arguments": dict(path=str(path), incremental=True, **kwargs),
    })
    assert result["call_status"] == "ok", result["error"]
    assert not result["can_promote_to_success"]
    return result["result"]


def test_incremental_force_series_preserves_pending_ionic_iteration(tmp_path):
    path = tmp_path / "OUTCAR"
    block = "TOTAL-FORCE\n-----\n0 0 0 0 0 1\n-----\n"
    path.write_text("NIONS = 1\nIteration 12( 1)\n" + block + "Iteration 13( 1)\nIteration 14( 1)\n")
    initial = probe("outcar_summary", path, persistent_cursor=True)
    assert initial["force_history"][0]["ionic_iteration"] == 12
    with path.open("a") as handle:
        handle.write(block)
    updated = probe("outcar_summary", path, persistent_cursor=True)
    assert [(r["step"], r["ionic_iteration"]) for r in updated["force_history"]] == [(1, 12), (2, 14)]
    assert probe("outcar_summary", path, persistent_cursor=True)["bytes_read"] == 0


def test_incremental_outcar_waits_for_lines_and_complete_forces(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        "vasp.6.4\n NIONS = 2\n" + " filler\n" * 20000
        + " free energy TOTEN = -2 eV\nTOTAL-FORCE\n-----\n0 0 0 0 0 1\n1 1 1 0 0 2"
    )
    first = probe("outcar_summary", path)
    assert first["status"] == "partial"
    assert first["complete_force_blocks"] == 0
    assert first["pending_bytes"] and not first["latest_force_block_complete"]
    assert probe("outcar_summary", path)["bytes_read"] == 0
    with path.open("ab") as handle:
        handle.write(b".5\n-----\n free energy TOTEN = -3.0 eV\n")
    second = probe("outcar_summary", path)
    assert second["read_strategy"] == "append"
    assert second["bytes_read"] < 10000
    assert second["max_force_ev_per_ang"] == 2.5
    assert second["total_energy_ev"] == -3
    assert second["scientific_qualification_status"] == "not_evaluated"
    assert "source_sha256" not in second
    from chem_compute_vasp.text_output import stream_outcar_summary

    full = stream_outcar_summary(path)
    for key in ("force_history", "complete_force_blocks", "total_energy_ev", "nions"):
        assert second[key] == full[key]
    with path.open("ab") as handle:
        handle.write(b"General timing and accounting informations\nvasp.6.5\n NIONS = 1\n")
    restarted = probe("outcar_summary", path)
    assert not restarted["completed"] and restarted["complete_force_blocks"] == 0
    assert restarted["total_energy_ev"] is None and restarted["segment"] == 2


def test_incremental_oszicar_partial_restarts_and_replacements(tmp_path):
    path = tmp_path / "OSZICAR"
    path.write_text("DAV: 1 -10 1e-3 1e-3\n 1 F= -2 E0= -3\n 2 F= -3")
    result = probe("oszicar", path)
    assert result["ionic_step_count"] == 1 and result["last_free_energy"] == -2
    with path.open("ab") as handle:
        handle.write(b".5 E0= -4\n")
    assert probe("oszicar", path)["last_free_energy"] == -3.5
    path.write_text("1 F= -8\n")
    assert probe("oszicar", path)["read_strategy"] == "rescan"
    path.write_text("1 F= -9\n")
    assert probe("oszicar", path)["last_free_energy"] == -9
    path.write_text("1 F= -6\n2 F= -10\n")
    assert probe("oszicar", path)["ionic_steps"][0]["free_energy"] == -6
    other = path.with_name("new")
    other.write_text("3 F= -7\n" + " filler\n" * 200)
    other.replace(path)
    assert probe("oszicar", path)["ionic_step_count"] == 1
    with path.open("a") as handle:
        handle.write("DAV: 1 -1 1e-3 1e-4\n1 F= -1\n")
    result = probe("oszicar", path)
    assert result["segment"] == 2 and result["ionic_step_count"] == 1
    assert result["electronic_step_count"] == 1
    assert result["first_ionic_step"]["free_energy"] == -1
    with path.open("a") as handle:
        handle.write("DAV: 1 -2 1e999 1e-4\n")
    growing = probe("oszicar", path, if_observation_version=result["observation_version"])
    assert growing["last_electronic_step"] is None and growing["pending_electronic_steps"] == 1
    with path.open("a") as handle:
        handle.write("DAV: 2 -2 1e-6 1e-5\n2 F= -2 E0= -2\n")
    complete = probe("oszicar", path, if_observation_version=growing["observation_version"])
    assert complete["read_strategy"] == "append" and complete["pending_electronic_steps"] == 0
    assert complete["last_electronic_step"]["iteration"] == 2
    assert complete["first_ionic_step"] == result["first_ionic_step"] and complete["last_free_energy"] == -2


@pytest.mark.parametrize("kind", ["oszicar", "outcar_summary"])
def test_incremental_local_only(kind):
    result = probe(kind, "/ignored", backend="remote", remote_fixture_mode="local_snapshot")
    assert result["blockers"] == ["incremental_requires_local_file"]


def test_constraint_change_invalidates_history_and_bounded_views_are_isolated(tmp_path):
    path = tmp_path / "OUTCAR"
    poscar = tmp_path / "POSCAR"
    header = "Cu\n1\n1 0 0\n0 1 0\n0 0 1\nCu\n1\nSelective dynamics\nDirect\n0 0 0 "
    poscar.write_text(header + "T T T\n")
    path.write_text("NIONS = 1\n" + "TOTAL-FORCE\n-----\n0 0 0 0 0 2\n-----\n" * 21)
    first = probe("outcar_summary", path)
    assert first["active_max_force_ev_per_ang"] == 2
    assert first["complete_force_blocks"] == 21 and len(first["force_history"]) == 12
    first["force_history"].clear()
    assert len(probe("outcar_summary", path)["force_history"]) == 12
    poscar.write_text(header + "T T F\n")
    updated = probe("outcar_summary", path)
    assert updated["read_strategy"] == "rescan"
    assert updated["active_max_force_ev_per_ang"] == 0


def test_mutation_during_read_discards_uncommitted_state(tmp_path, monkeypatch):
    from chem_compute_vasp import live_log

    path = tmp_path / "OSZICAR"
    path.write_text("1 F= -1\n")
    sample = live_log._sample

    def append_in_flight(stream, size):
        with path.open("a") as output:
            output.write("2 F= -2\n")
        return sample(stream, size)

    with monkeypatch.context() as patch:
        patch.setattr(live_log, "_sample", append_in_flight)
        result = live_log.observe_log(path, "OSZICAR")
    assert result["warnings"] == ["source_changed_during_read"]
    assert result["status"] == "partial" and "last_free_energy" not in result
    assert live_log.observe_log(path, "OSZICAR")["ionic_step_count"] == 2
    with path.open("a") as output:
        output.write("3 F= -3\n")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: live_log.observe_log(path, "OSZICAR"), range(8)))
    assert sum(row["read_strategy"] == "append" for row in results) == 1
    assert all(row["ionic_step_count"] == 3 for row in results)
    live_log._cursor.cache_clear()
    cold = live_log.observe_log(path, "OSZICAR")
    assert cold["read_strategy"] == "initial" and cold["ionic_steps"] == results[0]["ionic_steps"]


def test_incremental_outcar_no_header_restart_and_observation_version(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text("vasp.6.4\n NIONS=1\n NELM=60\n IBRION=2\n EDIFFG=-.03\n"
                    "Iteration 1( 1)\n EDIFF is reached\n"
                    "TOTAL-FORCE\n-----\n0 0 0 0 0 2\n-----\n"
                    "Iteration 2( 1)\n")
    initial = probe("outcar_summary", path)
    assert initial["first_force_block"]["max_force_ev_per_ang"] == 2
    assert not initial["electronic_cycles"]["last_cycle_converged"]
    assert initial["executed_optimization_settings"]["IBRION"] == 2
    same = probe("outcar_summary", path, if_observation_version=initial["observation_version"])
    assert same["not_modified"] and same["bytes_read"] == 0 and "force_history" not in same
    with path.open("a") as output:
        output.write(" EDIFF is reached\n IBRION=1\n EDIFFG=-.02\nIteration 1( 1)\n"
                     "TOTAL-FORCE\n-----\n0 0 0 0 0 .025\n-----\n")
    updated = probe("outcar_summary", path, if_observation_version=initial["observation_version"])
    assert not updated["not_modified"] and updated["segment"] == 2
    assert updated["executed_optimization_settings"] == {"IBRION": 1, "EDIFFG": -.02}
    assert updated["electronic_cycles"]["cycles"] == 1
    assert not updated["electronic_cycles"]["last_cycle_converged"]
    assert updated["first_force_block"]["max_force_ev_per_ang"] == .025


def test_active_force_uses_the_cell_of_its_complete_frame(tmp_path):
    path = tmp_path / "OUTCAR"
    (tmp_path / "POSCAR").write_text(
        "H\n1\n2 0 0\n0 2 0\n0 0 2\nH\n1\nSelective dynamics\nDirect\n0 0 0 T F F\n"
    )
    path.write_text(
        "Iteration 1( 1)\nEDIFF is reached\ndirect lattice vectors    reciprocal lattice vectors\n"
        "2 2 0\n0 2 0\n0 0 2\nTOTAL-FORCE\n---\n0 0 0 0 1 0\n---\n"
        "Iteration 2( 1)\ndirect lattice vectors    reciprocal lattice vectors\n2 0 0\n0 2 0\n0 0 2\n"
    )
    first = probe("outcar_summary", path)
    assert first["active_max_force_ev_per_ang"] == pytest.approx(2 ** -.5)
    assert first["active_max_force_atom_1based"] == 1
    assert not first["electronic_cycles"]["last_cycle_converged"]
    with path.open("a") as stream:
        stream.write("EDIFF is reached\nTOTAL-FORCE\n---\n0 0 0 0 1 0\n---\n")
    final = probe("outcar_summary", path)
    assert final["active_max_force_ev_per_ang"] == 0
    assert final["first_force_block"]["active_max_force_ev_per_ang"] == pytest.approx(2 ** -.5)
    assert final["read_strategy"] == "append"


def test_outcar_rotation_and_single_ionic_step_restart(tmp_path):
    path = tmp_path / "OUTCAR"
    first_run = "Iteration 1( 1)\nEDIFF is reached\nfree energy TOTEN = -1 eV\n"
    path.write_text(first_run)
    first = probe("outcar_summary", path)
    with path.open("a") as stream:
        stream.write("Iteration 1( 1)\nfree energy TOTEN = -2 eV\n")
    restarted = probe("outcar_summary", path)
    assert restarted["segment"] == first["segment"] + 1
    assert restarted["total_energy_ev"] == -2
    assert not restarted["electronic_cycles"]["last_cycle_converged"]
    rotated = path.with_suffix(".old")
    path.rename(rotated)
    path.write_text(first_run)
    replacement = probe("outcar_summary", path, if_observation_version=restarted["observation_version"])
    assert replacement["read_strategy"] == "rescan"
    assert replacement["total_energy_ev"] == -1 and replacement["segment"] == 1
    assert replacement["electronic_cycles"]["last_cycle_converged"]


def test_thousand_directory_progress_stdio(tmp_path, record_property):
    import json
    from time import perf_counter

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="local_progress")
    small = " NIONS=1\nIteration 1( 1)\n EDIFF is reached\nTOTAL-FORCE\n-----\n0 0 0 0 0 2\n-----\n"
    paths = []
    for i in range(1000):
        directory = tmp_path / str(i)
        directory.mkdir()
        path = directory / "OUTCAR"
        path.write_text(small + (" filler\n" * 500_000 if i == 0 else ""))
        paths.append(path)
    evidence = tmp_path / "evidence"
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence)}
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })["tools"][0]
        assert schema["local_batch"] is True
        assert "if_observation_version" in schema["inputSchema"]["properties"]
        selected = ["observation_version", "not_modified", "bytes_read", "read_strategy",
                    "max_force_ev_per_ang", "complete_force_blocks"]

        def poll(phase, prior=None, *, changes_only=False):
            rows, sizes = [], []
            started = perf_counter()
            for start in range(0, 1000, 100):
                batch = []
                for i in range(start, start + 100):
                    arguments = dict(example["arguments"], path=str(paths[i]), changes_only=changes_only)
                    if prior:
                        arguments["if_observation_version"] = prior[i]["observation_version"]
                    batch.append({"id": str(i), "arguments": arguments})
                reply = call_mcp_tool(process, "chem_compute_call_tool", {
                    "server": example["server"], "tool": example["tool"], "batch": batch,
                    "max_workers": 2,
                })
                assert reply["call_status"] == "ok", reply["error"]
                sizes.append(len(json.dumps(reply).encode()))
                rows.extend(item["result"] for item in reply["result"]["items"])
            record_property(f"{phase}_seconds", perf_counter() - started)
            record_property(f"{phase}_source_bytes", sum(row.get("bytes_read", 0) for row in rows))
            record_property(f"{phase}_checkpoint_read", sum(row.get("checkpoint_bytes_read", 0) for row in rows))
            record_property(f"{phase}_checkpoint_written", sum(row.get("checkpoint_bytes_written", 0) for row in rows))
            record_property(f"{phase}_json_bytes", sum(sizes))
            return rows

        cold = poll("cold")
        assert all(row["complete_force_blocks"] == 1 for row in cold)
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        warm = poll("warm", cold)
        assert all(row["not_modified"] and row["cursor_restored"] and row["bytes_read"] == 0 for row in warm)
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        compact = poll("compact", cold, changes_only=True)
        assert all(row["not_modified"] and "transport_receipt" not in row for row in compact)
        with paths[0].open("a") as output:
            output.write("Iteration 2( 1)\nTOTAL-FORCE\n-----\n0 0 0 0 0 1.25")
        partial = poll("partial", cold)
        assert [i for i, row in enumerate(partial) if not row["not_modified"]] == [0]
        assert partial[0]["complete_force_blocks"] == 1
        with paths[0].open("a") as output:
            output.write("\n-----\n EDIFF is reached\n")
        updated = poll("one_change", partial, changes_only=True)
        assert updated[0]["read_strategy"] == "append" and updated[0]["bytes_read"] < 4000
        assert updated[0]["max_force_ev_per_ang"] == 1.25
        assert all(row["not_modified"] for row in updated[1:])
        full = call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {"path": str(paths[0])}, "fields": selected[-2:],
        })["result"]
        assert all(full[key] == updated[0][key] for key in selected[-2:])
    finally:
        process.kill()
        process.wait()


def test_full_prefix_verification_and_compact_progress_stdio(tmp_path):
    from hashlib import sha256

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="verified_progress")
    log = tmp_path / "OUTCAR"
    body = b" filler\n" * 500
    log.write_bytes(body + b"free energy TOTEN = -2 eV\n"
                    b"number of electron 1.0 magnetization 0.5\n" + body * 3)
    env = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "cache")}

    def run(process, **options):
        return call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {**example["arguments"], "path": str(log), **options},
        })["result"]

    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        assert "prefix_verification" in schema["tools"][0]["inputSchema"]["properties"]
        first = run(process)
        assert first["total_energy_ev"] == -2
        assert first["parsed_prefix_sha256"] == sha256(log.read_bytes()).hexdigest()
        assert first["last_reported_total_moment_mu_b"] == .5
        short = run(process, if_observation_version=first["observation_version"])
        assert set(short) == {"status", "not_modified", "observation_version", "can_promote_to_success"}
        (tmp_path / "INCAR").write_text("NELM=80\n")
        changed_input = run(process, if_observation_version=first["observation_version"])
        assert not changed_input["not_modified"] and changed_input["bytes_read"] == 0
        original_size = log.stat().st_size
        with log.open("r+b") as stream:
            stream.seek(len(body))
            stream.write(b"free energy TOTEN = -3 eV\n")
            stream.seek(0, 2)
            stream.write(b" elapsed\n")
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        rewritten = run(process)
        assert rewritten["read_strategy"] == "rescan" and rewritten["total_energy_ev"] == -3
        assert rewritten["last_reported_total_moment_mu_b"] == .5
        assert rewritten["verification_bytes"] == original_size
        before_append = log.stat().st_size
        new_line = b"free energy TOTEN = -4 eV\n"
        with log.open("ab") as stream:
            stream.write(new_line)
        new = run(process)
        assert new["read_strategy"] == "append" and new["total_energy_ev"] == -4
        assert new["verification_bytes"] == before_append and new["consumed_bytes"] == len(new_line)
        assert new["parsed_prefix_sha256"] == sha256(log.read_bytes()).hexdigest()
    finally:
        process.kill()
        process.wait()


def test_append_only_progress_stdio(tmp_path, record_property):
    import os
    import stat
    from time import perf_counter

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="append_only_progress")
    path = tmp_path / "OUTCAR"
    path.write_bytes(b" padding\n" * 500_000 + b"free energy TOTEN = -1.25")
    env = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "cache")}
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        assert "append_only" in schema["tools"][0]["inputSchema"]["properties"]["prefix_verification"]["enum"]

        def read(**options):
            return call_mcp_tool(process, "chem_compute_call_tool", {
                **example, "arguments": {**example["arguments"], "path": str(path), **options},
            })["result"]

        assert read()["blockers"] == ["incremental_append_only_protection_required"]
        if not hasattr(os, "chflags"):
            pytest.skip("filesystem append-only flags required")
        baseline = read(prefix_verification="full")
        try:
            os.chflags(path, stat.UF_APPEND)
        except OSError as exc:
            pytest.skip(f"filesystem lacks append-only protection: {exc}")
        cold = read()
        assert cold["pending_bytes"] == baseline["pending_bytes"]
        with pytest.raises(PermissionError), path.open("r+b") as handle:
            handle.write(b"x")
        with path.open("ab") as handle:
            handle.write(b" eV\n")
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        started = perf_counter()
        resumed = read()
        record_property("protected_append_seconds", perf_counter() - started)
        record_property("protected_append_bytes", resumed["bytes_read"])
        assert resumed["read_strategy"] == "append" and resumed["cursor_restored"]
        assert resumed["verification_bytes"] == 0 and resumed["bytes_read"] < 40
        assert resumed["total_energy_ev"] == -1.25
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        os.chflags(path, 0)
        started = perf_counter()
        full = read(prefix_verification="full")
        record_property("full_prefix_seconds", perf_counter() - started)
        record_property("full_prefix_bytes", full["bytes_read"])
        assert full["total_energy_ev"] == resumed["total_energy_ev"]
        assert full["verification_bytes"] >= 4_000_000
        assert read()["blockers"] == ["incremental_append_only_protection_required"]
        # Clearing protection invalidates the trusted cursor.  Re-enabling it
        # must not let a stale checkpoint skip a rewrite window.
        os.chflags(path, stat.UF_APPEND)
        restarted = read()
        assert restarted["read_strategy"] == "initial"
        assert not restarted["cursor_restored"]
        assert restarted["total_energy_ev"] == resumed["total_energy_ev"]
    finally:
        if hasattr(os, "chflags"):
            os.chflags(path, 0)
        process.kill()
        process.wait()


def test_observation_page_reports_only_changes_and_errors_stdio(tmp_path, record_property):
    import json
    from time import perf_counter

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="progress_page")
    entries = []
    small = " NIONS=1\nIteration 1( 1)\n EDIFF is reached\nTOTAL-FORCE\n-----\n0 0 0 0 0 2\n-----\n"
    for index in range(1000):
        directory = tmp_path / str(index)
        directory.mkdir()
        path = directory / "OUTCAR"
        path.write_text(small + (" filler\n" * 500_000 if index == 0 else ""))
        entries.append({"id": str(index), "path": str(path)})
    env = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "cache")}
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        assert "observation_page" in schema["tools"][0]["inputSchema"]["properties"]

        def read(**options):
            request = {
                **example, "arguments": {**example["arguments"], "observation_page": {
                    **example["arguments"]["observation_page"], "entries": entries, **options,
                }},
            }
            reply = call_mcp_tool(process, "chem_compute_call_tool", request)
            assert reply["call_status"] == "ok", reply["error"]
            return reply, len(json.dumps(request).encode())

        def scan(phase, **options):
            offset, token = 0, None
            results, count, source_bytes, checkpoint_bytes, request_bytes, receipt_bytes = [], 0, 0, 0, 0, 0
            start = perf_counter()
            while offset is not None:
                reply, sent_bytes = read(offset=offset, **({"page_token": token} if token else {}), **options)
                result = reply["result"]
                offset, token = result["next_offset"], result["page_token"]
                results.extend(result["changes"])
                count += result["unchanged_count"]
                source_bytes += result["source_bytes_read"]
                checkpoint_bytes += result["checkpoint_bytes_read"]
                request_bytes += sent_bytes
                receipt_bytes += len(json.dumps(reply).encode())
            record_property(f"{phase}_seconds", perf_counter() - start)
            record_property(f"{phase}_receipt_bytes", receipt_bytes)
            record_property(f"{phase}_source_bytes", source_bytes)
            record_property(f"{phase}_checkpoint_bytes", checkpoint_bytes)
            record_property(f"{phase}_request_bytes", request_bytes)
            return results, count, token

        cold, unchanged, _ = scan("page_cold")
        assert [row["id"] for row in cold] == [entry["id"] for entry in entries] and unchanged == 0
        assert all(row["complete_force_blocks"] == 1 for row in cold)
        for row, entry in zip(cold, entries, strict=True):
            entry["if_observation_version"] = row["observation_version"]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        warm, unchanged, prior_token = scan("page_warm", limit=500)
        assert not warm and unchanged == 1000
        from pathlib import Path

        with Path(entries[0]["path"]).open("a") as handle:
            handle.write("Iteration 2( 1)\nTOTAL-FORCE\n-----\n0 0 0 0 0 1.25\n-----\n EDIFF is reached\n")
        Path(entries[700]["path"]).unlink()
        changed, unchanged, _ = scan("page_changed", limit=500)
        assert unchanged == 998 and [row["id"] for row in changed] == ["0", "700"]
        assert changed[0]["read_strategy"] == "append"
        assert changed[0]["max_force_ev_per_ang"] == 1.25
        assert changed[0]["active_max_force_ev_per_ang"] is None
        assert changed[1]["blockers"] == ["incremental_source_missing"]
        serial, unchanged, _ = scan("page_serial", workers=1)
        assert unchanged == 998
        assert [{k: v for k, v in row.items() if k != "read_strategy"} for row in serial] == [
            {k: v for k, v in row.items() if k != "read_strategy"} for row in changed
        ]
        full = call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {"path": entries[0]["path"], "incremental": True},
        })["result"]
        assert full["max_force_ev_per_ang"] == changed[0]["max_force_ev_per_ang"]
        entries.reverse()
        assert read(offset=100, page_token=prior_token)[0]["result"]["blockers"] == [
            "observation_page_expired_or_invalid_offset"
        ]
    finally:
        process.kill()
        process.wait()


def test_observation_page_concurrent_corrupt_checkpoint_recovery_stdio(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="progress_page")
    cache = tmp_path / "cache"
    entries = []
    for label, log in (("ok", "free energy TOTEN = -1 eV\n"), ("warning", "BRMIX: very serious problems\n")):
        path = tmp_path / label / "OUTCAR"
        path.parent.mkdir()
        path.write_text(log)
        entries.append({"id": label, "path": str(path)})
    args = example["arguments"]
    args["observation_page"]["entries"] = entries

    def read(process):
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        assert "observation_page" in schema["tools"][0]["inputSchema"]["properties"]
        reply = call_mcp_tool(process, "chem_compute_call_tool", example)
        assert reply["call_status"] == "ok", reply
        return reply["result"]

    def server():
        return start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(cache)})

    process = server()
    try:
        cold = read(process)
    finally:
        process.kill()
        process.wait()
    assert cold["changes"][1]["error_markers"]
    for entry, row in zip(entries, cold["changes"], strict=True):
        entry["if_observation_version"] = row["observation_version"]
    checkpoints = sorted(cache.glob("vasp-live-log-*/*.json"))
    assert len(checkpoints) == 2
    checkpoints[0].write_text("{")
    processes = [server(), server()]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            recovered = list(pool.map(read, processes))
        for result in recovered:
            assert result["unchanged_count"] == 1
            assert [item["id"] for item in result["changes"]] == ["warning"]
            assert result["changes"][0]["error_markers"] == cold["changes"][1]["error_markers"]
        assert any(result["source_bytes_read"] for result in recovered)
        assert all(checkpoint.read_text().startswith('{"state":') for checkpoint in checkpoints)
    finally:
        for process in processes:
            process.kill()
            process.wait()


def test_retained_observation_pages_stdio(tmp_path, record_property):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from time import perf_counter

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="retained_progress_page")
    edit_example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="edit_retained_progress_page")
    evidence = tmp_path / "evidence"
    fixture = tmp_path / "runs"
    shards = []
    for group in range(20):
        entries = []
        for index in range(500):
            path = fixture / str(group) / str(index) / "OUTCAR"
            path.parent.mkdir(parents=True)
            path.write_text("free energy TOTEN = -1 eV\n")
            entries.append({"id": str(index), "path": str(path)})
        shards.append(entries)
    common = example["arguments"]
    page = common["observation_page"]

    def server():
        process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence)})
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        discovery = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        props = discovery["tools"][0]["inputSchema"]["properties"]["observation_page"]["properties"]
        assert {"page_ref", "edit_entries"} <= props.keys()
        return process

    def call(process, **kwargs):
        requests = {**example, "arguments": {**common, "observation_page": {
            "limit": page["limit"], "workers": page["workers"], **kwargs,
        }}}
        reply = call_mcp_tool(process, "chem_compute_call_tool", requests)
        assert reply["call_status"] == "ok", reply["error"]
        return reply["result"], len(json.dumps(requests).encode()), len(json.dumps(reply).encode())

    def scan(process, arguments, label):
        started = perf_counter()
        runs = [call(process, **item) for item in arguments]
        record_property(label + "_seconds", perf_counter() - started)
        for field, metric in (("source_bytes_read", "source_bytes"), ("checkpoint_bytes_read", "cursor_bytes"),
                              ("page_ref_bytes_read", "page_bytes"), ("page_ref_bytes_written", "written_bytes")):
            record_property(label + "_" + metric, sum(row.get(field, 0) for row, _, _ in runs))
        record_property(label + "_request_bytes", sum(n for _, n, _ in runs))
        record_property(label + "_reply_bytes", sum(n for _, _, n in runs))
        return [row for row, _, _ in runs]

    process = server()
    try:
        cold = scan(process, [{"entries": entries, "retain": True} for entries in shards], "retained_cold")
    finally:
        process.kill()
        process.wait()
    references = [row["page_ref"] for row in cold]
    assert len(set(references)) == 20

    process = server()
    try:
        legacy = scan(
            process,
            [{"entries": [{**item, "if_observation_version": row["observation_version"]}
                          for item, row in zip(entries, result["changes"], strict=True)]}
             for entries, result in zip(shards, cold, strict=True)],
            "inline_warm",
        )
        assert all(row["unchanged_count"] == 500 and not row["changes"] for row in legacy)
        assert sum(row["checkpoint_bytes_read"] for row in legacy) > 10_000_000
    finally:
        process.kill()
        process.wait()

    process = server()
    try:
        warm = scan(process, [{"page_ref": ref} for ref in references], "retained_warm")
        assert all(row["unchanged_count"] == 500 and not row["changes"] for row in warm)
        assert all(row["source_bytes_read"] == row["checkpoint_bytes_read"] == 0 for row in warm)
        assert sum(row["page_ref_bytes_read"] for row in warm) < 750_000
        path = Path(shards[0][3]["path"])
        with path.open("a") as stream:
            stream.write("free energy TOTEN = -2 eV\n")
        path.with_name("INCAR").write_text("EDIFFG = -0.01\n")
        Path(shards[7][3]["path"]).unlink()
        changed = scan(process, [{"page_ref": ref} for ref in references], "retained_changed")
        assert [index for index, row in enumerate(changed) if row["changes"]] == [0, 7]
        assert changed[0]["changes"][0]["total_energy_ev"] == -2
        assert changed[7]["changes"][0]["blockers"] == ["incremental_source_missing"]
        assert all(not row["checkpoint_bytes_read"] for index, row in enumerate(changed) if index != 0)
        assert changed[0]["page_ref"] != references[0]
        extra = fixture / "new" / "OUTCAR"
        extra.parent.mkdir()
        extra.write_text("free energy TOTEN = -3 eV\n")
        patch = edit_example["arguments"]["observation_page"]["edit_entries"]
        patch["remove_ids"] = ["0"]
        patch["upsert_entries"] = [{"id": "new", "path": str(extra)}]
        patched, request_bytes, response_bytes = call(process, page_ref=references[3], edit_entries=patch)
        record_property("retained_edit_request_bytes", request_bytes)
        record_property("retained_edit_reply_bytes", response_bytes)
        record_property("retained_edit_source_bytes", patched["source_bytes_read"])
        assert request_bytes < 1_000
        assert [row["id"] for row in patched["changes"]] == ["new"]
        assert patched["changes"][0]["total_energy_ev"] == -3
        assert patched["unchanged_count"] == 499
        assert patched["checkpoint_bytes_read"] == 0
        assert extra.stat().st_size <= patched["source_bytes_read"] <= 2 * extra.stat().st_size
        full_manifest = [
            {**item, "if_observation_version": row["observation_version"]}
            for item, row in zip(shards[3][1:], cold[3]["changes"][1:], strict=True)
        ] + patch["upsert_entries"]
        inline, inline_bytes, _ = call(process, entries=full_manifest)
        record_property("inline_edit_request_bytes", inline_bytes)
        record_property("inline_edit_checkpoint_bytes", inline["checkpoint_bytes_read"])
        assert inline_bytes > 100 * request_bytes
        assert inline["checkpoint_bytes_read"] > 0
        assert inline["changes"][0]["observation_version"] == patched["changes"][0]["observation_version"]
        assert inline["changes"][0]["total_energy_ev"] == patched["changes"][0]["total_energy_ev"]
        assert call(process, page_ref=references[3])[0]["unchanged_count"] == 500
        assert call(process, page_ref=patched["page_ref"])[0]["unchanged_count"] == 500
        assert call(process, page_ref=patched["page_ref"], edit_entries=patch)[0]["blockers"] == [
            "observation_page_invalid_edits",
        ]
        bad_ref = references[4]
        (evidence / "vasp-outcar-pages-v1" / bad_ref).write_bytes(b"broken")
        assert call(process, page_ref=bad_ref)[0]["blockers"] == ["observation_page_corrupt_ref"]
        assert call(process, page_ref=references[5])[0]["unchanged_count"] == 500
        baseline = [{"id": item["id"], "path": item["path"], "if_observation_version": row["observation_version"]}
                    for item, row in zip(shards[4], cold[4]["changes"], strict=True)]
        other = server()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(call, p, entries=baseline, retain=True) for p in (process, other)]
                assert [job.result()[0]["page_ref"] for job in jobs] == [bad_ref, bad_ref]
            assert call(other, page_ref=bad_ref)[0]["unchanged_count"] == 500
        finally:
            other.kill()
            other.wait()
    finally:
        process.kill()
        process.wait()


def test_xml_ionic_frames_and_sibling_disagreement_stdio(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_vasprun", case="ionic_frames")
    body = "H\n1\n2 0 0\n0 2 0\n0 0 2\nH\n1\nSelective dynamics\nDirect\n"
    (tmp_path / "POSCAR").write_text(body + "0 0 0 T F F\n")
    contcar = tmp_path / "CONTCAR"
    contcar.write_text(body + ".25 0 0 T F F\n")
    basis = '<crystal><varray name="basis"><v>2 0 0</v><v>0 2 0</v><v>0 0 2</v></varray></crystal>'
    frames = []
    for x, energy, force in ((0, -1, .3), (.25, -2, .01)):
        frames.append(
            f'<calculation><scstep/><energy><i name="e_fr_energy">{energy}</i></energy><structure>{basis}'
            f'<varray name="positions"><v>{x} 0 0</v></varray></structure>'
            f'<varray name="forces"><v>{force} .5 0</v></varray></calculation>'
        )
    xml = tmp_path / "vasprun.xml"
    settings = '<parameters><separator><i name="NELM">60</i><i name="NSW">2</i><i name="EDIFFG">-.02</i></separator></parameters>'
    atoms = '<atominfo><array name="atoms"><set><rc><c>H</c><c>1</c></rc></set></array></atominfo>'
    contents = "<modeling>" + settings + atoms + "".join(frames)
    xml.write_text(contents + "</modeling>")
    (tmp_path / "OSZICAR").write_text("DAV: 1 -1 0 0\n1 F= -1 E0= -1\nDAV: 1 -2 0 0\n2 F= -2 E0= -2\n")
    outcar = tmp_path / "OUTCAR"
    outcar.write_text(
        "vasp.6.4\nNIONS=1\nIteration 1( 1)\nEDIFF is reached\n"
        "POSITION TOTAL-FORCE\n---\n0 0 0 .3 .5 0\n---\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM\nfree energy TOTEN = -1 eV\n"
        "Iteration 2( 1)\nEDIFF is reached\nPOSITION TOTAL-FORCE\n---\n.5 0 0 .01 .5 0\n---\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM\nfree energy TOTEN = -2 eV\n"
        "number of electron 1.0 magnetization 0.5\n"
        "reached required accuracy\nGeneral timing and accounting informations\n"
    )
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })
        assert "ionic_steps" in schema["tools"][0]["inputSchema"]["properties"]

        def read(**options):
            reply = call_mcp_tool(process, "chem_compute_call_tool", {
                **example, "arguments": {**example["arguments"], "path": str(xml), "max_bytes": 128, **options},
            })
            assert reply["call_status"] == "ok", reply["error"]
            return reply["result"]

        good = read()
        assert good["output_crosscheck"]["status"] == "consistent", good
        assert good["output_crosscheck"]["active_max_force_ev_per_ang"] == .01
        assert good["output_crosscheck"]["outcar_last_reported_total_moment_mu_b"] == .5
        assert good["output_crosscheck"]["force_groups"]["active_region"]["active_max_force_ev_per_ang"] == .01
        assert good["output_crosscheck"]["final_electronic_review"] == {
            "xml_steps": 1, "outcar_steps": 1, "oszicar_steps": 1, "nelm": 60,
            "nelm_contact": False, "status": "converged",
        }
        assert good["output_crosscheck"]["ionic_stop_review"]["blockers"] == []
        assert good["executed_ionic_settings"]["NELM"] == 60
        assert good["ordered_species"] == ["H"]
        assert good["selected_ionic_frames"][0]["step"] == 1
        assert good["last_complete_ionic_frame"]["electronic_steps"] == 1
        assert good["last_complete_ionic_frame"]["max_force_atom_1based"] == 1
        assert not read(ionic_steps=[])["selected_ionic_frames"]
        oszicar = tmp_path / "OSZICAR"
        original_oszicar = oszicar.read_text()
        oszicar.write_text(original_oszicar.rstrip("\n"))
        assert "oszicar_trailing_record_incomplete" in read()["output_crosscheck"]["issues"]
        oszicar.write_text(original_oszicar + "DAV: 1 -3 0 0\n")
        pending = read()["output_crosscheck"]
        assert "oszicar_newer_electronic_cycle_pending" in pending["issues"]
        assert pending["active_max_force_ev_per_ang"] is None and not pending["force_groups"]
        assert pending["ionic_stop_review"]["blockers"]
        oszicar.write_text(original_oszicar.replace("2 F=", "DAV: 2 -2 0 0\n2 F="))
        assert "xml_oszicar_electronic_step_mismatch" in read()["output_crosscheck"]["issues"]
        oszicar.write_text(original_oszicar * 2)
        assert "oszicar_contains_restarted_segments" in read()["output_crosscheck"]["issues"]
        oszicar.write_text(original_oszicar)
        xml.write_text(contents.replace(">60<", ">1<") + "</modeling>")
        contact = read()["output_crosscheck"]["final_electronic_review"]
        assert contact["nelm_contact"] and contact["status"] == "converged"
        original_outcar = outcar.read_text()
        outcar.write_text(original_outcar.replace("Iteration 2( 1)\nEDIFF is reached", "Iteration 2( 1)\nNELM reached"))
        limited = read()["output_crosscheck"]
        assert limited["final_electronic_review"]["status"] == "unverified"
        assert limited["ionic_stop_review"]["blockers"]
        outcar.write_text(original_outcar)
        xml.write_text(contents.replace(">-.02</i>", ">-.02</i><i name='ISIF'>3</i>") + "</modeling>")
        assert "outcar_final_cell_missing" in read()["output_crosscheck"]["issues"]
        xml.write_text(contents.replace(">-.02</i>", ">-.02</i><i name='IBRION'>0</i>") + "</modeling>")
        oszicar.write_text(original_oszicar.replace(" F=", " T= 300 E= -9 F="))
        md = read()["output_crosscheck"]
        assert md["status"] == "consistent" and md["ionic_stop_review"]["criterion"] == "not_applicable_md"
        oszicar.write_text(original_oszicar)
        xml.write_text(contents.replace("<v>0.01 .5 0</v>", "<v>0.01 -.5 0</v>") + "</modeling>")
        assert "xml_outcar_final_force_vectors_mismatch" in read()["output_crosscheck"]["issues"]
        xml.write_text(contents.replace(">-.02<", ">0<") + "</modeling>")
        assert read()["output_crosscheck"]["ionic_stop_review"]["step_budget_reached"]
        xml.write_text(contents.replace(">-.02<", ">0.02<") + "</modeling>")
        assert "adjacent_ionic_energy_change_missing_or_above_threshold" in read()[
            "output_crosscheck"]["ionic_stop_review"]["blockers"]
        xml.write_text(contents.replace(">-.02<", ">1.01<") + "</modeling>")
        positive = read()["output_crosscheck"]["ionic_stop_review"]
        assert positive["blockers"] == [] and positive["absolute_energy_change_ev"] == 1
        oszicar.write_text(original_oszicar.replace("1 F= -1", "1 F= -1.25"))
        mixed_pair = read()["output_crosscheck"]
        assert "xml_oszicar_previous_toten_mismatch" in mixed_pair["issues"]
        assert mixed_pair["ionic_stop_review"]["blockers"]
        oszicar.write_text(original_oszicar)
        xml.write_text(contents + "</modeling>")
        contcar.write_text(body + "0 0 0 T F F\n")
        assert "xml_contcar_final_geometry_mismatch" in read()["output_crosscheck"]["issues"]
        contcar.write_text(body + ".25 .1 0 T F F\n")
        assert "fixed_fractional_coordinate_moved" in read()["output_crosscheck"]["issues"]
        contcar.write_text(body + ".25 0 0 T F F\n")
        xml.write_text(contents + "<calculation><scstep>")
        half = read(ionic_steps=[1, 3])
        assert half["status"] == "BLOCK" and half["output_crosscheck"]["status"] == "incomplete"
        assert half["last_complete_ionic_frame"]["step"] == 2 and half["missing_ionic_steps"] == [3]
        xml.write_text(contents + "</modeling>")
        contcar.write_text(body.replace("\nH\n1\nSelective", "\nHe\n1\nSelective") + ".25 0 0 T F F\n")
        assert "xml_contcar_atom_order_mismatch" in read()["output_crosscheck"]["issues"]
        contcar.write_text(body + ".25 0 0 T F F\n")
        assert read()["output_crosscheck"]["status"] == "consistent"
        assert "force_group_atom_index_out_of_range:bad" in read(force_groups={"bad": [2]})[
            "output_crosscheck"]["issues"]
        xml.write_text("<modeling>" + settings + frames[0] * 20 + "</modeling>")
        process_health = read(compare_local_outputs=False, force_groups={"active_region": [1]})
        assert process_health["blockers"] == ["xml_force_groups_require_local_crosscheck"]
        example["arguments"].pop("force_groups")
        process_health = read(compare_local_outputs=False)["process_health"]
        assert process_health["first_force_block"]["step"] == 1
        assert [process_health["first_raw_force_windows"][str(n)]["window_steps"] for n in (5, 10, 20)] == [5, 10, 20]
        xml.write_text("<modeling>" + settings + "".join(frames * 10) + "</modeling>")
        oscillation = read(compare_local_outputs=False)["process_health"]["recent_raw_force_trend"]
        assert oscillation["window_steps"] == 20
        assert oscillation["current_max_ev_per_ang"] == pytest.approx((.01**2 + .5**2)**.5)
        setup = '<i name="LEPSILON" type="logical">T</i><i name="SIGMA">0.025</i><i name="ISMEAR">-1</i>'
        tensors = ('<varray name="epsilon"><v>4 0 0</v><v>0 5 0</v><v>0 0 6</v></varray>'
                   '<varray name="epsilon_ion"><v>1 0 0</v><v>0 2 0</v><v>0 0 3</v></varray>')
        dielectric = ("<modeling>" + settings.replace("</separator>", setup + "</separator>")
                      + frames[-1].replace("</calculation>", tensors + "</calculation>") + "</modeling>")
        xml.write_text(dielectric)
        response = read(compare_local_outputs=False, ionic_steps=[])
        assert response["dfpt_dielectric"]["static_tensor"] == [[5, 0, 0], [0, 7, 0], [0, 0, 9]]
        assert response["electronic_smearing"]["electronic_temperature_k"] == pytest.approx(290.11295)
        xml.write_text(dielectric.replace("<v>1 0 0</v>", "<v>1 1 0</v>").replace(">-1</i>", ">0</i>"))
        invalid = read(compare_local_outputs=False, ionic_steps=[])
        assert invalid["dfpt_dielectric"]["reason"] == "missing_or_nonsymmetric_dfpt_dielectric_tensor"
        assert "electronic_smearing" not in invalid
        xml.write_text(dielectric.replace(tensors, tensors.split('<varray name="epsilon_ion">')[0]))
        recovered = read(compare_local_outputs=False, ionic_steps=[])["dfpt_dielectric"]
        assert recovered["scope"] == "ion_clamped" and "static_tensor" not in recovered
    finally:
        process.kill()
        process.wait()


@pytest.mark.parametrize("kind,filename", [("outcar_summary", "OUTCAR"), ("oszicar", "OSZICAR")])
def test_cross_process_cursor_recovers_final_record(tmp_path, kind, filename):
    import os

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    path = tmp_path / filename
    prefix = b" filler\n" * 100_000
    if filename == "OUTCAR":
        (tmp_path / "POSCAR").write_text("H\n1\n2 0 0\n0 2 0\n0 0 2\nH\n1\nSelective dynamics\nDirect\n0 0 0 T F F\n")
        partial = (b"NIONS=1\nIteration 1( 1)\nEDIFF is reached\n"
                   b"TOTAL-FORCE\n---\n0 0 0 1 2 3\n---\n"
                   b"Iteration 2( 1)\nTOTAL-FORCE\n---\n0 0 0 2 4")
        suffix = b" 5\n---\nfree energy TOTEN = -2 eV\n"
        field = "total_energy_ev"
    else:
        prefix = b"\n" * 800_000 + b"       N        E            dE          d eps\n"
        partial = b"DAV: 1 -1 1e-4 1e-4\n1 F= -1 E0= -1\nDAV: 1 -2 1e-4 1e-4\n2 F= -"
        suffix = b"2 E0= -2 mag= 1.5\n"
        field = "last_free_energy"
    path.write_bytes(prefix + partial)
    env = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}

    def read(**options):
        process = start_mcp_server("compute", env_overrides=env)
        try:
            initialize_mcp(process)
            tool = f"vasp_parse_{kind}"
            schema = call_mcp_tool(process, "chem_compute_list_tools", {
                "server": "vasp", "tool": tool, "detail": "full",
            })
            assert "persistent_cursor" in schema["tools"][0]["inputSchema"]["properties"]
            return call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "vasp", "tool": tool, "arguments": {
                    "path": str(path), "incremental": True, "persistent_cursor": True, **options,
                },
            })["result"]
        finally:
            process.kill()
            process.wait()

    cold = read()
    assert cold["cursor_persisted"] and cold["status"] == "partial"
    assert cold["observed_at_unix_ns"] >= cold["source_modified_at_unix_ns"]
    assert read(if_observation_version=cold["observation_version"])["bytes_read"] == 0
    with path.open("ab") as stream:
        stream.write(suffix)
    with ThreadPoolExecutor(max_workers=2) as pool:
        resumed = list(pool.map(lambda _: read(), range(2)))
    for row in resumed:
        assert row["cursor_restored"] and row["read_strategy"] in {"append", "reuse"}
        assert row["bytes_read"] < 4000 and row[field] == -2
        if filename == "OUTCAR":
            assert row["active_max_force_ev_per_ang"] == 2
            assert row["complete_force_blocks"] == 2
            assert not row["electronic_cycles"]["last_cycle_converged"]
            assert (row["last_ionic_iteration"], row["last_electronic_iteration"]) == (2, 1)
        else:
            assert row["electronic_step_count"] == row["ionic_step_count"] == 2
            assert row["ionic_steps"][-1]["magnetization_mu_b"] == 1.5
    if filename == "OSZICAR":
        from pymatgen.io.vasp.outputs import Oszicar

        independent = Oszicar(path)
        assert [step["free_energy"] for step in resumed[0]["ionic_steps"]] == [
            step["F"] for step in independent.ionic_steps
        ]
        assert resumed[0]["electronic_step_count"] == sum(map(len, independent.electronic_steps))
    stamp = path.stat()
    path.write_bytes(path.read_bytes().replace(b"-2", b"-3"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    rewritten = read()
    assert rewritten["read_strategy"] == "rescan" and rewritten[field] == -3
    path.write_bytes(b"1 F= -9\n" if filename == "OSZICAR" else b"free energy TOTEN = -9 eV\n")
    assert read()[field] == -9
    for checkpoint in (tmp_path / "evidence").rglob("*.json"):
        checkpoint.write_text("corrupt")
    recovered = read()
    assert not recovered["cursor_restored"] and recovered[field] == -9


def test_batch_isolates_deadline_missing_file_and_retargeted_link(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="local_progress")
    for name, energy in (("first", -1), ("second", -2)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "OUTCAR").write_text(f"free energy TOTEN = {energy} eV\n")
    link = tmp_path / "linked"
    link.symlink_to(tmp_path / "first", target_is_directory=True)
    missing = tmp_path / "missing"
    slow = tmp_path / "slow"
    slow.write_text("free energy TOTEN = -3 eV\n")
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")})
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": example["tool"], "detail": "full",
        })["tools"][0]
        assert "parse_timeout_seconds" in schema["inputSchema"]["properties"]

        def poll(timeout, version=None, *, changed_batch=False):
            items = [
                {"id": "link", "arguments": {"path": str(link / "OUTCAR"), **(
                    {"if_observation_version": version} if version else {}
                )}},
                {"id": "missing", "arguments": {"path": str(missing)}},
                {"id": "slow", "arguments": {"path": str(slow), "parse_timeout_seconds": timeout}},
            ]
            if changed_batch:
                items = [items[1], items[0], {"id": "added", "arguments": {"path": str(tmp_path / "first/OUTCAR")}}]
            return call_mcp_tool(process, "chem_compute_call_tool", {
                "server": example["server"], "tool": example["tool"], "max_workers": 2,
                "arguments": {k: v for k, v in example["arguments"].items() if k != "path"},
                "batch": items,
            })["result"]

        mixed = poll(1e-9)
        assert mixed["unsuccessful_ids"] == ["missing", "slow"]
        good, bad, timeout = [x["result"] for x in mixed["items"]]
        assert good["total_energy_ev"] == -1
        assert bad["blockers"] == ["incremental_source_missing"]
        assert timeout["blockers"] == ["incremental_parser_timeout"]
        version = good["observation_version"]
        link.unlink()
        link.symlink_to(tmp_path / "second", target_is_directory=True)
        missing.write_text("free energy TOTEN = -4 eV\n")
        rows = [x["result"] for x in poll(30, version)["items"]]
        assert [row["total_energy_ev"] for row in rows] == [-2, -4, -3]
        assert rows[0]["observation_version"] != version and not rows[0]["not_modified"]
        reshaped = poll(30, rows[0]["observation_version"], changed_batch=True)["items"]
        assert [row["id"] for row in reshaped] == ["missing", "link", "added"]
        assert reshaped[1]["result"]["not_modified"]
        assert reshaped[2]["result"]["total_energy_ev"] == -1
    finally:
        process.kill()
        process.wait()


def test_readonly_neb_fixture_matches_pymatgen_stdio(tmp_path):
    from pathlib import Path

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    fixture = (Path(__file__).resolve().parents[3] / "packages/chem_compute_vasp/src/chem_compute_vasp/"
               "reference_fixtures/neb_project_qualification")
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_outcar_summary", case="local_progress")
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)})
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        discovery = call_mcp_tool(process, "chem_compute_list_tools", {
            "detail": "full", "selections": {"vasp": [example["tool"], "vasp_parse_neb"]},
        })
        assert discovery["status"] == "ok"
        live = call_mcp_tool(process, "chem_compute_call_tool", {
            **example, "arguments": {**example["arguments"], "path": str(fixture / "01/OUTCAR")},
        })["result"]
        observed = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "vasp", "tool": "vasp_parse_neb", "arguments": {"backend": "local", "workdir": str(fixture)},
        })["result"]
        from pymatgen.analysis.transition_state import NEBAnalysis
        from pymatgen.io.vasp.inputs import Poscar
        from pymatgen.io.vasp.outputs import Outcar

        independent = NEBAnalysis.from_dir(fixture)
        # NEBAnalysis.read_neb uses energy(sigma->0), while final_fr_energy is TOTEN.
        images = observed["images"]
        free_energies = [Outcar(fixture / f"{i:02d}/OUTCAR").final_fr_energy for i in range(len(images))]
        assert [image["final_energy_ev"] for image in images] == pytest.approx(free_energies)
        assert [image["energy_sigma0_ev"] for image in images] == pytest.approx(independent.energies)
        # This image has just one nonzero Cartesian component, parallel to the tangent.
        assert live["max_force_ev_per_ang"] == pytest.approx(abs(independent.forces[1]))
        assert live["total_energy_ev"] == pytest.approx(Outcar(fixture / "01/OUTCAR").final_fr_energy)
        poscar = Poscar.from_file(fixture / "01/CONTCAR", check_for_potcar=False)
        assert observed["images"][1]["structure"]["atom_count"] == len(poscar.structure)
        assert live["electronic_cycles"]["cycles"] == 0 and not live["completed"]
        assert not observed["scientific_qualification_performed"]
    finally:
        process.kill()
        process.wait()


def test_total_moment_matches_incremental_outcar_and_project_tail(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    overview = load_mcp_module("project_status_overview_evidence")
    path = tmp_path / "OUTCAR"
    path.write_text("vasp.6.4\nIteration 1( 1)\n")
    task = {
        "path_status": "observed", "resolved_workdir": str(tmp_path),
        "files": {"OUTCAR": {"path_status": "observed", "resolved_path": str(path)}},
    }
    for fields, expected in [
        ("-1.5", -1.5), ("0.000  3.000  -4.000", 5.0), ("0 3", None),
        ("2.0", 2.0), ("1 NaN 2", None), ("1 2 3 4", None), ("-3", -3.0), ("", None),
    ]:
        with path.open("a") as stream:
            stream.write(f" number of electron   28.000 magnetization  {fields}\n")
        current = probe("outcar_summary", path, persistent_cursor=True)
        task["outcar_tail"] = path.read_text()
        tail = overview._vasp_tail_iteration(task, str(tmp_path))
        assert current["last_reported_total_moment_mu_b"] == expected
        assert tail["last_reported_total_moment_mu_b"] == expected

    # A pending vector must not look like either a scalar or the prior moment.
    from chem_compute_vasp.text_output import stream_outcar_summary

    for suffix, expected in [
        ("number of electron 28 magnetization -2\nnumber of electron 28 magnetization 0", None),
        (" 3 -4\n", 5.0),
    ]:
        with path.open("a") as stream:
            stream.write(suffix)
        task["outcar_tail"] = path.read_text()
        assert overview._vasp_tail_iteration(task, str(tmp_path))["last_reported_total_moment_mu_b"] == expected
        assert stream_outcar_summary(path, history_limit=2)["last_reported_total_moment_mu_b"] == expected
        for _ in range(2):
            assert probe("outcar_summary", path, persistent_cursor=True)["last_reported_total_moment_mu_b"] == expected
