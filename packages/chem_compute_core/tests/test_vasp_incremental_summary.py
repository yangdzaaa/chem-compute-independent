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
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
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

        def poll(phase, prior=None):
            rows, sizes = [], []
            started = perf_counter()
            for start in range(0, 1000, 100):
                batch = []
                for i in range(start, start + 100):
                    arguments = dict(example["arguments"], path=str(paths[i]))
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
            record_property(f"{phase}_source_bytes", sum(row["bytes_read"] for row in rows))
            record_property(f"{phase}_json_bytes", sum(sizes))
            return rows

        cold = poll("cold")
        assert all(row["complete_force_blocks"] == 1 for row in cold)
        warm = poll("warm", cold)
        assert all(row["not_modified"] and row["bytes_read"] == 0 for row in warm)
        with paths[0].open("a") as output:
            output.write("Iteration 2( 1)\nTOTAL-FORCE\n-----\n0 0 0 0 0 1.25")
        partial = poll("partial", cold)
        assert [i for i, row in enumerate(partial) if not row["not_modified"]] == [0]
        assert partial[0]["complete_force_blocks"] == 1
        with paths[0].open("a") as output:
            output.write("\n-----\n EDIFF is reached\n")
        updated = poll("one_change", partial)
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
