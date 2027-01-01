"""A static campaign stage needs current, complete electronic evidence."""

import base64
import json
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
from servers import vasp

HEADER = " vasp.6.4.0 20Jan24 (build Jan 20 2024 12:00:00) complex\n"
ITERATION = "-------------------------------- Iteration      1(   1) --------------------\n"
EDIFF = " aborting loop because EDIFF is reached\n"
ENERGY = " free  energy   TOTEN  =       -2.50000000 eV\n"
FOOTER = " General timing and accounting informations for this job:\n"
COMPLETE = HEADER + ITERATION + EDIFF + ENERGY + FOOTER


def _run_dir(tmp_path, text):
    workdir = tmp_path / "static"
    workdir.mkdir()
    (workdir / "INCAR").write_text("NSW=0\nIBRION=-1\nEDIFF=1E-5\n")
    (workdir / "OUTCAR").write_text(text)
    # Old OSZICAR energy must not rescue a missing or invalid final TOTEN.
    (workdir / "OSZICAR").write_text(" 1 F= -1.0 E0= -1.0 d E =-.1\n")
    (workdir / "CONTCAR").write_text("nonempty restart artifact\n")
    return workdir


def _remote_row(workdir):
    return _remote_rows([workdir])[1][0]


def _remote_rows(workdirs):
    script = vasp.build_remote_campaign_summary_script([str(path) for path in workdirs])
    result = subprocess.run(
        ["bash", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout, [json.loads(line) for line in result.stdout.splitlines()]


@pytest.fixture(params=["local", "remote-script"])
def classify(request, tmp_path):
    def run(text):
        workdir = _run_dir(tmp_path, text)
        if request.param == "local":
            return vasp.classify_vasp_task_dir(workdir, {})
        return vasp.classify_remote_campaign_summary(_remote_row(workdir), {})

    return run


@pytest.mark.parametrize(
    "text",
    [
        COMPLETE,
        COMPLETE.replace(ENERGY, ENERGY.replace("-2.50000000", "0.00000000")),
        COMPLETE.replace(ITERATION, ITERATION + " Iteration      1(   2)\n"),
    ],
    ids=["normal-static", "zero-energy", "multiple-scf-steps"],
)
def test_current_electronically_converged_static_is_finished(classify, text):
    assert classify(text)["state"] == "finished"


@pytest.mark.parametrize(
    "text",
    [
        HEADER + ENERGY + FOOTER,
        HEADER + ITERATION + ENERGY + FOOTER,
        HEADER + EDIFF + ITERATION + ENERGY + FOOTER,
        HEADER + ITERATION + EDIFF + " Iteration      2(   1)\n" + ENERGY + FOOTER,
        COMPLETE + " The electronic self-consistency was not achieved in the given\n"
        " number of steps (NELM).\n",
        COMPLETE + " ERROR EDDDAV\n",
        COMPLETE + " ZBRENT: fatal error\n",
        COMPLETE.replace(FOOTER, ""),
        HEADER + ITERATION + EDIFF + FOOTER,
        COMPLETE + HEADER,
        COMPLETE.removeprefix(HEADER) + HEADER,
        COMPLETE + HEADER + ITERATION + ENERGY,
        HEADER + ITERATION + ENERGY + FOOTER + EDIFF,
    ],
    ids=[
        "footer-and-energy-only",
        "no-ediff",
        "ediff-before-cycle",
        "historical-ediff-only",
        "multiline-nelm",
        "edddav",
        "zbrent",
        "no-footer",
        "no-current-toten",
        "appended-header-no-iteration",
        "old-header-cut-off",
        "appended-incomplete-run",
        "footer-before-ediff",
    ],
)
def test_incomplete_or_failed_static_cannot_be_finished(classify, text):
    assert classify(text)["state"] != "finished"


@pytest.mark.parametrize(
    "token", ["NaN", "*****", "1e999", "Infinity", "-2.5junk", "", ".", "-", "1E+"]
)
def test_invalid_final_energy_cannot_borrow_old_toten_or_oszicar(classify, token):
    text = HEADER + ITERATION + EDIFF + ENERGY
    text += f" free  energy   TOTEN  =       {token} eV\n" + FOOTER
    assert classify(text)["state"] != "finished"


def test_large_output_uses_contiguous_tail_with_complete_final_cycle(classify):
    # The final cycle is in the tail; the version header is outside it.
    text = HEADER + " real-style diagnostic padding\n" * 12_000
    text += ITERATION + EDIFF + ENERGY + FOOTER
    assert len(text.encode()) > 262_144
    assert classify(text)["state"] == "finished"


def test_large_output_tail_cannot_join_head_cycle_to_tail_success_markers(classify):
    # A head+tail excerpt must not manufacture a complete final cycle.
    text = HEADER + ITERATION + " real-style diagnostic padding\n" * 12_000
    text += EDIFF + ENERGY + FOOTER
    assert len(text.encode()) > 262_144
    assert classify(text)["state"] != "finished"


def test_summary_only_remote_row_cannot_certify_static_without_raw_tail():
    row = {
        "workdir": "/campaign/static",
        "files": {"OUTCAR": {"exists": True, "size": 100}},
        "outcar_summary": {
            "completed": True,
            "reached_required_accuracy": True,
            "nelm_reached": False,
            "error_markers": [],
        },
        "stderr_summary": {"markers": []},
        "metrics": {"energy_toten_ev": -2.5, "oszicar_last_free_energy_ev": -1.0},
    }
    assert vasp.classify_remote_campaign_summary(row, {})["state"] != "finished"


def test_eight_task_script_batch_stays_within_transport_budget_and_keeps_classifications(tmp_path):
    cases = [
        (COMPLETE, True),
        (HEADER + ITERATION + ENERGY + FOOTER, False),
        (COMPLETE.replace("-2.50000000", "0.00000000"), True),
        (HEADER + ITERATION + EDIFF + " Iteration 2( 1)\n" + ENERGY + FOOTER, False),
        (
            COMPLETE + " The electronic self-consistency was not achieved in the given\n"
            " number of steps (NELM).\n",
            False,
        ),
        (COMPLETE + " ERROR EDDDAV\n", False),
        (COMPLETE.replace(ITERATION, ITERATION + " Iteration 1( 2)\n"), True),
        (COMPLETE + HEADER, False),
    ]
    workdirs = []
    for index, (text, _) in enumerate(cases):
        parent = tmp_path / f"task-{index}"
        parent.mkdir()
        # Ordinary diagnostic output must not consume the transport budget.
        text = (
            HEADER
            + " diagnostic padding without static events\n" * 7_000
            + text.removeprefix(HEADER)
        )
        workdirs.append(_run_dir(parent, text))
    stdout, rows = _remote_rows(workdirs)

    assert len(stdout.encode("utf-8")) <= 19_000
    assert len(rows) == len(cases) == 8
    by_workdir = {row["workdir"]: row for row in rows}
    for workdir, (_, expected_finished) in zip(workdirs, cases, strict=True):
        classified = vasp.classify_remote_campaign_summary(by_workdir[str(workdir)], {})
        assert (classified["state"] == "finished") is expected_finished


def test_excessive_static_events_leave_completion_unknown_instead_of_truncating(tmp_path):
    text = HEADER + ITERATION + EDIFF + ENERGY * 2_500 + FOOTER
    workdir = _run_dir(tmp_path, text)
    stdout, rows = _remote_rows([workdir])

    assert len(stdout.encode("utf-8")) <= 19_000
    assert vasp.classify_remote_campaign_summary(rows[0], {})["state"] != "finished"


def test_many_electronic_steps_have_the_same_completion_alone_and_in_a_batch(tmp_path):
    # VASP writes a provisional TOTEN per electronic iteration. A final EDIFF
    # record followed by the last energy must survive the per-task byte limit.
    iterations = "".join(
        f" Iteration      1({n:4d})\n free energy    TOTEN  =  {-2.5 + 0.4/n:.8f} eV\n"
        for n in range(1, 43)
    )
    text = HEADER + iterations + EDIFF + ENERGY + FOOTER
    workdirs = []
    for i in range(8):
        parent = tmp_path / f"sample-{i}"
        parent.mkdir()
        workdirs.append(_run_dir(parent, text if i < 7 else text + ITERATION))
    single = vasp.classify_remote_campaign_summary(_remote_row(workdirs[0]), {})
    assert single["state"] == "finished"
    stdout, rows = _remote_rows(workdirs)
    assert len(stdout.encode()) <= 19_000 and len(rows) == 8
    tasks = [vasp.classify_remote_campaign_summary(row, {}) for row in rows]
    assert [task["state"] for task in tasks[:7]] == [single["state"]] * 7
    assert tasks[7]["state"] != "finished"
    assert all(task["metrics"] == single["metrics"] for task in tasks[:7])


def test_unreadable_or_ambiguous_event_stream_cannot_inherit_completion(tmp_path):
    original = _remote_row(_run_dir(tmp_path, COMPLETE))
    data = zlib.compress(original.pop("outcar_static_events").encode())
    for raw in (data[:-1], data + data, b"invalid", zlib.compress(b"x" * 20_000)):
        task = vasp.classify_remote_campaign_summary({
            **original, "outcar_events_zlib": base64.b64encode(raw).decode(),
        }, {})
        assert task["state"] == "blocked" and task["remote_error"] == "remote_summary_invalid_events"
    original["outcar_events_zlib"] = base64.b64encode(data).decode()
    assert vasp.classify_remote_campaign_summary(original, {})["state"] == "finished"
    assert vasp.classify_remote_campaign_summary({**original, "outcar_static_events": ""}, {})["state"] == "blocked"


@pytest.mark.parametrize("stderr,blocked", [
    ("Intel MPI environment\nZBRENT: interpolating\nwalltime remaining 300\n", False),
    ("mpirun noticed that process rank 0 exited on signal 11\n", True),
    ("SIGSEGV\n", True),
    ("ZBRENT: fatal error in bracketing\n", True),
])
def test_remote_stderr_markers_match_local_vasp(stderr, blocked, tmp_path):
    workdir = _run_dir(tmp_path, COMPLETE)
    (workdir / "vasp.err").write_text(stderr)
    local = vasp.classify_vasp_task_dir(workdir, {})
    remote = vasp.classify_remote_campaign_summary(_remote_row(workdir), {})
    assert local["state"] == ("blocked" if blocked else "finished")
    assert remote["state"] == local["state"]
    assert set(remote["stderr_markers"]) == set(local["stderr_markers"])


def test_remote_events_keep_multiline_nelm_between_other_static_events(tmp_path):
    warning = (
        " The electronic self-consistency was not achieved in the given\n number of steps (NELM).\n"
    )
    text = HEADER + ITERATION + EDIFF + warning + ENERGY + FOOTER
    workdir = _run_dir(tmp_path, text)
    _, rows = _remote_rows([workdir])

    assert vasp.classify_remote_campaign_summary(rows[0], {})["state"] != "finished"


def test_oversized_batch_metadata_omits_whole_rows_and_fetch_blocks_missing_tasks(monkeypatch):
    workdirs = [f"/nonexistent/{'long-path-' * 400}/task-{index}/static" for index in range(8)]
    stdout, rows = _remote_rows(workdirs)

    assert len(stdout.encode("utf-8")) <= 19_000
    assert rows == []  # Even a row with no events exceeds its metadata budget.
    monkeypatch.setattr(
        'servers.vasp_campaign_snapshot.run_remote_process',
        lambda **_kwargs: {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""},
    )
    tasks = vasp.fetch_remote_campaign_task_summary_batch("default", workdirs, 30, {})

    assert len(tasks) == len(workdirs) == 8
    assert {task["workdir"] for task in tasks} == set(workdirs)
    assert all(task["state"] == "blocked" for task in tasks)


def test_batch_monitor_uses_remote_failure_not_same_named_local_file(tmp_path, monkeypatch):
    workdir = _run_dir(tmp_path, HEADER + "ZBRENT: fatal error in bracketing\n")
    stdout, _ = _remote_rows([workdir])
    (workdir / "OUTCAR").write_text("out of memory\n")
    monkeypatch.setattr(
        "servers.vasp_campaign_snapshot.run_remote_process",
        lambda **_: {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""},
    )
    report = vasp.monitor_vasp_campaign_readonly(dict(
        target="fixture-target", backend="remote", remote_root=str(tmp_path),
        task_dirs=[str(workdir)], include_scheduler_state=False,
    ))
    assert report["stage_dag"]["summary"]["blocked"] == 1
    failure, = report["recent_failures"]
    assert failure["failure_family"] == "runtime_zbrent"
    assert failure["markers"] == ["zbrent_fatal_error"]
    assert failure["auto_recoverable"] is False


@pytest.mark.parametrize("live", ["RUNNING", "PENDING"])
def test_runtime_marker_and_scheduler_activity_remain_separate(classify, live):
    task = classify(HEADER + "ZBRENT: fatal error\n")
    vasp.apply_scheduler_state_to_campaign_tasks(
        [task], [{"workdir": task["workdir"], "state": live, "job_id": "123"}]
    )
    assert task["scheduler_state"] == live
    assert task["state"] == "blocked"


def test_previous_segment_failure_not_attributed_to_new_run(classify):
    task = classify(HEADER + "ZBRENT: fatal error\n" + COMPLETE)
    # Multiple headers still preclude certification, not a current fatal error.
    assert task["state"] not in {"blocked", "finished"}


def test_derived_stage_keeps_startup_block_and_ignores_previous_outcar_attempt(tmp_path):
    from servers.vasp_campaign_classification import classify_vasp_stage_path

    workdir = _run_dir(tmp_path, HEADER + "ZBRENT: fatal error\n" + COMPLETE)
    args = dict(task_family="static", finish_policy={}, scheduler_jobs=[
        {"workdir": str(workdir), "state": "RUNNING", "job_id": "123"}
    ])
    assert classify_vasp_stage_path(str(workdir), **args)["state"] == "running"
    (workdir / "vasp.err").write_text("vasp_module_missing\n")
    stage = classify_vasp_stage_path(str(workdir), **args)
    assert stage["scheduler_state"] == "running"
    assert stage["state"] == "blocked"
