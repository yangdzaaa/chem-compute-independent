import csv
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path, PurePosixPath

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_bridge_replay import matrix

TOOL = "chem_compute_campaign_evidence_matrix"
SKILL = "chem-real-compute-orchestration"


def _discover_history(process, *additional):
    initialize_mcp(process)
    assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
    schema = call_mcp_tool(
        process,
        "chem_compute_list_tools",
        dict(server="chem-compute", tools=[TOOL, *additional], detail="full"),
        2,
    )
    assert {row["name"] for row in schema["tools"]} == {TOOL, *additional}
    assert all(row["inputSchema"] for row in schema["tools"])
    matrix_schema = next(row["inputSchema"] for row in schema["tools"] if row["name"] == TOOL)
    history = matrix_schema["properties"]["efficiency"]["properties"]["history"]
    assert {"required": ["inputs", "receipts"]} in history["anyOf"]
    assert {"required": ["snapshot_ref"]} in history["anyOf"]
    assert history["properties"]["group_limit"]["minimum"] == 0


def test_history():
    rel = "Cu_FCC111/01_NO3"
    manifest = dict(rel=rel, hashes={"POSCAR": "a" * 64})
    receipts = [dict(workdir=rel, job_id="12")]
    snapshot = [dict(job_id="12", workdir="/archive/" + rel, state="PENDING")]
    h = dict(inputs=[manifest], receipts=receipts, snapshot=snapshot)

    def run():
        return matrix(efficiency=dict(history=h))

    a = run()["efficiency"]["history"]
    assert a["historical_states"] == {"PENDING": 1} and a["current_status"] is None
    assert a["dft_core_hours"]["sum"] is None
    assert a["groups"][0]["adsorbate"] == "NO3"
    h["allocations"] = [
        dict(
            JobId="12", WorkDir="/archive/" + rel, JobState="COMPLETED", AllocCPUS=4, ElapsedRaw=900
        )
    ]
    assert run()["efficiency"]["history"]["dft_core_hours"]["sum"] == 1
    snapshot[0]["workdir"] = "/elsewhere"
    assert run()["status"] == "BLOCK"


def _unique_snapshot_keys(pairs):
    values = dict(pairs)
    assert len(values) == len(pairs), "duplicate key in archived snapshot"
    return values


def _receipt_snapshot(html, receipts, snapshot):
    """The project dashboard can include subsequent batches. Join by ID and exact relative path."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_snapshot_keys)
    cached, _ = decoder.raw_decode(html.split("const snapshot=", 1)[1])
    jobs = cached["jobs"]
    submitted = {row["job_id"]: row["workdir"] for row in receipts}
    paths = {row["job_id"]: row["workdir"] for row in snapshot}
    assert len(submitted) == len(receipts) == len(snapshot) == len(paths)
    assert len(set(submitted.values())) == len(submitted)
    assert submitted.keys() == paths.keys() and submitted.keys() <= jobs.keys()
    assert len({rel for rel, _ in jobs.values()}) == len(jobs)
    assert dict(Counter(state for _, state in jobs.values())) == cached["counts"]
    selected = []
    roots = set()
    for job, rel in submitted.items():
        cached_rel, state = jobs[job]
        relative = PurePosixPath(rel)
        assert not relative.is_absolute() and ".." not in relative.parts and str(relative) == rel
        assert cached_rel == rel and paths[job].endswith("/" + rel)
        roots.add(paths[job].removesuffix("/" + rel))
        selected.append(dict(job_id=job, workdir=paths[job], state=state))
    assert len(roots) == 1 and PurePosixPath(roots.pop()).is_absolute()
    return cached, selected


@pytest.mark.parametrize("fault", [
    "none", "missing", "duplicate", "duplicate_row", "other_job_same_dir",
    "wrong_workdir", "wrong_root", "short_suffix", "bad_counts",
])
def test_archive_snapshot_requires_complete_unambiguous_batch(fault):
    receipts = [dict(job_id="1", workdir="Cu/NO3")]
    snapshot = [dict(job_id="1", workdir="/batch/Cu/NO3")]
    jobs = {"1": ["Cu/NO3", "RUNNING"], "2": ["Ag/NO3", "PENDING"]}
    if fault == "missing":
        jobs.pop("1")
    if fault == "duplicate_row":
        snapshot *= 2
    if fault == "other_job_same_dir":
        jobs["2"][0] = "Cu/NO3"
    if fault == "wrong_workdir":
        snapshot[0]["workdir"] = "/batch/Pt/NO3"
    if fault == "wrong_root":
        receipts.append(dict(job_id="2", workdir="Ag/NO3"))
        snapshot.append(dict(job_id="2", workdir="/other/Ag/NO3"))
    if fault == "short_suffix":
        jobs["1"][0] = "NO3"
    counts = Counter(state for _, state in jobs.values())
    if fault == "bad_counts":
        counts["RUNNING"] += 1
    html = "const snapshot=" + json.dumps(dict(jobs=jobs, counts=counts)) + ";"
    if fault == "duplicate":
        html = html.replace('"1":', '"1": ["Pt/NO3", "FAILED"], "1":')
    if fault != "none":
        with pytest.raises(AssertionError):
            _receipt_snapshot(html, receipts, snapshot)
        return
    _, selected = _receipt_snapshot(html, receipts, snapshot)
    assert selected == [dict(job_id="1", workdir="/batch/Cu/NO3", state="RUNNING")]


@pytest.mark.skipif(not os.getenv("CHEM_RECEIPT_REPLAY"), reason="optional read-only archive")
def test_local_no3rr_campaign_replay_stdio(tmp_path, monkeypatch):
    root = Path(os.environ["CHEM_RECEIPT_REPLAY"])
    project = root.parents[1]
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    try:
        hash_tool = "chem_compute_campaign_hash_manifest"
        _discover_history(process, hash_tool)
        manifest = json.loads((root / "verify.json").read_text())
        original = json.loads((root / "inputs.json").read_text())["inputs"]
        assert len(original) == len(manifest) == len({row["rel"] for row in original})
        assert {row["rel"] for row in original} == set(manifest)
        with (root / "sbatch_receipts.tsv").open() as stream:
            receipts = list(csv.DictReader(stream, delimiter="\t"))
        with (root / "slurm_check.tsv").open() as stream:
            snapshot = list(csv.DictReader(stream, delimiter="\t"))
        html = (project / "05_成果/项目导航.html").read_text()
        cached, selected = _receipt_snapshot(html, receipts, snapshot)
        assert all(not r["dependency"] for r in snapshot)
        batch = project / "03_计算/NO3RR221_20261215"
        assert batch.resolve(strict=True) == batch
        paths = {
            str(batch / rel / name): (rel, name)
            for rel in manifest
            for name in ("POSCAR", "INCAR", "KPOINTS")
        }
        assert all(Path(path).is_relative_to(batch) and Path(path).resolve(strict=True) == Path(path)
                   for path in paths)
        checked = call_mcp_tool(
            process,
            hash_tool,
            dict(source_root=str(batch), paths=list(paths)),
            3,
        )
        observed = {rel: {} for rel in manifest}
        assert len(checked["files"]) == len(paths)
        assert {item["path"] for item in checked["files"]} == set(paths)
        for item in checked["files"]:
            assert item["status"] == "ok"
            rel, name = paths[item["path"]]
            observed[rel][name] = item["sha256"]
        entries = [
            dict(
                row,
                hashes=manifest[row["rel"]],
                observed_hashes=observed[row["rel"]],
                generator=row["basis"],
            )
            for row in original
        ]
        args = dict(
            efficiency=dict(
                history=dict(
                    inputs=entries,
                    receipts=receipts,
                    snapshot=snapshot,
                    detail_ids=["571040"],
                )
            )
        )
        report = call_mcp_tool(process, TOOL, args, 4)["efficiency"]["history"]
        assert (
            report["manifest_inputs"] == 1162
            and report["mapped_inputs"] == report["receipts"] == 1079
        )
        assert report["unmapped_inputs"] == 83
        assert (
            report["reference_inputs"] == 83 and report["adsorption_inputs_without_receipts"] == 0
        )
        assert report["additional_submission_receipts"] == 0
        assert report["input_identity"] == {"partial_hash_match": 1162}
        assert len({group["metal"] for group in report["groups"]}) == 28
        assert len({(group["metal"], group["facet"]) for group in report["groups"]}) == 83
        assert len({group["adsorbate"] for group in report["groups"]}) == 13
        assert report["dft_core_hours"] == dict(n=0, unknown=1079, sum=None, mean=None)
        assert report["evidence_coverage"] == dict(
            submitted_receipts=1079,
            scheduler_snapshots=1079,
            allocation_receipts=0,
            final_core_hour_receipts=0,
            final_gpu_hour_receipts=0,
            resolved_scientific_reviews=0,
        )
        assert (
            report["current_status"]
            is report["matched_arm_pairs"]
            is report["scientific_acceptance"]
            is None
        )
        assert report["historical_states"] == {"PENDING": 1079}
        assert sum(group["receipts"] for group in report["groups"]) == 1079
        assert all(group["dft_core_hours"]["sum"] is None for group in report["groups"])
        assert report["details"]["571040"]["manifest"]["site"]
        assert report["report_boundary"]["details_returned"] == 1
        assert report["report_boundary"]["scientific_claim_release"] is False
        print(
            f"NO3RR archived replay: {len(report['groups'])} strata, {report['receipts']} attempts"
        )
        args["efficiency"]["history"].update(
            snapshot=selected,
            snapshot_observed_s=cached["updated"],
            snapshot_error=cached.get("error"),
            group_by=["metal", "site", "generator", "hardware"],
            group_limit=5,
        )
        latest = call_mcp_tool(process, TOOL, args, 5)["efficiency"]["history"]
        assert latest["current_status"] is latest["scientific_acceptance"] is None
        assert latest["scientific_evidence"] == {"missing_review": 1079}
        assert latest["historical_states"] == dict(Counter(row["state"] for row in selected))
        assert latest["snapshot_observed_s"] == cached["updated"]
        assert latest["gpu_hours"]["unknown"] == 1079
        assert len(latest["groups"]) == 5 and latest["group_count"] > 5
        assert latest["next_group_cursor"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_historical_pagination_skill_stdio(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    args = skill_example(SKILL, TOOL, case="historical-pagination")
    history = args["efficiency"]["history"]
    process = start_mcp_server("compute")
    try:
        _discover_history(process)
        first = call_mcp_tool(process, TOOL, args, 3)["efficiency"]["history"]
        assert [row["metal"] for row in first["groups"]] == ["Ag"]
        assert first["current_status"] is None and first["snapshot_observed_s"] == 100
        assert first["snapshot_error"] == "latest import unavailable"
        assert first["reference_inputs"] == 1 and first["receipts"] == 2
        assert first["dft_core_hours"] == dict(n=1, unknown=1, sum=1, mean=1)
        assert first["gpu_hours"] == dict(n=1, unknown=1, sum=0, mean=0)
        assert first["scientific_evidence"] == {"accepted": 1, "missing_review": 1}
        assert first["scientific_acceptance"]["bounds"] == [0.5, 1]
        assert first["details"]["12"]["review"]["source_ref"] == "independent-review-12"
        history["group_cursor"] = first["next_group_cursor"]
        history["inputs"].reverse()
        second = call_mcp_tool(process, TOOL, args, 4)["efficiency"]["history"]
        assert [row["metal"] for row in second["groups"]] == ["Cu"]
        assert second["next_group_cursor"] is None
        assert [row["dft_core_hours"]["sum"] for row in second["groups"]] == [1]
        review = history["reviews"].pop()
        stale = call_mcp_tool(process, TOOL, args, 5)
        assert stale["status"] == "BLOCK" and stale["reason"] == "historical_group_cursor_changed"
        del history["group_cursor"]
        recovered = call_mcp_tool(process, TOOL, args, 6)["efficiency"]["history"]
        assert recovered["scientific_acceptance"] is None
        assert recovered["scientific_evidence"] == {"missing_review": 2}
        assert recovered["next_group_cursor"] != first["next_group_cursor"]
        review["poscar_sha256"] = "c" * 64
        history["reviews"].append(review)
        assert (
            call_mcp_tool(process, TOOL, args, 7)["reason"] == "historical_review_identity_mismatch"
        )
        review["poscar_sha256"] = "a" * 64
        assert call_mcp_tool(process, TOOL, args, 8)["efficiency"]["history"] == first

        # The repeated basename is not an identity. A changed Cu input
        # must not invalidate Ag, hide an unrelated gap or count a reference.
        history["inputs"].append(dict(rel="Zn_FCC111/01_NO3"))
        cu = next(row for row in history["inputs"] if row["rel"] == "Cu_FCC111/01_NO3")
        cu["observed_hashes"]["POSCAR"] = "d" * 64
        rejected = call_mcp_tool(process, TOOL, args, 9)
        assert rejected["status"] == "BLOCK" and "efficiency" not in rejected
        diagnostics = rejected["history_diagnostics"]
        assert diagnostics["conflicts"] == [dict(reason="historical_input_hash_mismatch",
                                                  workdir=cu["rel"], fields=["POSCAR"])]
        assert diagnostics["unaffected"]["receipts"] == 1
        assert diagnostics["unaffected"]["dft_core_hours"]["sum"] is None
        assert diagnostics["missing_submission_receipt_count"] == 1
        assert diagnostics["missing_submission_receipts"] == ["Zn_FCC111/01_NO3"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_history_conflicts_retries_and_cost_coverage():
    rel = "Cu_FCC111/01_NO3"
    abs_path = "/archive/" + rel
    history = dict(
        inputs=[
            dict(rel=rel, hashes={"POSCAR": "a" * 64}),
            dict(rel="Cu_FCC111/00_clean"),
            dict(rel="Cu_FCC111/02_NO2"),
        ],
        receipts=[dict(workdir=rel, job_id=i) for i in ("1", 1, "2", "3")],
        snapshot=[dict(job_id="1", workdir=abs_path, state="FAILED")],
        allocations=[
            dict(
                JobId="1",
                WorkDir=abs_path,
                JobState="NODE_FAIL",
                AllocCPUS=8,
                ElapsedRaw=900,
                AllocTRES="gres/gpu=0",
            ),
            dict(
                JobId="2",
                WorkDir=abs_path,
                JobState="RUNNING",
                AllocCPUS=4,
                ElapsedRaw=1800,
                AllocTRES="gres/gpu=1",
            ),
        ],
        detail_ids=["1", "4"],
    )
    history["receipts"].append(dict(workdir="Cu_FCC111/00_clean", job_id="4"))

    def run():
        return matrix(efficiency=dict(history=history))

    observed = run()["efficiency"]["history"]
    assert observed["additional_submission_receipts"] == 2
    assert (
        observed["excluded_reference_receipts"]
        == observed["adsorption_inputs_without_receipts"]
        == 1
    )
    assert observed["details"]["4"]["excluded_reference"]
    assert observed["allocation_states"] == {"NODE_FAIL": 1, "RUNNING": 1, "missing": 1}
    assert observed["scientific_evidence"] == {"missing_review": 3}
    assert observed["dft_core_hours"] == dict(n=1, sum=2, mean=2, unknown=2)
    assert observed["dft_core_hours_bounds"] == [4, None]
    assert observed["gpu_hours_bounds"] == [0.5, None]
    history["allocations"][1]["WorkDir"] = "/wrong/" + rel
    assert run()["reason"] == "scheduler_receipt_mismatch"
    history["allocations"][1]["WorkDir"] = abs_path
    for allocation in history["allocations"]:
        allocation.update(target="scheduler-a", SLUID="same-proven-epoch")
    assert run()["reason"] == "scheduler_allocation_epoch_reused_across_jobs"
    history["allocations"][1]["SLUID"] = "independent-epoch"
    assert run()["efficiency"]["history"] == observed | {
        "details": observed["details"]
        | {"1": observed["details"]["1"] | {"allocation": history["allocations"][0]}}
    }
    history["inputs"][0]["observed_hashes"] = {"POSCAR": "b" * 64}
    assert run()["reason"] == "historical_input_hash_mismatch"
    history["inputs"][0]["observed_hashes"]["POSCAR"] = "a" * 64
    history["receipts"].append(dict(workdir="Cu_FCC111/02_NO2", job_id="1"))
    assert run()["reason"].startswith("conflicting_receipts")


def test_history_10000_stdio_parallel_replay(tmp_path, monkeypatch):
    from time import perf_counter

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    inputs, receipts, allocations = [], [], []
    for i in range(10_000):
        rel = f"Cu_FCC111/{i:05d}_NO3"
        inputs.append(dict(rel=rel, site=f"site-{i:05d}"))
        receipts.append(dict(job_id=str(i + 1), workdir=rel))
        allocations.append(
            dict(
                JobId=str(i + 1),
                WorkDir=f"/archive/{rel}",
                JobState="COMPLETED",
                ElapsedRaw=1800,
                AllocCPUS=2,
            )
        )
    spec = dict(
        inputs=inputs,
        receipts=receipts,
        allocations=allocations,
        remote_root="/archive",
        group_by=["site"],
        group_limit=4,
    )

    def replay(history):
        process = start_mcp_server("compute")
        try:
            _discover_history(process)
            return call_mcp_tool(process, TOOL, dict(efficiency=dict(history=history)), 3)
        finally:
            process.terminate()
            process.communicate(timeout=10)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, full = pool.map(replay, [spec, dict(spec, group_limit=None)])
    old = first["efficiency"]["history"]
    census = full["efficiency"]["history"]
    assert old["dft_core_hours"]["sum"] == old["group_count"] == 10_000
    assert old["groups"] == census["groups"][:4]
    assert old["gpu_hours"]["unknown"] == 10_000
    assert [row["site"] for row in old["groups"]] == [f"site-{i:05d}" for i in range(4)]
    assert len(json.dumps(old)) < len(json.dumps(census)) / 500
    small = dict(
        spec, inputs=inputs[:1079], receipts=receipts[:1079], allocations=allocations[:1079]
    )
    initial = replay(small)["efficiency"]["history"]
    assert old["dft_core_hours"]["sum"] - initial["dft_core_hours"]["sum"] == 8921
    assert initial["groups"] == old["groups"]
    following = dict(spec, group_cursor=old["next_group_cursor"])
    allocations[731]["ElapsedRaw"] = 3600
    assert replay(following)["reason"] == "historical_group_cursor_changed"
    updated = replay(spec)["efficiency"]["history"]
    assert updated["dft_core_hours"]["sum"] == 10_001
    assert updated["groups"] == old["groups"]
    allocations[731]["ElapsedRaw"] = 1800
    cache = tmp_path / "mcp-schemas"
    for cached in cache.glob("*.json"):
        cached.write_text("corrupted test schema")
    next_page = replay(following)["efficiency"]["history"]
    assert next_page["groups"] == census["groups"][4:8]
    assert next_page["dft_core_hours"] == old["dft_core_hours"]
    allocations.pop(731)
    withdrawn = replay(spec)["efficiency"]["history"]
    assert withdrawn["dft_core_hours"] == dict(n=9999, unknown=1, sum=9999, mean=1)
    assert withdrawn["dft_core_hours_bounds"] == [9999, None]
    assert withdrawn["groups"] == old["groups"]
    assert {p.name for p in tmp_path.iterdir()} <= {"mcp-schemas"}
    allocations.insert(
        731,
        dict(
            JobId="732",
            WorkDir="/archive/Cu_FCC111/00731_NO3",
            JobState="COMPLETED",
            ElapsedRaw=1800,
            AllocCPUS=2,
        ),
    )
    start = perf_counter()
    saved = replay(dict(spec, save_snapshot=True))["efficiency"]["history"]
    publication_s = perf_counter() - start
    short = dict(snapshot_ref=saved["snapshot_ref"], group_limit=4)
    start = perf_counter()
    page = replay(short)["efficiency"]["history"]
    snapshot_s = perf_counter() - start
    start = perf_counter()
    inline = replay(spec)["efficiency"]["history"]
    inline_s = perf_counter() - start
    for key in census.keys() - {"groups", "next_group_cursor"}:
        assert census[key] == page[key] == inline[key]
    assert page["groups"] == census["groups"][:4]
    assert page["snapshot_io"]["read_bytes"] < saved["snapshot_io"]["written_bytes"] / 5
    assert page["snapshot_io"]["written_bytes"] == 0
    assert len(json.dumps(short)) < len(json.dumps(spec)) / 10_000
    revised = replay(
        dict(
            short,
            compare_to_ref=saved["snapshot_ref"],
            change_limit=1,
            changes=[
                dict(collection="allocations", id="732", action="remove"),
                dict(
                    collection="allocations",
                    id="733",
                    action="upsert",
                    row=dict(allocations[732], ElapsedRaw=3600),
                ),
            ],
        )
    )["efficiency"]["history"]
    assert revised["changed_record_count"] == 2
    assert revised["removed_records"] == {"allocations": ["732"]}
    assert revised["dft_core_hours"] == dict(n=9999, unknown=1, sum=10_000, mean=10_000 / 9999)
    assert revised["snapshot_io"]["written_bytes"] < saved["snapshot_io"]["written_bytes"] / 5
    next_change = replay(
        dict(
            snapshot_ref=revised["snapshot_ref"],
            compare_to_ref=saved["snapshot_ref"],
            group_limit=0,
            change_limit=1,
            change_cursor=revised["next_change_cursor"],
        )
    )["efficiency"]["history"]
    assert next_change["changed_records"] == {"allocations": ["733"]}
    assert next_change["next_change_cursor"] is None
    before_metadata = perf_counter()
    refreshed = replay(
        dict(
            snapshot_ref=revised["snapshot_ref"],
            compare_to_ref=revised["snapshot_ref"],
            group_limit=0,
            snapshot_metadata={"snapshot_error": "archived refresh unavailable"},
        )
    )["efficiency"]["history"]
    metadata_s = perf_counter() - before_metadata
    assert refreshed["dft_core_hours"] == revised["dft_core_hours"]
    assert refreshed["evidence_coverage"] == revised["evidence_coverage"]
    assert refreshed["changed_record_count"] == 0 and refreshed["metadata_changed"]
    assert refreshed["snapshot_io"]["read_bytes"] < revised["snapshot_io"]["read_bytes"] / 5
    assert refreshed["snapshot_io"]["written_bytes"] < revised["snapshot_io"]["written_bytes"]
    print(
        "history-10000",
        {
            "seconds_publish_page_inline": [
                round(x, 3) for x in (publication_s, snapshot_s, inline_s)
            ],
            "request_bytes_inline_page": [len(json.dumps(x).encode()) for x in (spec, short)],
            "result_bytes_full_page": [len(json.dumps(x).encode()) for x in (census, page)],
            "storage_publish": saved["snapshot_io"],
            "storage_page": page["snapshot_io"],
            "storage_delta": revised["snapshot_io"],
            "metadata_seconds": round(metadata_s, 3),
            "storage_metadata": refreshed["snapshot_io"],
        },
    )


def test_saved_history_pages_delta_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    data = skill_example(SKILL, TOOL, case="historical-pagination")["efficiency"]["history"]

    def run(spec, project=None):
        env = {"CHEM_COMPUTE_PROJECT_ROOT": str(project)} if project else None
        process = start_mcp_server("compute", env_overrides=env)
        try:
            _discover_history(process)
            return call_mcp_tool(process, TOOL, dict(efficiency=dict(history=spec)), 3)
        finally:
            process.terminate()
            process.communicate(timeout=10)

    base = run(dict(data, save_snapshot=True))["efficiency"]["history"]
    ref = base["snapshot_ref"]
    assert base["groups"][0]["metal"] == "Ag"
    assert base["snapshot_io"]["written_bytes"] > 0
    tail = run(dict(snapshot_ref=ref, group_cursor=base["next_group_cursor"], group_limit=1))
    assert tail["efficiency"]["history"]["groups"][0]["metal"] == "Cu"
    lookup = skill_example(SKILL, TOOL, case="historical-snapshot-read")["efficiency"]["history"]
    lookup["snapshot_ref"] = ref
    evidence = run(lookup)["efficiency"]["history"]
    assert evidence["groups"] == []
    assert evidence["details"]["12"] == base["details"]["12"]
    assert evidence["snapshot_io"]["written_bytes"] == 0
    assert evidence["report_boundary"]["scientific_claim_release"] is False
    assert evidence["report_boundary"]["details_requested"] == ["12"]
    assert evidence["report_boundary"]["details_returned"] == 1
    filtered = run(dict(snapshot_ref=ref, group_filter={"metal": "Cu"}))["efficiency"]["history"]
    assert filtered["matching_group_count"] == 1 and filtered["group_count"] == 2
    assert filtered["groups"][0]["metal"] == "Cu" and filtered["receipts"] == 2
    assert filtered["matching_totals"]["dft_core_hours_bounds"] == [1, 1]
    assert filtered["matching_totals"]["scientific_evidence"] == {"accepted": 1}
    assert run(dict(snapshot_ref=ref, group_filter={"adsorbate": "NO"}))["reason"] == (
        "invalid_historical_group_filter"
    )
    stale = run(dict(lookup, as_of_s=200, max_observation_age_s=40))["efficiency"]["history"]
    assert stale["observation_age"] == {"age_s": 100, "max_age_s": 40, "status": "stale"}
    assert stale["snapshot_ref"] == evidence["snapshot_ref"]
    assert stale["current_status"] is None
    assert run(dict(lookup, as_of_s=50, max_observation_age_s=40))["reason"] == (
        "historical_observation_follows_as_of"
    )
    assert run(lookup, tmp_path / "different")["reason"] == "historical_snapshot_scope_mismatch"
    revision = dict(
        snapshot_ref=ref,
        compare_to_ref=ref,
        group_limit=0,
        detail_ids=["12"],
        changes=[dict(collection="reviews", id="12", action="remove")],
    )
    allocation = dict(data["allocations"][0], ElapsedRaw=1800)
    sibling = dict(
        revision,
        changes=[dict(collection="allocations", id="12", action="upsert", row=allocation)],
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        withdrawn, raised = [r["efficiency"]["history"] for r in pool.map(run, [revision, sibling])]
    assert withdrawn["scientific_acceptance"] is None
    assert withdrawn["removed_records"] == {"reviews": ["12"]}
    assert raised["changed_records"] == {"allocations": ["12"]}
    assert raised["dft_core_hours"]["sum"] == 2
    assert raised["snapshot_ref"] != withdrawn["snapshot_ref"] != ref
    assert run(lookup)["efficiency"]["history"]["details"] == evidence["details"]
    import hashlib

    saved_index = json.loads((tmp_path / "bridge-snapshots" / (ref + ".json")).read_bytes())
    shard = hashlib.sha256(b"12").hexdigest()[:2]
    blob = tmp_path / "bridge-snapshots" / "records" / (saved_index["records"][shard] + ".json")
    rows = {
        collection: [
            row
            for row in data.get(collection, [])
            if hashlib.sha256(str(row[key]).encode()).hexdigest()[:2] == shard
        ]
        for collection, key in (
            ("inputs", "rel"),
            ("receipts", "job_id"),
            ("snapshot", "job_id"),
            ("allocations", "JobId"),
            ("reviews", "job_id"),
        )
    }
    blob.write_bytes(b"bad")
    assert run(lookup)["reason"] == "historical_snapshot_unavailable_resend_full_history"
    corrupted = deepcopy(rows)
    corrupted["allocations"][0]["ElapsedRaw"] = 1
    assert run(dict(lookup, repair_records={"shard": shard, "records": corrupted}))["reason"] == (
        "historical_shard_repair_digest_mismatch"
    )
    repaired = run(dict(lookup, repair_records={"shard": shard, "records": rows}))["efficiency"][
        "history"
    ]
    assert repaired["repaired_shard"] == shard and repaired["snapshot_ref"] == ref
    assert repaired["details"] == evidence["details"]
    no_op = run(
        dict(
            snapshot_ref=ref,
            group_limit=0,
            changes=[
                dict(
                    collection="allocations",
                    id="12",
                    action="upsert",
                    row=data["allocations"][0],
                )
            ],
        )
    )["efficiency"]["history"]
    assert no_op["snapshot_ref"] == ref and no_op["snapshot_io"]["written_bytes"] == 0
    stale = dict(snapshot_ref=withdrawn["snapshot_ref"], group_cursor=base["next_group_cursor"])
    assert run(stale)["reason"] == "historical_group_cursor_changed"
    reversed_time = dict(snapshot_ref=ref, snapshot_metadata={"snapshot_observed_s": 1})
    assert run(reversed_time)["reason"] == "historical_snapshot_observation_reversed"
    bad = dict(
        sibling,
        changes=[
            dict(
                collection="allocations",
                id="12",
                action="upsert",
                row=dict(allocation, WorkDir="/wrong"),
            )
        ],
    )
    assert run(bad)["reason"] == "scheduler_receipt_mismatch"
    (tmp_path / "bridge-snapshots" / (ref + ".json")).write_bytes(b"corrupt")
    assert run(lookup)["reason"] == "historical_snapshot_unavailable_resend_full_history"
    rebuilt = run(dict(data, save_snapshot=True))["efficiency"]["history"]
    assert rebuilt["snapshot_ref"] == ref
    assert run(lookup)["efficiency"]["history"]["details"] == evidence["details"]
    stored = json.loads((tmp_path / "bridge-snapshots" / (ref + ".json")).read_bytes())
    group_shard = tmp_path / "bridge-snapshots" / "indices" / (stored["groups"][0] + ".json")
    group_shard.write_bytes(b"corrupt group")
    assert (
        run(dict(snapshot_ref=ref))["reason"]
        == "historical_snapshot_unavailable_resend_full_history"
    )
    assert run(lookup)["efficiency"]["history"]["details"] == evidence["details"]
    repaired = run(dict(data, save_snapshot=True))["efficiency"]["history"]
    assert repaired["snapshot_ref"] == ref and repaired["groups"] == rebuilt["groups"]


def test_final_geometry_cost():
    old, new = "a" * 64, "b" * 64
    report = dict(
        parent_task_id="p",
        source_contcar_sha256=new,
        geometry_checked=True,
        readback_verified=True,
        submission_performed=False,
        incar_changes={},
        parent_sha256={"POSCAR": old},
        child_sha256={"POSCAR": new},
    )
    lineage = dict(
        parent_task_id="p",
        recovery_mode="final_geometry",
        recovery_report=report,
        source_artifact=dict(name="CONTCAR", sha256=new),
        parent_input_identity={"POSCAR": {"sha256": old}},
        child_input_identity={"POSCAR": {"sha256": new}},
    )
    tasks = [
        dict(system_id="s", task_id="p", attempt=1, state="FAILED", dft_core_hours=4),
        dict(
            system_id="s",
            task_id="c",
            attempt=2,
            state="DONE",
            lineage=lineage,
            dft_core_hours=2,
            accepted=True,
            result_id="child",
        ),
    ]
    out = matrix(tasks=tasks, efficiency=dict(closed=True))["efficiency"]
    assert out["dft_core_hours_per_valid"] == 6
    recovery = out["recoveries"][0]
    assert recovery["retry_core_hours"] == 2 and recovery["checkpoint_reuse"] is None
    assert recovery["avoided_core_hours"] is None
    lineage["source_artifact"]["sha256"] = old
    assert matrix(tasks=tasks, efficiency={})["status"] == "BLOCK"


def test_restart_finds_archive_handoff_without_known_job_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    inputs = [dict(rel=f"Cu_FCC111/{i:05d}_NO3") for i in range(1079)]
    receipts, allocations = [], []
    expected = {}
    for i, entry in enumerate(inputs):
        rel = entry["rel"]
        if i % 5 == 0:
            expected[rel] = ("missing_submission_receipt", None)
            continue
        jid = str(5000 - i)
        receipts.append(dict(job_id=jid, workdir=rel, target="fixture"))
        if i % 5 == 1:
            expected[rel] = ("missing_allocation", jid)
            continue
        state = {2: "PENDING", 3: "NODE_FAIL", 4: "COMPLETED"}[i % 5]
        allocations.append(dict(JobId=jid, WorkDir="/archive/" + rel, JobState=state,
                                ElapsedRaw=900, AllocCPUS=4))
        if state != "COMPLETED":
            expected[rel] = ("waiting" if state == "PENDING" else "failed", jid)
    inputs.extend([dict(rel="Ag_FCC111/01_NO"), dict(rel="Cu_FCC111/00_clean")])
    process = start_mcp_server("compute")
    try:
        _discover_history(process)
        archive = dict(inputs=inputs, receipts=receipts + receipts[:5], allocations=allocations,
                       remote_root="/archive", save_snapshot=True)
        saved = call_mcp_tool(process, TOOL, dict(efficiency=dict(history=archive)), 3)["efficiency"]["history"]
    finally:
        process.terminate()
        process.communicate(timeout=10)
    process = start_mcp_server("compute")
    try:
        _discover_history(process)
        query = dict(snapshot_ref=saved["snapshot_ref"], group_filter={"metal": "Cu"}, group_limit=0,
                     handoff_limit=200)
        seen = {}
        for page in range(5):
            reply = call_mcp_tool(process, TOOL, dict(efficiency=dict(history=query)), page + 3)
            history = reply["efficiency"]["history"]
            assert history["snapshot_io"]["written_bytes"] == 0
            assert history["current_status"] is None and history["dft_core_hours"]["sum"] == 431
            assert history["handoff_counts"] == dict(missing_submission_receipt=216,
                                                     missing_allocation=216, waiting=216, failed=216)
            for row in history["handoff"]:
                assert row["workdir"] not in seen
                seen[row["workdir"]] = row["reason"], row.get("job_id")
            cursor = history["next_handoff_cursor"]
            if not cursor:
                break
            query["handoff_cursor"] = cursor
        assert cursor is None and seen == expected
        other = dict(query, group_filter={"metal": "Ag"})
        assert call_mcp_tool(process, TOOL, dict(efficiency=dict(history=other)), 10)["reason"] == (
            "historical_handoff_cursor_changed"
        )
    finally:
        process.terminate()
        process.communicate(timeout=10)
