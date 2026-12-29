"""File screening against real, exported grouped regressors and source MCP."""

import hashlib
import json
from pathlib import Path

import pytest


def training(seed=9):
    return dict(
        operation="grouped_regression_v1",
        seed=seed,
        folds=2,
        trees=6,
        export_model=True,
        features=[dict(name="volume", unit="A^3", source="cell:v1")],
        target=dict(name="modulus", unit="GPa", source="EOS:v2"),
        coverage=0.5,
        rows=[
            dict(
                **candidate(f"ref{i}", i),
                label=12 + i * 2,
                species="AB",
                split="train" if i < 8 else "calibration" if i < 12 else "test",
            )
            for i in range(16)
        ],
    )


def candidate(name, value=3):
    return dict(
        sample_id=name,
        values=[value],
        material_id="m" + name,
        parent_id="p" + name,
        task_id="t" + name,
        rotation_group="r" + name,
        element="Fe",
        source_sha256=hashlib.sha256(name.encode()).hexdigest(),
    )


def write_pool(project, rows, model):
    source = project / "pool.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    directory = project / "scores"
    directory.mkdir()
    model_path = project / "forest.json"
    model_path.write_text(json.dumps(model["artifact"]))
    return dict(
        source_path=str(source),
        expected_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        expected_rows=len(rows),
        checkpoint_dir=str(directory),
        models=[dict(path=str(model_path), expected_sha256=model["artifact_sha256"])],
        features=training()["features"],
        direction="maximize",
        top_k=3,
        outside="explore",
        batch_size=2,
    )


def test_source_mcp_restart(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_data_stream_candidates"
    project = tmp_path.resolve()
    args = {"project_root": str(project)}
    for restart in [False, True]:
        process = start_mcp_server(
            "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(project)}
        )
        try:
            initialize_mcp(process)
            servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 1)
            assert servers["status"] == "ok"

            def invoke(domain, name, request, process=process):
                listed = call_mcp_tool(
                    process,
                    "chem_compute_list_tools",
                    dict(server=domain, tool=name, detail="input"),
                    2,
                )
                assert listed["tool_count"] == 1, listed
                assert "request" in listed["tools"][0]["inputSchema"]["properties"]
                reply = call_mcp_tool(
                    process,
                    "chem_compute_call_tool",
                    dict(
                        server=domain,
                        tool=name,
                        execution_mode="assist",
                        arguments={**args, "request": request},
                    ),
                    3,
                )
                assert reply["call_status"] == "ok", reply
                return reply["result"]

            if not restart:
                fitted = invoke("ml-train", "ml_train_evaluate_predictions", training())
                assert fitted["training_executed"], fitted
                rows = [
                    candidate("b"),
                    candidate("a"),
                    candidate("c"),
                    candidate("b"),
                    candidate("ref12"),
                    candidate("d"),
                ]
                request = write_pool(project, rows, fitted["receipt"])
                listed = call_mcp_tool(
                    process,
                    "chem_compute_list_tools",
                    dict(server="ml-data", tool=tool, detail="input"),
                    4,
                )
                assert listed["tool_count"] == 1, listed
                example = skill_example(
                    "chem-ml-real-compute-runbook", tool, reference="streaming.md"
                )
                spec = example["arguments"]["request"]
                for key in ("source_path", "expected_source_sha256", "checkpoint_dir", "models"):
                    spec[key] = request[key]
                result = invoke("ml-data", tool, spec)
                assert result["status"] == "partial" and result["processed_rows"] == 2, result
                assert "top" not in result
                # Exercise the same Skill arguments on a library larger than
                # one maximum-size page. Include real held-out categories.
                split = training()
                split["leave_out_by"] = "element"
                for i, r in enumerate(split["rows"]):
                    r["element"] = ["Cu", "Ag", "Ni", "Fe"][i // 4]
                held = invoke("ml-train", "ml_train_evaluate_predictions", split)
                large = project / "large"
                large.mkdir()
                candidates = [candidate(f"s{i:04}") | {"element": "Ag"} for i in range(1021)]
                candidates[2]["element"] = "fe"
                candidates[3]["element"] = "Ni"
                candidates[4]["parent_id"] = candidates[2]["parent_id"]
                bound = write_pool(large, candidates, held["receipt"])
                big = {**spec, **bound, "batch_size": 128}
                big.pop("max_batches")
                origin = invoke("ml-data", tool, big)
                assert origin["eligible_count"] == 1018 and origin["boundary_ties"] == 1018
                assert origin["directly_protected_ids"] == 2
            else:
                result = invoke("ml-data", tool, request)
                assert result["status"] == "ok" and result["reused_rows"] == 2, result
                assert [r["sample_id"] for r in result["top"]] == ["a", "b", "c"]
                assert result["eligible_count"] == 4 and result["duplicate_rows"] == 1
                artifact = Path(result["ranking_path"]).read_bytes()
                assert hashlib.sha256(artifact).hexdigest() == result["ranking_file_sha256"]
                assert json.loads(artifact)["top"] == result["top"]
                later = invoke(
                    "ml-data", tool, dict(request, rank_offset=result["next_rank_offset"])
                )
                assert later["top"][0]["sample_id"] == "d" and later["top"][0]["rank"] == 4
                assert later["next_rank_offset"] is None and later["new_batches"] == 0
                assert later["binding_sha256"] == result["binding_sha256"]
                selected = [rows[r["line"] - 1] for r in result["top"]]
                check = invoke(
                    "ml-train",
                    "ml_train_evaluate_predictions",
                    dict(
                        operation="predict_grouped_v1",
                        artifact=fitted["receipt"]["artifact"],
                        expected_sha256=fitted["receipt"]["artifact_sha256"],
                        features=request["features"],
                        candidates=[
                            dict(sample_id=r["sample_id"], values=r["values"]) for r in selected
                        ],
                    ),
                )
                assert [p["prediction"] for p in check["receipt"]["predictions"]] == [
                    r["prediction"] for r in result["top"]
                ]
                failed = invoke("ml-data", tool, dict(request, expected_source_sha256="0" * 64))
                assert failed["status"] == "BLOCK" and "top" not in failed
                page_request = dict(big, rank_offset=origin["next_rank_offset"], batch_size=7)
                page = invoke("ml-data", tool, page_request)
                assert page["pool_sha256"] == origin["pool_sha256"]
                assert page["reused_rows"] == 1021 and page["new_batches"] == 0
                assert [r["sample_id"] for r in page["top"]] == ["s0006", "s0007", "s0008"]
                order = next(Path(big["checkpoint_dir"]).glob("order-*.bin"))
                order.write_bytes(order.read_bytes()[:-1])
                rejected = invoke("ml-data", tool, dict(page_request, rank_offset=6))
                assert rejected["status"] == "BLOCK" and "top" not in rejected
        finally:
            process.stdin.close()
            process.wait(timeout=20)
            assert process.returncode == 0


@pytest.fixture(scope="module")
def fitted():
    from chem_compute_ml.grouped_regression import grouped_regression

    return grouped_regression(training())


def screen(raw, **overrides):
    from chem_compute_ml.streaming_candidates import StreamingRequest, screen_file

    return screen_file(StreamingRequest.model_validate({**raw, **overrides}))


def test_page_reads_only_selected_rows_without_rebuilding(tmp_path, fitted, monkeypatch):
    import chem_compute_ml.streaming_candidates as stream

    monkeypatch.setattr(stream, "_INDEX_ROWS", 16)

    rows = [candidate(f"id-{i:04}", 3) for i in range(1030)]
    rows[0]["task_id"] = "tref1"
    rows[1]["parent_id"] = rows[0]["parent_id"]
    rows[-1] = candidate("id-0002", 5)
    raw = write_pool(tmp_path, rows[::-1], fitted)
    first = screen(raw, batch_size=199, top_k=25)
    assert first["eligible_count"] == 1026 and first["conflicting_ids"] == 1
    assert first["boundary_ties"] == 1026
    monkeypatch.setattr(stream, "_ingest", lambda *a: pytest.fail("rebuilt candidate table"))
    old = stream._batch
    parsed = []

    def track(*args, **kwargs):
        values, checksum = old(*args, **kwargs)
        parsed.extend(row.sample_id for row in values)
        return values, checksum

    monkeypatch.setattr(stream, "_batch", track)
    page = screen(raw, batch_size=3, top_k=20, rank_offset=first["next_rank_offset"])
    assert page["new_batches"] == 0 and page["reused_rows"] == len(rows)
    assert page["pool_sha256"] == first["pool_sha256"]
    assert [r["sample_id"] for r in page["top"]] == [f"id-{n:04}" for n in range(28, 48)]
    assert len(parsed) == 20
    assert page["boundary_ties_omitted"] == 1006
    assert (
        screen(raw, batch_size=257, top_k=25)["ranking_file_sha256"] == first["ranking_file_sha256"]
    )
    end = screen(raw, rank_offset=1025)
    assert end["next_rank_offset"] is None and len(end["top"]) == 1
    assert screen(raw, rank_offset=2**63 - 1)["top"] == []


@pytest.mark.parametrize("damage", ["order", "meta", "off_page", "source", "model", "missing"])
def test_index_rechecks_inputs_and_nonselected_blocks(tmp_path, fitted, damage):
    rows = [candidate(f"r{i:05d}", i % 7) for i in range(1002)]
    raw = write_pool(tmp_path, rows, fitted)
    result = screen(raw, batch_size=127)
    folder = Path(raw["checkpoint_dir"])
    target = {
        "source": Path(raw["source_path"]),
        "off_page": sorted(folder.glob("rows-*.bin"))[-1],
        "missing": sorted(folder.glob("rows-*.bin"))[-1],
        "order": next(folder.glob("order-*.bin")),
        "meta": next(folder.glob("order-*.meta")),
        "model": Path(raw["models"][0]["path"]),
    }[damage]
    data = target.read_bytes()
    if damage == "missing":
        target.unlink()
    else:
        import os

        old = target.stat()
        target.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns))
    before = set(folder.iterdir())
    with pytest.raises(ValueError):
        screen(raw, rank_offset=3)
    assert set(folder.iterdir()) == before
    target.write_bytes(data)
    assert screen(raw, rank_offset=3)["pool_sha256"] == result["pool_sha256"]


def test_resume_after_interrupted_index_publication(tmp_path, fitted, monkeypatch):
    import chem_compute_ml.streaming_candidates as stream

    raw = write_pool(tmp_path, [candidate(str(i), i % 9) for i in range(1100)], fitted)
    publish = stream.publish_new_bytes
    folder = Path(raw["checkpoint_dir"])

    def stop(path, data, **kwargs):
        if path.suffix == ".meta":
            raise OSError("before commit marker")
        return publish(path, data, **kwargs)

    monkeypatch.setattr(stream, "publish_new_bytes", stop)
    with pytest.raises(OSError, match="before commit"):
        screen(raw, batch_size=64)
    assert list(folder.glob("order-*.bin")) and not list(folder.glob("ranking*.json"))
    monkeypatch.setattr(stream, "publish_new_bytes", publish)
    resumed = screen(raw, batch_size=41)
    assert resumed["new_batches"] == 0 and resumed["reused_rows"] == 1100
    monkeypatch.setattr(
        stream, "publish_new_bytes", lambda *a, **kw: pytest.fail("wrote during replay")
    )
    assert screen(raw)["ranking_file_sha256"] == resumed["ranking_file_sha256"]


def test_index_scopes_direction_and_support_policy(tmp_path, fitted):
    rows = [candidate(f"r{i:05d}", i % 9) for i in range(1050)]
    raw = write_pool(tmp_path, rows, fitted)
    for mode in ["maximize", "minimize"]:
        for outside in ["explore", "exclude"]:
            result = screen(raw, batch_size=256, top_k=1000, direction=mode, outside=outside)
            restored = screen(raw, top_k=3, rank_offset=166, direction=mode, outside=outside)
            assert result["top"][166:169] == restored["top"]
            assert result["eligible_count"] == (1050 if outside == "explore" else 934)
            if outside == "exclude":
                assert all(r["domain"] == "inside" for r in result["top"])
    assert len(list(Path(raw["checkpoint_dir"]).glob("order-*.meta"))) == 4


def test_held_element_spelling_must_not_evade_leakage_check(tmp_path):
    from chem_compute_ml.grouped_regression import grouped_regression

    fit = training()
    fit["leave_out_by"] = "element"
    for i, r in enumerate(fit["rows"]):
        r["element"] = ["Cu", "Ag", "Ni", "Fe"][i // 4]
    rows = [candidate(f"c{i}") | {"element": "Cu"} for i in range(1003)]
    rows[1]["element"] = "fe"
    rows[2]["element"] = "F\u0435"  # Cyrillic small e
    rows[3]["parent_id"] = rows[2]["parent_id"]
    raw = write_pool(tmp_path, rows, grouped_regression(fit))
    result = screen(raw, batch_size=3, top_k=10)
    assert result["eligible_count"] == 1000
    assert result["directly_protected_ids"] == 2
    assert not {"c1", "c2", "c3"}.intersection(r["sample_id"] for r in result["top"])
    assert screen(raw, rank_offset=10)["eligible_count"] == 1000


def test_connected_exclusions_order_invariance_and_aliases(tmp_path, fitted):
    pool = [
        candidate("retained-b"),
        candidate("retained-a"),
        candidate("c1"),
        candidate("c2") | dict(parent_id="pc1"),
        candidate("c3") | dict(rotation_group="rc2", task_id="tref1"),
        candidate("conflict", 1),
        candidate("other") | dict(material_id="alternate"),
        candidate("source") | dict(source_sha256=candidate("ref9")["source_sha256"].upper()),
        candidate("ref12"),
        candidate("same-a"),
        candidate("same-b") | dict(task_id="tsame-a"),
        candidate("conflict", 4) | dict(material_id="alternate"),
        candidate("conflict", 1),
        candidate("retained-b"),
    ]
    reports = []
    for size, rows in [(1, pool), (5, pool[::-1]), (30, pool[::2] + pool[1::2])]:
        d = tmp_path / str(size)
        d.mkdir()
        report = screen(write_pool(d, rows, fitted), batch_size=size)
        assert report["unique_ids"] == 11 and report["duplicate_rows"] == 2
        assert report["excluded_component_ids"] == 9 and report["directly_protected_ids"] == 3
        assert report["conflicting_ids"] == 1 and report["ambiguous_task_or_source_keys"] == 1
        assert [r["sample_id"] for r in report["top"]] == ["retained-a", "retained-b"]
        assert report["boundary_ties"] == 2
        reports.append(report)
    for key in ["ranking_sha256", "pool_sha256"]:
        assert len({r[key] for r in reports}) == 1


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_full_pool_exact_consensus_and_cache(tmp_path, fitted, direction):
    from chem_compute_ml.grouped_regression import grouped_regression
    from chem_compute_ml.portable_forest import predict

    rows = [candidate(str(i), (17 * i % 41) / 5) for i in range(83)]
    raw = write_pool(tmp_path, rows, fitted)
    other = grouped_regression(training(seed=11))
    path = tmp_path / "second.json"
    path.write_text(json.dumps(other["artifact"]))
    raw["models"].append(dict(path=str(path), expected_sha256=other["artifact_sha256"]))
    scores = []
    for model in (fitted, other):
        full = predict(
            dict(
                operation="predict_grouped_v1",
                artifact=model["artifact"],
                expected_sha256=model["artifact_sha256"],
                features=raw["features"],
                candidates=[dict(sample_id=r["sample_id"], values=r["values"]) for r in rows],
            )
        )
        scores.append({p["sample_id"]: p["prediction"] for p in full["predictions"]})
    order = 1 if direction == "minimize" else -1
    keys = sorted(scores[0], key=lambda key: (order * (scores[0][key] + scores[1][key]) / 2, key))
    report = screen(raw, direction=direction, top_k=len(rows), batch_size=13)
    assert [r["sample_id"] for r in report["top"]] == keys
    for r in report["top"]:
        assert r["model_predictions"] == [s[r["sample_id"]] for s in scores]
    smaller = screen(raw, direction=direction, top_k=10)
    assert smaller["reused_rows"] == len(rows) and not smaller["new_batches"]
    assert smaller["top"] == report["top"][:10]
    assert smaller["boundary_ties_omitted"] == sum(
        p["prediction"] == report["top"][9]["prediction"] for p in report["top"][10:]
    )
    assert all("lower" not in r and "upper" not in r for r in report["top"])
    assert report["interval_status"] == "not_validated_for_pool"
    pages = []
    offset = 0
    while offset is not None:
        page = screen(raw, direction=direction, rank_offset=offset, top_k=17)
        assert page["reused_rows"] == len(rows) and not page["new_batches"]
        assert page["pool_sha256"] == report["pool_sha256"]
        assert page["top"][0]["rank"] == offset + 1
        pages.extend(page["top"])
        offset = page["next_rank_offset"]
        assert len(pages) <= len(rows)
    assert pages == report["top"]
    end = screen(raw, rank_offset=len(rows), top_k=17)
    assert end["next_rank_offset"] is None and end["top"] == []


def test_holdout_categories_missing_metadata_and_outside(tmp_path):
    from chem_compute_ml.grouped_regression import grouped_regression

    data = training()
    data.update(leave_out_by="element")
    for i, r in enumerate(data["rows"]):
        r["element"] = ["Cu", "Ag", "Ni", "Fe"][i // 4]
    rows = [
        candidate("X"),
        candidate("Y") | dict(element=None),
        candidate("Z") | dict(element="Ni"),
        candidate("A", 300) | dict(element="Cu"),
        candidate("B") | dict(element="Ag"),
    ]
    raw = write_pool(tmp_path, rows, grouped_regression(data))
    report = screen(raw, outside="exclude")
    assert report["directly_protected_ids"] == 3
    assert report["eligible_count"] == 1 and report["top"][0]["sample_id"] == "B"
    extended = screen(raw, outside="explore")
    assert extended["eligible_count"] == 2
    assert extended["top"][0]["domain"] == "outside"


@pytest.mark.parametrize(
    "fault", ["truncated", "swapped", "modified", "source", "version", "width"]
)
def test_bad_checkpoint_or_drift_is_never_ranked(tmp_path, fitted, fault):
    raw = write_pool(tmp_path, [candidate(str(i), i) for i in range(9)], fitted)
    report = screen(raw, max_batches=2)
    assert report["status"] == "partial" and report["processed_rows"] == 4
    folder = Path(raw["checkpoint_dir"])
    a, b = sorted(folder.glob("*.bin"))
    if fault == "truncated":
        a.write_bytes(a.read_bytes()[:-1])
    elif fault == "swapped":
        a.write_bytes(b.read_bytes())
    elif fault == "modified":
        blob = a.read_bytes()
        a.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    elif fault == "source":
        p = Path(raw["source_path"])
        p.write_bytes(p.read_bytes()[:-10])
    elif fault == "version":
        raw["models"][0]["expected_sha256"] = "0" * 64
    else:
        raw["features"][0]["unit"] = "nm^3"
    before = {p: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(ValueError):
        screen(raw)
    assert before == {p: p.read_bytes() for p in folder.iterdir()}
    if fault in ("truncated", "swapped", "modified"):
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        assert screen(raw, checkpoint_dir=str(fresh))["eligible_count"] == 9


def test_capped_calls_validate_prefix_and_rank_once(tmp_path, fitted, monkeypatch):
    import chem_compute_ml.streaming_candidates as stream

    raw = write_pool(tmp_path, [candidate(str(i)) for i in range(7)], fitted)
    original = stream._score
    seen = []

    def counting(models, rows):
        seen.extend(r.sample_id for r in rows)
        yield from original(models, rows)

    monkeypatch.setattr(stream, "_score", counting)
    reports = [screen(raw, max_batches=1, batch_size=n) for n in (1, 3, 2, 3)]
    assert [r["processed_rows"] for r in reports] == [1, 4, 6, 7]
    assert [r["reused_rows"] for r in reports] == [0, 1, 4, 6]
    assert all("top" not in r and "ranking_sha256" not in r for r in reports[:-1])
    assert reports[-1]["complete"] and reports[-1]["eligible_count"] == 7
    assert seen == list("0123456")
    cached = screen(raw, max_batches=1)
    assert cached["reused_rows"] == 7 and cached["top"] == reports[-1]["top"]
    batches = []
    ingest = stream._ingest

    def bounded(db, chunk, *args):
        batches.append(len(chunk[1]))
        return ingest(db, chunk, *args)

    monkeypatch.setattr(stream, "_ingest", bounded)
    assert screen(raw, batch_size=1)["top"] == cached["top"]
    assert batches == [1] * 7
    assert cached["ranking_file_sha256"] == reports[-1]["ranking_file_sha256"]
    assert len(list(Path(raw["checkpoint_dir"]).glob("ranking*.json"))) == 1
    saved = Path(cached["ranking_path"])
    saved.write_bytes(b"modified")
    with pytest.raises(ValueError, match="collision"):
        screen(raw)
    assert saved.read_bytes() == b"modified"
    assert seen == list("0123456")


def test_mid_publish_crash_reopens_exclusively(tmp_path, fitted):
    import os
    import subprocess
    import sys

    raw = write_pool(tmp_path, [candidate(str(i)) for i in range(7)], fitted)
    code = """
import json, os, sys
import chem_compute_ml.streaming_candidates as stream
original = stream.publish_new_bytes
def stop(path, data, **kw):
    result = original(path, data, **kw)
    if path.suffix == '.bin':
        os._exit(73)
    return result
stream.publish_new_bytes = stop
stream.screen_file(stream.StreamingRequest.model_validate(json.load(sys.stdin)))
"""
    # Only the isolated child exits, immediately after publication and
    # before the application can record progress or deliver a reply.
    child = subprocess.run(
        [sys.executable, "-c", code],
        input=json.dumps(raw),
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert child.returncode == 73
    result = screen(raw, batch_size=5)
    assert result["reused_rows"] == 2 and result["new_batches"] == 1
    assert result["eligible_count"] == 7


def test_scope_and_controlled_mode(tmp_path, fitted, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_core.execution_mode import execution_mode_scope
    from servers.ml_data import ml_data_stream_candidates

    project = tmp_path / "project"
    project.mkdir()
    raw = write_pool(project, [candidate("x")], fitted)

    def run(**override):
        return ml_data_stream_candidates(
            {"project_root": str(project), "request": {**raw, **override}}
        )

    with execution_mode_scope("controlled"):
        assert run()["status"] == "BLOCK"
    link = project / "linked"
    link.symlink_to(tmp_path, target_is_directory=True)
    with execution_mode_scope("assist"):
        assert run(checkpoint_dir=str(link))["status"] == "BLOCK"
        assert run(checkpoint_dir=str(tmp_path))["status"] == "BLOCK"
        assert run(source_path=str(link / "project/pool.jsonl"))["status"] == "BLOCK"
        assert run(checkpoint_dir=str(project))["status"] == "BLOCK"
    assert not list(Path(raw["checkpoint_dir"]).iterdir())
    with execution_mode_scope("reproducible"):
        assert run()["status"] == "ok"


def test_blocks_mixed_targets_and_invalid_versions(tmp_path, fitted):
    from chem_compute_ml.matrix_regression import digest

    raw = write_pool(tmp_path, [candidate("x")], fitted)
    path = tmp_path / "other.json"
    for altered in (
        {"target": {**fitted["artifact"]["target"], "unit": "Pa"}},
        {"versions": {}},
        {"matrix_spec": {"x": 1}},
        {"seen": {**fitted["artifact"]["seen"], "task_id": []}},
    ):
        model = {**fitted["artifact"], **altered}
        path.write_text(json.dumps(model))
        with pytest.raises(ValueError):
            screen(
                raw, models=raw["models"] + [dict(path=str(path), expected_sha256=digest(model))]
            )
    with pytest.raises(ValueError, match="duplicate_stream_model"):
        screen(raw, models=raw["models"] * 2)
    assert not list(Path(raw["checkpoint_dir"]).iterdir())


def test_empty_eligible_and_checkpoint_collision(tmp_path, fitted):
    raw = write_pool(tmp_path, [candidate("ref1")], fitted)
    target = Path(raw["checkpoint_dir"]) / "user.txt"
    target.write_text("keep")
    with pytest.raises(ValueError, match="not_empty"):
        screen(raw)
    assert target.read_text() == "keep"
    fresh = tmp_path / "new"
    fresh.mkdir()
    result = screen(raw, checkpoint_dir=str(fresh))
    assert result["eligible_count"] == 0 and result["top"] == [] and result["complete"]
    assert result["boundary_ties_omitted"] == 0
    src = Path(raw["source_path"])
    src.write_text(json.dumps(candidate("new")))
    with pytest.raises(ValueError, match="binding_mismatch"):
        screen(
            raw,
            checkpoint_dir=str(fresh),
            expected_source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        )


@pytest.mark.parametrize("stage", ["source", "model", "checkpoint"])
def test_files_replaced_while_scoring(tmp_path, monkeypatch, fitted, stage):
    import chem_compute_ml.streaming_candidates as stream

    raw = write_pool(tmp_path, [candidate("a"), candidate("b")], fitted)
    original = stream._score

    def replace(models, rows):
        if stage == "checkpoint":
            dest = Path(raw["checkpoint_dir"])
            dest.rename(tmp_path / "renamed")
            dest.mkdir()
        else:
            path = Path(raw["source_path"] if stage == "source" else raw["models"][0]["path"])
            path.rename(path.with_suffix(".old"))
            path.write_bytes(b"changed")
        yield from original(models, rows)

    monkeypatch.setattr(stream, "_score", replace)
    with pytest.raises(ValueError):
        screen(raw)
    if stage == "checkpoint":
        assert not list(Path(raw["checkpoint_dir"]).iterdir())


@pytest.mark.parametrize(
    "bad", ["empty", "json", "duplicate", "nan", "unknown", "long", "values", "count"]
)
def test_invalid_source_cannot_produce_partial_top(tmp_path, fitted, bad):
    raw = write_pool(tmp_path, [candidate("a")], fitted)
    src = Path(raw["source_path"])
    changes = dict(
        empty="",
        json="{",
        duplicate='{"values":1,"values":2}',
        nan='{"values":[1e999]}',
        unknown=json.dumps(candidate("X") | dict(task_id="?")),
        long="x" * 150000,
        values=json.dumps(candidate("X") | dict(values=[1, 2])),
        count=src.read_text() * 2,
    )
    src.write_text(changes[bad])
    raw["expected_source_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        screen(raw)
