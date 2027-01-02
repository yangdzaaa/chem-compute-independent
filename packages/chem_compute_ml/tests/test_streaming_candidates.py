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
                fit_request = training()
                for row in fit_request["rows"]:
                    row.update(
                        reference="synthetic",
                        settings_hash="synthetic-v1",
                        label_evidence=dict(
                            kind="mlp", method="synthetic-potential", unit="GPa",
                            artifact_sha256="a" * 64, observation_id=row["sample_id"],
                        ),
                    )
                fitted = invoke("ml-train", "ml_train_evaluate_predictions", fit_request)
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
                assert "expected_group_scope_sha256" in json.dumps(
                    listed["tools"][0]["inputSchema"]
                )
                pin = fitted["receipt"]["dataset_version"]["group_scope_sha256"]
                request["models"][0]["expected_group_scope_sha256"] = pin
                for key in ("source_path", "expected_source_sha256", "checkpoint_dir", "models"):
                    spec[key] = request[key]
                result = invoke("ml-data", tool, spec)
                assert result["status"] == "partial" and result["processed_rows"] == 2, result
                assert "top" not in result
                lineage = fitted["receipt"]["artifact"]["label_provenance"]
                assert lineage["kind"] == "mlp" and not lineage["source_verified"]
                assert result["training_label_provenance"] == lineage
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
                fit = by_class()
                trained = invoke("ml-train", "ml_train_evaluate_predictions", fit)
                grouped = project / "grouped"
                grouped.mkdir()
                pool = [
                    candidate("A") | dict(rotation_group="shared", material_class="ox"),
                    candidate("OK") | dict(material_class="ox"),
                    candidate("C") | dict(parent_id="pA", material_class="ox"),
                    candidate("missing") | dict(material_class="NaN"),
                    candidate("held") | dict(material_class="metal"),
                    candidate("B") | dict(rotation_group="shared", material_class="hyd"),
                ]
                by_group = {**spec, **write_pool(grouped, pool, trained["receipt"])}
                paused = invoke("ml-data", tool, by_group)
                assert paused["status"] == "partial" and "top" not in paused
                fit["rows"][0]["material_class"] = "null"
                bad = invoke("ml-train", "ml_train_evaluate_predictions", fit)
                assert bad["status"] == "BLOCK" and "require material_class" in bad["message"]
            else:
                by_group.pop("max_batches")
                revised = invoke("ml-data", tool, dict(by_group, batch_size=3))
                assert revised["status"] == "ok" and revised["reused_rows"] == 2
                assert revised["conflicting_group_keys"] == 1
                assert revised["excluded_component_ids"] == 5
                assert [r["sample_id"] for r in revised["top"]] == ["OK"]
                previous = Path(request["checkpoint_dir"]) / "ranking-v3-maximize-explore-0-3.json"
                previous.write_bytes(b"old receipt")
                result = invoke("ml-data", tool, request)
                assert previous.read_bytes() == b"old receipt"
                assert result["status"] == "ok" and result["reused_rows"] == 2, result
                assert result["group_scope_sha256"] == pin
                drift = dict(request["models"][0], expected_group_scope_sha256="0" * 64)
                blocked = invoke("ml-data", tool, dict(request, models=[drift]))
                assert blocked["status"] == "BLOCK" and "top" not in blocked
                assert blocked["blockers"] == ["group_scope_pin_mismatch"]
                assert [r["sample_id"] for r in result["top"]] == ["a", "b", "c"]
                assert result["eligible_count"] == 4 and result["duplicate_rows"] == 1
                artifact = Path(result["ranking_path"]).read_bytes()
                assert hashlib.sha256(artifact).hexdigest() == result["ranking_file_sha256"]
                assert json.loads(artifact)["top"] == result["top"]
                assert json.loads(artifact)["training_label_provenance"] == lineage
                assert result["training_label_provenance"] == lineage
                later = invoke(
                    "ml-data", tool, dict(request, rank_offset=result["next_rank_offset"])
                )
                assert later["top"][0]["sample_id"] == "d" and later["top"][0]["rank"] == 4
                assert later["next_rank_offset"] is None and later["new_batches"] == 0
                assert later["binding_sha256"] == result["binding_sha256"]
                assert later["training_label_provenance"] == lineage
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
                assert check["receipt"]["training_label_provenance"] == lineage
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


def test_sqlite_resume_matches_jsonl_and_rejects_non_snapshot(tmp_path, fitted):
    import sqlite3
    from contextlib import closing

    rows = [candidate(f"pool-{i}", (i % 17) / 2) for i in range(1100)]
    rows[2]["task_id"] = "tref12"  # test group
    rows[-1]["parent_id"] = rows[2]["parent_id"]
    rows[1001] = rows[1]
    raw = write_pool(tmp_path, rows, fitted)
    oracle = screen(raw, batch_size=250, top_k=50)
    db = tmp_path / "snapshot.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE candidates(position INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        conn.executemany("INSERT INTO candidates(payload) VALUES (?)", ((json.dumps(r),) for r in rows[::-1]))
        conn.commit()
    scores = tmp_path / "sqlite-scores"
    scores.mkdir()
    raw.update(source_format="sqlite", source_path=str(db), checkpoint_dir=str(scores),
               expected_source_sha256=hashlib.sha256(db.read_bytes()).hexdigest())
    part = screen(raw, batch_size=128, max_batches=1)
    assert part["status"] == "partial" and "top" not in part
    complete = screen(raw, batch_size=31, top_k=50)
    assert complete["reused_rows"] == 128 and complete["eligible_count"] == 1097
    for key in ("pool_sha256", "ranking_sha256"):
        assert complete[key] == oracle[key]
    page = screen(raw, rank_offset=15, top_k=30)
    assert page["top"] == complete["top"][15:45] and page["new_batches"] == 0
    assert all(rows[-r["line"]]["sample_id"] == r["sample_id"] for r in page["top"])
    assert hashlib.sha256(db.read_bytes()).hexdigest() == raw["expected_source_sha256"]
    (tmp_path / "snapshot.sqlite-wal").touch()
    with pytest.raises(ValueError, match="requires_closed_rollback_snapshot"):
        screen(raw)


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


def by_class():
    fit = training()
    fit["leave_out_by"] = "material_class"
    for i, row in enumerate(fit["rows"]):
        row["material_class"] = ("ox", "hyd", "metal", "carbide")[i // 4]
    return fit


@pytest.fixture(scope="module")
def class_model():
    from chem_compute_ml.grouped_regression import grouped_regression

    return grouped_regression(by_class())


@pytest.mark.parametrize("key", ["material_id", "parent_id", "rotation_group"])
def test_cross_category_link_and_transitive_neighbors(tmp_path, class_model, key):
    from chem_compute_ml.grouped_regression import grouped_regression

    fit = by_class()
    fit["rows"][0][key] = fit["rows"][4][key] = "shared"
    with pytest.raises(ValueError, match=f"{key}=shared spans material_class"):
        grouped_regression(fit)

    other, third = [k for k in ("material_id", "parent_id", "rotation_group") if k != key]
    rows = [
        candidate("A") | {key: "shared", "material_class": "ox", other: "neighbor"},
        candidate("OK") | {"material_class": "ox", other: "shared"},
        candidate("C") | {"material_class": "ox", other: "neighbor", third: "more"},
        candidate("D") | {"material_class": "ox", third: "more"},
        candidate("OK2") | {"material_class": "ox", other: "shared"},
        candidate("B", 300) | {key: "shared", "material_class": "hyd"},
    ]
    results = []
    for size, pool in [(1, rows), (3, rows[::-1]), (10, rows[::2] + rows[1::2])]:
        path = tmp_path / str(size)
        path.mkdir()
        raw = write_pool(path, pool, class_model)
        if size == 1:
            partial = screen(raw, batch_size=1, max_batches=5)
            assert partial["status"] == "partial" and "top" not in partial
        res = screen(raw, batch_size=size)
        assert [r["sample_id"] for r in res["top"]] == ["OK", "OK2"]
        assert res["excluded_component_ids"] == 4 and res["conflicting_group_keys"] == 1
        assert res["directly_protected_ids"] == res["ambiguous_task_or_source_keys"] == 0
        assert res["reused_rows"] == (5 if size == 1 else 0)
        # Filtering out an extrapolated row must not hide its conflict.
        inside = screen(raw, outside="exclude")
        assert inside["excluded_component_ids"] == 4
        assert inside["ranking_sha256"] == res["ranking_sha256"]
        results.append((res["pool_sha256"], res["ranking_sha256"]))
    assert len(set(results)) == 1


def test_missing_categories_and_case_sensitive_labels(tmp_path, class_model):
    missing = [None, " NaN ", "null", "nOnE", "?", "uNKnown", "N/A", "<NA>", "  "]
    rows = [candidate(str(i)) | {"material_class": v} for i, v in enumerate(missing)]
    rows += [
        candidate("linked") | dict(material_class="ox", rotation_group="r1"),
        candidate("a") | dict(material_class="OX", parent_id="both"),
        candidate("b") | dict(material_class="ox", parent_id="both"),
        candidate("c") | dict(material_class="Na"),
        candidate("d") | dict(material_class="NA"),
        candidate("e") | dict(material_class="Metal"),
        candidate("held") | dict(material_class="metal"),
    ]
    res = screen(write_pool(tmp_path, rows, class_model))
    assert [r["sample_id"] for r in res["top"]] == ["c", "d", "e"]
    assert res["directly_protected_ids"] == len(missing) + 1
    assert res["conflicting_group_keys"] == 1 and res["eligible_count"] == 3


@pytest.mark.parametrize("axis", ["material_class", "element", "parent_id", "material_id"])
def test_category_consistency_without_explicit_partitions(tmp_path, axis):
    from chem_compute_ml.grouped_regression import grouped_regression

    fit = by_class()
    fit.update(leave_out_by=axis, folds=None)
    fit.pop("coverage")
    for i, row in enumerate(fit["rows"]):
        row.pop("split")
        row["element"] = ("Na", "Fe")[i // 8]
    model = grouped_regression(fit)
    assert model["artifact"]["held_out_categories"] == []
    rows = [
        candidate("a") | dict(rotation_group="shared", element="Na", material_class="ox"),
        candidate("b") | dict(rotation_group="shared", element="Fe", material_class="hyd"),
        candidate("c") | dict(element="Na", material_class="hyd"),
    ]
    if axis in ("element", "material_class"):
        rows.append(candidate("bad") | {axis: None if axis == "material_class" else "na"})
    res = screen(write_pool(tmp_path, rows, model))
    assert [r["sample_id"] for r in res["top"]] == ["c"]
    assert res["conflicting_group_keys"] == 1


def test_no_axis_preserves_mixed_annotations(tmp_path, fitted):
    rows = [
        candidate("a") | dict(material_class="ox", rotation_group="shared"),
        candidate("b") | dict(material_class="hyd", rotation_group="shared", element="Cu"),
    ]
    res = screen(write_pool(tmp_path, rows, fitted))
    assert res["eligible_count"] == 2 and res["conflicting_group_keys"] == 0


@pytest.mark.parametrize(
    ("key", "placeholder"),
    [
        ("material_class", "NaN"),
        ("material_class", "null"),
        ("material_id", "?"),
        ("parent_id", "<NA>"),
        ("rotation_group", "unknown"),
    ],
)
def test_training_group_placeholders_do_not_define_categories(key, placeholder):
    from chem_compute_ml.grouped_regression import grouped_regression

    fit = by_class()
    # Replace a whole class so neither fold count nor split leakage masks the issue.
    for row in fit["rows"][12:]:
        row[key] = placeholder
    with pytest.raises(ValueError, match="require"):
        grouped_regression(fit)


@pytest.mark.parametrize(
    "change",
    [
        dict(held_out_categories=["carbide", "null"]),
        dict(held_out_categories=["carbide", " metal"]),
        dict(held_out_categories=["metal", "metal"]),
        dict(held_out_categories=["metal"]),
        dict(leave_out_by="element", held_out_categories=["Fe", "na"]),
        dict(leave_out_by="parent_id", held_out_categories=["pref9", "absent"]),
    ],
)
def test_invalid_legacy_holdout_metadata_never_scores(tmp_path, class_model, change):
    from chem_compute_ml.matrix_regression import digest

    artifact = class_model["artifact"] | change
    raw = write_pool(
        tmp_path,
        [candidate("ok") | dict(material_class="ox")],
        dict(artifact=artifact, artifact_sha256=digest(artifact)),
    )
    with pytest.raises(ValueError, match="holdout_categories"):
        screen(raw)
    assert not list(Path(raw["checkpoint_dir"]).iterdir())


def test_recheck_model_versions_and_binding_before_cached_page(tmp_path, class_model):
    from chem_compute_ml.grouped_regression import grouped_regression
    from chem_compute_ml.matrix_regression import digest

    rows = [candidate(f"x{i}") | dict(material_class="ox") for i in range(1001)]
    raw = write_pool(tmp_path, rows, class_model)
    res = screen(raw, batch_size=257)
    original = raw["models"][0]
    model_path = Path(original["path"])
    data = model_path.read_bytes()
    changed = grouped_regression(dict(by_class(), seed=10))
    for altered, reason in [
        (class_model["artifact"] | dict(versions={}), "dependency_version_mismatch"),
        (changed["artifact"], "stream_checkpoint_binding_mismatch"),
    ]:
        model_path.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match=reason):
            screen(raw, models=[dict(original, expected_sha256=digest(altered))], rank_offset=3)
    model_path.write_bytes(data)
    replay = screen(raw)
    assert replay["ranking_file_sha256"] == res["ranking_file_sha256"]
    assert replay["reused_rows"] == len(rows)


def test_legacy_rank_ignored_but_legacy_scores_reusable(tmp_path, class_model):
    rows = [candidate(f"a{i:04d}") | dict(material_class="ox") for i in range(1002)]
    rows[-1].update(material_class="hyd", rotation_group=rows[0]["rotation_group"])
    raw = write_pool(tmp_path, rows, class_model)
    folder = Path(raw["checkpoint_dir"])
    assert screen(raw, batch_size=128, max_batches=2)["processed_rows"] == 256
    old = [
        folder / name
        for name in (
            "order-v1-maximize-explore.meta",
            "order-v1-maximize-explore-0.bin",
            "ranking-maximize-explore-0-3.json",
            "order-v2-maximize-explore.meta",
            "order-v2-maximize-explore-0.bin",
            "ranking-v2-maximize-explore-0-3.json",
        )
    ]
    for f in old:
        f.write_bytes(b"obsolete")
    res = screen(raw, batch_size=59)
    assert res["reused_rows"] == 256 and res["eligible_count"] == 1000
    assert res["top"][0]["sample_id"] == "a0001"
    assert res["eligibility_policy"] == "group_consistency_v3"
    assert all(f.read_bytes() == b"obsolete" for f in old)
    replay = screen(raw, rank_offset=3)
    assert replay["top"][0]["sample_id"] == "a0004" and replay["new_batches"] == 0
    next(folder.glob("order-v3-*.meta")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="stream_index_invalid"):
        screen(raw)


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



def test_structure_keys_link_stream_holdouts_without_becoming_unique_task_ids(tmp_path):
    from chem_compute_ml.grouped_regression import grouped_regression

    request = training()
    for i, row in enumerate(request["rows"]):
        row["structure_sha256"] = hashlib.sha256(f"geometry-{i}".encode()).hexdigest()
    model = grouped_regression(request)
    rows = [
        dict(candidate("alias"), structure_sha256=request["rows"][14]["structure_sha256"]),
        dict(candidate("A"), structure_sha256="a"*64),
        dict(candidate("linked"), parent_id="palias", structure_sha256="b"*64),
        dict(candidate("B"), structure_sha256="a"*64),
        dict(candidate("bridge"), structure_sha256="b"*64),
        candidate("no-key"),
    ]
    raw = write_pool(tmp_path, rows, model)
    assert not screen(raw, max_batches=1)["complete"]
    result = screen(raw, batch_size=1)
    assert result["target"]["unit"] == "GPa"
    assert result["reused_rows"] == 2 and result["directly_protected_ids"] == 1
    assert result["excluded_component_ids"] == 3 and not result["ambiguous_task_or_source_keys"]
    assert [(r["sample_id"], r.get("structure_sha256")) for r in result["top"]] == [
        ("A", "a"*64), ("B", "a"*64), ("no-key", None),
    ]
    assert not result["independent_validation"]


def test_review_pinned_page_with_off_page_family_bridge(tmp_path, fitted):
    rows = [candidate(key, 6) for key in "abcd"]
    bridge = candidate("outside", 0)
    bridge.update(parent_id="pa", rotation_group="rb")
    raw = write_pool(tmp_path, [*rows, bridge], fitted)
    ranked = screen(raw)
    assert [point["sample_id"] for point in ranked["top"]] == list("abc")
    pin = dict(expected_ranking_file_sha256=ranked["ranking_file_sha256"], budget=2)
    review = screen(raw, follow_up=pin, batch_size=1)
    assert review["ranking_file_sha256"] == pin["expected_ranking_file_sha256"]
    assert review["new_batches"] == 0
    assert review["follow_up"]["review_sample_ids"] == ["a", "c"]
    assert review["follow_up"]["selected"][1]["source_sha256"] == rows[2]["source_sha256"]
    excluded = screen(raw, follow_up=dict(pin, exclude_sample_ids=["outside"]))
    assert excluded["follow_up"]["review_sample_ids"] == ["c"]
    assert screen(raw, follow_up=dict(pin, budget=0))["follow_up"]["status"] == "budget_exhausted"
    with pytest.raises(ValueError, match="pinned_ranking"):
        screen(raw, top_k=4, follow_up=pin)
    with pytest.raises(ValueError, match="unknown_exclusion"):
        screen(raw, follow_up=dict(pin, exclude_sample_ids=["absent"]))


def test_review_next_call_replays_pinned_plan_and_skips_empty_family_page(tmp_path, fitted, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_core.execution_mode import execution_mode_scope
    from servers.ml_data import ml_data_stream_candidates

    # The last page connects the first two. The second page adds no new family.
    rows = [candidate(key) for key in "abcd"]
    rows.append(candidate("z") | dict(parent_id="pa", rotation_group="rb"))
    raw = write_pool(tmp_path, rows, fitted) | dict(top_k=1)
    args = dict(project_root=str(tmp_path), request=raw)
    run = ml_data_stream_candidates
    with execution_mode_scope("reproducible"):
        first = run(args)
        raw["follow_up"] = dict(budget=2, expected_ranking_file_sha256=first["ranking_file_sha256"])
        review = run(args)
        assert review["follow_up"]["review_sample_ids"] == ["a"]
        call = review["next_call"]
        assert call["execution_mode"] == "reproducible"
        for change in ("budget", "rank_offset", "exclude_sample_ids"):
            edited = json.loads(json.dumps(call["arguments"]))
            previous = edited["request"]["resume_review"]["previous"]
            if change == "rank_offset":
                edited["request"]["rank_offset"] += 1
            elif change == "budget":
                previous["budget"] += 1
            else:
                previous["exclude_sample_ids"] = ["d"]
            assert run(edited)["blockers"] == ["stream_review_cursor_mismatch"]
        second = run(call["arguments"])
        assert second["new_batches"] == 0
        assert second["follow_up"]["status"] == "no_eligible_family"
        assert second["follow_up"]["budget"] == 1
        assert second["follow_up"]["exclude_sample_ids"] == ["a"]
        assert run(call["arguments"])["next_call"] == second["next_call"]
        third = run(second["next_call"]["arguments"])
        assert third["follow_up"]["review_sample_ids"] == ["c"]
        assert "next_call" not in third and third["next_rank_offset"] is not None


def test_preview_only_pinned_selected_poscars_across_pages(tmp_path, fitted, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_core.execution_mode import execution_mode_scope
    from servers.ml_data import ml_data_stream_candidates as run

    rows = [candidate("z")]
    for key, scale in [("b", 4), ("a", 3)]:
        path = tmp_path / f"{key}.poscar"
        path.write_text(f"Fe\n{scale}\n1 0 0\n0 1 0\n0 0 1\nFe\n1\nDirect\n0 0 0\n")
        rows.append(candidate(key) | dict(
            poscar_path=path.name, structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ))
    args = dict(project_root=str(tmp_path), request=write_pool(tmp_path, rows, fitted) | dict(top_k=1))
    with execution_mode_scope("assist"):
        first = run(args)
        args["request"]["follow_up"] = dict(budget=3, expected_ranking_file_sha256=first["ranking_file_sha256"])
        plan = run(args)["follow_up"]
        options = dict(
            task_family="static", periodic_boundary_flags=[True]*3, kpoints=[4]*3,
            workdir=str(tmp_path), expected_plan_sha256=plan["plan_sha256"],
        )
        checked = run(dict(args, selection_structures=options))
        batch = checked["selection_structures"]
        assert set(batch["items"]) == {"a"} and not batch["submission_requested"]
        item = batch["items"]["a"]
        assert item["selection"]["line"] == 3
        preview = item["preview_call"]["arguments"]
        assert not preview["write"] and preview["expected_structure_sha256"] == rows[2]["structure_sha256"]
        assert not Path(preview["workdir"]).exists()
        second = checked["next_call"]["arguments"]
        assert "selection_structures" not in second
        assert run(dict(second, selection_structures=options))["blockers"] == ["selected_structure_plan_mismatch"]
        options["expected_plan_sha256"] = run(second)["follow_up"]["plan_sha256"]
        (tmp_path / "b.poscar").write_bytes((tmp_path / "a.poscar").read_bytes())
        swapped = run(dict(second, selection_structures=options))
        assert swapped["selection_structures"]["blocked"] == {"b": "structure_digest_mismatch"}
        assert not swapped["selection_structures"]["items"]
        third = swapped["next_call"]["arguments"]
        options["expected_plan_sha256"] = run(third)["follow_up"]["plan_sha256"]
        missing = run(dict(third, selection_structures=options))["selection_structures"]
        assert not missing["items"] and "z" in missing["blocked"]


def test_stream_static_review_keeps_only_matching_single_points(tmp_path, fitted, monkeypatch):
    pytest.importorskip("pymatgen.io.vasp.inputs")
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools/mcp"))
    monkeypatch.syspath_prepend(str(root / "packages/chem_compute_core/tests"))
    from chem_compute_core.execution_mode import execution_mode_scope
    from servers.ml_data import ml_data_stream_candidates as run
    from test_electronic_adsorption import xml

    rows, refs = [], {}
    for key, scale in [("b", 3), ("a", 4)]:
        path = tmp_path / f"{key}.poscar"
        path.write_text(f"Fe\n{scale}\n1 0 0\n0 1 0\n0 0 1\nFe\n1\nDirect\n0 0 0\n")
        rows.append(candidate(key) | dict(
            poscar_path=path.name, structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ))
        result = tmp_path / f"{key}.xml"
        text = xml(["Fe"], -scale, 1)
        for vector in ("4 0 0", "0 4 0", "0 0 4"):
            text = text.replace(vector, vector.replace("4", str(scale)))
        result.write_text(text)
        refs[key] = dict(task_id="t"+key, path=result.name, source_sha256=hashlib.sha256(result.read_bytes()).hexdigest())

    args = dict(project_root=str(tmp_path), request=write_pool(tmp_path, rows, fitted))
    with execution_mode_scope("assist"):
        first = run(args)
        args["request"]["follow_up"] = dict(budget=2, expected_ranking_file_sha256=first["ranking_file_sha256"])
        plan = run(args)["follow_up"]
        args["selection_structures"] = dict(
            task_family="static", periodic_boundary_flags=[True]*3, kpoints=[1]*3,
            workdir=str(tmp_path), expected_plan_sha256=plan["plan_sha256"],
            static_results=dict(evidence_kind="synthetic", samples=refs),
        )
        pair = run(args)["static_observations"]
        assert not pair["training_performed"] and pair["review_only"]
        assert {k: v["total_ev"] for k, v in pair["observations"].items()} == {"a": -4, "b": -3}
        # A separate, same-context synthetic fit takes XML labels directly.
        # No caller-provided numbers or observation IDs enter this review.
        from chem_compute_ml.grouped_regression import grouped_regression

        request = training()
        request["target"] = pair["target"]
        for row in request["rows"]:
            row.update(reference=pair["target"]["source"], settings_hash=pair["observations"]["a"]["settings_hash"])
            row["label"] = -4 + .01 * row["values"][0]
        fit = grouped_regression(request)
        path = tmp_path / "fit.json"
        path.write_text(json.dumps(fit))
        folder = tmp_path / "xml"
        folder.mkdir()
        raw = write_pool(folder, rows, fit) | dict(prediction_window=dict(minimum=-5, maximum=-3.5))
        page = screen(raw)
        raw["follow_up"] = dict(budget=2, expected_ranking_file_sha256=page["ranking_file_sha256"])
        pin = screen(raw)["follow_up"]["plan_sha256"]
        audit = dict(
            training=dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
            target=page["target"], label_context=page["label_context"], evidence_kind="synthetic",
            expected_plan_sha256=pin, observations="static_results",
        )
        check = dict(args, request=raw, window_audit=audit,
                     selection_structures=dict(args["selection_structures"], expected_plan_sha256=pin))
        answer = run(check)
        assert "window_audit" in answer, answer.get("blockers")
        report = answer["window_audit"]
        assert report["selected_hits"] == ["a"] and report["selected_misses"] == ["b"]
        assert report["observations"][0]["artifact_sha256"] == refs["a"]["source_sha256"]
        changed = dict(check, window_audit=dict(audit, evidence_kind="replay"))
        assert run(changed)["blockers"] == ["window_audit_requires_matching_static_results"]
        result = tmp_path / refs["a"]["path"]
        result.write_text(result.read_text().replace('name="NSW">0', 'name="NSW">1'))
        stale = run(check)["window_audit"]
        assert stale["static_blocked"] == {"a": "static_xml_digest_mismatch"}
        assert stale["selected_pending"] == ["a"] and stale["selected_misses"] == ["b"]
        refs["a"]["source_sha256"] = hashlib.sha256(result.read_bytes()).hexdigest()
        partial = run(args)["static_observations"]
        assert partial["blocked"] == {"a": "single_static_step_required"}
        assert list(partial["observations"]) == ["b"]
        refs["a"] = dict(refs["b"], task_id="ta")
        assert run(args)["static_observations"]["blocked"] == {"a": "energy_step_geometry_mismatch"}


def test_prediction_window_filters_after_isolation_and_before_family_review(tmp_path, fitted):
    rows = [candidate(k, 5) for k in "abc"]
    # Both bridges lie outside the requested interval. They must still link
    # a to b and quarantine the hidden relative of a known test row.
    rows.extend([
        candidate("bridge", 0) | dict(parent_id="pa", rotation_group="rb"),
        candidate("known", 0) | dict(task_id="tref15", parent_id="linked"),
        candidate("alias", 5) | dict(parent_id="linked"),
    ])
    raw = write_pool(tmp_path, rows + [candidate("z", 7)] * 1000, fitted)
    whole = screen(raw, batch_size=87)
    assert [p["sample_id"] for p in whole["top"]] == ["z", "a", "b"]
    value = whole["top"][1]["prediction"]
    window = dict(minimum=value, maximum=value)
    filtered = screen(raw, prediction_window=window)
    assert filtered["new_batches"] == 0 and filtered["reused_rows"] == 1006
    assert [p["sample_id"] for p in filtered["top"]] == ["a", "b", "c"]
    assert filtered["prediction_window_excluded_ids"] == 2
    assert filtered["excluded_component_ids"] == 2
    pin = dict(expected_ranking_file_sha256=filtered["ranking_file_sha256"], budget=2)
    review = screen(raw, prediction_window=window, follow_up=pin)
    assert review["follow_up"]["review_sample_ids"] == ["a", "c"]
    with pytest.raises(ValueError, match="pinned_ranking"):
        screen(raw, follow_up=pin)
    with pytest.raises(ValueError, match="minimum_exceeds_maximum"):
        screen(raw, prediction_window=dict(minimum=value, maximum=value-1))
    empty = screen(raw, prediction_window=dict(minimum=-20, maximum=-10))
    assert not empty["top"] and not empty["new_batches"]
    assert screen(raw)["ranking_file_sha256"] == whole["ranking_file_sha256"]


def test_window_audit_distinguishes_selection_and_threshold_misses(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_core.execution_mode import execution_mode_scope
    from chem_compute_ml.grouped_regression import grouped_regression
    from servers.ml_data import ml_data_stream_candidates as run

    request = training()
    for row in request["rows"]:
        row.update(reference="bulk", settings_hash="toy")
    fit = grouped_regression(request)
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(fit))
    rows = [candidate("a", 5), candidate("b", 5), candidate("c", 0), candidate("d", 7)]
    raw = write_pool(tmp_path, rows, fit) | dict(top_k=10)
    pool = {r["sample_id"]: r for r in screen(raw)["top"]}
    value = pool["a"]["prediction"]
    raw["prediction_window"] = dict(minimum=value, maximum=value)
    page = screen(raw)
    raw["follow_up"] = dict(expected_ranking_file_sha256=page["ranking_file_sha256"], budget=1)
    plan = screen(raw)["follow_up"]
    assert plan["review_sample_ids"] == ["a"]
    labels = [
        dict(sample_id=k, row_sha256=pool[k]["row_sha256"], label=value if k != "d" else 0,
             artifact_sha256="a"*64, observation_id=k) for k in "abcd"
    ]
    audit = dict(
        target=page["target"], label_context=page["label_context"], evidence_kind="synthetic",
        training=dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        expected_plan_sha256=plan["plan_sha256"], observations=labels[:1],
    )
    args = dict(project_root=str(tmp_path), request=raw, window_audit=audit)
    with execution_mode_scope("assist"):
        first = run(args)["window_audit"]
        assert first["observed_selected_hit_rate"] == 1
        assert first["window_recall"] is first["selection_recall"] is None
        audit["observations"] = labels[::-1]
        complete = run(args)["window_audit"]
        assert complete["observed_hits_not_selected_in_window"] == ["b"]
        assert complete["observed_hits_outside_window"] == ["c"]
        assert complete["window_recall"] == 2/3 and complete["selection_recall"] == 1/3
        assert not complete["budget_guidance"]["automatic_budget_granted"]
        labels[1]["row_sha256"] = labels[0]["row_sha256"]
        assert run(args)["blockers"] == ["window_audit_candidate_mismatch:b"]


def test_window_nearest_alternative_uses_train_only_and_same_family_budget(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_core.execution_mode import execution_mode_scope
    from chem_compute_ml.grouped_regression import grouped_regression
    from servers.ml_data import ml_data_stream_candidates as run

    request = training() | dict(compare_baselines=True)
    for row in request["rows"]:
        row.update(reference="bulk", settings_hash="toy", label=22 + abs(row["values"][0] - 3))
    fit = grouped_regression(request)
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(fit))
    rows = [candidate("a", 12), candidate("b", 12), candidate("c", 5), candidate("d", 7),
            candidate("bridge") | dict(parent_id="pa", material_id="mb")]
    raw = write_pool(tmp_path, rows, fit) | dict(top_k=10, prediction_window=dict(minimum=23, maximum=30))
    page = screen(raw)
    raw["follow_up"] = dict(expected_ranking_file_sha256=page["ranking_file_sha256"], budget=2,
                            exclude_sample_ids=["d"])
    plan = screen(raw)["follow_up"]
    audit = dict(
        target=page["target"], label_context=page["label_context"], evidence_kind="synthetic",
        training=dict(receipt_path=str(path), expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        expected_plan_sha256=plan["plan_sha256"], observations=[], compare_nearest=True,
    )
    with execution_mode_scope("assist"):
        reply = run(dict(project_root=str(tmp_path), request=raw, window_audit=audit))
    assert reply["follow_up"] == plan
    review = reply["window_audit"]["nearest_review"]
    # a/b both exactly match a held feature, but only train IDs may compete.
    assert review["review_sample_ids"] == ["a", "c"]
    assert review["comparison"]["a"]["nearest_sample_id"] == "ref7"
    assert review["comparison"]["a"]["nearest_prediction"] == 26
    assert review["comparison"]["c"]["nearest_sample_id"] == "ref5"


def test_static_page_holds_rewrapped_geometry_without_reassigning_budget(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.ml_selection_handoff import StreamSelection, stream_selected_structures

    selected = []
    for key, x in (("first", 0), ("renamed", 1), ("other", 0.25)):
        path = tmp_path / f"{key}.poscar"
        path.write_text(f"{key}\n4\n1 0 0\n0 1 0\n0 0 1\nFe O\n1 1\nDirect\n0 0 0\n{x} .5 .5\n")
        selected.append(dict(sample_id=key, poscar_path=path.name, structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    page = dict(pool_sha256="a"*64, model_sha256="b"*64, follow_up=dict(
        plan_sha256="c"*64, status="review_only", selected=selected,
    ))
    options = StreamSelection(workdir=str(tmp_path), expected_plan_sha256="c"*64, task_family="static",
                              periodic_boundary_flags=[True]*3, kpoints=[2]*3)
    preview = stream_selected_structures(tmp_path, page, options)
    assert list(preview["items"]) == ["first", "other"]
    assert preview["blocked"] == {"renamed": "duplicate_static_geometry_review:first"}
    assert len(page["follow_up"]["selected"]) == 3 and not preview["submission_requested"]

    # Previous page only contributes previously excluded structures. Never
    # trust an unpinned geometry, reassign a slot or copy its energy.
    prior = tmp_path / "preview.json"
    prior.write_text(json.dumps(dict(selection_structures=preview)))
    next_options = StreamSelection.model_validate(dict(
        options.model_dump(exclude_unset=True), previous_selection=dict(
            receipt_path=str(prior), expected_file_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),
        ),
    ))
    page["follow_up"].update(selected=[selected[1]], exclude_sample_ids=["first", "other"])
    replay = stream_selected_structures(tmp_path, page, next_options)
    assert not replay["items"] and replay["blocked"] == {"renamed": "duplicate_static_geometry_review:first"}
    assert replay["previous_handoff_sha256"] == preview["handoff_sha256"]
    changed = next_options.model_copy(update={"kpoints": [4]*3})
    with pytest.raises(ValueError, match="previous_selection_geometry_or_settings_changed"):
        stream_selected_structures(tmp_path, page, changed)
    page["follow_up"]["exclude_sample_ids"] = []
    with pytest.raises(ValueError, match="previous_selection_requires_excluded_static_page"):
        stream_selected_structures(tmp_path, page, next_options)
