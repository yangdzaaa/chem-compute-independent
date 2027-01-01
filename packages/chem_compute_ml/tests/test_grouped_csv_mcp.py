"""Project-local grouped descriptors, without manual numeric row transcription."""

import csv
import io
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save
from packages.chem_compute_ml.tests.test_portable_reopen_mcp import _server


def _table(path: Path) -> tuple[JsonDict, list[JsonDict]]:
    rows = []
    for i in range(32):
        x = i / 10 if i != 1 else 0.
        rows.append(dict(
            sample_id=f"m{i}", material_id=f"surface{i//2}", parent_id=f"cat{i//4}",
            source_sha256=sha256(str(i).encode()).hexdigest(), rotation_group=f"rot{i//2}",
            width=x, strain=x*x, width_unit="eV", strain_unit="1", status="ok",
            activity=3*x+.25, activity_unit="eV", transfer=1-x, transfer_unit="e",
        ))
    request = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-csv",
    )["request"]
    request["rows"]["csv_path"] = str(path)
    _write(request, rows)
    return request, rows


def _write(request: JsonDict, rows: list[JsonDict]) -> None:
    path = Path(request["rows"]["csv_path"])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    request["rows"]["expected_file_sha256"] = sha256(path.read_bytes()).hexdigest()


def test_descriptor_csv_to_grouped_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "activity.csv"
    query, rows = _table(path)
    inline = dict(query, rows=[
        dict(
            {key: row[key] for key in ("sample_id", "material_id", "parent_id", "source_sha256", "rotation_group")},
            values=[row["width"], row["strain"]], label=row["activity"],
        ) for row in rows
    ])
    assert len(json.dumps(query)) < len(json.dumps(inline)) // 4
    with _server(tmp_path) as ml:
        result = ml(query)
        assert "receipt" in result, str(result)[:500]
        fit = result["receipt"]
        audit = fit["table_audit"]
        assert audit["repeated_feature_label_pairs"] == 1
        assert audit["checked_unit_columns"] == ["activity_unit", "strain_unit", "transfer_unit", "width_unit"]
        assert audit["file_sha256"] == query["rows"]["expected_file_sha256"]
        assert fit["predictions"] == ml(inline)["receipt"]["predictions"]
        explain = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-explanation",
        )["request"]
        explain.update(
            regression=query, regression_receipt=fit, expected_regression_receipt_sha256=digest(fit),
            permutation_repeats=2,
        )
        checked = ml(explain)
        assert checked["training_executed"], str(checked.get("message"))
        assert checked["receipt"]["scope_evidence"]["reference_prediction_rows_checked"] == 32

        # Process-local library replay: ordinary group permutations and scores
        # need neither elemental strata nor the optional chemistry library.
        from chem_compute_ml.feature_explanation import explain_grouped_regression

        with monkeypatch.context() as isolated:
            isolated.setitem(sys.modules, "ase.data", None)
            numeric = explain_grouped_regression(dict(explain, regression=fit["request"]))
        assert numeric["scope_evidence"]["reference_prediction_status"] == "matched"
        assert numeric["metrics"]["unknown_element_rows"] == 32
        assert numeric["metrics"]["model"] == checked["receipt"]["metrics"]["model"]

        other = dict(query, target=query["rows"]["other_targets"][0],
                     rows=dict(query["rows"], other_targets=[query["target"]]))
        second = ml(other)["receipt"]
        assert second["request"]["target"]["unit"] == "e"
        assert [p["fold"] for p in second["predictions"]] == [p["fold"] for p in fit["predictions"]]
        for parent in {row["parent_id"] for row in rows}:
            assert len({p["fold"] for p, row in zip(fit["predictions"], rows, strict=True)
                        if row["parent_id"] == parent}) == 1
        parity = dict(_save(tmp_path / "model.json", result), operation="grouped_parity_v1",
                      scope="out_of_fold", export_format="csv")
        assert "training_median" in ml(parity)["receipt"]["export"]["content"]
        table = dict(csv_path=str(path), expected_file_sha256=query["rows"]["expected_file_sha256"])
        verify = dict(parity, linear_feature="width", source_table=table, evaluation_weights={"m0": 7.})
        linear = ml(verify)
        assert linear["training_executed"] and not linear["independent_validation"]
        report = linear["receipt"]
        assert not report["refitted"] and report["baseline_fit_executed"]
        assert all(report["overall"][method]["rows"] == len(rows)
                   for method in ("model", "training_median", "linear"))
        assert report["overall"]["linear"]["group_mae"] == pytest.approx(0.)
        assert report["transfer"]["element_rows"] == dict(seen=0, unseen=0, unknown=32)
        assert report["transfer"]["overlapping_parent_rows"] == 0
        assert all(item["training_element_status"] == "unknown" for item in report["transfer"]["strata"])
        assert report["linear_reference"]["model_minus_linear_group_mae"] > 0
        for line in report["linear_reference"]["fits"]:
            assert line["slope"] == pytest.approx(3.)
            assert line["intercept"] == pytest.approx(.25)
        diagnostics = report["parent_diagnostics"]
        assert report["csv_checked"] and diagnostics["parents"] == 8
        worst = diagnostics["worst_sample"]
        assert abs(worst["prediction_minus_label"]) == max(
            abs(p["prediction"] - p["label"]) for p in fit["predictions"]
        )
        records = list(csv.DictReader(io.StringIO(report["export"]["content"])))
        assert len(records) == 32
        for record in records:
            i = int(record["request_index"])
            assert record["sample_id"] == rows[i]["sample_id"]
            assert int(record["csv_record_number"]) == i+2 and record["source_sha256"] == rows[i]["source_sha256"]
        family = [r for r in records if r["parent_id"] == "cat0"]
        losses = sorted(abs(float(r["prediction_minus_label"])) for r in family)
        weighted = [abs(float(r["prediction_minus_label"])) * float(r["weight"]) for r in family]
        assert sum(r["parent_worst_sample"] == "True" for r in family) == 1
        assert float(family[0]["parent_mae"]) == pytest.approx(sum(weighted) / 10)
        assert float(family[0]["parent_linear_mae"]) == pytest.approx(0.)
        assert float(family[0]["parent_p90_absolute_error"]) == pytest.approx(.3*losses[2] + .7*losses[3])
        plot = ml(dict(verify, export_format="svg"))["receipt"]
        assert plot["points_sha256"] == report["points_sha256"]
        assert f'CSV record: {worst["csv_record_number"]}' in plot["export"]["content"]
        assert "linear_reference_unknown_feature" in ml(dict(parity, linear_feature="transfer"))["message"]
        path.write_bytes(path.read_bytes()+b"\n")
        assert "grouped_csv_digest_mismatch" in ml(verify)["message"]
        stale = dict(table, expected_file_sha256=sha256(path.read_bytes()).hexdigest())
        assert "parity_source_table_mismatch" in ml(dict(verify, source_table=stale))["message"]
        assert "grouped_csv_digest_mismatch" in ml(query)["message"]
        for changes, code in (
            (dict(width=""), "grouped_csv_missing_or_invalid_number"),
            (dict(status="failed"), "grouped_csv_ineligible"),
            (dict(transfer_unit="eV"), "grouped_csv_unit_mismatch"),
            (dict(source_sha256=rows[0]["source_sha256"].upper()), "duplicate_source"),
            (dict(sample_id="m0"), "duplicate_sample"),
        ):
            _write(query, [*rows[:-1], dict(rows[-1], **changes)])
            refused = ml(query)
            assert code in refused["message"] and not refused["training_executed"]

        # Only one group has a nonzero strain. Keeping all held rows requires an
        # intercept-only comparator in the fold which holds this group out.
        for i, row in enumerate(rows):
            row["strain"] = float(i < 4)
        rows[0]["parent_id"] = "satellite"  # still connected through material and rotation
        _write(query, rows)
        parity.update(_save(tmp_path / "constant.json", ml(query)), linear_feature="strain")
        flat = ml(parity)["receipt"]
        line, = [line for line in flat["linear_reference"]["fits"] if line["constant_feature"]]
        assert flat["parent_diagnostics"]["parents"] == 9 and flat["overall"]["model"]["groups"] == 8
        assert not flat["csv_checked"]
        observed = list(csv.DictReader(io.StringIO(flat["export"]["content"])))
        by_id = {r["sample_id"]: r for r in observed}
        train_mean = fmean(row["activity"] for row in rows
                           if int(by_id[row["sample_id"]]["fold"]) != line["fold"])
        assert len(observed) == 32 and flat["overall"]["linear"]["rows"] == 32
        assert line["slope"] == 0 and line["intercept"] == pytest.approx(train_mean)
        assert float(by_id["m0"]["linear_prediction"]) == pytest.approx(train_mean)
        assert by_id["m0"]["outside_linear_range"] == "True"
        assert "csv_record_number" not in by_id["m0"]
        assert by_id["m0"]["parent_rows"] == "1"
        assert by_id["m0"]["parent_p50_absolute_error"] == by_id["m0"]["parent_max_absolute_error"]


def test_partial_descriptor_table_keeps_candidate_rows_out_of_every_fold(tmp_path: Path) -> None:
    query, labelled = _table(tmp_path / "mixed.csv")
    query["export_model"] = True
    with _server(tmp_path) as ml:
        reference = ml(query)["receipt"]
        for row in labelled:
            row["split"] = ""
        near = dict(labelled[0], activity="", split="candidate", sample_id="001", source_sha256="a"*64)
        far = dict(near, sample_id="1E4", parent_id="new", material_id="surface-new", rotation_group="new",
                   width=50, source_sha256="b"*64)
        rows = [near, *labelled[:12], far, *labelled[12:]]
        _write(query, rows)
        assert "grouped_csv_missing_or_invalid_number" in ml(query)["message"]
        query["rows"]["include_candidates"] = True
        result = ml(query)
        assert "receipt" in result, str(result)[:500]
        fit = result["receipt"]
        assert fit["predictions"] == reference["predictions"]
        assert fit["training_bounds"] == reference["training_bounds"]
        assert len(fit["request"]["rows"]) == 32
        assert [c["sample_id"] for c in fit["candidates"]] == ["001", "1E4"]
        first, second = fit["table_audit"]["candidate_records"]
        assert first["training_family_overlap"] and first["csv_record_number"] == 2
        assert second["parent_scope"] == "unseen_parent" and second["csv_record_number"] == 15
        assert fit["candidates"][1]["outside_features"] == ["width"]
        table = {k: query["rows"][k] for k in ("csv_path", "expected_file_sha256")}
        saved = _save(tmp_path / "model.json", result)
        parity = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-parity",
        )["request"]
        parity.update(saved, source_table=table)
        plot = ml(parity)["receipt"]
        assert plot["scope"] == "out_of_fold" and plot["export"]["format"] == "svg"
        report = ml(dict(parity, export_format="csv"))
        assert plot["points_sha256"] == report["receipt"]["points_sha256"]
        assert "receipt" in report, str(report)[:500]
        records = list(csv.DictReader(io.StringIO(report["receipt"]["export"]["content"])))
        assert len(records) == 32
        for record in records:
            assert rows[int(record["csv_record_number"])-2]["sample_id"] == record["sample_id"]
        replay = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="reopen-mixed-csv",
        )["request"]
        replay.update(artifact=saved, expected_sha256=fit["artifact_sha256"], page_size=1)
        replay["candidates"].update(table)
        for offset, position in enumerate((2, 15)):
            page = ml(replay)
            assert "receipt" in page, str(page)[:500]
            assert page["prediction_executed"] is (offset == 0) and not page["training_executed"]
            prediction = page["receipt"]
            assert not prediction["reopened_training"]["refitted"]
            output = prediction["candidate_table"]["export"]
            assert sha256(output["content"].encode()).hexdigest() == output["sha256"]
            (entry,) = list(csv.DictReader(io.StringIO(output["content"])))
            assert int(entry["csv_record_number"]) == position
            assert entry["sample_id"] == "id:" + rows[position-2]["sample_id"]
            assert entry["unit"] == "unit:eV" and "label" not in entry
            assert float(entry["prediction"]) == pytest.approx(fit["candidates"][offset]["prediction"])
            assert entry["training_family_overlap"] == ("false" if offset else "true")
            assert entry["descriptor_support"] == prediction["domain"][0]["status"]
            replay.update(page_offset=1, expected_pool_sha256=prediction["page"]["pool_sha256"])
        assert "feature_or_target_mismatch" in ml(dict(replay, features=query["features"][::-1]))["message"]
        compact = ml(dict(replay, compact=True))["receipt"]
        assert compact["candidate_table"]["export"] == dict(output, rows=1)
        assert "records" not in compact["candidate_table"] and "domain" not in compact and "predictions" not in compact
        assert compact["page"] == prediction["page"] and compact["count"] == 2
        assert "source_table_mismatch" in ml(dict(
            replay, candidates=dict(replay["candidates"], expected_file_sha256="f"*64),
        ))["message"]
        for change, code in (
            (dict(activity=0), "labelled_candidate"),
            (dict(width=""), "missing_or_invalid_number"),
            (dict(split=""), "missing_or_invalid_number"),
            (dict(parent_id=labelled[-1]["parent_id"]), "candidate_bridges"),
            (dict(source_sha256=labelled[-1]["source_sha256"]), "repeated_identity"),
            (dict(width_unit="meV"), "unit_mismatch"),
            (dict(status="failed"), "ineligible"),
        ):
            _write(query, [dict(near, **change), *rows[1:]])
            assert code in ml(query)["message"]

        for row in rows:
            row.update(element="Cu", species="H")
        for i, row in enumerate(labelled):
            row["split"] = "train" if i < 16 else "calibration" if i < 24 else "test"
        query["coverage"] = 0.8
        _write(query, rows)
        explicit = ml(query)
        assert "receipt" in explicit, str(explicit)[:500]
        trained = explicit["receipt"]
        assert len(trained["predictions"]) == 16
        assert trained["training_bounds"][1][0] == 1.5
        table.update(expected_file_sha256=query["rows"]["expected_file_sha256"])
        holdout = ml(dict(parity, **_save(tmp_path/"holdout.json", explicit), scope="independent_test", export_format="csv"))
        assert "receipt" in holdout, str(holdout)[:500]
        records = list(csv.DictReader(io.StringIO(holdout["receipt"]["export"]["content"])))
        assert len(records) == 8
        assert all(rows[int(r["csv_record_number"])-2]["split"] == "test" for r in records)
        for row in labelled[24:]:
            row["activity"] += 1000
        _write(query, rows)
        assert ml(query)["receipt"]["candidates"] == trained["candidates"]


def test_mixed_replay_checks_declared_structure_before_intervals(tmp_path: Path) -> None:
    query, rows = _table(tmp_path / "identity.csv")
    query.update(export_model=True, coverage=.75)
    query["rows"]["include_candidates"] = True
    for i, row in enumerate(rows):
        row.update(
            element="Fe", species="O", settings_hash="pbe", reference="clean+O",
            split="train" if i < 16 else "calibration" if i < 28 else "test",
            structure_sha256=sha256(f"structure-{i}".encode()).hexdigest(),
        )
    for key, structure in (("001", rows[0]["structure_sha256"]), ("002", "b"*64)):
        rows.append(dict(
            rows[0], sample_id=key, source_sha256=sha256(key.encode()).hexdigest(), split="candidate",
            activity="", material_id="material-" + key, parent_id="parent-" + key, rotation_group="rot-" + key,
            structure_sha256=structure,
        ))
    _write(query, rows)
    with _server(tmp_path) as ml:
        stored = ml(query)
        assert "receipt" in stored, str(stored.get("message"))
        replay = skill_example(
            "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="reopen-mixed-csv", reference="workflows.md",
        )["request"]
        replay.update(
            artifact=_save(tmp_path / "mixed.json", stored), expected_sha256=stored["receipt"]["artifact_sha256"],
            interval_policy="supported_only", interval_contexts={
                key: dict(element="Fe", species="O", settings_hash="pbe", reference="clean+O") for key in ("001", "002")
            },
        )
        replay["candidates"].update(
            csv_path=query["rows"]["csv_path"], expected_file_sha256=query["rows"]["expected_file_sha256"],
            review_sample_ids=["001"],
        )
        result = ml(replay)
        assert "receipt" in result, str(result.get("message"))
        report = result["receipt"]
        known, fresh = report["predictions"]
        assert "lower" in fresh, fresh
        assert "known_structure" in known["interval_evidence"]["reasons"] and "lower" not in known, known
        audit = report["candidate_table"]
        assert audit["records"][0]["structure_sha256"] == rows[0]["structure_sha256"]
        assert audit["review"][0]["structure"] is None and audit["review_features"] == query["features"]


def test_nitride_blind_transfer_reuses_pinned_chemistry_without_overwriting_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same bond length, three cases: unseen metal, independent Ti, another
    # source for an existing geometry. None of the three is a measured label.
    def key(text: str) -> str:
        return sha256(text.encode()).hexdigest()

    rows: list[JsonDict] = []
    for i in range(15):
        sample = f"nitride-{i}"
        x = 1.8 + .03 * (i % 8)
        rows.append(dict(
            sample_id=sample, material_id=sample, parent_id="p" + sample, rotation_group="r" + sample,
            split="train" if i < 8 else "calibration" if i < 12 else "test",
            task_id="t" + sample, source_sha256=key("src" + sample), structure_sha256=key("geo" + sample),
            element=("Ti" if i % 2 == 0 else "Zr") if i < 12 else "Nb", species="N",
            reference="vacuum", settings_hash="nitride-PBE", bond=x, bond_unit="angstrom",
            work=4.5 + (x - 1.8) * 3 + (0 if i < 12 else 1.2), work_unit="eV",
        ))
    for name, metal in (("blind", "Nb"), ("fresh", "Ti"), ("alias", "Ti")):
        rows.append(dict(
            rows[2], sample_id=name, task_id=name, element=metal, material_id=name, parent_id="p" + name,
            rotation_group="r" + name, source_sha256=key("src" + name), split="candidate", work="",
            structure_sha256=rows[2]["structure_sha256"] if name == "alias" else key(name),
        ))
    settings: JsonDict = dict(
        operation="grouped_regression_v1", seed=11, trees=9, folds=3, coverage=.75, export_model=True,
        features=[dict(name="bond", unit="angstrom", source="geo")],
        target=dict(name="work", unit="eV", source="dft"),
        rows=dict(csv_path=str(tmp_path / "slabs.csv"), include_candidates=True),
    )
    _write(settings, rows)
    with _server(tmp_path) as ml:
        stored = ml(settings)
        saved = _save(tmp_path / "work.json", stored)
        parity = ml(dict(operation="grouped_parity_v1", scope="independent_test", export_format="csv", **saved))["receipt"]
        assert parity["transfer"]["element_rows"] == dict(seen=0, unseen=3, unknown=0)
        assert parity["transfer"]["overlapping_parent_rows"] == 0
        holdout = list(csv.DictReader(io.StringIO(parity["export"]["content"])))
        assert {r["sample_id"] for r in holdout} == {r["sample_id"] for r in rows[12:15]}
        labels = {r["sample_id"]: r["work"] for r in rows[12:15]}
        errors = [abs(float(r["prediction"]) - labels[r["sample_id"]]) for r in holdout]
        assert parity["overall"]["model"]["row_mae"] == pytest.approx(fmean(errors))
        query: JsonDict = dict(
            operation="predict_grouped_v1", artifact=saved, expected_sha256=stored["receipt"]["artifact_sha256"],
            candidates=dict(
                csv_path=settings["rows"]["csv_path"], expected_file_sha256=settings["rows"]["expected_file_sha256"],
                target=settings["target"], from_training_table=True, export_format="csv",
            ),
            interval_policy="supported_only", cache_policy="use",
        )
        result = ml(query)
        assert result["prediction_executed"] and not result["training_executed"]
        report = result["receipt"]
        assert all(d["status"] == "inside" for d in report["domain"])
        assert [d["training_element_status"] for d in report["domain"]] == ["unseen", "seen", "seen"]
        unseen, fresh, alias = report["predictions"]
        assert unseen["prediction"] == fresh["prediction"] == alias["prediction"]
        assert "lower" in fresh and "lower" not in alias and "lower" not in unseen
        assert "known_structure" in alias["interval_evidence"]["reasons"]
        assert "element_species_absent_from_train" in unseen["interval_evidence"]["reasons"]
        exported = list(csv.DictReader(io.StringIO(report["candidate_table"]["export"]["content"])))
        assert exported[0]["training_element_status"] == "unseen" and exported[0]["interval_status"] == "withheld"

        # A stale copy of the Ti context must not hide Nb transfer in an
        # otherwise supported neighborhood, nor invalidate the unrelated Ti.
        ti = {k: rows[2][k] for k in ("element", "species", "settings_hash", "reference")}
        changed = ml(dict(query, interval_contexts=dict(blind=ti, fresh=ti)))["receipt"]
        conflict, supported, _ = changed["predictions"]
        assert "lower" not in conflict and conflict["prediction"] == unseen["prediction"]
        assert conflict["interval_evidence"]["conflicting_fields"] == ["element"]
        assert "candidate_csv_context_conflict" in conflict["interval_evidence"]["reasons"]
        assert supported == fresh

        # Apply the same checks to a standalone candidate export without
        # inventing an element from the species column or the sample ID.
        external = [{k: v for k, v in r.items() if k not in ("work", "work_unit", "split")} for r in rows[-3:]]
        external.append(dict(external[1], sample_id="Ti-missing", element="", structure_sha256=key("other"),
                             source_sha256=key("source"), task_id="other"))
        pool = dict(csv_path=str(tmp_path / "new.csv"))
        _write({"rows": pool}, external)
        query.update(features=settings["features"], candidates=dict(pool, target=settings["target"]))
        other = ml(query)["receipt"]
        assert other["predictions"][:3] == report["predictions"]
        assert other["domain"][-1]["training_element_status"] == "unknown"
        assert "missing_candidate_context" in other["predictions"][-1]["interval_evidence"]["reasons"]
        external[0]["bond_unit"] = "nm"
        _write({"rows": query["candidates"]}, external)
        assert "grouped_csv_unit_mismatch" in ml(query)["message"]

    # Reuse the very same fit without the optional chemical-symbol table.
    # The numeric report and points remain available; chemistry is not verified.
    from chem_compute_ml.grouped_csv import CandidateCsv, expand_pool
    from chem_compute_ml.grouped_parity import grouped_parity
    from chem_compute_ml.grouped_regression import GroupedRegression
    from chem_compute_ml.portable_forest import predict

    monkeypatch.setitem(sys.modules, "ase.data", None)
    monkeypatch.setitem(sys.modules, "ase.formula", None)
    fit = stored["receipt"]
    numeric = grouped_parity(fit, saved["expected_file_sha256"], "independent_test", {}, None)
    assert numeric["overall"]["model"] == parity["overall"]["model"]
    assert numeric["transfer"]["element_rows"] == dict(seen=0, unseen=0, unknown=3)
    mixed = CandidateCsv.model_validate(dict(
        csv_path=settings["rows"]["csv_path"], expected_file_sha256=settings["rows"]["expected_file_sha256"],
        target=settings["target"], from_training_table=True,
    ))
    raw, audit = expand_pool(
        dict(operation="predict_grouped_v1", artifact=fit["artifact"], expected_sha256=fit["artifact_sha256"],
             interval_policy="supported_only"),
        GroupedRegression.model_validate(fit["request"]), mixed, Path(mixed.csv_path).read_bytes(), fit,
    )
    numeric = predict(raw, csv_records={r["sample_id"]: r for r in audit["records"]})
    assert all(d["training_element_status"] == "unknown" for d in numeric["domain"])
    for actual, reference in zip(numeric["predictions"], report["predictions"], strict=True):
        assert actual["prediction"] == reference["prediction"] and "lower" not in actual
        assert "candidate_element_support_unverified" in actual["interval_evidence"]["reasons"]


def test_join_project_descriptors_by_sample_not_file_order(tmp_path: Path) -> None:
    query, data = _table(tmp_path / "labels.csv")
    query.update(export_model=True, coverage=.75, features=[
        dict(name="gap_cp", source="CP2K:vacuum", unit="Ha"),
        dict(name="gap_v", source="VASP:fermi", unit="eV"),
    ])
    tables = query["rows"]["descriptor_tables"] = [
        dict(csv_path=str(tmp_path / f"{key}.csv"), source=src, columns={key: "gap"})
        for key, src in (("gap_v", "VASP:fermi"), ("gap_cp", "CP2K:vacuum"))
    ]
    for i, row in enumerate(data):
        row.update(sample_id=f"{i:03d}", element="Zn", species="O", blockers="[\n]",
                   settings_hash="same", reference="ZnO", structure_sha256=digest(["cell", i]))
        row["split"] = "test" if i >= 28 else "calibration" if i >= 16 else "train"
        for field in ("width", "strain", "width_unit", "strain_unit"):
            del row[field]
    _write(query, data)

    def descriptors(ids: list[str], unit: str, scale: float) -> list[JsonDict]:
        return [dict(sample_id=k, gap=float(k)*scale, gap_unit=unit, task_id=f"t-{k}", blockers="[\n]") for k in ids]

    ids = [row["sample_id"] for row in data]
    _write(dict(rows=tables[0]), descriptors(ids, "eV", .25))
    second = descriptors(ids[::-1], "Ha", .01)
    with _server(tmp_path) as ml:
        _write(dict(rows=tables[1]), second[:-1])
        assert "descriptor_missing_sample:CP2K:vacuum:000" in ml(query)["message"]
        _write(dict(rows=tables[1]), [*second, second[-1]])
        assert "descriptor_duplicate_sample:CP2K:vacuum:000" in ml(query)["message"]
        second = [dict(row, gap_source="CP2K:vacuum") for row in second]
        _write(dict(rows=tables[1]), [dict(second[0], gap_source="CP2K:fermi"), *second[1:]])
        assert "descriptor_source_mismatch:gap_source" in ml(query)["message"]
        _write(dict(rows=tables[1]), second)
        result = ml(query)
        assert "receipt" in result, str(result)[:500]
        fit = result["receipt"]
        assert [r["values"] for r in fit["request"]["rows"]] == [[i*.01, i*.25] for i in range(32)]
        assert fit["table_audit"]["descriptor_tables"][1]["record_numbers_in_primary_order"] == list(range(33, 1, -1))
        saved = _save(tmp_path / "model.json", result)
        table = {k: v for k, v in query["rows"].items() if k != "other_targets"}
        check = dict(operation="grouped_parity_v1", scope="independent_test", source_table=table, **saved)
        parity = ml(dict(check, export_format="csv"))["receipt"]
        assert parity["csv_checked"]
        csv_rows = list(csv.DictReader(io.StringIO(parity["export"]["content"])))
        assert [r["sample_id"] for r in csv_rows] == ids[28:]
        worst = parity["parent_diagnostics"]["worst_sample"]
        assert worst["sample_id"] == "031" and worst["csv_record_number"] == 33
        # Each blockers cell spans physical lines. All locators count
        # logical CSV records including the header, not lines.
        for record in csv_rows:
            for ref in json.loads(record["descriptor_records"]):
                source = tables[ref["table_1based"] - 1]
                assert ref["file_sha256"] == source["expected_file_sha256"]
                with Path(source["csv_path"]).open(newline="") as stream:
                    actual = list(csv.DictReader(stream))[ref["csv_record_number"] - 2]
                assert actual["sample_id"] == record["sample_id"]
        assert worst["descriptor_records"] == json.loads(csv_rows[-1]["descriptor_records"])
        svg = ml(dict(check, plot="absolute_error", export_format="svg", review=dict(limit=1)))["receipt"]
        assert svg["review"]["rows"][0]["descriptor_records"] == worst["descriptor_records"]
        assert svg["points_sha256"] == parity["points_sha256"]
        image = svg["export"]["content"]
        assert str(tmp_path) not in image + parity["export"]["content"]
        title = image.split("031 · prediction: ")[1].split("</title>")[0]
        assert "reference: 9.55 eV" in title and "gap_cp: 0.31 Ha outside [0, 0.15]" in title
        assert "descriptor 1 record: 33" in title and "descriptor 2 record: 2" in title
        unchecked = ml({k: v for k, v in check.items() if k != "source_table"})
        assert "descriptor_records" not in unchecked["receipt"]["parent_diagnostics"]["worst_sample"]
        # Group IDs need not be copied from the original, independently
        # pinned calculations into a separate response file.
        orphan = [{k: v for k, v in row.items() if k not in ("material_id", "parent_id", "rotation_group")}
                  for row in data]
        _write(query, orphan)
        assert "grouped_csv_missing_column:material_id:sample:000" in ml(query)["message"]
        surfaces = [dict(d, material_id=row["material_id"], rotation_group=row["rotation_group"])
                    for d, row in zip(descriptors(ids, "eV", .25), data, strict=True)]
        families = [dict(d, parent_id=row["parent_id"]) for d, row in zip(second, reversed(data), strict=True)]
        _write(dict(rows=tables[0]), surfaces)
        _write(dict(rows=tables[1]), [dict(d, material_id="wrong") for d in families])
        assert "descriptor_group_mismatch:CP2K:vacuum:000:material_id" in ml(query)["message"]
        _write(dict(rows=tables[1]), families)
        joined = ml(query)
        for field in ("request", "predictions", "folds", "artifact_sha256"):
            assert joined["receipt"][field] == fit[field]
        # Reopen in another directory using only the relocated files.
        saved = _save(tmp_path / "joined.json", joined)
        moved = tmp_path / "relocated"
        moved.mkdir()
        for ref in (saved, query["rows"], *tables):
            field = "csv_path" if "csv_path" in ref else "receipt_path"
            path = Path(ref[field])
            ref[field] = str(path.rename(moved / path.name))
        migrated = {k: v for k, v in query["rows"].items() if k != "other_targets"}
        recheck = ml(dict(check, **saved, source_table=migrated))
        assert not recheck["training_executed"] and recheck["receipt"]["csv_checked"]
        assert recheck["receipt"]["overall"] == parity["overall"]

        pool = dict(csv_path=str(tmp_path / "pool.csv"), target=query["target"], descriptor_tables=[
            dict(src, csv_path=str(tmp_path / f"new{i}.csv")) for i, src in enumerate(tables)
        ])
        _write(dict(rows=pool), [
            dict(sample_id=k, parent_id="new", element="Zn", species="O", settings_hash="same", reference="ZnO")
            for k in ("100", "0012")
        ])
        a, b = pool["descriptor_tables"]
        _write(dict(rows=a), descriptors(["0012", "100"], "eV", .1))
        _write(dict(rows=b), descriptors(["100", "0012"], "eV", .005))
        replay = dict(operation="predict_grouped_v1", artifact=saved, expected_sha256=fit["artifact_sha256"],
                      features=query["features"], candidates=pool, cache_policy="use", page_size=2,
                      interval_policy="supported_only")
        assert "unit_mismatch:gap_unit" in ml(replay)["message"]
        _write(dict(rows=b), descriptors(["100", "0012"], "Ha", .004))
        swapped = dict(replay, features=list(reversed(query["features"])))
        assert "candidate_csv_feature_or_target_mismatch" in ml(swapped)["message"]
        predictions = ml(replay)
        assert not predictions["training_executed"] and predictions["prediction_executed"]
        report = predictions["receipt"]
        assert [r["sample_id"] for r in report["predictions"]] == ["100", "0012"]
        assert report["domain"][0]["outside_features"] == ["gap_cp", "gap_v"]
        assert report["domain"][1]["status"] == "inside"
        assert report["candidate_table"]["descriptor_tables"][0]["record_numbers_in_primary_order"] == [3, 2]

        # Only the side table now discloses an old geometry. No descriptor
        # value, primary file or fitted parameter has changed.
        assert "lower" in report["predictions"][1]
        pool["export_format"] = "csv"
        updated = descriptors(["100", "0012"], "Ha", .004)
        for row, key in zip(updated, (90, 2), strict=True):
            row["structure_sha256"] = digest(["cell", key])
        _write(dict(rows=b), updated)
        cursor = report["page"]["pool_sha256"]
        assert "prediction_pool_digest_mismatch" in ml(dict(replay, expected_pool_sha256=cursor))["message"]
        current = ml(replay)["receipt"]
        assert current["page"]["pool_sha256"] != cursor
        alias = current["predictions"][1]
        assert alias["prediction"] == report["predictions"][1]["prediction"]
        assert "lower" not in alias and "known_structure" in alias["interval_evidence"]["reasons"]
        assert ml(replay)["receipt"]["cache_status"] == "hit"
        audit = current["candidate_table"]
        assert audit["file_sha256"] == report["candidate_table"]["file_sha256"]
        assert audit["joined_input_sha256"] != report["candidate_table"]["joined_input_sha256"]
        exported = list(csv.DictReader(io.StringIO(audit["export"]["content"])))
        assert exported[1]["joined_input_sha256"] == "sha256:" + audit["joined_input_sha256"]
        cold = ml(dict(replay, cache_policy="bypass"))["receipt"]
        for field in ("domain", "predictions", "candidate_table"):
            assert cold[field] == current[field]

        short = ml(dict(replay, compact=True, page_size=1, page_offset=1))["receipt"]["candidate_table"]
        assert short["joined_input_sha256"] == audit["joined_input_sha256"]
        assert [s["record_numbers_by_primary_record"] for s in short["descriptor_tables"]] == [{"3": 2}, {"3": 3}]
        assert all(s["rows"] == 2 and "record_numbers_in_primary_order" not in s for s in short["descriptor_tables"])
        off_page = ml(dict(replay, compact=True, page_size=1,
                           candidates=dict(pool, review_sample_ids=["0012"])))["receipt"]["candidate_table"]
        assert off_page["descriptor_tables"][0]["record_numbers_by_primary_record"] == {"2": 3, "3": 2}
        assert list(csv.DictReader(io.StringIO(short["export"]["content"]))) == exported[1:]

        _write(dict(rows=pool), [
            dict(sample_id=k, element="Zn", species="O", settings_hash="same", reference="ZnO")
            for k in ("100", "0012")
        ])
        _write(dict(rows=a), [dict(d, parent_id=parent) for d, parent in zip(
            descriptors(["0012", "100"], "eV", .1), ("cat0", "cat7"), strict=True,
        )])
        inherited = ml(replay)
        assert not inherited["training_executed"]
        assert [(r["sample_id"], r["parent_scope"]) for r in inherited["receipt"]["candidate_table"]["records"]] == [
            ("100", "held_out_parent"), ("0012", "training_parent"),
        ]


def test_aligned_mixed_export_preserves_primary_records_without_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_ml.grouped_csv import CsvReference
    from servers.ml_reopen import read_table
    from servers.ml_selection_sheet import _identifier

    query, rows = _table(tmp_path / "labels.csv")
    query["coverage"] = .75
    tables = [
        dict(csv_path=str(tmp_path / (f["name"] + ".csv")), source=f["source"], columns={f["name"]: f["name"]})
        for f in query["features"]
    ]
    query["rows"].update(include_candidates=True, descriptor_tables=tables)
    rows[0].update(sample_id="1", activity=0)
    for i, r in enumerate(rows):
        r.update(split="train" if i < 16 else "calibration" if i < 28 else "test", element="Cu", species="H",
                 settings_hash="same", reference="gas")
    for n, sid in zip((1, 9, 34), ("0001", "9223372036854775807123", "1E04"), strict=True):
        rows.insert(n, dict(rows[n-1], sample_id=sid, source_sha256=digest(sid), activity="", split="candidate"))
    for i, src in enumerate(tables):
        col = next(iter(src["columns"]))
        values = [dict(sample_id=r["sample_id"], **{k: r.pop(k) for k in (col, col + "_unit")}) for r in rows]
        _write(dict(rows=src), values[::-1] if i else values[3:] + values[:3])
    _write(query, rows)
    table = {k: v for k, v in query["rows"].items() if k not in ("include_candidates", "other_targets")}
    with _server(tmp_path) as ml:
        fit = ml(query)
        receipt = fit["receipt"]
        assert not receipt.get("artifact")
        receipt["candidates"].reverse()  # stored order must not stand in for a join
        expected = {r["sample_id"]: r["prediction"] for r in receipt["candidates"]}
        parity = dict(operation="grouped_parity_v1", scope="independent_test", source_table=table,
                      export_format="aligned_csv", **_save(tmp_path / "fit.json", fit))
        result = ml(parity)
        assert "receipt" in result, str(result)[:400]
        assert not result["training_executed"] and not result["receipt"]["inference_executed"]
        output = result["receipt"]["export"]
        assert (output["rows"], output["evaluated_rows"], output["candidate_rows"]) == (35, 4, 3)
        path = tmp_path / "aligned.csv"
        path.write_bytes(output["content"].encode())
        ref = CsvReference(csv_path=str(path), expected_file_sha256=output["sha256"])
        content = read_table(tmp_path, ref)
        assert sha256(content).hexdigest() == output["sha256"]
        parsed = list(csv.DictReader(io.StringIO(content.decode(), newline=""), strict=True))
        attached = [list(csv.DictReader(io.StringIO(Path(s["csv_path"]).read_text(encoding="utf-8-sig"))))
                    for s in tables]
        for n, (r, raw) in enumerate(zip(parsed, rows, strict=True), 2):
            sid = _identifier(r["sample_id"])
            assert int(r["csv_record_number"]) == n and sid == raw["sample_id"]
            assert r["target"] == "target:activity" and r["unit"] == "unit:eV"
            for i, descriptor in enumerate(attached, 1):
                assert descriptor[int(r[f"descriptor_{i}_record"]) - 2]["sample_id"] == sid
            if sid in expected:
                assert not r["label"] and float(r["candidate_prediction"]) == expected[sid]
            else:
                assert float(r["label"]) == raw["activity"] and not r["candidate_prediction"]
            if raw["split"] == "test":
                assert float(r["prediction_minus_label"]) == pytest.approx(float(r["evaluation_prediction"]) - raw["activity"])
            else:
                assert not r["prediction_minus_label"] and not r["evaluation_prediction"]
        assert ml(dict(parity, scope="out_of_fold"))["receipt"]["export"]["evaluated_rows"] == 16
        receipt["candidates"].pop()
        assert "aligned_csv_candidate_mismatch" in ml(dict(parity, **_save(tmp_path / "lost.json", fit)))["message"]


def test_candidate_export_keeps_supported_bounds_without_chemistry_columns(tmp_path: Path) -> None:
    settings, rows = _table(tmp_path / "training.csv")
    context = dict(element="Ni", species="H", reference="half H2", settings_hash="fixture")
    for i, row in enumerate(rows):
        row.update(**context, split="train" if i < 16 else "calibration" if i < 24 else "test")
    settings.update(export_model=True, coverage=.5)
    _write(settings, rows)
    candidates = [dict(sample_id=k, width=x, width_unit="eV", strain=x*x, strain_unit="1")
                  for k, x in [("001", .65), ("1e4", 11.)]]
    pool = dict(csv_path=str(tmp_path / "new.csv"), target=settings["target"], export_format="csv")
    _write(dict(rows=pool), candidates)
    with _server(tmp_path) as ml:
        trained = ml(settings)
        query = dict(
            operation="predict_grouped_v1", artifact=_save(tmp_path / "trained.json", trained),
            expected_sha256=trained["receipt"]["artifact_sha256"], candidates=pool, features=settings["features"],
            interval_policy="supported_only", interval_contexts={r["sample_id"]: context for r in candidates},
            cache_policy="use",
        )
        complete = ml(query)["receipt"]
        compact = ml(dict(query, compact=True))["receipt"]
        assert "predictions" not in compact
        exported = compact["candidate_table"]["export"]["content"]
        assert exported == complete["candidate_table"]["export"]["content"]
        supported, outside = list(csv.DictReader(io.StringIO(exported)))
        assert supported["sample_id"] == "id:001" and supported["unit"] == "unit:eV"
        assert supported["interval_status"] == "empirical_radius" and float(supported["interval_nominal"]) == .5
        for bound in ("lower", "upper"):
            assert float(supported["interval_" + bound]) == complete["predictions"][0][bound]
            assert not outside["interval_" + bound]
        assert outside["interval_status"] == "withheld" and outside["sample_id"] == "id:1e4"
        assert "descriptor_support_outside_or_unverified" in json.loads(outside["interval_reasons"])
        diagnostic = ml(dict(query, interval_policy="diagnostic", interval_contexts={}))["receipt"]
        assert "lower" in diagnostic["predictions"][1]
        content = diagnostic["candidate_table"]["export"]["content"]
        assert "interval_lower" not in content
        assert all(row["interval_status"] == "diagnostic_only" for row in csv.DictReader(io.StringIO(content)))


def test_paged_candidate_csv_has_whole_pool_columns(tmp_path: Path) -> None:
    settings, _ = _table(tmp_path / "training.csv")
    settings["export_model"] = True
    pool = dict(csv_path=str(tmp_path / "pool.csv"), target=settings["target"], export_format="csv")
    _write(dict(rows=pool), [
        dict(sample_id=k, width=.4, strain=.1, width_unit="eV", strain_unit="1",
             element="Ni" if i else "", structure_sha256="a"*64 if i == 2 else "")
        for i, k in enumerate(("001", "1E4", "002"))
    ])
    with _server(tmp_path) as ml:
        trained = ml(settings)
        query = dict(
            operation="predict_grouped_v1", artifact=_save(tmp_path / "trained.json", trained),
            expected_sha256=trained["receipt"]["artifact_sha256"], candidates=pool,
            features=settings["features"], cache_policy="use", compact=True,
        )
        full = ml(query)["receipt"]["candidate_table"]["export"]["content"]
        expected = list(csv.reader(io.StringIO(full)))
        for i in range(3):
            reply = ml(dict(query, page_size=1, page_offset=i))
            assert not reply["training_executed"] and not reply["prediction_executed"]
            page = reply["receipt"]
            assert list(csv.reader(io.StringIO(page["candidate_table"]["export"]["content"]))) == [
                expected[0], expected[i + 1],
            ]
            query["expected_pool_sha256"] = page["page"]["pool_sha256"]


def test_external_polymorphs_keep_class_split_separate_from_numeric_support(tmp_path: Path) -> None:
    context = dict(reference="bulk", settings_hash="pbe", element="Ti", species="O")
    train: JsonDict = dict(
        operation="grouped_regression_v1", features=[dict(name="angle", unit="degree", source="geometry")],
        target=dict(name="gap", unit="eV", source="dft"), rows=dict(csv_path=str(tmp_path / "bands.csv")),
        leave_out_by="material_class", trees=9, coverage=.75, seed=3, export_model=True,
    )
    rows: list[JsonDict] = []
    for i in range(24):
        key = f"cell{i}"
        rows.append(dict(
            sample_id=key, task_id="task" + key, material_id=key, parent_id=key, rotation_group=key,
            material_class=("rutile", "anatase", "brookite", "bronze")[i // 6],
            split="train" if i < 12 else "calibration" if i < 18 else "test",
            source_sha256=sha256(key.encode()).hexdigest(), angle=85. + i % 6, angle_unit="degree",
            gap=.2 + i * .1, gap_unit="eV", **context,
        ))
    _write(train, rows)
    classes = ["bronze", "rutile", "new", "brookite", ""]
    candidates = [dict(sample_id=f"{i:03}", material_class=c, angle=87., angle_unit="degree", **context)
                  for i, c in enumerate(classes)]
    pool = dict(csv_path=str(tmp_path / "external.csv"), target=train["target"], export_format="csv")
    _write(dict(rows=pool), candidates)
    with _server(tmp_path) as ml:
        fit = ml(train)
        query = dict(
            operation="predict_grouped_v1", artifact=_save(tmp_path / "model.json", fit),
            expected_sha256=fit["receipt"]["artifact_sha256"], features=train["features"], candidates=pool,
            local_sample_ids=[r["sample_id"] for r in candidates], interval_policy="supported_only", cache_policy="use",
        )
        result = ml(query)
        assert not result["training_executed"] and "receipt" in result, result.get("message")
        full = result["receipt"]
        assert [r.get("held_out_category") for r in full["local_attribution"]] == ["bronze", None, None, "brookite", None]
        export = ml(dict(query, compact=True))["receipt"]["candidate_table"]["export"]
        assert export["content"] == full["candidate_table"]["export"]["content"]
        saved = list(csv.DictReader(io.StringIO(export["content"])))
        assert [r["material_class"] for r in saved] == ["id:" + c if c else "" for c in classes]
        assert [r["material_class_partition"] for r in saved] == ["test", "train", "unseen", "calibration", "unknown"]
        assert all(r["descriptor_support"] == "inside" and r["interval_status"] == "empirical_radius" for r in saved)
        assert len({r["prediction"] for r in saved}) == 1
        assert "do not guarantee coverage" in export["scope"]
        strict = ml(dict(query, interval_policy="transfer_supported_only"))["receipt"]
        decisions = strict["predictions"]
        assert [r["prediction"] for r in decisions] == [r["prediction"] for r in full["predictions"]]
        assert [("lower" in r) for r in decisions] == [False, True, False, False, False]
        assert strict["candidate_table"]["training_context_summary"]["counts"] == {
            "observed": 1, "unseen": 3, "unknown": 1,
        }
        assert "training_material_class_unknown" in decisions[-1]["interval_evidence"]["reasons"]
        assert "training_material_class_unseen" in decisions[0]["interval_evidence"]["reasons"]
        assert [r["matching_training_groups"] for r in saved] == ["0", "6", "0", "0", "0"]

        # No test labels are model inputs, but a new dataset is a different archive.
        for row in rows[-6:]:
            row["gap"] += 100.
        _write(train, rows)
        second = ml(train)
        changed = dict(query, artifact=_save(tmp_path / "second.json", second))
        assert ml(changed)["status"] == "BLOCK"
        changed["expected_sha256"] = second["receipt"]["artifact_sha256"]
        assert ml(changed)["receipt"]["predictions"] == full["predictions"]
        _write(dict(rows=pool), [{k: v for k, v in r.items() if k != "material_class"} for r in candidates])
        plain = ml(query)["receipt"]
        assert plain["predictions"] == full["predictions"]
        assert all(r["material_class_partition"] == "unknown" for r in plain["candidate_table"]["records"])


def test_reopened_descriptor_observations_follow_aliases_across_partitions(tmp_path: Path) -> None:
    query, data = _table(tmp_path / "labels.csv")
    source = "CP2K:vacuum"
    query.update(export_model=True, coverage=.75, features=[dict(name="g", source=source, unit="Ha")])

    def side(i: int, key: str, origin: str = "first") -> JsonDict:
        return dict(sample_id=key, gap=(i+1)/100, gap_unit="Ha", task_id=f"task-{i}",
                    source_sha256=digest([origin, i]))

    def pin(filename: str, rows: list[JsonDict]) -> JsonDict:
        spec = dict(csv_path=str(tmp_path / filename), source=source, columns={"g": "gap"})
        _write(dict(rows=spec), rows)
        return spec

    for i, row in enumerate(data):
        row.update(element="Zn", species="O", settings_hash="same", reference="ZnO")
        row["split"] = "test" if i >= 28 else "calibration" if i >= 16 else "train"
        for field in ("width", "strain", "width_unit", "strain_unit"):
            del row[field]
    _write(query, data)
    pool = dict(csv_path=str(tmp_path / "new.csv"), target=query["target"], descriptor_tables=[
        pin("observations.csv", [side(29, "held"), side(6, "alias")]),
    ])
    _write(dict(rows=pool), [
        dict(sample_id=k, parent_id=k, material_id=k, rotation_group=k,
             element="Zn", species="O", settings_hash="same", reference="ZnO")
        for k in ("alias", "held")
    ])
    with _server(tmp_path) as ml:
        # Identical names, numeric values, task IDs, fitted weights and inference
        # table. Only the first training run used these exact source bytes.
        models = []
        for key in ("other", "first"):
            query["rows"]["descriptor_tables"] = [pin(
                key + ".csv", [side(i, row["sample_id"], key) for i, row in reversed(list(enumerate(data)))],
            )]
            models.append(ml(query))
        assert models[0]["receipt"]["artifact_sha256"] == models[1]["receipt"]["artifact_sha256"]
        request = dict(operation="predict_grouped_v1", features=query["features"], candidates=pool,
                       interval_policy="supported_only", cache_policy="use", page_size=2,
                       expected_sha256=models[0]["receipt"]["artifact_sha256"])
        unrelated = ml(dict(request, artifact=_save(tmp_path / "other.json", models[0])))["receipt"]
        assert "lower" in unrelated["predictions"][0]
        assert unrelated["candidate_table"]["records"][0]["training_family_overlap"] is False
        request["artifact"] = _save(tmp_path / "first.json", models[1])
        stale = dict(request, expected_pool_sha256=unrelated["page"]["pool_sha256"])
        assert "prediction_pool_digest_mismatch" in ml(stale)["message"]
        fresh = ml(request)["receipt"]
        assert fresh["predictions"] == ml(dict(request, cache_policy="bypass"))["receipt"]["predictions"]
        before, after = unrelated["predictions"][0], fresh["predictions"][0]
        assert after["prediction"] == before["prediction"] and "lower" not in after
        assert after["interval_evidence"]["reasons"] == ["replayed_descriptor_source"]
        alias, held = fresh["candidate_table"]["records"]
        assert alias["training_family_overlap"] and alias["replayed_descriptor_samples"] == ["m6"]
        assert held["linked_partitions"] == ["test"] and held["replayed_descriptor_samples"] == ["m29"]

        # Historical archives still support an exact source-table recheck.
        # Their original per-file and row digests must remain binding.
        historical = models[1]["receipt"].copy()
        historical["table_audit"] = dict(historical["table_audit"])
        historical["table_audit"].pop("descriptor_source_owners")
        table = {k: v for k, v in query["rows"].items() if k != "other_targets"}
        check = dict(operation="grouped_parity_v1", scope="independent_test", source_table=table,
                     **_save(tmp_path / "legacy.json", historical))
        assert ml(check)["receipt"]["csv_checked"]
        table["descriptor_tables"] = [pin("other.csv", [side(i, r["sample_id"], "other") for i, r in enumerate(data)])]
        assert "parity_source_records_mismatch" in ml(check)["message"]
