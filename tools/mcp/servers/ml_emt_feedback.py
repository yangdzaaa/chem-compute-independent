"""Read-only bridge between a checked mixed-table plan and neutral periodic ASE EMT single points."""

import csv
import io
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.grouped_csv import CandidateCsv, GroupedCsv, expand_csv
from chem_compute_ml.grouped_regression import GroupedRegression
from chem_compute_ml.matrix_regression import digest

from servers.ml_data import _check_dataset_paths
from servers.ml_reopen import (
    SavedRegression,
    _read_project_json,
    _receipt,
    parity_report,
    read_feedback,
    read_table,
)
from servers.ml_selection_handoff import EmtReuse, EmtRound

_REFERENCE = "ASE_EMT_neutral_periodic_no_medium_v1"


def _call(project: Path, key: str, item: JsonDict, plan: str) -> JsonDict:
    from chem_compute_vasp.modeling import (
        CandidateManifestEntry,
        CandidateStructureManifest,
        LocalStructureSnapshot,
    )

    from servers.structure_poscar import parse_poscar

    path = item["canonical_call"]["arguments"]["structure_path"]
    _check_dataset_paths(project, {path})
    if not 0 < Path(path).stat().st_size <= 8_000_000:
        raise ValueError("invalid_local_attachment")
    structure = parse_poscar(Path(path))
    if structure["source_poscar_sha256"] != item["structure_sha256"] or structure["selective_dynamics"]:
        raise ValueError("emt_requires_unchanged_unconstrained_poscar")
    if len(structure["atom_symbols"]) > 256:
        raise ValueError("emt_feedback_exceeds_256_atoms")
    snapshot = LocalStructureSnapshot.from_payload(
        structure_id=item["structure_sha256"], species=structure["atom_symbols"],
        lattice_angstrom=structure["lattice"], fractional_coordinates=structure["fractional"],
    )
    # A screening manifest needs a common cell. Do not coerce differing lattices.
    source = "provider:mixed_csv:" + plan
    manifest = CandidateStructureManifest.issue(
        manifest_id=digest([plan, key]), source_kind="structure_provider_record", source_ref=source,
        candidates=[CandidateManifestEntry(
            candidate_id=key, source_ref=source + "/candidate:" + key,
            structure_sha256=snapshot.content_sha256, structure=snapshot,
        )],
    )
    return dict(server="vasp", tool="vasp_modeling_structure_screen_preview", arguments=dict(
        manifest=manifest.model_dump(mode="json"), mode="execute_local", backend="ase_emt",
        metric="potential_energy", unit="eV", top_k=1, tie_break="score_ascending_candidate_id",
        failure_policy="fail_all", receipt_ttl_seconds=3600,
    ))


def _energy(key: str, call: JsonDict, data: JsonDict, version: str) -> JsonDict:
    from chem_compute_vasp.modeling.screening import (
        CandidateScreeningReceipt,
        StructureScreeningRequest,
        build_vasp_candidate_prepare_preview,
        screening_output_ref,
    )

    if not isinstance(data, dict) or any(data.get(k) != expected for k, expected in dict(
        status="ok", operation="structure_screening_and_vasp_prepare_preview", screening_mode="execute_local",
        backend="ase_emt", backend_version=version, metric="potential_energy", unit="eV",
    ).items()) or data.get("local_backend_executed") is not True or data.get("vasp_calculation_performed") is not False:
        raise ValueError("emt_requires_successful_local_single_point:" + key)
    request = StructureScreeningRequest.model_validate(call["arguments"])
    result = CandidateScreeningReceipt.model_validate(data["prescreen_receipt"])
    if not result.created_at <= datetime.now(UTC) < result.expires_at:
        raise ValueError("emt_screening_receipt_not_current:" + key)
    score = result.candidate_scores[0]
    expected = CandidateScreeningReceipt.issue(
        manifest=request.manifest, request=request, score_values={key: score.score},
        backend_version=version, created_at=result.created_at,
    )
    output_ref = screening_output_ref(expected)
    preview = build_vasp_candidate_prepare_preview(manifest=request.manifest, receipt=expected, output_ref=output_ref)
    checks = dict(
        input_sha256=expected.manifest_sha256, manifest_sha256=expected.manifest_sha256,
        manifest_id=expected.manifest_id, prescreen_output_sha256=expected.output_sha256,
        prescreen_receipt=expected.model_dump(mode="json"), prescreen_output_ref=output_ref.model_dump(mode="json"),
        vasp_prepare_preview=preview.model_dump(mode="json"), output_sha256=preview.output_sha256,
        ranking=[dict(candidate_id=key, rank=1, score=score.score, unit="eV", structure_sha256=score.structure_sha256)],
    )
    if digest({k: data.get(k) for k in checks}) != digest(checks):
        raise ValueError("emt_screening_receipt_mismatch:" + key)
    return dict(energy_ev=score.score, snapshot_sha256=score.structure_sha256,
                manifest_sha256=result.manifest_sha256, receipt_sha256=result.output_sha256)


def _update(
    project: Path, original: JsonDict, items: JsonDict, observations: JsonDict, settings_hash: str,
) -> JsonDict:
    table = CandidateCsv.model_validate(original["candidates"])
    training = _receipt(_read_project_json(project, SavedRegression.model_validate(original["artifact"])))
    raw = training["request"]
    content = read_table(project, table)
    if sha256(content).hexdigest() != table.expected_file_sha256:
        raise ValueError("emt_original_table_changed")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    rows = list(reader)
    remaining = 0
    changed = set()
    for row in rows:
        key = row["sample_id"]
        if row.get("reference") != _REFERENCE or row.get("settings_hash") != settings_hash:
            raise ValueError("emt_feedback_row_method_or_reference_mismatch:" + key)
        if key not in observations:
            remaining += int(row["split"] == "candidate")
            continue
        if (key in changed or row["split"] != "candidate" or row["energy"] != ""
                or row["structure_sha256"] != items[key]["structure_sha256"]):
            raise ValueError("emt_feedback_requires_unlabelled_matching_structure:" + key)
        observations[key].update(
            poscar_sha256=row["structure_sha256"], source_sha256=row["source_sha256"], task_id=row["task_id"],
        )
        row.update(energy=repr(observations[key]["energy_ev"]), split="train" if raw["coverage"] else "")
        changed.add(key)
    if changed != observations.keys():
        raise ValueError("emt_feedback_missing_selected_row")
    fields = list(reader.fieldnames or [])
    if not remaining:
        fields.remove("poscar_path")
        if not raw["coverage"]:
            fields.remove("split")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    encoded = output.getvalue().encode()
    update = GroupedCsv(csv_path=table.csv_path, expected_file_sha256=sha256(encoded).hexdigest(),
                        include_candidates=bool(remaining))
    # Re-run the normal importer before offering bytes. Never pass the old candidate pool to a new fit.
    new_input = {k: v for k, v in raw.items() if k != "candidates"}
    expanded, _ = expand_csv(new_input, update, encoded)
    GroupedRegression.model_validate(expanded)
    return dict(content=output.getvalue(), rows=update.model_dump(exclude={"csv_path"}),
                original_file_sha256=table.expected_file_sha256, remaining_candidates=remaining)


def _reuse(
    project: Path, archive: EmtRound, binding: JsonDict, method: JsonDict,
) -> tuple[JsonDict, str]:
    """Reuse only labels already admitted in a verified before/after round, never an expired raw screen."""
    report = parity_report(project, dict(
        operation="grouped_parity_v1", scope="independent_test", feedback_round=True,
        compare_to=archive.before, feedback_evidence=archive.feedback, **archive.after.model_dump(),
    ))
    saved = read_feedback(project, archive.feedback)
    evidence = saved["evidence"]
    plan = saved["plan"]
    if (not isinstance(evidence, dict) or not isinstance(plan, dict)
            or evidence["calculator"] != method or evidence["reference"] != _REFERENCE
            or report["feedback_round"]["plan_sha256"] != plan["plan_sha256"]):
        raise ValueError("emt_reuse_requires_matching_method_and_reference")
    prior = {row["sample_id"]: row for row in plan["selected"]}
    source = dict(
        plan_sha256=plan["plan_sha256"], evidence_sha256=evidence["evidence_sha256"],
        before_file_sha256=archive.before.expected_file_sha256, after_file_sha256=archive.after.expected_file_sha256,
        feedback_file_sha256=archive.feedback.expected_file_sha256,
    )
    observations = {}
    for key, item in binding["items"].items():
        if key not in prior:
            raise ValueError("emt_reuse_missing_archived_label:" + key)
        if any(prior[key][k] != item["selection"][k] for k in (
            "parent_id", "material_id", "task_id", "element", "structure_sha256", "source_sha256",
        )):
            raise ValueError("emt_reuse_source_identity_mismatch:" + key)
        # Replay the original geometry manifest, not the new model's acquisition plan.
        manifest = _call(project, key, item, plan["plan_sha256"])["arguments"]["manifest"]
        obs = evidence["observations"][key]
        if "reused_from" in obs:
            raise ValueError("emt_reuse_supply_original_calculation_round:" + key)
        if (obs["manifest_sha256"] != manifest["content_sha256"]
                or obs["snapshot_sha256"] != manifest["candidates"][0]["structure_sha256"]):
            raise ValueError("emt_reuse_manifest_mismatch:" + key)
        observations[key] = dict(obs, reused_from=source)
    return observations, evidence["results_file_sha256"]


def emt_feedback(
    project: Path, original: JsonDict, artifact: JsonDict, binding: JsonDict, source: Literal["prepare"] | SavedRegression | EmtReuse,
) -> JsonDict:
    from servers.vasp_modeling_tools import _emt_identity

    try:
        method = _emt_identity()
    except ImportError as exc:
        raise ValueError("emt_feedback_requires_ase") from exc
    if (artifact["target"] != dict(name="energy", unit="eV", source="ASE_EMT")
            or artifact.get("label_context") != dict(reference=_REFERENCE, settings_hash=digest(method))
            or artifact.get("label_provenance") or original["candidates"].get("descriptor_tables")):
        raise ValueError("emt_feedback_requires_matching_neutral_periodic_settings_and_energy_ev")
    if binding["blocked"] or not binding["items"]:
        raise ValueError("emt_feedback_requires_all_selected_structures")
    items = binding["items"]
    if isinstance(source, EmtReuse):
        observations, results_sha = _reuse(project, source.reuse_round, binding, method)
    else:
        calls = {key: _call(project, key, item, binding["plan_sha256"]) for key, item in items.items()}
        if source == "prepare":
            return dict(calls=calls, calculator=method, executed=False, reference=_REFERENCE)
        results = _read_project_json(project, source)
        if results.keys() != calls.keys():
            raise ValueError("emt_feedback_requires_exact_selected_results")
        observations = {
            key: _energy(key, call, results[key], method["model_version"]) for key, call in calls.items()
        }
        results_sha = source.expected_file_sha256
    preview = _update(project, original, items, observations, digest(method))
    evidence = dict(
        plan_sha256=binding["plan_sha256"], artifact_sha256=binding["artifact_sha256"],
        calculator=method, reference=_REFERENCE, results_file_sha256=results_sha,
        observations=observations, original_file_sha256=preview["original_file_sha256"],
        updated_file_sha256=preview["rows"]["expected_file_sha256"],
    )
    return dict(
        **evidence, evidence_sha256=digest(evidence), csv_preview=preview,
        reused_sample_ids=sorted(observations) if isinstance(source, EmtReuse) else [],
        origin_authenticated=False, files_written=False, retrained=False,
        scope="ASE EMT per-cell potential energies only. Receipt integrity, not issuer authentication or DFT.",
    )
