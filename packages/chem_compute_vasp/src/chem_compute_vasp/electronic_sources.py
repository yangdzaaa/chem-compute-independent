"""Optional local cross-checks. Matching a local receipt does not authenticate its issuer."""

import hashlib
import math
from functools import lru_cache

from chem_compute_core.local_engine_files import local_reference_path


def verified_site_atoms(source, row):
    """Check that the site selector resolves even if the orbital is unavailable."""
    from chem_compute_vasp.electronic_descriptors import selected_atom_indices

    if row["orbital"] == "total":
        if row.get("projection_error"):
            raise ValueError("unresolved_site")
        return []
    if not row.get("projection_error"):
        return row.get("atoms", [])
    selection = row
    if selection.get("mapped"):
        indices = source.get("site_atoms", {}).get(row["site"])
        if not indices:
            raise ValueError("unresolved_site")
        selection = dict(selection, atoms=indices)
    return selected_atom_indices(source["symbols"], selection)


def ordered_geometry_check(structure, frame):
    import numpy as np

    if "fractional" not in frame:
        return {"status": "unknown", "reason": "dos_calculation_structure_unavailable"}
    tolerance = 1e-5
    if not np.allclose(
        structure.lattice.matrix, frame["lattice_angstrom"], atol=tolerance, rtol=0
    ):
        return {"status": "conflict", "reason": "lattice_mismatch"}
    distances = [
        float(structure.lattice.get_distance_and_image(a, b)[0])
        for a, b in zip(frame["fractional"], structure.frac_coords, strict=True)
    ]
    if not all(map(math.isfinite, distances)):
        return {"status": "unknown", "reason": "invalid_positions"}
    result = {"tolerance_angstrom": tolerance, "max_displacement_angstrom": max(distances)}
    if max(distances) > tolerance:
        return {**result, "status": "conflict", "reason": "ordered_positions_mismatch"}
    return {**result, "status": "matched"}


def structure_check(raw, source, rows):
    from pymatgen.io.vasp.inputs import Poscar

    text = raw.decode("utf-8")
    if text.splitlines()[5].split()[0].isdigit():
        return {"status": "unknown", "reason": "explicit_elements_required"}
    structure = Poscar.from_str(text, read_velocities=False).structure
    if [s.specie.symbol for s in structure] != source["symbols"]:
        return {"status": "conflict", "reason": "element_order_mismatch"}
    frame = source.get("dos_frame", source)
    result = ordered_geometry_check(structure, frame)
    if result["status"] != "matched":
        return result
    sites = {}
    for row in rows:
        try:
            ids = verified_site_atoms(source, row)
        except ValueError:
            return {**result, "status": "unknown", "reason": "unresolved_site"}
        if not ids:
            continue
        if row["site"] in sites and sites[row["site"]] != ids:
            return {**result, "status": "conflict", "reason": "ambiguous_site_mapping"}
        sites[row["site"]] = ids
    return {**result, "status": "matched", "site_atoms": sites, "site_labels_verified": False}


def receipt_check(raw, source, path, evidence, rows):
    import json

    from chem_compute_core.artifact_provenance import ArtifactReceiptModel
    from chem_compute_core.execution_lifecycle import ExecutionAttemptRecord

    obj = json.loads(raw)
    if "attempt_ref" in obj:
        attempt = ExecutionAttemptRecord.model_validate_json(raw)
        task = attempt.task_ref.ref_id
        candidates = [
            a
            for a in attempt.collected_artifacts
            if a.sha256 == source["source_sha256"].lower()
            and a.byte_size == path.stat().st_size
            and a.role.value == "raw_output"
        ]
        if len(candidates) != 1:
            return {"status": "conflict", "reason": "unique_collected_output_required"}
        kind = "execution_attempt"
    else:
        receipt = ArtifactReceiptModel.model_validate(obj, strict=True)
        if (
            receipt.artifact_role not in ("output", "raw_output")
            or receipt.sha256 != source["source_sha256"].lower()
            or receipt.byte_size != path.stat().st_size
        ):
            return {"status": "conflict", "reason": "receipt_artifact_mismatch"}
        if local_reference_path(receipt.uri).resolve() != path:
            return {"status": "conflict", "reason": "receipt_path_mismatch"}
        task = receipt.metadata.get("task_id")
        if "site_atoms" in receipt.metadata:
            sites = receipt.metadata["site_atoms"]
            for row in rows:
                if row["orbital"] == "total":
                    continue
                try:
                    ids = verified_site_atoms(source, row)
                except ValueError:
                    ids = None
                if not ids or sites.get(row["site"]) != ids:
                    return {"status": "conflict", "reason": "receipt_site_mapping_mismatch"}
        declared = evidence.get("potcar_sha256")
        recorded = receipt.metadata.get("potcar_sha256")
        if declared and recorded and declared.lower() != recorded.lower():
            return {"status": "conflict", "reason": "potcar_digest_claim_mismatch"}
        kind = "artifact_receipt"
    if not isinstance(task, str) or not task.strip() or not source.get("task_id"):
        return {"status": "unknown", "reason": "missing_task_id"}
    if task != source["task_id"]:
        return {"status": "conflict", "reason": "task_id_conflict"}
    return {"status": "matched", "kind": kind, "task_id_consistent": True}


@lru_cache(maxsize=128)
def attachment_bytes(path, stamp):
    from chem_compute_vasp.electronic_descriptors import unchanged

    raw = path.read_bytes()
    unchanged([(path, stamp)])
    return raw


def check_sources(root, source, rows, evidence, *, incremental=False):
    from chem_compute_vasp.electronic_descriptors import file_stamp

    report = {"task_identity_verified": False, "source_sha256_verified": source is not None}
    if source is None:
        return {**report, "status": "unknown", "reason": "source_unavailable"}
    path = (root / source["path"]).resolve()
    for key, reader in (("structure", structure_check), ("receipt", receipt_check)):
        if key not in evidence:
            continue
        ref = evidence[key]
        try:
            local = (root / ref["path"]).resolve()
            if (
                not local.is_relative_to(root)
                or local.name.upper().startswith("POTCAR")
                or not local.is_file()
                or not 0 < local.stat().st_size <= 8000000
            ):
                report[key] = {"status": "unknown", "reason": "invalid_local_attachment"}
                continue
            raw = (
                attachment_bytes(local, file_stamp(local))
                if incremental and local.stat().st_size <= 256000
                else local.read_bytes()
            )
            digest = hashlib.sha256(raw).hexdigest()
            if "sha256" in ref and digest != ref["sha256"].lower():
                report[key] = {"status": "conflict", "reason": "digest_mismatch"}
                continue
            result = (
                reader(raw, source, rows)
                if key == "structure"
                else reader(raw, source, path, evidence, rows)
            )
            report[key] = {**result, "sha256": digest, "digest_checked": "sha256" in ref}
        except Exception:
            report[key] = {"status": "unknown", "reason": "invalid_local_attachment"}
    if "potcar_sha256" in evidence:
        report["potcar"] = {"status": "declared_only", "sha256": evidence["potcar_sha256"].lower()}
    states = [report[k]["status"] for k in ("structure", "receipt") if k in report]
    report["status"] = (
        "conflict"
        if "conflict" in states
        else "unknown"
        if "unknown" in states or not states
        else "matched"
    )
    return report
