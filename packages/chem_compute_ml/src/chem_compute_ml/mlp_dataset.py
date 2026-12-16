"""Immutable revisions of AIMD-derived labels, before bounded local fitting."""

from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpLabeledFrame,
    canonical_labels,
    digest,
    frame_groups,
    label_lineage,
    split_geometry_key,
)

DATASET_VERSION = "chem.compute.ml.labeled-dataset.v1"
MAX_DATASET_FRAMES = 10_000


def _entry(row):
    frame = MlpLabeledFrame.model_validate(row)
    atoms, *_ = canonical_labels(frame)
    return {
        "label_sha256": digest(row),
        "geometry_sha256": split_geometry_key(atoms),
        "groups": [list(group) for group in frame_groups(frame)],
        "lineage_sha256": digest(label_lineage(frame.source)),
        "electronic_state_sha256": (
            digest(frame.source.electronic_state.model_dump(mode="json"))
            if frame.source.electronic_state is not None
            else None
        ),
        "frame": row,
    }


def relabel_dataset_identity(dataset):
    """Read already-checked geometry and split identities without rebuilding atoms."""
    if dataset.get("dataset_version") != DATASET_VERSION:
        raise MlpError("mlp_dataset_revision_required")
    known, holdout_groups, holdout_geometries = set(), set(), set()
    for entry in dataset["entries"].values():
        geometry = entry["geometry_sha256"]
        state = entry["electronic_state_sha256"]
        if state is not None:
            known.add((geometry, state))
        if entry["frame"]["split"] != "train":
            holdout_groups.update(map(tuple, entry["groups"]))
            holdout_geometries.add(geometry)
    return known, holdout_groups, holdout_geometries


def revise_dataset(rows, previous, expected, removals):
    if previous is not None and previous.get("dataset_version") != DATASET_VERSION:
        raise MlpError("mlp_dataset_revision_required")
    entries = dict(previous["entries"]) if previous else {}
    old = entries.copy()
    change_ids = set(expected) - set(removals)
    if set(removals) - expected.keys() or not change_ids <= {row["frame_id"] for row in rows}:
        raise MlpError("mlp_dataset_edits_must_match_pins")
    for frame_id, pin in expected.items():
        if frame_id not in old or old[frame_id]["label_sha256"] != pin:
            raise MlpError("mlp_dataset_label_pin_mismatch", frame_id)
    for frame_id in removals:
        del entries[frame_id]
    updated = 0
    duplicates = 0
    for row in rows:
        frame_id = row["frame_id"]
        if frame_id in removals:
            raise MlpError("mlp_dataset_conflicting_edit", frame_id)
        prior = entries.get(frame_id)
        if prior is not None and prior["frame"] == row:
            duplicates += 1
            continue
        if prior is not None and frame_id not in change_ids:
            raise MlpError("mlp_dataset_label_pin_required", frame_id)
        new = _entry(row)
        if prior is not None:
            identity = ("parent_id", "trajectory_id", "split", "metal_group", "rotation_group")
            if (
                any(prior["frame"].get(key) != row.get(key) for key in identity)
                or prior["geometry_sha256"] != new["geometry_sha256"]
                or prior["lineage_sha256"] != new["lineage_sha256"]
            ):
                raise MlpError("mlp_dataset_frame_identity_changed", frame_id)
        entries[frame_id] = new
        updated += 1
    if len(entries) > MAX_DATASET_FRAMES:
        raise MlpError("mlp_dataset_capacity_exceeded")
    _check_entries(entries)
    return {
        "status": "ok",
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": digest({key: entry["label_sha256"] for key, entry in entries.items()}),
        "parent_dataset_sha256": previous["dataset_sha256"] if previous else None,
        "frame_count": len(entries),
        "checked_labels": updated,
        "duplicate_labels": duplicates,
        "removed_labels": len(removals),
        "entries": entries,
    }


def _check_entries(entries):
    split_by_group, split_by_geometry, sources = {}, {}, set()
    lineage = {entry["lineage_sha256"] for entry in entries.values()}
    if len(lineage) > 1:
        raise MlpError("incompatible_method_or_energy_reference")
    for frame_id, entry in entries.items():
        row = entry["frame"]
        split = row["split"]
        for group in entry["groups"]:
            if split_by_group.setdefault(tuple(group), split) != split:
                raise MlpError(f"cross_split_{group[0]}_leakage", group[1])
        if split_by_geometry.setdefault(entry["geometry_sha256"], split) != split:
            raise MlpError("cross_split_duplicate_geometry", frame_id)
        source = row["source"]["source_sha256"], row["source"]["source_frame_index"]
        if source in sources:
            raise MlpError("duplicate_source_frame", frame_id)
        sources.add(source)
