"""Immutable revisions of AIMD-derived labels, before bounded local fitting."""

from collections import defaultdict
from hashlib import sha256
from itertools import chain
from pathlib import Path

from chem_compute_core.file_output import publish_new_bytes

from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpLabeledFrame,
    canonical_labels,
    digest,
    frame_groups,
    geometry_key,
    json_bytes,
    label_lineage,
    split_geometry_key,
)

DATASET_VERSION = "chem.compute.ml.labeled-dataset.v2"
MAX_DATASET_FRAMES = 10_000
MAX_SHARD_BYTES = 4_000_000
MAX_DATASET_BYTES = 48_000_000


def dataset_bucket(frame_id):
    return digest(frame_id)[:2]


def _shard_name(sha256):
    if (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(char not in "0123456789abcdef" for char in sha256)
    ):
        raise MlpError("mlp_dataset_invalid_shard_digest")
    return f"mlp-dataset-shard-{sha256}.json"


def _read_shard(directory, sha256, decode, max_bytes=MAX_SHARD_BYTES):
    filename = _shard_name(sha256)
    try:
        raw, _ = directory.read_bytes(filename, max_bytes=max_bytes)
    except FileNotFoundError as exc:
        raise MlpError("mlp_dataset_shard_missing", filename) from exc
    if digest_bytes(raw) != sha256:
        raise MlpError("mlp_dataset_shard_digest_mismatch", filename)
    return decode(raw), len(raw)


def digest_bytes(raw):
    return sha256(raw).hexdigest()


def read_dataset_shards(revision, directory, decode, *, frame_ids=None, buckets=None):
    if revision.get("dataset_version") != DATASET_VERSION:
        raise MlpError("mlp_dataset_revision_required")
    index = revision["shards"]
    if len(index) > 256:
        raise MlpError("mlp_dataset_invalid_shard_index")
    wanted = (
        {dataset_bucket(frame_id) for frame_id in frame_ids}
        if frame_ids is not None
        else index.keys()
    )
    if buckets is not None:
        wanted = set(buckets)
    entries, retired = {}, {}
    remaining = MAX_DATASET_BYTES
    for bucket in sorted(wanted & index.keys()):
        ref = index[bucket]
        shard, size = _read_shard(directory, ref["sha256"], decode, min(MAX_SHARD_BYTES, remaining))
        remaining -= size
        if (
            shard["bucket"] != bucket
            or size != ref["bytes"]
            or len(shard["entries"]) != ref["active"]
            or len(shard["retired"]) != ref["retired"]
            or sum(
                entry["frame"]["split"] != "train"
                for entry in chain(shard["entries"].values(), shard["retired"].values())
            )
            != ref["holdouts"]
            or any(
                dataset_bucket(frame_id) != bucket
                for frame_id in shard["entries"].keys() | shard["retired"].keys()
            )
        ):
            raise MlpError("mlp_dataset_invalid_shard_index", bucket)
        entries.update(shard["entries"])
        retired.update(shard["retired"])
    return {**revision, "entries": entries, "retired": retired}, MAX_DATASET_BYTES - remaining


def dataset_publication_missing(revision, directory):
    """Check the objects published by this revision without decoding labels."""
    missing = False
    for bucket in revision["changed_shards"]:
        ref = revision["shards"][bucket]
        try:
            _, size = _read_shard(directory, ref["sha256"], len)
        except MlpError as exc:
            if exc.code != "mlp_dataset_shard_missing":
                raise
            missing = True
        else:
            if size != ref["bytes"]:
                raise MlpError("mlp_dataset_invalid_shard_index", bucket)
    return missing


def publish_dataset_shards(revision, directory, previous, changed_ids, *, expected_refs=None):
    """Write affected immutable shards before the caller publishes the new revision."""
    refs = dict(previous["shards"]) if previous else {}
    touched = {dataset_bucket(frame_id) for frame_id in changed_ids}
    buckets = defaultdict(lambda: {"entries": {}, "retired": {}})
    for field in ("entries", "retired"):
        for frame_id, row in revision[field].items():
            bucket = dataset_bucket(frame_id)
            if bucket in touched:
                buckets[bucket][field][frame_id] = row
    pending = {}
    for bucket in sorted(touched):
        shard = buckets[bucket]
        if not (shard["entries"] or shard["retired"]):
            refs.pop(bucket, None)
            continue
        raw = json_bytes({"bucket": bucket, **shard})
        if len(raw) > MAX_SHARD_BYTES:
            raise MlpError("mlp_dataset_shard_capacity_exceeded", bucket)
        sha = digest_bytes(raw)
        name = _shard_name(sha)
        pending[name] = raw
        refs[bucket] = {
            "sha256": sha,
            "bytes": len(raw),
            "active": len(shard["entries"]),
            "retired": len(shard["retired"]),
            "holdouts": sum(
                row["frame"]["split"] != "train"
                for row in chain(shard["entries"].values(), shard["retired"].values())
            ),
        }
    if sum(ref["bytes"] for ref in refs.values()) > MAX_DATASET_BYTES:
        raise MlpError("mlp_dataset_capacity_exceeded")
    if expected_refs is not None and refs != expected_refs:
        raise MlpError("mlp_dataset_recovery_binding_mismatch")
    written = 0
    for name, raw in pending.items():
        try:
            existing, _ = directory.read_bytes(name, max_bytes=MAX_SHARD_BYTES)
        except FileNotFoundError:
            directory.verify()
            publish_new_bytes(Path(name), raw, parent_fd=directory.fd)
            written += len(raw)
        else:
            if existing != raw:
                raise MlpError("mlp_dataset_shard_digest_mismatch", name)
    return refs, written


def _entry(row):
    frame = MlpLabeledFrame.model_validate(row)
    atoms, *_ = canonical_labels(frame)
    return {
        "label_sha256": digest(row),
        "geometry_sha256": split_geometry_key(atoms),
        "periodic_geometry_sha256": geometry_key(atoms),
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
    for frame_id, entry in chain(dataset["entries"].items(), dataset.get("retired", {}).items()):
        geometry = entry["geometry_sha256"]
        state = entry["electronic_state_sha256"]
        if state is not None and frame_id in dataset["entries"]:
            known.add((geometry, state))
        if entry["frame"]["split"] != "train":
            holdout_groups.update(map(tuple, entry["groups"]))
            holdout_geometries.add(geometry)
    return known, holdout_groups, holdout_geometries


def revise_dataset(rows, previous, expected, removals):
    if previous is not None and previous.get("dataset_version") != DATASET_VERSION:
        raise MlpError("mlp_dataset_revision_required")
    entries = dict(previous["entries"]) if previous else {}
    retired = dict(previous.get("retired", {})) if previous else {}
    change_ids = set(expected) - set(removals)
    if set(removals) - expected.keys() or not change_ids <= {row["frame_id"] for row in rows}:
        raise MlpError("mlp_dataset_edits_must_match_pins")
    for frame_id, pin in expected.items():
        if frame_id not in entries or entries[frame_id]["label_sha256"] != pin:
            raise MlpError("mlp_dataset_label_pin_mismatch", frame_id)
    for frame_id in removals:
        entry = entries.pop(frame_id)
        retired[frame_id] = {
            **entry,
            "frame": {key: entry["frame"][key] for key in ("split", "source")},
        }
    updated = 0
    duplicates = 0
    for row in rows:
        frame_id = row["frame_id"]
        if frame_id in removals:
            raise MlpError("mlp_dataset_conflicting_edit", frame_id)
        if frame_id in retired:
            raise MlpError("mlp_dataset_frame_withdrawn", frame_id)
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
                or prior["frame"]["source"].get("origin_trajectory_ref")
                != row["source"].get("origin_trajectory_ref")
            ):
                raise MlpError("mlp_dataset_frame_identity_changed", frame_id)
        entries[frame_id] = new
        updated += 1
    if len(entries) + len(retired) > MAX_DATASET_FRAMES:
        raise MlpError("mlp_dataset_capacity_exceeded")
    _check_entries(entries, retired)
    return {
        "status": "ok",
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": digest({key: entry["label_sha256"] for key, entry in entries.items()}),
        "parent_dataset_sha256": previous["dataset_sha256"] if previous else None,
        "frame_count": len(entries),
        "withdrawn_frame_count": len(retired),
        "checked_labels": updated,
        "duplicate_labels": duplicates,
        "removed_labels": len(removals),
        "entries": entries,
        "retired": retired,
    }


def _check_entries(entries, retired):
    split_by_group, split_by_geometry, sources, active_geometries = {}, {}, set(), set()
    lineage = {entry["lineage_sha256"] for entry in chain(entries.values(), retired.values())}
    if len(lineage) > 1:
        raise MlpError("incompatible_method_or_energy_reference")
    for frame_id, entry in chain(entries.items(), retired.items()):
        row = entry["frame"]
        split = row["split"]
        for group in entry["groups"]:
            if split_by_group.setdefault(tuple(group), split) != split:
                raise MlpError(f"cross_split_{group[0]}_leakage", group[1])
        if split_by_geometry.setdefault(entry["geometry_sha256"], split) != split:
            raise MlpError("cross_split_duplicate_geometry", frame_id)
        if frame_id in entries:
            key = entry["periodic_geometry_sha256"]
            if key in active_geometries:
                raise MlpError("mlp_dataset_duplicate_periodic_geometry", frame_id)
            active_geometries.add(key)
        source = row["source"]["source_sha256"], row["source"]["source_frame_index"]
        if source in sources:
            raise MlpError("duplicate_source_frame", frame_id)
        sources.add(source)
