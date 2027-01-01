"""Immutable revisions of AIMD-derived labels, before bounded local fitting."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpGeometry,
    MlpLabeledFrame,
    canonical_labels,
    check_qe_widths,
    cyclic_geometry_keys,
    digest,
    frame_groups,
    geometry_key,
    json_bytes,
    label_lineage,
    split_geometry_key,
)

DATASET_VERSION = "chem.compute.ml.labeled-dataset.v3"
_PREVIOUS_VERSION = "chem.compute.ml.labeled-dataset.v2"
MAX_DATASET_FRAMES = 100_000
MAX_SHARD_BYTES = 4_000_000
MAX_DATASET_BYTES = 384_000_000


def dataset_bucket(frame_id: str) -> str:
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
    if revision.get("dataset_version") not in {DATASET_VERSION, _PREVIOUS_VERSION}:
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
            or (
                "splits" in ref
                and Counter(row["frame"]["split"] for row in shard["entries"].values()) != ref["splits"]
            )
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


def dataset_quality(
    revision: JsonDict, directory: PinnedOutputDirectory, decode: Callable[[bytes], JsonDict], limit: int,
) -> JsonDict:
    """Scan one verified label shard at a time. Holdout labels stay blind."""
    from bisect import insort
    from math import hypot, isfinite
    from operator import itemgetter

    splits = ("train", "validation", "test")
    read: Callable[..., tuple[JsonDict, int]] = read_dataset_shards
    labels: Callable[..., tuple[Any, float, Any, Any]] = canonical_labels
    parents: dict[str, set[str]] = defaultdict(set)
    trajectories: dict[str, set[str]] = defaultdict(set)
    element_frames: dict[str, Counter[str]] = defaultdict(Counter)
    element_atoms: dict[str, Counter[str]] = defaultdict(Counter)
    element_parents: dict[tuple[str, str], set[str]] = defaultdict(set)
    classes: dict[str, Counter[str]] = defaultdict(Counter)
    unclassified: Counter[str] = Counter()
    peak_forces: list[JsonDict] = []
    size = 0
    for bucket in sorted(revision["shards"]):
        data, count = read(revision, directory, decode, buckets=[bucket])
        size += count
        if size > MAX_DATASET_BYTES:
            raise MlpError("mlp_dataset_capacity_exceeded")
        for frame_id, entry in data["entries"].items():
            row = entry["frame"]
            split = row["split"]
            parents[split].add(row["parent_id"])
            trajectories[split].add(row["trajectory_id"])
            species = row["geometry"]["species"]
            if row.get("structure_class") is None:
                unclassified[split] += 1
            else:
                classes[split][row["structure_class"]] += 1
            element_atoms[split].update(species)
            for element in set(species):
                element_frames[split][element] += 1
                element_parents[split, element].add(row["parent_id"])
            if split != "train":
                continue
            frame = MlpLabeledFrame.model_validate(row)
            _, _, forces, _ = labels(frame)
            index, norm = max(enumerate(hypot(*vector) for vector in forces), key=itemgetter(1))
            if not isfinite(norm):
                raise MlpError("nonfinite_force_norm", frame_id)
            item = dict(
                frame_id=frame_id, label_sha256=entry["label_sha256"], parent_id=frame.parent_id,
                source_ref=frame.source.source_ref, source_frame_index=frame.source.source_frame_index,
                geometry_atom_index=index, element=species[index], norm_ev_per_angstrom=norm,
            )
            insort(peak_forces, item, key=lambda record: (-record["norm_ev_per_angstrom"], record["frame_id"]))
            del peak_forces[limit:]
        del data
    summary = {}
    for split in splits:
        counts = classes[split]
        unknown = unclassified[split]
        total = sum(counts.values()) + unknown
        missing = counts.keys() - classes["train"].keys()
        names = sorted(counts, key=lambda key: (key not in missing, -counts[key], key))
        summary[split] = dict(
            frames=total, parents=len(parents[split]), trajectories=len(trajectories[split]),
            elements={
                element: dict(frames=frames, atoms=element_atoms[split][element],
                              parents=len(element_parents[split, element]))
                for element, frames in sorted(element_frames[split].items())
            },
            elements_absent_from_train=sorted(element_frames[split].keys() - element_frames["train"].keys()),
            unclassified_frames=unknown,
            structure_classes=[dict(name=name, frames=counts[name], absent_from_train=name in missing)
                               for name in names[:32]],
            omitted_classes=max(0, len(names) - 32), classes_absent_from_train=len(missing),
        )
    return dict(
        splits=summary, training_force_peaks=peak_forces, dataset_sha256=revision["dataset_sha256"],
        shard_bytes_read=size, model_executed=False,
        scope="All active frames; declared classes and parent IDs, not independent support. "
              "Unweighted training frame maxima in geometry order (zero-based). Neither rejection nor validation.",
    )


def dataset_publication_missing(revision, directory):
    """Check the objects published by this revision without decoding labels."""
    missing = False
    for field, changes in (("shards", "changed_shards"), ("identities", "changed_identities")):
        for bucket in revision[changes]:
            ref = revision[field][bucket]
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


def _write_objects(directory, pending):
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
    return written


def _prepare_dataset_shards(revision, previous, changed_ids):
    """Write affected immutable shards before the caller publishes the new revision."""
    refs = dict(previous["shards"]) if previous else {}
    touched = {dataset_bucket(frame_id) for frame_id in changed_ids}
    # An initial publication normally touches all 256 buckets. Partition once,
    # retaining references to existing entries instead of rehashing every ID
    # for each bucket. Include unchanged neighbors of edited or retired labels.
    grouped = {bucket: {"entries": {}, "retired": {}} for bucket in touched}
    if touched:
        for field in ("entries", "retired"):
            for frame_id, row in revision[field].items():
                bucket = dataset_bucket(frame_id)
                if bucket in grouped:
                    grouped[bucket][field][frame_id] = row
    pending = {}
    for bucket, shard in sorted(grouped.items()):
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
            "splits": dict(Counter(row["frame"]["split"] for row in shard["entries"].values())),
        }
    if sum(ref["bytes"] for ref in refs.values()) > MAX_DATASET_BYTES:
        raise MlpError("mlp_dataset_capacity_exceeded")
    return refs, pending


def _axis_probes(
    entries: JsonDict, candidates: Iterable[str], *, skip_split: str | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Read-only probes against the original geometry index, including retired labels."""
    for frame_id in candidates:
        entry = entries.get(frame_id)
        if entry is None or entry["frame"]["split"] == skip_split:
            continue
        row = entry["frame"]
        atoms = MlpGeometry.model_validate(row["geometry"]).to_ase()
        for key in cyclic_geometry_keys(atoms):
            yield key, row["split"], frame_id


def _check_axes(entries: JsonDict, retired: JsonDict) -> None:
    if not entries:
        return
    # Probe the smaller partitions unless a withdrawn entry (hash only)
    # makes a reverse lookup impossible.
    counts = Counter(row["frame"]["split"] for row in entries.values())
    dominant = counts.most_common(1)[0][0]
    if any(row["frame"]["split"] != dominant for row in retired.values()):
        dominant = None
    elif len(counts) == 1:
        return
    splits = {
        row["geometry_sha256"]: row["frame"]["split"]
        for row in chain(entries.values(), retired.values())
    }
    for key, split, frame_id in _axis_probes(entries, entries, skip_split=dominant):
        if splits.get(key, split) != split:
            raise MlpError("cross_split_duplicate_geometry", frame_id)


def _build_identity_refs(entries):
    _check_axes(entries, {})
    buckets = defaultdict(dict)
    for entry in entries.values():
        for identity, split in _identities(entry, True):
            hashed = digest(identity)
            values = buckets[hashed[:2]]
            prior = values.get(hashed)
            if prior is not None and (prior[0] != split or split == "unique"):
                kind = identity[0]
                code = {
                    "geometry": "cross_split_duplicate_geometry",
                    "periodic": "mlp_dataset_duplicate_periodic_geometry",
                    "source": "duplicate_source_frame",
                }.get(kind, f"cross_split_{kind.removeprefix('group_')}_leakage")
                raise MlpError(code, identity[1])
            values[hashed] = [split, 1 if prior is None else prior[1] + 1]
    refs, pending = {}, {}
    for bucket, values in sorted(buckets.items()):
        raw = json_bytes({"identity_bucket": bucket, "keys": values})
        if len(raw) > MAX_SHARD_BYTES:
            raise MlpError("mlp_dataset_identity_index_capacity_exceeded", bucket)
        ref = {"sha256": digest_bytes(raw), "bytes": len(raw)}
        refs[bucket] = ref
        pending[_shard_name(ref["sha256"])] = raw
    return refs, pending


def publish_dataset_shards(revision, directory, previous, changed_ids):
    refs, pending = _prepare_dataset_shards(revision, previous, changed_ids)
    return refs, _write_objects(directory, pending)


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


def _source_frame(entry):
    source = entry["frame"]["source"]
    return source["source_sha256"], source["source_frame_index"]


def _retain_source_identity(entry, prior):
    current, superseded = _source_frame(entry), _source_frame(prior)
    history = {tuple(source) for source in prior.get("superseded_sources", ())}
    history.add(superseded)
    history.discard(current)
    if history:
        entry["superseded_sources"] = [list(source) for source in sorted(history)]
        entry["groups"] = [
            list(group)
            for group in sorted(
                {tuple(group) for group in entry["groups"]}
                | {("source", source_sha) for source_sha, _ in history}
            )
        ]


def relabel_dataset_identity(dataset, *, include_known=True):
    """Read already-checked geometry and split identities without rebuilding atoms."""
    if dataset.get("dataset_version") not in {DATASET_VERSION, _PREVIOUS_VERSION}:
        raise MlpError("mlp_dataset_revision_required")
    known, holdout_groups, holdout_geometries = set(), set(), set()
    for frame_id, entry in chain(dataset["entries"].items(), dataset.get("retired", {}).items()):
        geometry = entry["geometry_sha256"]
        state = entry["electronic_state_sha256"]
        if include_known and state is not None and frame_id in dataset["entries"]:
            known.add((geometry, state))
        if entry["frame"]["split"] != "train":
            holdout_groups.update(map(tuple, entry["groups"]))
            holdout_geometries.add(geometry)
    return known, holdout_groups, holdout_geometries


def read_dataset_identities(revision, directory, decode):
    """Collect recorded identities with at most one full label shard in memory."""
    known, groups, geometries = set(), set(), set()
    bytes_read = 0
    for bucket in revision["shards"]:
        data, size = read_dataset_shards(revision, directory, decode, buckets=(bucket,))
        keys, reserved, structures = relabel_dataset_identity(data)
        known.update(keys)
        groups.update(reserved)
        geometries.update(structures)
        bytes_read += size
        if bytes_read > MAX_DATASET_BYTES:
            raise MlpError("mlp_dataset_capacity_exceeded")
        del data
    return (known, groups, geometries), bytes_read


def _edit_entries(rows, previous, expected, removals):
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
            _retain_source_identity(new, prior)
        entries[frame_id] = new
        updated += 1
    return entries, retired, updated, duplicates


def revise_dataset(rows, previous, expected, removals):
    """Validate and edit an in-memory label collection."""
    if previous is not None and previous.get("dataset_version") not in {DATASET_VERSION, _PREVIOUS_VERSION}:
        raise MlpError("mlp_dataset_revision_required")
    entries, retired, updated, duplicates = _edit_entries(rows, previous, expected, removals)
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
        for source in chain((_source_frame(entry),), map(tuple, entry.get("superseded_sources", ()))):
            if source in sources:
                raise MlpError("duplicate_source_frame", frame_id)
            sources.add(source)
    _check_axes(entries, retired)


def _identities(entry, active):
    split = entry["frame"]["split"]
    for kind, key in entry["groups"]:
        yield (f"group_{kind}", key), split
    yield ("geometry", entry["geometry_sha256"]), split
    if active:
        yield ("periodic", entry["periodic_geometry_sha256"]), "unique"
    for source in chain((_source_frame(entry),), map(tuple, entry.get("superseded_sources", ()))):
        yield ("source", *source), "unique"


def _identity_changes(before, entries, retired, frame_ids):
    changes = Counter()
    owners = {}
    for frame_id in sorted(frame_ids):
        if before is not None and frame_id in before["entries"]:
            changes.subtract(_identities(before["entries"][frame_id], True))
        active = frame_id in entries
        added = tuple(_identities((entries if active else retired)[frame_id], active))
        changes.update(added)
        owners.update((identity, frame_id) for identity, _ in added)
    return changes, owners


def _prepare_identities(directory, decode, previous, changes, owners, probes):
    buckets = defaultdict(list)
    checks = defaultdict(list)
    for key, split, frame_id in probes:
        hashed = digest(("geometry", key))
        checks[hashed[:2]].append((hashed, split, frame_id))
    for (key, split), amount in changes.items():
        if amount:
            hashed = digest(key)
            buckets[hashed[:2]].append((hashed, split, amount, key))
    refs = dict(previous.get("identities", {})) if previous else {}
    pending, bytes_read = {}, 0
    for bucket in sorted(buckets.keys() | checks.keys()):
        deltas = buckets[bucket]
        ref = refs.get(bucket)
        values = {}
        if ref is not None:
            values, size = _read_shard(directory, ref["sha256"], decode)
            if size != ref["bytes"] or values["identity_bucket"] != bucket:
                raise MlpError("mlp_dataset_invalid_identity_index", bucket)
            values = values["keys"]
            bytes_read += size
        for hashed, split, amount, key in sorted(deltas, key=lambda delta: delta[2]):
            old_split, old_count = values.get(hashed, (split, 0))
            if amount < 0 and (old_split != split or old_count < -amount):
                raise MlpError("mlp_dataset_invalid_identity_index", bucket)
            if old_split != split or (split == "unique" and old_count + amount > 1):
                kind = key[0]
                code = {
                    "geometry": "cross_split_duplicate_geometry",
                    "periodic": "mlp_dataset_duplicate_periodic_geometry",
                    "source": "duplicate_source_frame",
                }.get(kind, f"cross_split_{kind.removeprefix('group_')}_leakage")
                detail = key[1] if kind.startswith("group_") else owners[key]
                raise MlpError(code, detail)
            count = old_count + amount
            if count:
                values[hashed] = [split, count]
            else:
                del values[hashed]
        for hashed, split, frame_id in checks[bucket]:
            if hashed in values and values[hashed][0] != split:
                raise MlpError("cross_split_duplicate_geometry", frame_id)
        if not deltas:
            continue
        if not values:
            del refs[bucket]
            continue
        raw = json_bytes({"identity_bucket": bucket, "keys": values})
        if len(raw) > MAX_SHARD_BYTES:
            raise MlpError("mlp_dataset_identity_index_capacity_exceeded", bucket)
        ref = {"sha256": digest_bytes(raw), "bytes": len(raw)}
        refs[bucket] = ref
        pending[_shard_name(ref["sha256"])] = raw
    return refs, pending, bytes_read


def _changed_buckets(current, previous):
    return sorted(
        bucket for bucket, ref in current.items()
        if ref["sha256"] != previous.get(bucket, {}).get("sha256")
    )


def revise_published_dataset(rows, previous, expected, removals, directory, decode, *, cached=None):
    """Validate a single revision against the pinned label and identity partitions it touches."""
    selected, label_bytes = None, 0
    upgrading = previous is not None and previous.get("dataset_version") == _PREVIOUS_VERSION
    if previous is not None:
        ids = None if upgrading else {row["frame_id"] for row in rows} | set(removals) | expected.keys()
        selected, label_bytes = read_dataset_shards(previous, directory, decode, frame_ids=ids)
    entries, retired, updated, duplicates = _edit_entries(rows, selected, expected, removals)
    changed_ids = set(removals)
    changed_ids.update(
        frame_id for frame_id, entry in entries.items()
        if selected is None or selected["entries"].get(frame_id) is not entry
    )
    lineage = {entry["lineage_sha256"] for entry in chain(entries.values(), retired.values())}
    # Keep the exact width in the manifest for diagnostics on incremental
    # revisions without having to reopen an arbitrary historical shard.
    widths = {
        (entry["frame"]["source"].get("qe_smearing_contract") or {}).get("degauss_ry")
        for entry in chain(entries.values(), retired.values())
    }
    if previous and previous.get("lineage_sha256"):
        lineage.add(previous["lineage_sha256"])
        widths.add((previous.get("qe_smearing_contract") or {}).get("degauss_ry"))
    check_qe_widths(widths)
    width = next(iter(widths), None)
    if len(lineage) > 1:
        raise MlpError("incompatible_method_or_energy_reference")
    if previous is None:
        identity_refs, pending_index = _build_identity_refs(entries)
        index_bytes = 0
    else:
        indexed_ids = entries.keys() | retired.keys() if upgrading else changed_ids
        changes, owners = _identity_changes(
            None if upgrading else selected, entries, retired, indexed_ids
        )
        # Train-only history cannot conflict with a new train row. New
        # holdouts still probe all incoming keys after applying the deltas.
        train_only = not any(ref["holdouts"] for ref in previous["shards"].values())
        probes = _axis_probes(entries, indexed_ids, skip_split="train" if train_only else None)
        identity_refs, pending_index, index_bytes = _prepare_identities(
            directory, decode, previous, changes, owners, probes
        )
    indexed_ids = entries.keys() | retired.keys() if upgrading else changed_ids
    refs, pending_labels = _prepare_dataset_shards(
        {"entries": entries, "retired": retired}, previous, indexed_ids
    )
    frame_count = sum(ref["active"] for ref in refs.values())
    retired_count = sum(ref["retired"] for ref in refs.values())
    if frame_count + retired_count > MAX_DATASET_FRAMES:
        raise MlpError("mlp_dataset_capacity_exceeded")
    if cached is not None and (
        refs != cached["shards"] or identity_refs != cached["identities"]
    ):
        raise MlpError("mlp_dataset_recovery_binding_mismatch")
    label_bytes_written = _write_objects(directory, pending_labels)
    index_bytes_written = _write_objects(directory, pending_index)
    return {
        "status": "ok",
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": digest({bucket: ref["sha256"] for bucket, ref in refs.items()}),
        "parent_dataset_sha256": previous["dataset_sha256"] if previous else None,
        "lineage_sha256": next(iter(lineage), None),
        **({"qe_smearing_contract": dict(kind="gaussian", degauss_ry=width)} if width is not None else {}),
        "frame_count": frame_count,
        "withdrawn_frame_count": retired_count,
        "checked_labels": updated,
        "duplicate_labels": duplicates,
        "removed_labels": len(removals),
        "shards": refs,
        "identities": identity_refs,
        "changed_shards": _changed_buckets(refs, previous["shards"] if previous else {}),
        "changed_identities": _changed_buckets(
            identity_refs, previous.get("identities", {}) if previous else {}
        ),
        "shard_count": len(refs),
        "shard_bytes_written": label_bytes_written,
        "identity_index_bytes_written": index_bytes_written,
    }, label_bytes, index_bytes
