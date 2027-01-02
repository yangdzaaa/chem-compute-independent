"""Preview three flat surface layers around one declared adatom. No site inference."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from ase.geometry import find_mic, get_layers
from chem_compute_ml.json_records import parse_json_record
from chem_compute_vasp.modeling.adapters import snapshot_to_ase
from chem_compute_vasp.modeling.common import LocalModelCandidate

COLUMNS = [f"L{i}_{field}" for i in (1, 2, 3) for field in ("nearest_A", "tied_atoms", "offset_A")]


def features(atoms, anchor):
    """One minimum image per explicit substrate atom, not an infinite coordination count."""
    if not all(atoms.pbc[:2]) or atoms.cell.rank != 3 or abs(atoms.get_volume()) < 1e-8:
        raise ValueError("requires a nonsingular slab periodic along a,b")
    slab = atoms[[i for i in range(len(atoms)) if i != anchor]]
    if len(set(slab.numbers)) != 1:
        raise ValueError("requires a unary substrate")
    # Orient +normal toward positive fractional c; use the actual skew cell.
    normal = np.cross(*atoms.cell[:2])
    normal /= np.linalg.norm(normal)
    if normal @ atoms.cell[2] < 0:
        normal *= -1
    vectors, distances = find_mic(slab.positions - atoms.positions[anchor], atoms.cell, atoms.pbc)
    heights = vectors @ normal
    if max(heights) >= 0 or min(heights) <= -0.5 * (normal @ atoms.cell[2]):
        raise ValueError("expected one top-side adatom and slab within half the normal cell height")
    # Place the adatom at fractional c=0.5 to avoid cutting a layer at a periodic seam.
    slab.positions[:] = vectors + 0.5 * atoms.cell[2]
    tags, levels = get_layers(slab, (0, 0, 1), tolerance=0.01)
    if len(levels) < 3 or min(np.diff(levels)) < 0.5:
        raise ValueError("requires at least three well-separated flat layers")
    offsets = np.linalg.norm(vectors - heights[:, None] * normal, axis=1)
    values = []
    for layer in range(len(levels)-1, len(levels)-4, -1):
        mask = tags == layer
        d = distances[mask]
        if np.ptp(heights[mask]) > 0.01:
            raise ValueError("layer is not flat")
        values.extend([round(float(d.min()), 6), int(sum(d <= d.min()+1e-5)), round(float(offsets[mask].min()), 6)])
    return dict(zip(COLUMNS, values, strict=True))


def records(raw):
    batch = parse_json_record(raw.decode("utf-8"))
    items = batch["candidates"]
    if (batch["status"] != "ok" or batch["operation"] != "adsorbate_coverage_enumeration"
            or not 1 <= len(items) <= 128 or batch["candidate_count"] != len(items)):
        raise ValueError("expected a successful coverage enumeration of 1-128 candidates")
    for key in ("input_sha256", "output_sha256"):
        if batch[key] != sha256(json.dumps([v[key] for v in items], separators=(",", ":")).encode()).hexdigest():
            raise ValueError("candidate list digest mismatch")
    rows = {}
    for item in items:
        c = LocalModelCandidate.model_validate(item)
        s = c.structure
        sites = c.metadata.get("site_ids", [])
        if (c.operation != batch["operation"] or c.output_sha256 != s.content_sha256
                or c.candidate_id in rows or not isinstance(sites, list) or len(sites) != 1):
            raise ValueError("ambiguous candidate, site declaration or structure binding")
        for text in (c.candidate_id, c.source_structure_ref, sites[0]):
            if not isinstance(text, str) or not text or not text.isprintable() or not text[0].isalnum():
                raise ValueError("invalid identifier")
        roles = [v.role for v in s.atom_identity]
        if roles.count("adsorbate") != 1 or roles.count("substrate") != len(roles)-1:
            raise ValueError("requires exactly one declared adsorbate atom and substrate atoms")
        index = roles.index("adsorbate")
        atoms = snapshot_to_ase(s)
        rows[c.candidate_id] = dict(
            sample_id=c.candidate_id, structure_sha256=s.content_sha256, parent=c.source_structure_ref,
            anchor_index_0=index, anchor=s.species[index], pbc="".join("T" if p else "F" for p in s.pbc),
            split="preview", declared_initial_site=sites[0], **features(atoms, index),
        )
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("new_csv", type=Path)
    args = parser.parse_args()
    raw = args.result.read_bytes()
    rows = records(raw)
    with args.new_csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    refs = ["sha256:" + sha256(raw).hexdigest()]
    request = dict(
        dataset_id="surface.geometry.preview", source_path=str(args.new_csv.resolve()), source_refs=refs,
        split_strategy=dict(strategy_id="group", strategy="fixed_column", split_column="split",
                            method_profile_ref="parent-preview", source_refs=refs, group_columns=["parent"]),
        feature_recipe=dict(recipe_id="layer-mic-v1", feature_columns=COLUMNS, target_column="declared_initial_site",
                            method_profile_ref="ase.get_layers(001)+find_mic", source_refs=refs),
    )
    print(json.dumps(request, indent=2))


if __name__ == "__main__":
    main()
