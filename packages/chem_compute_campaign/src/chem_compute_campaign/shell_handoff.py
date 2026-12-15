"""Replay whole-molecule shell assignments from retained trajectory frames."""

from collections import Counter
from io import StringIO

import numpy as np
from ase import Atoms
from ase.io import write


def _residence(mask, times):
    change = np.diff(mask.astype(int), prepend=0, append=0)
    start = np.flatnonzero(change == 1)
    end = np.flatnonzero(change == -1)
    complete = (start > 0) & (end < len(mask))
    duration = times[end[complete]] - times[start[complete]]
    return dict(
        events=len(start),
        rebindings=max(0, len(start) - 1),
        complete_events=len(duration),
        left_censored=bool(mask[0]),
        right_censored=bool(mask[-1]),
        mean_complete_residence_ps=float(duration.mean()) if len(duration) else None,
        longest_observed_span_ps=float((times[end - 1] - times[start]).max())
        if len(start)
        else None,
    )


def verify_shell(md):
    r = md.result
    shell = r.shell
    groups = [m.atom_indices for m in r.molecules]
    center = shell["center"]
    radius = shell["radius_nm"]
    if (
        not groups
        or center not in md.surface
        or not r.snapshots
        or sorted(md.surface + [i for g in groups for i in g]) != list(range(len(md.symbols)))
    ):
        raise ValueError("complete_shell_partition_and_snapshots_required")
    masks = []
    for i, f in enumerate(r.snapshots):
        if (
            not hasattr(f, "whole_xyz_nm")
            or not 0 < radius <= 0.5 / np.linalg.norm(np.linalg.inv(f.cell()), axis=1).max()
            or (
                i
                and hasattr(f, "joined_frame")
                and (
                    f.joined_frame != r.snapshots[i - 1].joined_frame + 1
                    or f.step <= r.snapshots[i - 1].step
                )
            )
        ):
            raise ValueError("shell_geometry_or_restart_gap")
        atoms = Atoms(md.symbols, positions=f.xyz_nm, cell=f.cell(), pbc=True)
        distances = atoms.get_distances(center, range(len(md.symbols)), mic=True)
        masks.append([distances[g].min() <= radius for g in groups])
    active = np.asarray(masks)
    counts = active.sum(1)
    joint = active @ np.array(
        [[len(set(g) & set(idx)) for idx in (md.carbon, md.nitrogen)] for g in groups]
    )
    residence = [
        dict(atom_indices=g, **_residence(mask, np.asarray(r.time_ps)))
        for g, mask in zip(groups, active.T, strict=True)
    ]
    if (
        counts.tolist() != shell["coordination"]
        or joint.tolist() != shell["joint_counts"]
        or residence != shell["residence"]
        or shell["entries"] != int((np.diff(active.astype(int), axis=0) == 1).sum())
        or shell["exits"] != int((np.diff(active.astype(int), axis=0) == -1).sum())
    ):
        raise ValueError("shell_population_or_residence_mismatch")
    states = [tuple(row) for row in np.column_stack([counts, joint]).tolist()]
    mode = Counter(states).most_common(1)[0][0]
    index = min(
        (i for i, v in enumerate(states) if v == mode), key=lambda i: abs(i - (len(states) - 1) / 2)
    )
    selected = shell["representative"]
    frame = r.snapshots[index]
    expected = sorted(
        md.surface + [j for g, on in zip(groups, active[index], strict=True) if on for j in g]
    )
    if (
        not selected
        or selected["frame"] != index
        or selected["time_ps"] != frame.time_ps
        or selected["atom_indices"] != expected
        or selected.get("seed", r.seed) != r.seed
        or not np.array_equal(selected["cell_nm"], frame.cell())
    ):
        raise ValueError("unverified_shell_representative")
    atoms = Atoms(md.symbols, positions=frame.whole_xyz_nm, cell=frame.cell(), pbc=True)
    for group in groups:
        vectors = atoms.get_distances(center, group, mic=True, vector=True)
        k = int(np.linalg.norm(vectors, axis=1).argmin())
        atoms.positions[group] += atoms.positions[center] + vectors[k] - atoms.positions[group[k]]
    if np.shape(selected["xyz_nm"]) != (len(expected), 3) or not np.allclose(
        atoms.positions[expected], selected["xyz_nm"], rtol=0, atol=1e-7
    ):
        raise ValueError("shell_coordinate_mismatch")
    return dict(
        frame=index,
        seed=r.seed,
        residence=residence,
        groups=groups,
        center=center,
        radius_nm=radius,
        duplicates_removed=r.duplicates_removed,
        concentration_mol_L={k: getattr(r, k).mol_L for k in ("C", "N")},
    )


def select_shell(data, runs, source):
    if set(data) - {"md_analysis", "shell_seed", "center", "target", "cutoff_angstrom"} or data[
        "target"
    ] not in {"dft", "aimd"}:
        raise ValueError("ambiguous_shell_request")
    reports = [verify_shell(md) for md in runs]
    i = [r["seed"] for r in reports].index(data["shell_seed"])
    md = runs[i]
    report = reports[i]
    if any(any(r[k] != report[k] for k in ("groups", "center", "radius_nm")) for r in reports) or (
        md.particle_ids[report["center"]] != data["center"]
        or not np.isclose(data["cutoff_angstrom"], report["radius_nm"] * 10)
    ):
        raise ValueError("inconsistent_shell_selection")
    r = md.result
    frame = r.snapshots[report["frame"]]
    selected = r.shell["representative"]
    indices = selected["atom_indices"]
    atoms = Atoms(
        [md.symbols[j] for j in indices],
        positions=np.asarray(selected["xyz_nm"]) * 10,
        cell=frame.cell() * 10,
        pbc=True,
    )
    output = StringIO()
    write(output, atoms, format="vasp", sort=False)
    meta = frame.model_dump(exclude={"xyz_nm", "whole_xyz_nm"})
    if not source.get("independent_replicas_ref"):
        meta.pop("concentration_replica_sem_mol_L", None)
    return dict(
        type=data["target"],
        center=data["center"],
        time_ps=frame.time_ps,
        poscar=output.getvalue(),
        poscar_unit="angstrom",
        geometry_only=True,
        particle_ids=[md.particle_ids[j] for j in indices],
        selection="explicit_replica_modal_shell",
        md_source=dict(
            source,
            selected_frame=meta,
            selected_replica_index=i,
            shell=reports,
            sampling_limit="one modal frame per replica; censored events excluded from residence mean",
        ),
    )
