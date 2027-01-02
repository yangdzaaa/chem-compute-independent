"""Portable concentration reports from fresh or previously captured interface observations."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .aimd_sampling_export import _write_new_bundle, static_geometry, static_order
from .archive_bytes import read_pinned
from .bias_report import _style
from .interface_profile_statistics import Record, capture_profile, summarize
from .msd_comparison import ObservationKeys, observation_keys

_LIMIT = 32 * 1024**2
_RDF_PAIR_FIELDS = ("reference_atoms", "eligible_neighbors_per_reference", "matches_reference_selection")


def read_saved_result(
    source: Record, resolve: Callable[[str], Path], *, kind: str = "profile"
) -> Record:
    """Verify exactly the bytes decoded, without reserving the whole limit per read."""
    data = read_pinned(
        resolve(source["path"]),
        source["sha256"],
        _LIMIT,
        error=f"saved {kind} SHA-256 mismatch",
        size_error=f"saved {kind} exceeds 32 MiB",
    )
    raw = json.loads(data)
    if isinstance(raw, dict):
        raw = raw.get("result", raw)
    if not isinstance(raw, dict):
        raise ValueError(f"expected saved {kind} result")
    return raw


def saved_results(
    saved: list[Record], resolve: Callable[[str], Path], *, kind: str = "profile"
) -> list[Record]:
    return [read_saved_result(source, resolve, kind=kind) for source in saved]


def snapshot_topology(path: str, identity: list[str | int], mapping: list[Record] | None) -> Record:
    """Read only a fresh, project-resolved topology. Never follow paths in saved receipts."""
    import mdtraj as md  # type: ignore[import-untyped]

    from .trajectory_stream import _identity

    if identity != _identity(path):
        raise ValueError("snapshot topology changed during analysis")
    top = md.load_topology(path)
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if identity != _identity(path):
        raise ValueError("snapshot topology changed during analysis")
    labels = [(a.residue.name, a.name) for a in top.atoms]
    elements = None
    if mapping is not None:
        assignments = {(row["residue_name"], row["atom_name"]): row["element"] for row in mapping}
        if len(mapping) != len(assignments) or set(assignments) != set(labels):
            raise ValueError(
                "snapshot_elements must cover each parsed residue_name and atom_name pair exactly once"
            )
        elements = [assignments[label] for label in labels]
    return dict(path=path, sha256=digest, top=top, elements=elements)


def _order_file(
    topology: Record,
    run: Record,
    filename: str,
) -> tuple[list[str], tuple[str, bytes], Record]:
    from ase.data import atomic_numbers

    top = topology.get("top")
    elements = topology.get("elements")
    ids = run.get("lammps_ids")
    if top is None:
        evidence = run["lammps_dump_order"]
        elements = run["snapshot_elements"]
        count = evidence["particles"]
        if (
            not ids
            or len(ids) != count
            or ids != sorted(set(ids))
            or ids[0] <= 0
            or hashlib.sha256(json.dumps(ids).encode()).hexdigest() != evidence["sorted_ids_sha256"]
            or hashlib.sha256(" ".join(elements).encode()).hexdigest()
            != evidence["ordered_symbols_sha256"]
        ):
            raise ValueError("snapshot mapping conflicts with embedded LAMMPS order")
        source = dict(
            element_source="checked_lammps_dump_order",
            sorted_ids_sha256=evidence["sorted_ids_sha256"],
        )
    else:
        count = top.n_atoms
        source = dict(
            topology_sha256=topology["sha256"],
            element_source="checked_lammps_order" if ids is not None else "declared_label_mapping",
        )
    if ids is not None and top is not None:
        if len(ids) != count or (elements is not None and elements != run["snapshot_elements"]):
            raise ValueError("snapshot mapping conflicts with checked LAMMPS elements or IDs")
        elements = run["snapshot_elements"]
    if (
        not elements
        or len(elements) != count
        or any(not atomic_numbers.get(name) for name in elements)
    ):
        raise ValueError(
            "classical extracts require snapshot_elements with physical element symbols; force-field names are not elements"
        )
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "topology_index",
            "residue_index",
            "residue_number",
            "residue_name",
            "atom_name",
            "serial",
            "lammps_id",
            "element",
        ]
    )
    for i, element in enumerate(elements):
        if top is None:
            assert ids is not None  # verified against dump order above
            writer.writerow([i, None, None, None, element, ids[i], ids[i], element])
            continue
        a = top.atom(i)
        writer.writerow(
            [
                a.index,
                a.residue.index,
                a.residue.resSeq,
                a.residue.name,
                a.name,
                a.serial,
                ids[a.index] if ids is not None else None,
                elements[a.index],
            ]
        )
    return (
        elements,
        (filename, stream.getvalue().encode()),
        dict(
            atom_order_file=filename,
            **source,
            coordinate_scope="Analyzed coordinates, not molecule reconstruction or a restart. No velocities, charges, topology bonds or energies in extxyz.",
        ),
    )


def _molecule_file(
    request: Record, frames: list[Record], rows: list[Record], names: list[str], stem: str,
) -> tuple[str, bytes]:
    """Export one declared bonded group alongside its unchanged periodic parent frames."""
    from ase import Atoms
    from ase.io import write

    from .msd_sites import expand_blocks

    ids = request["particle_ids"]
    first = frames[0].get("whole_molecules", [])
    group = next((i for i, mol in enumerate(first) if mol["particle_ids"] == ids), None)
    if group is None:
        raise ValueError("snapshot_molecule_ids must match one complete ordered molecular group")
    if request["molecules"]:
        definition = request["molecules"][group]
    else:
        definition, = expand_blocks(request["blocks"], len(names), anchor=ids[0])
    from .slab_exchange import molecule_selection

    selection = molecule_selection(request, frames, group, definition)
    filename = stem + "-molecule.extxyz"
    stream = io.StringIO()
    for frame, row, ref in zip(frames, rows, request["sources"], strict=True):
        mol = frame["whole_molecules"][group]
        if mol["particle_ids"] != ids or ref["topology_sha256"] != row["topology_sha256"]:
            raise ValueError("snapshot molecular identity mismatch")
        info = dict(
            md_step=frame["step"], md_time_ps=frame["time_ps"], scope="isolated_molecule",
            **selection,
            **{k: v for k, v in ref.items() if k not in ("time_ps", "slab_event") and v is not None},
        )
        atoms = Atoms(
            [names[i] for i in ids], positions=np.asarray(mol["positions_nm"]) * 10,
            pbc=False, info=info,
        )
        atoms.new_array("topology_index", np.asarray(ids, dtype=np.int64))
        write(stream, atoms, format="extxyz", write_results=False)
        row["isolated_molecule"] = dict(
            file=filename, file_frame=row["file_frame"], particle_ids=ids,
            segment_sha256=ref["segment_sha256"], definition=definition, **selection,
            unit="Angstrom", pbc=False,
            scope="Single bonded image, not the periodic system or a restart. No environment, charge or spin assigned.",
        )
    return filename, stream.getvalue().encode()


def _snapshots(
    raw: Record,
    condition: int,
    topology: Record | None,
    engine: str | None,
    species: list[str] | None,
) -> tuple[list[tuple[str, Any]], list[Record]]:
    from ase import Atoms
    from ase.io import write

    files: list[tuple[str, Any]] = []
    index = []
    for replica, run in enumerate(raw.get("replicas", [raw])):
        frames = run.get("indexed_snapshots") or run.get("snapshots")
        if not frames:
            raise ValueError("snapshot export needs full extracted frames in each run")
        stream = io.StringIO()
        stem = f"snapshots-{condition}-{replica}"
        filename = stem + ".extxyz"
        info_source: Record = {}
        if topology is None:
            if run.get("source_format") not in ("extxyz", "vasp-xdatcar"):
                raise ValueError(
                    "classical extracts require fresh trajectory input and checked topology"
                )
            names = frames[0]["atom_names"]
        else:
            names, order_file, info_source = _order_file(topology, run, stem + "-order.csv")
            files.append(order_file)
        digest = hashlib.sha256(" ".join(names).encode()).hexdigest()
        if engine and len(frames) > 128:
            raise ValueError("at most 128 static geometries per run")
        order = static_order(names, species)
        for local, frame in enumerate(frames):
            if topology is None:
                matched = digest == run["ordered_symbols_sha256"] and names == frame["atom_names"]
            elif "dump_paths" in topology:
                matched = (
                    frame["topology"] == topology["dump_paths"][replica]
                    and frame["atom_names"] == names
                    and frame["atom_serials"] == run["lammps_ids"]
                )
            else:
                matched = frame["topology"] == topology["path"]
            if (
                not matched
                or frame["atom_indices"] != list(range(len(names)))
                or frame["nm_to_angstrom"] != 10
                or frame.get("seed") != run.get("seed")
            ):
                raise ValueError("snapshot atom order, units or seed mismatch")
            xyz = np.asarray(frame["xyz_nm"], dtype=float)
            cell = np.asarray(frame["cell_nm"], dtype=float)
            if (
                xyz.shape != (len(names), 3)
                or cell.shape != (3, 3)
                or not np.isfinite(xyz).all()
                or not np.isfinite(cell).all()
                or np.linalg.det(cell) <= 0
            ):
                raise ValueError("invalid periodic snapshot")
            info = dict(md_step=frame["step"], md_time_ps=frame["time_ps"])
            if frame.get("seed") is not None:
                info["seed"] = frame["seed"]
            atoms = Atoms(names, positions=xyz * 10, cell=cell * 10, pbc=True, info=info)
            if topology is not None:
                append_array: Callable[[str, np.typing.NDArray[np.int64]], None] = atoms.new_array
                append_array("topology_index", np.arange(len(names), dtype=np.int64))
                if "lammps_ids" in run:
                    append_array("lammps_id", np.asarray(run["lammps_ids"], dtype=np.int64))
            write(stream, atoms, format="extxyz", write_results=False)
            index.append(
                dict(
                    **info_source,
                    **(
                        {"source_segment": frame["source_segment"]}
                        if "source_segment" in frame
                        else {}
                    ),
                    file=filename,
                    file_frame=local,
                    ordered_symbols_sha256=digest,
                    **{
                        k: frame[k]
                        for k in (
                            "seed",
                            "source_path",
                            "source_frame",
                            "joined_frame",
                            "frame",
                            "step",
                            "time_ps",
                        )
                    },
                )
            )
            if engine:
                geometry, payload = static_geometry(
                    atoms, f"{stem}-{local}", engine, species, order
                )
                files.append((geometry["filename"], payload))
                if order is not None and len(names) > 128:
                    mapping_name = stem + "-permutations.json"
                    mapping = {
                        k: geometry.pop(k)
                        for k in ("label_to_source_atom_index", "source_to_label_atom_index")
                    }
                    if local == 0:
                        files.append((mapping_name, json.dumps(mapping, sort_keys=True).encode()))
                    geometry["permutation_file"] = mapping_name
                geometry["scope"] = (
                    "Geometry only, not an input deck, calculated label or AIMD store identity."
                )
                index[-1]["static_geometry"] = geometry
        files.append((filename, stream.getvalue().encode()))
        if topology and "molecule_export" in topology:
            files.append(_molecule_file(topology["molecule_export"], frames, index, names, stem))
    return files, index


def _rdf_selection(radial: Record) -> tuple:
    """Keep pair direction, ignoring index order and site-summary display order."""
    return tuple(
        (
            frozenset(radial[group]),
            frozenset(tuple(sorted(site.items())) for site in radial["site_summary"][group]),
        )
        for group in ("reference", "neighbors")
    )


def _series_label(row: Record, data: Record) -> str:
    label = row["label"]
    if row.get("matches_reference_selection") is False:
        label += " [different sites]"
    return label if data["sem_kind"] == "unavailable" else f"{label} ({data['sem_kind']} SEM)"


def _plot(rows: list[Record], key: str) -> ScientificPlot:
    radial = key in {"g_r", "coordination"}
    y_label = {"g_r": "g(r)", "coordination": "Coordination number"}.get(
        key, "Atomic concentration"
    )
    unit = "1" if radial else "mol/L"
    charge = key in {"density_e_nm3", "cumulative_e_nm2"}
    if charge:
        y_label, unit = (
            ("Signed charge density", "e/nm³")
            if key == "density_e_nm3" else ("Cumulative areal charge", "e/nm²")
        )
    datasets = []
    palette = ["#11658C", "#BB491C", "#2A804E", "#864895"]
    for i, row in enumerate(rows):
        edges = np.asarray(row["edges_nm"])
        centers = edges[1:] if key == "coordination" else (edges[:-1] + edges[1:]) / 2
        if key == "cumulative_e_nm2":
            centers = edges
        data = row[key]
        values, errors = (
            (data["mean"], data["sem"]) if radial or charge else (data["mol_L"], data["sem_mol_L"])
        )
        points = [
            dict(x=x, y=y, error=error, point_id=f"condition-{i}-bin-{j}")
            for j, (x, y, error) in enumerate(zip(centers, values, errors, strict=True))
        ]
        datasets.append(
            dict(
                dataset_id=f"condition-{i}",
                label=_series_label(row, data),
                x_unit="nm",
                y_unit=unit,
                points=points,
                style=dict(color=palette[i % len(palette)], marker="circle", marker_size_pt=5, width_pt=1.6),
                source=dict(
                    engine="md_analysis_interface",
                    source_sha256=row["profile_sha256"],
                    source_ref={"file": row["profile_file"]},
                    data_note="Directed pair g(r) at shell midpoints; cumulative coordination at upper edges. Missing SEM unavailable."
                    if radial
                    else "Integrated charge from the first recorded edge. Missing SEM unavailable."
                    if key == "cumulative_e_nm2"
                    else "Layer means at bin centers. Missing errors are unavailable. Independence not verified.",
                ),
            )
        )
    layer = rows[0].get("layer_nm") if radial else None
    return ScientificPlot.model_validate(
        dict(
            figure_id=f"layer-cn-{key}" if layer else f"rdf-{key}" if radial else f"density-{key}",
            title=f"C-N {rows[0]['geometry']} {layer[0]:g} to {layer[1]:g} nm: {y_label} ({rows[0]['weighting']})"
            if layer
            else f"{y_label} ({rows[0]['weighting']})"
            if radial or charge
            else f"{key} atomic concentration ({rows[0]['weighting']})",
            x_axis=dict(
                label="Radius" if radial else "Signed surface distance",
                unit="nm",
                bounds=[min(r["edges_nm"][0] for r in rows), max(r["edges_nm"][-1] for r in rows)],
            ),
            y_axis=dict(label=y_label, unit=unit),
            style=_style() | {"show_legend": True},
            datasets=datasets,
        )
    )


def _population_files(rows: list[Record]) -> list[tuple[str, bytes]]:
    """Only overlay equal physical shell definitions, never interpolate discrete states."""
    groups: dict[tuple[float, bool], list[Record]] = {}
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "condition",
            "cutoff_nm",
            "inclusive",
            "neighbors",
            "weighting",
            "probability",
            "replica_sem",
            "replicas",
            *_RDF_PAIR_FIELDS,
        ]
    )
    for i, row in enumerate(rows):
        data = row.get("coordination_population")
        if not data:
            continue
        cutoff = data["cutoff_nm"]
        inclusive = data["inclusive"]
        points = []
        for n, p, sem in zip(data["neighbors"], data["mean"], data["sem"], strict=True):
            writer.writerow(
                [
                    row["label"], cutoff, inclusive, n, row["weighting"], p, sem, row["replica_count"],
                    *(row[k] for k in _RDF_PAIR_FIELDS),
                ]
            )
            points.append(dict(x=n, y=p, error=sem, point_id=f"condition-{i}-count-{n}"))
        groups.setdefault((cutoff, inclusive), []).append(
            dict(
                dataset_id=f"condition-{i}",
                label=_series_label(row, data),
                x_unit="1",
                y_unit="1",
                points=points,
                style=dict(width_pt=1.4),
                source=dict(
                    engine="md_analysis_interface",
                    source_sha256=row["profile_sha256"],
                    source_ref={"file": row["profile_file"]},
                    data_note="Observed atom counts at the original cutoff. Unobserved counts are not excluded states. Check selections and independence.",
                ),
            )
        )
    if not groups:
        return []
    files = [("coordination-population.csv", stream.getvalue().encode())]
    transitions = io.StringIO(newline="")
    fields = [
        "intervals",
        "entries",
        "exits",
        "turnover_intervals",
        "left_censored",
        "right_censored",
        "complete_spells",
        "mean_complete_residence_ps",
    ]
    examples = [
        "before_frame",
        "after_frame",
        "before_ps",
        "after_ps",
        "example_entering_atom",
        "example_leaving_atom",
        "before_step",
        "after_step",
        "example_entering_lammps_id",
        "example_leaving_lammps_id",
    ]
    writer = csv.writer(transitions)
    for row in rows:
        for run in row["runs"]:
            exchange = run.get("neighbor_exchange")
            if exchange is None:
                continue
            if transitions.tell() == 0:
                writer.writerow([
                    "condition", "seed", "reference_atom", "cutoff_nm", "inclusive",
                    "sampling_tick_ps", "observed_duration_ps", *fields,
                    "lower_ps", "upper_ps", *examples,
                ])
            policy = row["coordination_population"]
            bounds = exchange["mean_complete_residence_bounds_ps"] or [None, None]
            example = exchange.get("first_turnover", {})
            writer.writerow([
                row["label"], run.get("seed"), run["reference_atom"],
                policy["cutoff_nm"], policy["inclusive"],
                run["sampling_tick_ps"], run["observed_duration_ps"],
                *(exchange[k] for k in fields), *bounds, *(example.get(k) for k in examples),
            ])
    if transitions.tell():
        files.append(("neighbor-exchange.csv", transitions.getvalue().encode()))
    for idx, ((cutoff, inclusive), datasets) in enumerate(groups.items()):
        slug = "coordination-population" + (f"-{idx}" if len(groups) > 1 else "")
        relation = "<=" if inclusive else "<"
        plot = ScientificPlot.model_validate(
            dict(
                figure_id=slug,
                kind="bar",
                title=f"Neighbors: r {relation} {cutoff} nm ({rows[0]['weighting']})",
                x_axis=dict(label="Atom neighbors per reference", unit="1"),
                y_axis=dict(label="Probability", unit="1"),
                style=_style() | {"show_legend": True},
                datasets=datasets,
            )
        )
        files.extend(
            [
                (slug + ".plot.json", plot.model_dump_json().encode()),
                (slug + ".png", render_plot(plot, dpi=160)),
            ]
        )
    return files


def _csv(rows: list[Record]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    if rows[0].get("detail") == "rdf":
        pair_fields = _RDF_PAIR_FIELDS if "matches_reference_selection" in rows[0] else ()
        writer.writerow(
            [
                "condition",
                "weighting",
                "replicas",
                "left_nm",
                "right_nm",
                "mid_nm",
                "g_r",
                "g_r_sem",
                "coordination_at_right",
                "coordination_sem",
                "sem_kind",
                *pair_fields,
                *(
                    ["geometry", "layer_left_nm", "layer_right_nm", "upper_inclusive"]
                    if "layer_nm" in rows[0]
                    else []
                ),
            ]
        )
        for row in rows:
            edges = row["edges_nm"]
            g, cn = row["g_r"], row["coordination"]
            for j, left in enumerate(edges[:-1]):
                right = edges[j + 1]
                writer.writerow(
                    [
                        row["label"],
                        row["weighting"],
                        row["replica_count"],
                        left,
                        right,
                        (left + right) / 2,
                        g["mean"][j],
                        g["sem"][j],
                        cn["mean"][j],
                        cn["sem"][j],
                        g["sem_kind"],
                        *(row[k] for k in pair_fields),
                        *(
                            [row["geometry"], *row["layer_nm"], row["upper_inclusive"]]
                            if "layer_nm" in row
                            else []
                        ),
                    ]
                )
        return stream.getvalue().encode()
    writer.writerow(
        [
            "condition",
            "marker",
            "bin",
            "left_nm",
            "right_nm",
            "mol_L",
            "number_nm3",
            "sem_mol_L",
            "sem_kind",
            "effective_sample_count",
            "delta_mol_L",
            "weighting",
            "replicas",
        ]
    )
    for row in rows:
        for key in ("C", "N"):
            data = row[key]
            for j, y in enumerate(data["mol_L"]):
                writer.writerow(
                    [
                        row["label"],
                        key,
                        j,
                        *row["edges_nm"][j : j + 2],
                        y,
                        data["number_nm3"][j],
                        data["sem_mol_L"][j],
                        data["sem_kind"],
                        data["effective_sample_count"][j],
                        data["delta_mol_L"][j] if data.get("delta_mol_L") is not None else None,
                        row["weighting"],
                        row["replica_count"],
                    ]
                )
    return stream.getvalue().encode()


def compare_profiles(
    raw: Iterable[Record],
    sources: list[Record],
    destination: Path | None,
    *,
    selection: Record | None = None,
    export_snapshots: bool = False,
    snapshot_topology_data: Record | None = None,
    static_geometry_format: str | None = None,
    vasp_species_order: list[str] | None = None,
    msd_comparison: Record | None = None,
    profile_weighting: str = "frame",
    profile_edges_nm: list[float] | None = None,
    profile_layer_cn_nm: list[float] | None = None,
    profile_residence_marker: str | None = None,
    profile_hydrogen_triple: list[int] | None = None,
    profile_hydrogen_pair: list[int] | None = None,
    residence_horizon_ps: float | None = None,
    single_run_sem: str = "block",
    save_resume_state: bool = False,
    rdf_progress: list[Record] | None = None,
    profile_alignment: bool = False,
) -> Record:
    if static_geometry_format and not export_snapshots:
        raise ValueError("static_geometry_format requires export_snapshots")
    if bool(vasp_species_order) != (static_geometry_format == "vasp"):
        raise ValueError("supply vasp_species_order exactly for static_geometry_format=vasp")
    labels = [s["label"].strip() for s in sources]
    if len(set(labels)) != len(labels) or not all(labels):
        raise ValueError("need distinct nonempty condition labels")
    results = iter(raw)
    result = next(results, None)
    if result is None or not labels:
        raise ValueError("need one measured result per condition")
    resume_state = result.get("resume_state") if save_resume_state else None
    alignment_only = result.get("detail") == "alignment"
    hydrogen = result.get("detail") == "hydrogen"
    radial = result.get("detail") == "rdf"
    motion_only = result.get("detail") == "msd"
    profile_alignment = profile_alignment or alignment_only
    pair_runs: list[list[Record]] = []
    if profile_hydrogen_pair is not None and (not hydrogen or profile_hydrogen_triple is not None):
        raise ValueError("profile_hydrogen_pair requires hydrogen detail without profile_hydrogen_triple")
    if not hydrogen and profile_hydrogen_triple is not None:
        raise ValueError("profile_hydrogen_triple requires hydrogen detail")
    if residence_horizon_ps is not None and (not hydrogen or profile_hydrogen_pair is not None):
        raise ValueError("saved residence horizon requires a hydrogen triple profile")
    if motion_only and not msd_comparison:
        msd_comparison = dict(basis="nonaffine", component="total")
    rows: list[Record] = []
    sample_sets: dict[str, list[ObservationKeys]] = {}
    reference_sites = None
    files: list[tuple[str, Any]] = []
    traces: list[tuple[str, Record]] = []
    for i, label in enumerate(labels):
        if i:
            result = next(results, None)
            if result is None:
                raise ValueError("need one measured result per condition")
        detail = result.get("detail")
        if (detail == "alignment") != alignment_only or (alignment_only and msd_comparison):
            raise ValueError("compare standalone alignment separately from other profiles")
        if (detail == "hydrogen") != hydrogen or (hydrogen and (msd_comparison or export_snapshots)):
            raise ValueError("compare hydrogen separately from MSD, RDF, density or snapshots")
        if (detail == "rdf") != radial or (radial and msd_comparison):
            raise ValueError("compare bulk RDF separately from density or MSD profiles")
        if (detail == "msd") != motion_only:
            raise ValueError("compare standalone MSD separately from density profiles")
        try:
            profile = capture_profile(result, selection, profile_alignment=profile_alignment)
            row = summarize(
                profile,
                label,
                profile_weighting,
                profile_edges_nm,
                single_run_sem,
                profile_hydrogen_triple,
                profile_hydrogen_pair,
            )
            if profile_residence_marker is not None:
                from .msd_region_profile import residence_curves

                measured_residence = residence_curves(profile, profile_residence_marker)
                if rows and rows[0]["residence_lags"]["layer_nm"] != measured_residence["layer_nm"]:
                    raise ValueError("different outer edges in residence profiles")
                row["residence_lags"] = measured_residence
            if profile_layer_cn_nm is not None:
                from .interface_profile_statistics import layer_cn

                measured = layer_cn(profile, profile_layer_cn_nm, profile_weighting)
                if rows and any(
                    rows[0]["layer_CN"][k] != measured[k] for k in ("geometry", "upper_inclusive")
                ):
                    raise ValueError(
                        "cannot mix layer C-N geometries or upper boundary conventions"
                    )
                row["layer_CN"] = measured
            if residence_horizon_ps is not None:
                from .hydrogen_profile import replay_horizon

                replay_horizon(row, profile["replicas"], residence_horizon_ps)
            if profile_hydrogen_pair is not None and destination is not None:
                pair_runs.append(profile["replicas"])
            if profile_alignment:
                from .alignment_report import describe
                from .alignment_stream import SCOPE

                row["alignment_scope"] = SCOPE
                for meta, run in zip(row["runs"], profile["replicas"], strict=True):
                    fit = run["aligned"]
                    if len(traces) >= 16:
                        raise ValueError("alignment comparison supports up to 16 runs")
                    if traces:
                        first = traces[0][1]["aligned"]
                        if (
                            set(fit["indices"]) != set(first["indices"])
                            or fit["image_policy"] != first["image_policy"]
                            or (
                                fit["image_policy"] == "first_atom_minimum_image"
                                and fit["indices"][0] != first["indices"][0]
                            )
                        ):
                            raise ValueError("alignment requires matching fit atoms and image policy")
                    meta["alignment"] = describe(run)
                    traces.append((label, run))
            if msd_comparison:
                from .msd_comparison import compare_msd, normal_axis_status

                motion = compare_msd(profile["replicas"], **msd_comparison)
                if "normal_axis_status" in motion:
                    reference = rows[0]["msd_comparison"]["replicas"] if rows else []
                    motion["axis_vs_reference"] = normal_axis_status(reference + motion["replicas"])
                row["msd_comparison"] = motion
            if radial:
                sites = _rdf_selection(profile["replicas"][0]["rdf"])
                if not rows:
                    reference_sites = sites
                row["matches_reference_selection"] = sites == reference_sites
            if radial or msd_comparison:
                sample_sets[label] = [observation_keys(run) for run in profile["replicas"]]
                row["shared_source_with"] = []
            if export_snapshots:
                snapshots, row["snapshot_index"] = _snapshots(
                    result, i, snapshot_topology_data, static_geometry_format, vasp_species_order
                )
                files.extend(snapshots)
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError(f"invalid saved profile or snapshot: {exc}") from exc
        if rdf_progress is not None:
            row["rdf_progress"] = rdf_progress[i]
        row["source"] = sources[i]
        row["shared_geometry"] = []
        for prior in rows:
            if (radial or msd_comparison) and any(
                a.overlaps(b) for a in sample_sets[label] for b in sample_sets[prior["label"]]
            ):
                row["shared_source_with"].append(prior["label"])
                prior["shared_source_with"].append(label)
            fingerprints = {r.get("sampled_geometry_sha256") for r in prior["runs"]} - {None}
            if any(r.get("sampled_geometry_sha256") in fingerprints for r in row["runs"]):
                row["shared_geometry"].append(prior["label"])
                prior["shared_geometry"].append(label)
        if rows and not (alignment_only or motion_only or radial or hydrogen):
            baseline = rows[0]
            same_grid = baseline["edges_nm"] == row["edges_nm"]
            same_range = all(baseline["edges_nm"][j] == row["edges_nm"][j] for j in (0, -1))
            for key in ("C", "N"):
                a, b = row[key], baseline[key]
                a["delta_mol_L"] = (
                    np.subtract(a["mol_L"], b["mol_L"]).tolist() if same_grid else None
                )
                a["delta_integrated_atoms_nm2"] = (
                    a["integrated_atoms_nm2"] - b["integrated_atoms_nm2"] if same_range else None
                )
        if destination is not None:
            data = json.dumps(profile, sort_keys=True, allow_nan=False).encode()
            if len(data) > _LIMIT:
                raise ValueError("reduced interface profile exceeds 32 MiB")
            row.update(
                profile_file=f"profile-{i}.json", profile_sha256=hashlib.sha256(data).hexdigest()
            )
            files.append((row["profile_file"], data))
        rows.append(row)
        # Full receipts can contain every extracted atom. Keep only reduced
        # measurements or requested export bytes before decoding another.
        del result, profile
    if next(results, None) is not None:
        raise ValueError("need one measured result per condition")
    summary: Record = dict(
        schema_version="chem.compute.md.interface-report.v1",
        conditions=rows,
        reference_label=labels[0],
        scientific_qualification_passed=False,
        interpretation="Atomic mol/L along a cross b; integrated number per area over stated edges. "
        "Differences relative to first condition only on matched bins or support. "
        "Frame estimates use complete blocks. Elapsed means use left-held observations. "
        "Multiple runs have equal weight; replica SEM assumes independence. "
        "Within-run block SEM assumes independent blocks; autocorrelation SEM assumes stationarity. "
        "Null errors are unavailable, not zero. Check shared geometry, selections, equilibrium and physical conditions separately.",
    )
    if hydrogen:
        if profile_hydrogen_pair is None and any(row["triple"] != rows[0]["triple"] for row in rows):
            raise ValueError("hydrogen reports require the same D-H-A triple")
        summary.update(
            detail="hydrogen",
            interpretation="Zero-based D-H-A. Check atom identity and geometry thresholds across conditions. "
            "Left-held time occupancy. Complete dwell means exclude censored events. "
            "Survival requires all saved observations occupied; intermittent allows rebinding. "
            "Lag curves show runs separately; absent origins are not zero probabilities. "
            "Replica SEM assumes independence; lag origins are not independent samples.",
        )
        if profile_hydrogen_pair is not None:
            summary["interpretation"] += (
                " Pooled occupied D-H-A origins within each run and observed lag only. "
                "Multiple acceptors at one time count separately. Same acceptor required; "
                "not an any-acceptor union or exchange rate. Check the measured acceptor sets."
            )
    if radial:
        summary.update(
            detail="rdf",
            interpretation="Homogeneous reference. Directed counts, no self. Whole measured shells "
            "only; g(r) displayed at midpoint, cumulative coordination at upper edge. "
            "Elapsed uses left-held exposure. Equal replica means; SEM requires independent seeds. "
            "matches_reference_selection compares directed atom index sets and site counts "
            "against the first condition, not chemical equivalence. Swapping groups may leave "
            "g(r) unchanged but change coordination per reference atom. Per-run eligible "
            "neighbor density (1/nm³) uses the weighted mean inverse volume. Compare shell "
            "edges, sampling windows, temperature and system density separately; none are "
            "assumed matched. No automated peak or shell assignment.",
        )
    if alignment_only:
        summary.update(detail="alignment", interpretation=rows[0]["alignment_scope"])
    if len(rows) > 1 and msd_comparison and msd_comparison.get("shared_lags_only"):
        from .msd_comparison import condition_lags

        summary["msd_common_lags"] = condition_lags(rows)
    if motion_only:
        summary.update(
            detail="msd",
            interpretation="Check the observable per condition. Molecular COM uses supplied "
            "graphs and masses; atomic hydrogen tracers include rotation and vibration. "
            "Check topology identity, sampling, drift, and replica independence.",
        )
    if radial or msd_comparison:
        summary["interpretation"] += (
            " shared_source_with flags common verified trajectory segments or, for MSD, "
            "identical first MSD blocks, not necessarily identical windows. Missing or distinct hashes "
            "do not prove independence."
        )
    if destination is not None:
        if save_resume_state:
            from .trajectory_state import pack_state

            if len(labels) != 1 or not resume_state:
                raise ValueError("save_resume_state requires one fresh streaming analysis")
            state_bytes=json.dumps(pack_state(resume_state),separators=(",",":")).encode()
            files.append(("resume-state.json",state_bytes))
            summary["resume_file"]=dict(
                path=str(destination / "resume-state.json"),
                sha256=hashlib.sha256(state_bytes).hexdigest(),
            )
        if traces:
            from .alignment_report import artifacts as alignment_files

            files.extend(alignment_files(traces))
        if profile_residence_marker is not None:
            from .msd_report import residence_files

            files.extend(residence_files(rows))
        if msd_comparison:
            from .msd_report import msd_files

            files.extend(msd_files(rows, summary.get("msd_common_lags")))
        if hydrogen:
            from .hydrogen_profile import hydrogen_files

            files.extend(hydrogen_files(rows, pair_runs))
        elif not (motion_only or alignment_only):
            files.append(("rdf.csv" if radial else "density.csv", _csv(rows)))
        if profile_layer_cn_nm is not None:
            layers = [
                dict(
                    row["layer_CN"],
                    **{k: row[k] for k in ("label", "profile_file", "profile_sha256")},
                )
                for row in rows
            ]
            files.append(("layer-cn.csv", _csv(layers)))
            for key in ("g_r", "coordination"):
                if not any(y is not None for layer in layers for y in layer[key]["mean"]):
                    continue
                slug = "layer-cn-" + key
                plot = _plot(layers, key)
                files.extend(
                    [
                        (slug + ".plot.json", plot.model_dump_json().encode()),
                        (slug + ".png", render_plot(plot, dpi=160)),
                    ]
                )
        if any("charge_scope" in row for row in rows):
            from .charge_archive import files as charge_files

            files.extend(charge_files(rows, _plot))
        if any("orientation" in row for row in rows):
            from .orientation_profile import files as orientation_files

            files.extend(orientation_files(rows))
        if radial:
            files.extend(_population_files(rows))
            if rdf_progress is not None:
                from .rdf_progress import artifacts

                files.extend(artifacts(rows))
        names = ("g_r", "coordination") if radial else ("C", "N")
        for key in () if motion_only or alignment_only or hydrogen else names:
            plot = _plot(rows, key)
            files.extend(
                [
                    (f"{key}.plot.json", plot.model_dump_json().encode()),
                    (f"{key}.png", render_plot(plot, dpi=160)),
                ]
            )
        summary["file_sha256"] = {}
        path = Path(_write_new_bundle(destination, files, summary))
        summary.update(
            manifest_path=str(path), manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    return summary
