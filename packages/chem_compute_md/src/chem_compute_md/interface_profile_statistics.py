"""Reduce and compare measured interface density profiles without replaying trajectories."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Record = dict[str, Any]
Vector = NDArray[np.float64]
CONVERSION = 0.602214076
SCHEMA = "chem.compute.md.interface-profile.v1"


def _grid(values: list[float]) -> Vector:
    edges = np.asarray(values, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or not (np.diff(edges) > 0).all()
    ):
        raise ValueError("need strictly increasing finite profile edges in nm")
    return edges


def capture_profile(
    raw: Record, selection: Record | None = None, *, profile_alignment: bool = False
) -> Record:
    """Copy only sufficient profile statistics. Do not retain coordinates or restart state."""
    source = raw.get("result", raw)
    if source.get("status", "ok") != "ok" or source.get("failed_replicas"):
        raise ValueError("need a complete interface result")
    if source.get("schema_version", SCHEMA) != SCHEMA:
        raise ValueError("unknown interface profile schema")
    radial = source.get("detail") == "rdf"
    standalone = {
        "msd": "block_msd",
        "rdf": "rdf",
        "hydrogen": "hydrogen_residence",
        "alignment": "aligned",
    }.get(source.get("detail", ""))
    if not standalone and "edges_nm" not in source:
        raise ValueError("missing interface profile edges_nm")
    edges = None if standalone else _grid(source["edges_nm"])
    replicas = source.get("replicas", [source])
    if not replicas:
        raise ValueError("no measured interface profiles")
    rows = []
    for run in replicas:
        if standalone and ("edges_nm" in run or standalone not in run):
            raise ValueError("require a consistent standalone trajectory profile")
        if edges is not None and not np.array_equal(run.get("edges_nm", edges), edges):
            raise ValueError("replica profile edges differ")
        row = {
            k: run[k]
            for k in (
                "seed",
                "frames",
                "blocks",
                "pending_frames",
                "block_msd",
                "sampled_geometry_sha256",
                "source_format",
                "ordered_symbols_sha256",
                "declared_time_grid",
                "lammps_coordinates",
                "lammps_dump_order",
                "time_range_ps",
                "observed_time_range_ps",
                "observed_duration_ps",
                "validated_step_clock",
                "msd_sampling",
                "rdf_sampling",
                "trajectory_source",
                "verified_segments_sha256",
                "duplicates_removed",
                "sampling_tick_ps",
                "hydrogen_entry_follow_up",
                "orientation_observations",
                "charge_profile",
            )
            if k in run
        }
        if radial or "block_msd" in row:
            for engine in ("openmm", "gromacs"):
                binding = run.get(f"{engine}_binding", {})
                if binding.get("trajectory_sha256"):
                    row["trajectory_source"] = dict(
                        engine=engine, trajectory_sha256=binding["trajectory_sha256"],
                        binding_status=binding.get("status"),
                    )
                    # A bound progress receipt may also list future segments.
                    # Only retain the closed files actually verified for this run.
                    count = binding.get("verified_segments", 0)
                    segments = binding.get("segments_sha256", [])
                    if binding.get("status") in ("verified", "verified_prefix") and (
                        type(count) is int and 0 < count <= len(segments)
                    ):
                        row["verified_segments_sha256"] = segments[:count]
                        row["trajectory_source"]["verified_segments"] = count
        if edges is not None and (
            "residence_lags" in run
            or (
                "origin_lags_ps" in run
                and "survival_sampling" in run
                and all("continuous_pairs" in run.get(key, {}) for key in ("C", "N"))
            )
        ):
            from .msd_region_profile import capture_residence

            row["residence_lags"] = capture_residence(run)
        if edges is not None and run.get("layer_CN"):
            row["layer_CN"] = {
                k: v
                for k, v in run["layer_CN"].items()
                if k
                in (
                    "edges_nm",
                    "geometry",
                    "normalization",
                    "pairs",
                    "reference_pairs",
                    "center_frames",
                    "time_center_exposure_ps",
                    "time_pairs_ps",
                    "time_reference_pairs_ps",
                )
            }
        if edges is not None and run.get("transport"):
            from .msd_region_profile import region_archive

            row["transport"] = region_archive(run["transport"], edges.tolist())
        if run.get("time_ps"):
            row["time_range_ps"] = [run["time_ps"][0], run["time_ps"][-1]]
        if profile_alignment or standalone == "aligned":
            from .alignment_report import capture

            if standalone and standalone != "aligned":
                raise ValueError("profile_alignment requires full interface analysis")
            row.update(capture(run))
        if standalone == "hydrogen_residence":
            row.update(
                hydrogen_residence=run["hydrogen_residence"],
                hydrogen_network=run["hydrogen_network"],
            )
        if radial:
            row["rdf"] = run["rdf"]
        if standalone:
            for key in ("lammps_type_evidence", "frame_clock_fields", "mlmd", "xdatcar_markers"):
                if key in run:
                    row[key] = run[key]
        if not row.get("frames") or (
            standalone not in ("rdf", "hydrogen_residence", "aligned") and not row.get("blocks")
        ):
            raise ValueError("missing frame or complete block counts")
        for key in () if standalone else ("C", "N"):
            if key not in run or "mol_L" not in run[key]:
                raise ValueError("missing measured C/N mol_L profile")
            row[key] = {
                k: run[key][k]
                for k in (
                    "mol_L",
                    "number_nm3",
                    "block_sem_mol_L",
                    "block_means_mol_L",
                    "time_mean_mol_L",
                    "time_block_sem_mol_L",
                    "sampling",
                    "half_drift_mol_L",
                )
                if k in run[key]
            }
        rows.append(row)
    if len(rows) > 1:
        seeds = [r.get("seed") for r in rows]
        if any(type(s) is not int or s <= 0 for s in seeds) or len(set(seeds)) != len(rows):
            raise ValueError("require distinct declared replica seeds")
        geometry = [r.get("sampled_geometry_sha256") for r in rows]
        if not all(geometry) or len(set(geometry)) != len(rows):
            raise ValueError("replicas have missing or repeated sampled geometry")
    return dict(
        schema_version=SCHEMA,
        **(dict(detail=source["detail"]) if edges is None else dict(edges_nm=edges.tolist())),
        replicas=rows,
        selection=selection or source.get("selection", {}),
        scientific_qualification_passed=False,
    )


def _vector(values: Any, bins: int) -> Vector:
    data = np.asarray(values, dtype=float)
    if data.shape != (bins,) or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("invalid interface profile statistics or grid mismatch")
    return data


def _merge_indices(edges: Vector, target: Vector) -> NDArray[np.intp]:
    indices = np.searchsorted(edges, target)
    if (
        edges[0] != target[0]
        or edges[-1] != target[-1]
        or not np.array_equal(edges[indices], target)
    ):
        raise ValueError("profile_edges_nm must merge whole bins and preserve endpoints")
    return indices[:-1]


def _merge(values: Vector, edges: Vector, target: Vector) -> Vector:
    if np.array_equal(edges, target):
        return values
    indices = _merge_indices(edges, target)
    # Each row is a density. Integrate along z, then normalize by the new width.
    return np.add.reduceat(values * np.diff(edges), indices, axis=-1) / np.diff(target)


def _single(
    run: Record,
    key: str,
    edges: Vector,
    target: Vector,
    weighting: str,
    sem: str,
) -> Record:
    profile = run[key]
    n = len(edges) - 1
    elapsed = weighting == "elapsed"
    if elapsed and profile.get("time_mean_mol_L") is None:
        raise ValueError("elapsed comparison needs measured time_mean_mol_L")
    mean = _vector(profile["mol_L"], n)
    if "number_nm3" in profile and not np.allclose(
        mean * CONVERSION, _vector(profile["number_nm3"], n), rtol=1e-7, atol=1e-12
    ):
        raise ValueError("inconsistent number_nm3 and mol_L")
    native = _vector(profile["time_mean_mol_L"], n) if elapsed else mean
    values = _merge(native, edges, target)
    error = [None] * len(values)
    effective = [None] * len(values)
    kind = "elapsed_block" if elapsed else "block"
    if sem == "autocorrelation":
        sampling = profile.get("sampling")
        if elapsed or not np.array_equal(edges, target) or not sampling:
            raise ValueError(
                "autocorrelation SEM needs native frame bins with sampling_diagnostics"
            )
        if sampling["sample_count"] != run["frames"]:
            raise ValueError("sampling diagnostics sample count mismatch")
        kind = sem
        series = sampling.get("series", [])
        if series and len(series) != n:
            raise ValueError("sampling diagnostics bin count mismatch")
        for i, item in enumerate(series):
            if item["status"] != "estimated":
                continue
            if item["label"] != f"bin_{i}" or not np.isclose(item["mean"], mean[i]):
                raise ValueError("sampling diagnostics do not match concentration")
            ess = item["effective_sample_count"]
            if not 1 <= ess <= run["frames"] or not np.isclose(
                item["correlated_sem"], item["sample_sd"] / np.sqrt(ess)
            ):
                raise ValueError("invalid autocorrelation SEM")
            effective[i] = ess
            error[i] = item["correlated_sem"]
    elif np.array_equal(edges, target):
        measured = profile.get("time_block_sem_mol_L" if elapsed else "block_sem_mol_L")
        if measured is not None and run["blocks"] > 1:
            error = _vector(measured, n).tolist()
    elif not elapsed and profile.get("block_means_mol_L") is not None and run["blocks"] > 1:
        blocks = np.asarray(profile["block_means_mol_L"], dtype=float)
        if (
            blocks.shape != (run["blocks"], n)
            or not (blocks >= 0).all()
            or not np.allclose(blocks.mean(axis=0), mean)
        ):
            raise ValueError("block means do not match profile")
        merged = _merge(blocks, edges, target)
        error = (merged.std(axis=0, ddof=1) / np.sqrt(len(blocks))).tolist()
    return dict(
        mol_L=values.tolist(), sem_kind=kind, sem_mol_L=error, effective_sample_count=effective
    )


def _population(runs: list[Record], weighting: str, edges: Vector, pairs: int, nref: int) -> Record:
    """Use original exposure, even when plotting a coarser RDF grid."""
    original = runs[0]["rdf"]["coordination_population"]
    cutoff = original["cutoff_nm"]
    if cutoff not in edges[1:]:
        raise ValueError("coordination cutoff must be an original RDF upper edge")
    index = int(np.searchsorted(edges, cutoff)) - 1
    inclusive = bool(cutoff == edges[-1])
    elapsed = weighting == "elapsed"
    probabilities = []
    for run in runs:
        radial = run["rdf"]
        population = radial["coordination_population"]
        if population["cutoff_nm"] != cutoff or population["inclusive"] != inclusive:
            raise ValueError("coordination cutoffs differ between replicas or RDF support")
        stats = radial["elapsed"] if elapsed else radial
        total = nref * (stats["duration_ps"] if elapsed else run["frames"])
        values: dict[int, float] = {}
        for state in population["states"]:
            number = state["neighbors"]
            observed = state["site_ps" if elapsed else "site_frames"]
            if (
                type(number) is not int
                or not 0 <= number <= pairs // nref
                or number in values
                or not 0 <= observed <= total * (1 + 1e-10)
                or (not elapsed and type(observed) is not int)
            ):
                raise ValueError("invalid coordination count or exposure")
            values[number] = observed / total
        if not np.isclose(sum(values.values()), 1, rtol=1e-9, atol=1e-12) or not np.isclose(
            sum(n * p for n, p in values.items()),
            stats["coordination"][index],
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError("coordination population inconsistent with native RDF counts")
        exchange = radial.get("neighbor_exchange")
        if exchange is not None and (
            nref != 1
            or exchange["intervals"] != run["frames"] - 1
            or exchange["entries"] - exchange["exits"]
            != exchange["right_censored"] - exchange["left_censored"]
            or not np.isclose(
                exchange["site_time_ps"],
                sum(radial["elapsed"]["pair_time_ps"][: index + 1]),
                rtol=1e-9,
                atol=1e-12,
            )
        ):
            raise ValueError("inconsistent RDF exchange intervals, counts or exposure")
        probabilities.append(values)
    numbers = sorted({n for p in probabilities for n in p})
    samples = np.asarray([[p.get(n, 0.0) for n in numbers] for p in probabilities])
    count = len(samples)
    return dict(
        cutoff_nm=cutoff,
        inclusive=inclusive,
        neighbors=numbers,
        mean=samples.mean(axis=0).tolist(),
        sem=(samples.std(axis=0, ddof=1) / np.sqrt(count)).tolist()
        if count > 1
        else [None] * len(numbers),
        sem_kind="replica" if count > 1 else "unavailable",
    )


def _radial(
    runs: list[Record], weighting: str, target_edges: list[float] | None, metadata: list[Record]
) -> Record:
    from .bulk_rdf import curves

    source = runs[0]["rdf"]
    edges = _grid(source["edges_nm"])
    target = edges if target_edges is None else _grid(target_edges)
    indices = _merge_indices(edges, target)
    nref, neighbors = len(source["reference"]), len(source["neighbors"])
    pairs = nref * (neighbors - int(source["same_group"]))
    if edges[0] != 0 or pairs < 1:
        raise ValueError("invalid RDF grid or group sizes")
    members = []
    for run, meta in zip(runs, metadata, strict=True):
        radial = run["rdf"]
        if radial["ordered_pairs_per_frame"] != pairs or any(
            source[k] != radial[k]
            for k in ("site_summary", "reference", "neighbors", "same_group", "edges_nm")
        ):
            raise ValueError("RDF selections or grids disagree between replicas")
        if weighting == "elapsed":
            data = radial.get("elapsed")
            if not data or data["duration_ps"] <= 0:
                raise ValueError("elapsed RDF requires measured time exposure")
            count, exposure, weight = (
                data["pair_time_ps"],
                data["integral_inverse_volume_ps_nm3"],
                data["duration_ps"],
            )
        else:
            data = radial
            count, exposure, weight = (
                data["pair_counts"],
                data["sum_inverse_volume_nm3"],
                run["frames"],
            )
        counts = _vector(count, len(edges) - 1)
        native = curves(edges, counts, pairs, nref, exposure, weight)
        if counts.sum() > pairs * weight * (1 + 1e-10) or any(
            not np.allclose(_vector(data[key], len(edges) - 1), native[key], rtol=1e-9, atol=1e-12)
            for key in native
        ):
            raise ValueError("stored RDF is inconsistent with measured pair or volume exposure")
        # Per-reference density used by g(r), not bulk mass density. The
        # inverse volume is averaged with the same weights as the pair counts.
        meta["eligible_neighbor_density_nm3"] = (pairs // nref) * (exposure / weight)
        merged = np.add.reduceat(counts, indices)
        members.append(curves(target, merged, pairs, nref, exposure, weight))
    result: Record = dict(
        detail="rdf",
        edges_nm=target.tolist(),
        native_edges_nm=edges.tolist(),
        weighting=weighting,
        site_summary=source["site_summary"],
        reference_atoms=nref,
        eligible_neighbors_per_reference=pairs // nref,
        ordered_pairs_per_frame=pairs,
        same_group=source["same_group"],
    )
    if any("coordination_population" in run["rdf"] for run in runs):
        result["coordination_population"] = _population(runs, weighting, edges, pairs, nref)
    for key in ("g_r", "coordination"):
        values = np.asarray([row[key] for row in members])
        result[key] = dict(
            mean=values.mean(axis=0).tolist(),
            sem_kind="replica" if len(values) > 1 else "unavailable",
            sem=(values.std(axis=0, ddof=1) / np.sqrt(len(values))).tolist()
            if len(values) > 1
            else [None] * (len(target) - 1),
        )
    return result


def summarize(
    profile: Record,
    label: str,
    weighting: str,
    target_edges: list[float] | None,
    sem: str,
    hydrogen_triple: list[int] | None = None,
    hydrogen_pair: list[int] | None = None,
) -> Record:
    runs = profile["replicas"]
    summary: Record = dict(
        label=label,
        replica_count=len(runs),
        selection=profile["selection"],
        runs=[
            {
                k: v
                for k, v in row.items()
                if k
                not in (
                    "C",
                    "N",
                    "block_msd",
                    "verified_segments_sha256",
                    "transport",
                    "layer_CN",
                    "residence_lags",
                    "rdf",
                    "hydrogen_residence",
                    "hydrogen_entry_follow_up",
                    "time_ps",
                    "aligned",
                )
            }
            for row in runs
        ],
    )
    if profile.get("detail") == "hydrogen":
        from .hydrogen_profile import select_bond, select_pair

        if target_edges is not None or weighting != "frame" or sem != "block":
            raise ValueError("hydrogen reports use elapsed occupancy and observed lag pairs only")
        if hydrogen_pair is not None:
            return select_pair(summary, runs, hydrogen_pair)
        return select_bond(summary, runs, hydrogen_triple)
    if profile.get("detail") == "rdf":
        if sem != "block":
            raise ValueError("RDF reports support between-replica SEM only")
        for meta, run in zip(summary["runs"], runs, strict=True):
            if "neighbor_exchange" in run["rdf"]:
                meta["neighbor_exchange"] = run["rdf"]["neighbor_exchange"]
                meta["reference_atom"] = run["rdf"]["reference"][0]
        return dict(summary, **_radial(runs, weighting, target_edges, summary["runs"]))
    if profile.get("detail") in ("msd", "alignment"):
        if target_edges is not None or weighting != "frame" or sem != "block":
            raise ValueError("standalone MSD or alignment has no density bins or density weighting")
        return dict(summary, detail=profile["detail"])
    edges = _grid(profile["edges_nm"])
    target = edges if target_edges is None else _grid(target_edges)
    summary.update(edges_nm=target.tolist(), native_edges_nm=edges.tolist(), weighting=weighting)
    if any("charge_profile" in run for run in runs):
        from .charge_archive import reduce_charge

        for run in summary["runs"]:
            reduce_charge(run, edges, target, weighting)
        summary["charge_scope"] = (
            "Signed density at bin centers; cumulative charge from the supplied left boundary. "
            "Frames include pending data. No block SEM for pending data or elapsed charge. "
            "Verify surface, charge source and electrode selection; not an electrostatic potential."
        )
    if "orientation_observations" in runs[0]:
        from .orientation_profile import summarize as orientation_summary

        ref = runs[0]["orientation_observations"]
        for run in runs:
            if any(run["orientation_observations"][k] != ref[k] for k in ("pairs", "vectors")):
                raise ValueError("different orientation definitions within replica set")
        summary["orientation"] = dict(pairs=ref["pairs"], vectors=ref["vectors"],
            scope="First atom bins the directed vector relative to a cross b. Includes pending frames. No bridging or interpolation across empty bins.")
        orientation_summary(summary["runs"], edges, target, weighting)
    for key in ("C", "N"):
        members = [
            _single(run, key, edges, target, weighting, sem if len(runs) == 1 else "block")
            for run in runs
        ]
        result = members[0]
        if len(members) > 1:
            values = np.asarray([member["mol_L"] for member in members])
            result = dict(
                mol_L=values.mean(axis=0).tolist(),
                sem_kind="replica",
                sem_mol_L=(values.std(axis=0, ddof=1) / np.sqrt(len(members))).tolist(),
                effective_sample_count=[None] * (len(target) - 1),
            )
        density = np.asarray(result["mol_L"]) * CONVERSION
        summary[key] = dict(
            **result,
            number_nm3=density.tolist(),
            integrated_atoms_nm2=float(density @ np.diff(target)),
        )
    return summary


def layer_cn(profile: Record, range_nm: list[float], weighting: str) -> Record:
    """Read lateral annuli or clipped 3D shells, never a bulk RDF denominator."""
    from .layer_pairs import nullable

    layers = profile.get("edges_nm", [])
    if len(range_nm) != 2 or range_nm[0] not in layers:
        raise ValueError("layer C-N requires one original surface layer")
    i = layers.index(range_nm[0])
    if layers[i : i + 2] != range_nm:
        raise ValueError("cannot merge or split surface layers for layer C-N")
    runs = profile["replicas"]
    source = runs[0].get("layer_CN")
    if not source or source["geometry"] not in ("slab", "lateral"):
        raise ValueError("need archived layer_rdf_edges_nm statistics")
    edges = _grid(source["edges_nm"])
    bins = len(edges) - 1
    curves = []
    elapsed = weighting == "elapsed"
    for run in runs:
        data = run["layer_CN"]
        if any(data[k] != source[k] for k in ("edges_nm", "geometry")) or edges[0] != 0:
            raise ValueError("layer C-N geometry or radial edges differ within condition")
        num, den, cen = (
            ("time_pairs_ps", "time_reference_pairs_ps", "time_center_exposure_ps")
            if elapsed
            else ("pairs", "reference_pairs", "center_frames")
        )
        if any(key not in data for key in (num, den, cen)):
            raise ValueError("layer C-N missing pair and center exposure for requested weighting")
        pairs = _vector(data[num][i], bins)
        ideal = _vector(data[den][i], bins)
        center = _vector(data[cen], len(layers) - 1)[i]
        if ((ideal == 0) & (pairs > 0)).any() or (not center and ideal.any()):
            raise ValueError("layer C-N counts without reference exposure")
        with np.errstate(invalid="ignore"):
            curves.append((pairs / ideal, pairs.cumsum() / center))
    result: Record = dict(
        detail="rdf",
        weighting=weighting,
        replica_count=len(runs),
        geometry=source["geometry"],
        layer_nm=range_nm,
        upper_inclusive=i + 2 == len(layers),
        edges_nm=edges.tolist(),
        normalization=source["normalization"],
    )
    for key, values in zip(("g_r", "coordination"), zip(*curves, strict=True), strict=True):
        result[key] = dict(
            mean=nullable(np.mean(values, axis=0)),
            sem_kind="replica" if len(values) > 1 else "unavailable",
            sem=nullable(np.std(values, axis=0, ddof=1) / np.sqrt(len(values)))
            if len(values) > 1
            else [None] * bins,
        )
    return result
