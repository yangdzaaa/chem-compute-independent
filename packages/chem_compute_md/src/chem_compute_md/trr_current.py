"""Reduce measured TRR velocities to the collective GROMACS charge current."""

from __future__ import annotations

import hashlib
import math
from array import array
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray

from .online import check_step_clock, check_trr_records, validate_step_clock
from .trajectory_stream import _identity


def _charges(
    gro: Path, top: Path, *, positions_only: bool = False
) -> tuple[NDArray[np.float64], JsonDict]:
    from .openmm_current import ordered_charge_data
    from .solution import _inspect_topology

    if gro.suffix.lower() != ".gro" or top.suffix.lower() != ".top":
        raise ValueError("require a GRO and a self-contained preprocessed TOP")
    # The analysis route resolves just these files, not an include tree.
    with top.open() as handle:
        if any(line.lstrip().startswith("#") for line in handle):
            raise ValueError("supply a preprocessed TOP without include or conditional directives")
    inspect: Callable[..., tuple[JsonDict, tuple[Any, Any, str]]] = _inspect_topology
    info, (_, parsed, xml) = inspect(str(gro), str(top))
    q, virtual_sites = ordered_charge_data(xml, parsed, positions_only=positions_only)
    evidence = {
        k: info[k]
        for k in (
            "coordinate_sha256",
            "topology_sha256",
            "system_sha256",
            "particles",
            "net_charge_e",
            "molecule_counts",
            "molecule_charges_e",
        )
    }
    if virtual_sites:
        evidence["virtual_sites"] = virtual_sites
    evidence["type_ranges"] = [
        (row["name"], row["start_index"], row["stop_exclusive"]) for row in info["atom_blocks"]
    ]
    return q, evidence


def current_inputs(file: Callable[[str], Path], source: JsonDict) -> tuple[JsonDict, JsonDict]:
    """Read one frame at a time. Never infer velocities by differencing images."""
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile  # type: ignore[import-untyped]

    if source.get("same_atom_order") is not True:
        raise ValueError("TRR has no atom labels; confirm full-system GRO/TOP order")
    clock = source["step_clock"]
    validate_step_clock(clock)
    charges, info = _charges(file(source["coordinate"]), file(source["topology"]))
    particles = len(charges)
    ranges = info.pop("type_ranges")
    groups: dict[str, array[float]] = {}
    if source.get("by_molecule_type"):
        groups = {name: array("d") for name in info["molecule_counts"]}
        if not 2 <= len(groups) <= 32:
            raise ValueError("need 2-32 TOP molecule types for current decomposition")
        info["contributor_basis"] = (
            "GROMACS molecule types. Each auto term includes correlations between "
            "different molecules of that type. The cross term includes both directions."
        )
    max_frames = min(250000, 1_000_000 // max(1, len(groups)))
    paths = [file(value) for value in source["paths"]]
    stamps = [_identity(path) for path in paths]
    measured: list[tuple[float, ...]] = []
    segments = []
    cell = None
    previous = None
    for path, stamp in zip(paths, stamps, strict=True):
        if path.suffix.lower() != ".trr":
            raise ValueError("current requires velocity TRR files")
        count = check_trr_records(path, particles, velocity=True)
        if not count or count + len(measured) > max_frames + int(previous is not None):
            raise ValueError(f"require nonempty segments and at most {max_frames} current samples")
        shared = False
        with TRRFile(str(path)) as reader:
            for index in range(count):
                frame = reader.read()
                if not frame.hasv or not np.isfinite(frame.v).all() or frame.lmbda != 0:
                    raise ValueError("require measured finite TRR velocities with zero lambda")
                if cell is None:
                    cell = frame.box.astype(float)
                    if not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
                        raise ValueError("current requires a positive periodic box")
                if not np.array_equal(frame.box, cell):
                    raise ValueError("current requires a constant TRR box")
                # The shared restart row must agree at the particle level,
                # even when opposite changes cancel in the total current.
                if index in (0, count - 1):
                    digest = hashlib.sha256(frame.v)
                    if frame.hasx:
                        digest.update(frame.x)
                    identity = frame.step, frame.time, digest.digest()
                    if not index and previous and frame.step == previous[0]:
                        if previous != identity:
                            raise ValueError("inconsistent TRR restart boundary")
                        shared = True
                        continue
                    if index == count - 1:
                        previous = identity
                measured.append((frame.step, frame.time, *(charges @ frame.v)))
                if groups:
                    parts = {key: np.zeros(3) for key in groups}
                    for name, start, end in ranges:
                        parts[name] += charges[start:end] @ frame.v[start:end]
                    for name, part in parts.items():
                        groups[name].extend(part)

            if reader._bytes_tell() != stamp[1] or count == int(shared):
                raise ValueError("incomplete or repeated TRR segment")
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        segments.append(dict(source_sha256=sha, records=count, shared_boundary=shared))
    if stamps != [_identity(path) for path in paths]:
        raise ValueError("TRR changed during current analysis")
    if cell is None or not 2 <= len(measured) <= max_frames:
        raise ValueError(f"require 2 to {max_frames} measured current samples")
    data = np.asarray(measured, dtype=float)
    steps = data[:, 0].astype(np.int64)
    if source.get("expected_last_step", steps[-1]) != steps[-1]:
        raise ValueError("unexpected final TRR step")
    expected = source.get("expected_sha256")
    if expected is not None and expected != dict(
        coordinate=info["coordinate_sha256"],
        topology=info["topology_sha256"],
        paths=[item["source_sha256"] for item in segments],
    ):
        raise ValueError("TRR current GRO, TOP or velocity SHA-256 mismatch")
    time = check_step_clock(data[:, 1], steps, None, clock)
    gaps = np.diff(steps)
    if "step_interval" in source and np.any(gaps != source["step_interval"]):
        raise ValueError("TRR velocity cadence differs from declared step_interval")
    if not np.isfinite(data).all() or np.any(gaps != gaps[0]) or np.any(np.diff(data[:, 1]) <= 0):
        raise ValueError("require a complete uniform measured TRR clock")
    first = int(
        np.searchsorted(time, math.nextafter(source.get("production_start_ps", time[0]), -math.inf))
    )
    if first >= len(time):
        raise ValueError("start time excludes all current samples")
    volume = float(np.linalg.det(cell))
    evidence = dict(
        **info,
        step_clock=clock,
        expected_files_verified=expected is not None,
        current_history_sha256=hashlib.sha256(
            np.ascontiguousarray(data[:, 2:], dtype="<f8")
        ).hexdigest(),
        ordered_charges_sha256=hashlib.sha256(charges.astype("<f8")).hexdigest(),
        segments=segments,
        volume_nm3=volume,
        cell_nm=cell.tolist(),
        step_range=[int(steps[first]), int(steps[-1])],
        selected_rows=len(time) - first,
        observed_window_ps=[float(time[first]), float(time[-1])],
        row_count=len(time),
        sample_interval_ps=float(gaps[0]) * clock["dt_ps"],
        velocity_unit="nm/ps",
        charge_unit="e",
        current_unit="e nm/ps",
        scope="All particle partial charges times recorded velocities, not a current density or an ion COM tracer. TRR atom order is caller-confirmed. Check velocity time staggering, sampling, ensemble and equilibrium before interpretation.",
    )
    result: JsonDict = dict(
        time_ps=time[first:],
        observable=data[first:, 2:],
        observable_unit="e_nm_ps",
        volume_nm3=volume,
    )
    if groups:
        result["current_contributors"] = {
            name: np.frombuffer(values, dtype=np.float64).reshape(len(time), 3)[first:]
            for name, values in groups.items()
        }
    return result, evidence


def review_collection(
    file: Callable[[str], Path],
    collection: JsonDict,
    options: JsonDict,
    evaluate: Callable[[str, JsonDict], JsonDict],
    *,
    paired: bool,
) -> JsonDict:
    """Reduce each collected replica independently, retaining only the lag curves."""
    from .gk_saved import summarize_runs
    from .trajectory_state import ANALYSIS_REFS
    from .transport_properties import paired_helfand

    if set(options) - {
        "property",
        "temperature_k",
        "max_lag",
        "blocks",
        "max_sample_gap_ps",
        "curve_page",
        "plateau_window_ps",
        "plateau_tolerance",
        *ANALYSIS_REFS,
    }:
        raise ValueError("current collection requires fixed-volume Green-Kubo inputs only")
    openmm = "seeds" in collection
    parents = collection.get("trajectory_refs", {})
    members = collection.get("replica_results", [])
    identities = collection["seeds"] if openmm else [member["seed"] for member in members]
    seeds = {str(seed) for seed in identities}
    if len(seeds) != len(identities) or (parents and set(parents) != seeds):
        raise ValueError(
            "require distinct collected seeds and one parent reference per declared seed"
        )
    rows = []
    if openmm and "temperature_k" in options:
        raise ValueError("OpenMM uses recorded target temperature")
    manifests = []
    for index, seed in enumerate(identities):
        if openmm:
            from .openmm_current import current_inputs as from_openmm

            signals, source = from_openmm(file, seed, collection.get("production_start_ps", 0))
            manifests.append(source["source_sha256"])
        else:
            member = members[index]
            spec = member["trr_current"]
            if not {"expected_sha256", "expected_last_step", "step_interval"} <= spec.keys():
                raise ValueError(
                    "use complete collected trr_current entries including expected file digests and step coverage"
                )
            signals, source = current_inputs(file, spec)
            source.update(seed=seed, production_mdp_sha256=member["production_mdp_sha256"])
        request = dict(options, **signals)
        request["curve_page"] = {"limit": 1025}
        curve = evaluate("green_kubo", request)
        if paired:
            curve["paired_helfand"] = paired_helfand(request, curve)
        curve["current_source"] = source
        rows.append(
            dict(
                id=f"seed-{seed}",
                trajectory_ref=parents.get(str(seed)),
                status="ok",
                result=curve,
                recorded_references={key: options.get(key) for key in ANALYSIS_REFS},
            )
        )
        del request, signals
    if openmm:
        from .openmm_thermo import production_digest

        actual = production_digest(collection["temperature"], manifests, collection.get("total_mass_da"))
        if actual != collection["manifest_sha256"]:
            raise ValueError("OpenMM production manifest mismatch")
    return summarize_runs(
        "conductivity", rows, collection.get("independent_replicas", False), archived=False
    )
