"""Read pinned OpenMM production thermodynamics without replaying binary trajectories."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from chem_compute_core.runtime_support import JsonDict

if TYPE_CHECKING:
    from .openmm_run import OpenMMProtocol

FIELDS = ["step", "time_ps", "potential_kj_mol", "kinetic_kj_mol", "pressure_bar", "volume_nm3"]
CURRENT_FIELDS = ["velocity_time_ps", "jx_e_nm_ps", "jy_e_nm_ps", "jz_e_nm_ps"]
UNITS = dict(
    potential_kj_mol="kJ/mol",
    kinetic_kj_mol="kJ/mol",
    pressure_bar="bar",
    volume_nm3="nm³",
    temperature_k="K",
    density_kg_m3="kg/m^3",
)


class OpenMMReceiptError(ValueError):
    """Known handoff conflict. Only include public field names, never paths or file contents."""

    def __init__(self, code: str, reason: str, action: str):
        super().__init__(reason)
        self.code = f"md_openmm_{code}"
        self.next_action = action


def _digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _manifest(identity: JsonDict, initial: str, segments: list[JsonDict]) -> str:
    fields = ("start_step", "end_step", "parent_checkpoint_sha256", "files")
    return _digest([identity, initial, [[s[k] for k in fields] for s in segments]])


def production_digest(
    temperature: JsonDict, manifests: list[str], total_mass_da: float | None
) -> str:
    """Preserve pre-density receipts, including the production current handoff."""
    if total_mass_da is None:
        return _digest([temperature, manifests])
    return _digest([temperature, manifests, float(total_mass_da)])


def extension_parent(identity: JsonDict, initial: str, segments: list[JsonDict]) -> JsonDict:
    """The immutable source prefix of a single-segment branch, independent of its location."""
    step = segments[-1]["end_step"]
    return dict(
        seed=identity["seed"],
        step=step,
        checkpoint_sha256=segments[-1]["files"]["state.chk"],
        manifest_sha256=_manifest(identity, initial, segments),
        target_step=step + identity["protocol"]["segment_steps"],
        first_new_step=step + identity["protocol"]["output_stride"],
        independent_replica=False,
    )


def thermo_inputs(
    output: Path, runs: list[JsonDict], *, parent_output: Path | None = None,
    history: list[JsonDict] | None = None,
) -> JsonDict:
    """Bind one unbiased ensemble to its original protocol and ordered records."""
    temperature = runs[0]["temperature"]
    seeds = [run["seed"] for run in runs]
    mass = runs[0].get("total_mass_da")
    if any(run.get("total_mass_da") != mass for run in runs):
        raise ValueError("OpenMM replica mass mismatch")
    manifests = [
        _manifest(
            run["input_identity"], run["checkpoint_chain"]["equilibrated_sha256"], run["segments"]
        )
        for run in runs
    ]
    return dict(
        path=str(output),
        column="temperature_k" if temperature["degrees_of_freedom"] > 0 else "potential_kj_mol",
        openmm_production=dict(
            seeds=seeds,
            **({"parent_output_dir": str(parent_output)} if parent_output is not None else {}),
            **({"extension_history": history} if history else {}),
            temperature=temperature,
            **({"total_mass_da": mass} if mass is not None else {}),
            manifest_sha256=production_digest(temperature, manifests, mass),
        ),
    )


def _read_series(
    file: Callable[[str], Path],
    seed: int,
    *,
    recorded_trr: list[str | None] | None = None,
    progress_end: int | None = None,
    parent_file: Callable[[str], Path] | None = None,
    history: tuple[tuple[Callable[[str], Path], str], ...] = (),
) -> tuple[str, OpenMMProtocol, list[list[float]], list[str], JsonDict]:
    from .openmm_run import OpenMMProtocol, _check_time

    base = f"seed-{seed}"
    original = parent_file if parent_file is not None else file
    warmup = json.loads(original(f"{base}/equilibrated/record.json").read_bytes())
    identity = warmup["identity"]
    if identity["seed"] != seed or "distance_umbrella" in identity:
        raise ValueError("expected unbiased OpenMM production seed")
    protocol = OpenMMProtocol.model_validate(identity["protocol"])
    fields = FIELDS + (CURRENT_FIELDS if protocol.record_current else [])
    start = protocol.nvt_steps + protocol.npt_steps
    if warmup["end_step"] != start or warmup["start_step"] is not None:
        raise ValueError("unexpected OpenMM equilibration interval")
    parent = initial = warmup["files"]["state.chk"]
    segments, rows, hashes = [], [], []
    extensions = (*history, (file, None)) if parent_file is not None else ()
    extra = protocol.segment_steps * len(extensions)
    span = protocol.production_steps + extra
    if progress_end is not None:
        span = progress_end - start
        if not 0 < span < protocol.production_steps or span % protocol.segment_steps:
            raise OpenMMReceiptError(
                "progress_interval", "Expected the end of a complete segment before the original target.",
                "Recover progress_thermo_inputs with the original request and max_segments=0.",
            )
    if span // protocol.segment_steps > 256:
        raise ValueError("OpenMM production exceeds 256 segments")
    for offset in range(0, span, protocol.segment_steps):
        appended = offset >= protocol.production_steps
        segment_file, pin = (
            extensions[(offset - protocol.production_steps) // protocol.segment_steps]
            if appended else (original, None)
        )
        begin = start + offset
        end = begin + protocol.segment_steps
        segment = f"{base}/production-{end:09}"
        try:
            record = json.loads(segment_file(f"{segment}/record.json").read_bytes())
        except (OSError, ValueError) as exc:
            if not appended:
                raise
            raise OpenMMReceiptError(
                "extension_history_missing",
                f"Cannot read the extension record ending at step {end}.",
                "Recover the ordered extension_history and path from the verified thermo_inputs.",
            ) from exc
        if (
            record["identity"] != identity
            or record["start_step"] != begin
            or record["end_step"] != end
            or record.get("parent_checkpoint_sha256") != parent
        ):
            if appended:
                raise OpenMMReceiptError(
                    "extension_parent_mismatch",
                    "OpenMM production record mismatch: extension identity, step bounds or "
                    "parent checkpoint differs from the original chain.",
                    "Pair path with the parent_output_dir used for this extension. Check the "
                    "original final checkpoint SHA-256 against extend_from.checkpoint_sha256.",
                )
            raise OpenMMReceiptError(
                "production_record_mismatch",
                f"OpenMM production record mismatch for seed {seed} ending at step {end}: "
                "identity, step bounds or parent checkpoint differs.",
                "Restore the ordered production records from the same seed and equilibration. "
                "Do not combine different runs with matching temperatures.",
            )
        if appended and (
            protocol.record_current
            or (pin is not None and pin != record["files"]["state.chk"])
            or record.get("extension_parent") != extension_parent(identity, initial, segments)
            or record.get("context_restarted") is not True
        ):
            raise OpenMMReceiptError(
                "extension_lineage_mismatch",
                "OpenMM extension does not match the supplied parent production or restart record.",
                "Restore the exact parent records. Verify the original extend_from request with "
                "execute=true, max_segments=0; do not edit the recorded lineage.",
            )
        segments.append(record)
        if recorded_trr is not None:
            recorded_trr.append(record["files"].get("trajectory.trr"))
        parent = record["files"]["state.chk"]
        data = segment_file(f"{segment}/thermo.tsv").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if record["files"]["thermo.tsv"] != digest:
            raise OpenMMReceiptError(
                "thermo_digest_mismatch",
                f"OpenMM thermo.tsv digest mismatch for seed {seed} ending at step {end}.",
                "Recover the original thermo.tsv paired with this segment's record.json. "
                "A matching time grid or target temperature does not establish origin.",
            )
        hashes.append(digest)
        header, *lines = data.decode("ascii").splitlines()
        steps = range(begin + protocol.output_stride, end + 1, protocol.output_stride)
        if header.split("\t") != fields or len(lines) != len(steps):
            raise ValueError(f"OpenMM thermo.tsv columns or row count mismatch at {segment}")
        for step, line in zip(steps, lines, strict=True):
            number, *raw = line.split("\t")
            values = list(map(float, raw))
            if (
                int(number) != step
                or len(values) != len(fields) - 1
                or not all(map(math.isfinite, values))
                or values[2] < 0
                or values[4] <= 0
            ):
                raise ValueError(f"invalid OpenMM thermo.tsv observation at step {step}")
            _check_time(values[0], step, protocol.dt_ps)
            if protocol.record_current and values[5] != (step - 0.5) * protocol.dt_ps:
                raise ValueError(f"invalid OpenMM velocity time at step {step}")
            rows.append(values)
    return _manifest(identity, initial, segments), protocol, rows, hashes, identity


def summarize(
    file: Callable[[str], Path],
    receipt: JsonDict,
    column: str,
    start_ps: float = 0,
    *,
    destination: Path | None = None,
    parent_file: Callable[[str], Path] | None = None,
    history_files: tuple[Callable[[str], Path], ...] = (),
    window: list[float] | None = None,
) -> JsonDict:
    import numpy as np

    from .online import analysis_times
    from .sampling_diagnostics import sampling_diagnostics

    seeds, temperature = receipt["seeds"], receipt["temperature"]
    if column not in UNITS or not math.isfinite(start_ps) or start_ps < 0:
        raise ValueError("invalid OpenMM thermo column or absolute start time in ps")
    if not 1 <= len(seeds) <= 8 or len(set(seeds)) != len(seeds):
        raise ValueError("require distinct OpenMM production seeds")
    if (parent_file is not None) != ("parent_output_dir" in receipt) or (
        parent_file is not None and len(seeds) != 1
    ):
        raise OpenMMReceiptError(
            "extension_seed_scope",
            "OpenMM extension requires one seed and its parent production directory.",
            "Use the original single-seed extension thermo_inputs unchanged. Analyze other "
            "seeds separately; the new segment is not an independent replica.",
        )
    links = receipt.get("extension_history", [])
    if len(links) != len(history_files) or (links and parent_file is None):
        raise OpenMMReceiptError(
            "extension_history_scope",
            "The extension history requires the complete ordered chain and original run.",
            "Use thermo_inputs unchanged from the verified final extension.",
        )
    history = tuple(
        (reader, link["checkpoint_sha256"])
        for reader, link in zip(history_files, links, strict=True)
    )
    progress = receipt.get("progress_end_step")
    if progress is not None and (
        type(progress) is not int or len(seeds) != 1 or parent_file or destination
        or column != "temperature_k" or start_ps != 0
    ):
        raise OpenMMReceiptError(
            "progress_scope", "Interim temperature is read-only for one original production seed.",
            "Use unchanged progress_thermo_inputs, optionally with absolute thermo_window_ps.",
        )
    if window is not None and progress is None:
        raise ValueError("direct temperature window requires progress_thermo_inputs")
    conversion = temperature["kelvin_per_kinetic_kj_mol"]
    if column == "temperature_k" and (not conversion or temperature["degrees_of_freedom"] <= 0):
        raise ValueError("kinetic temperature requires positive degrees of freedom")
    mass = receipt.get("total_mass_da")
    if mass is not None and not 0 < mass < math.inf:
        raise ValueError("require a positive finite OpenMM particle mass sum")
    if column == "density_kg_m3" and mass is None:
        raise ValueError("density requires total_mass_da; verify the complete run with max_segments=0. Nonvirtual massless particles leave the mass unknown")
    manifests, series = [], []
    traces: list[JsonDict] = []
    used: set[str] = set()
    for seed in seeds:
        recorded_trr: list[str | None] = []
        try:
            manifest, protocol, rows, hashes, _ = _read_series(
                file, seed, recorded_trr=recorded_trr, parent_file=parent_file, history=history,
                progress_end=progress,
            )
        except FileNotFoundError as exc:
            if progress is None:
                raise
            raise OpenMMReceiptError(
                "progress_missing", "Missing production records or thermal data in the pinned prefix.",
                "Restore the original equilibration and each segment up to progress_end_step.",
            ) from exc
        if used.intersection(hashes):
            raise ValueError("OpenMM thermo segment reused between seeds")
        used.update(hashes)
        manifests.append(manifest)
        data = np.asarray(rows, dtype=float)
        # Use the step clock, not rounded decimal timestamps, for boundary selection.
        stride = protocol.output_stride
        steps = protocol.nvt_steps + protocol.npt_steps + stride * np.arange(1, len(rows) + 1)
        time = analysis_times(steps.astype(np.int64), {"dt_ps": protocol.dt_ps}, relative=True)
        if window is not None:
            start_ps, end_ps = window
        first = int(np.searchsorted(time, math.nextafter(start_ps, -math.inf)))
        if window is not None:
            hi = int(np.searchsorted(time, math.nextafter(end_ps, math.inf), side="right"))
            if (not 0 <= start_ps <= end_ps or first >= hi or time[first] > math.nextafter(start_ps, math.inf)
                    or time[hi - 1] < math.nextafter(end_ps, -math.inf)):
                raise OpenMMReceiptError(
                    "progress_window",
                    f"Window endpoints must be saved samples ({time[0]} to {time[-1]} ps, "
                    f"stride {stride} steps of {protocol.dt_ps} ps).",
                    "Check the trajectory clock. Use two saved absolute times; no interpolation.",
                )
            steps, time, data = steps[:hi], time[:hi], data[:hi]
        if first == len(rows):
            raise ValueError("start time excludes all production samples")
        columns = {key: data[:, i] for i, key in enumerate(FIELDS[1:]) if i}
        if conversion:
            columns["temperature_k"] = columns["kinetic_kj_mol"] * conversion
        if mass is not None:
            # Numeric mass in Da corresponds to molar mass in g/mol; use each
            # observed volume before averaging, not the inverse mean volume.
            columns["density_kg_m3"] = mass / (0.602214076 * columns["volume_nm3"])
        # _read_series checked every file's row count and absolute step grid.
        # Keep its original segment index even when selection cuts through a file.
        per_segment = protocol.segment_steps // stride
        selected_segments = []
        for index in range(first // per_segment, (len(time) - 1) // per_segment + 1):
            start = max(first, index * per_segment)
            stop = min((index + 1) * per_segment, len(time))
            selected_segments.append(
                dict(
                    segment_index=index,
                    thermo_sha256=hashes[index],
                    recorded_trr_sha256=recorded_trr[index],
                    row_count=stop - start,
                    step_range=[int(steps[start]), int(steps[stop - 1])],
                    time_range_ps=[float(time[start]), float(time[stop - 1])],
                    means={k: float(v[start:stop].mean()) for k, v in columns.items()},
                )
            )
        if destination is not None:
            traces.append(
                dict(
                    step=steps,
                    time_ps=time,
                    recorded_time_ps=data[:, 0],
                    **columns,
                    selected=np.arange(len(rows)) >= first,
                    segment_index=np.arange(len(rows)) // per_segment,
                )
            )
        columns = {key: values[first:] for key, values in columns.items()}
        values = columns[column]
        half = len(values) // 2
        trace = np.column_stack((time[first:], values))
        series.append(
            dict(
                seed=seed,
                manifest_sha256=manifest,
                segment_count=len(hashes),
                selected_segment_count=len(selected_segments),
                selected_segments=selected_segments,
                target_temperature_k=protocol.temperature_k,
                production_ensemble=protocol.production_ensemble,
                equilibration_pressure_bar=protocol.pressure_bar,
                target_pressure_bar=(
                    protocol.pressure_bar if protocol.production_ensemble == "npt" else None
                ),
                saved_interval_steps=stride,
                row_count=len(values),
                discarded_rows=first,
                step_range=[int(steps[first]), int(steps[-1])],
                time_range_ps=[float(time[first]), float(time[-1])],
                **(dict(
                    observed_temperature_range_k=[
                        float(columns["temperature_k"].min()), float(columns["temperature_k"].max())
                    ],
                    mean_minus_target_k=float(columns["temperature_k"].mean()) - protocol.temperature_k,
                ) if "temperature_k" in columns else {}),
                min=float(values.min()),
                max=float(values.max()),
                last=float(values[-1]),
                mean=float(values.mean()),
                means={k: float(v.mean()) for k, v in columns.items()},
                second_minus_first_half=float(values[-half:].mean() - values[:half].mean())
                if half
                else None,
                sampling_diagnostics=sampling_diagnostics(
                    trace,
                    sample_count=len(trace),
                    source_sha256=_digest([manifest, column, first, temperature]
                                          + ([int(steps[-1])] if progress is not None else [])),
                    metadata=dict(xaxis="Time (ps)", yaxis=UNITS[column]),
                    legends={0: column},
                ) | {"source_engine": "openmm"},
            )
        )
    if production_digest(temperature, manifests, mass) != receipt["manifest_sha256"]:
        if parent_file is not None:
            raise OpenMMReceiptError(
                "extension_manifest_mismatch",
                "OpenMM production manifest or temperature conversion changed. A parent-only "
                "receipt cannot verify the combined series.",
                "Recover complete thermo_inputs from md_engine_openmm_run with the original "
                "extend_from request, execute=true and max_segments=0. Do not splice receipt fields.",
            )
        raise OpenMMReceiptError(
            "production_manifest_mismatch",
            "OpenMM production manifest, temperature conversion or mass changed.",
            "Use the complete thermo_inputs from the same run unchanged. With the original "
            "files, verify md_engine_openmm_run using execute=true and max_segments=0.",
        )
    means = np.array([run["mean"] for run in series])
    result = dict(
        status="ok",
        source_engine="openmm",
        limitations="Production is a stage, not an equilibrium test. Match recorded TRR hashes, seed, "
        "selected steps and stride before comparing geometry. RDF describes the saved frames only.",
        column=column,
        unit=UNITS[column],
        column_units={k: UNITS[k] for k in series[0]["means"]},
        replicas=series,
        temperature=temperature,
        requested_start_ps=start_ps,
        manifest_sha256=receipt["manifest_sha256"],
        mean=float(means.mean()),
        replica_sem=float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else None,
        scope="Production observations only. Verified record lineage and thermo bytes against "
        "the supplied handoff; no TRR or checkpoint binaries read. segment_count includes "
        "discarded segments. selected_segments uses zero-based file indices and selected "
        "observations only. Segments of a seed are not independent replicas. Equal replica means; "
        "SEM assumes independent seeds. Within-run diagnostics assume stationarity. "
        "No equilibration or convergence test.",
        scientific_qualification_passed=False,
    )

    if progress is not None:
        result.update(
            production_complete=False, progress_end_step=progress,
            target_end_step=protocol.nvt_steps + protocol.npt_steps + protocol.production_steps,
            requested_window_ps=window,
        )
        result["limitations"] = (
            f"Incomplete production at verification: step {progress} of {result['target_end_step']}. "
            "Windows of the same seed are not independent runs or temperature changes. "
            + result["limitations"]
        )
    if mass is not None:
        result.update(
            total_mass_da=mass,
            density_basis="Total simulated particle mass / instantaneous full cell volume. Includes isotope or force-field mass assignments. Not a solvent-only or accessible-volume density.",
        )
    if series[0]["production_ensemble"] == "nvt":
        result["scope"] += (
            " NVT cells are fixed separately at each NPT endpoint. Check per-seed volumes; "
            "between-seed variation can include different densities."
        )
    if destination is not None:
        from .openmm_thermo_report import publish

        result["report"] = publish(destination, result, traces)
    return result
