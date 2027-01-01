"""Re-estimate a shared requested time interval from pinned production CSV observations."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import numpy as np
from chem_compute_core.runtime_support import JsonDict

from .interface_report import saved_results
from .sampling_diagnostics import MAX_ROWS, sampling_diagnostics


def reopen(resolve: Callable[[str], Path], spec: JsonDict, manifest: JsonDict) -> JsonDict:
    hashes = manifest.get("file_sha256", {})
    if not isinstance(hashes, dict) or "analysis.json" not in hashes:
        raise ValueError("thermo_window_ps requires pinned thermo report manifests")
    path = Path(spec["path"]).with_name("analysis.json")
    source = saved_results(
        [dict(path=str(path), sha256=hashes["analysis.json"])], resolve, kind="thermo"
    )[0]
    if manifest.get("column") != source.get("column") or manifest.get(
        "source_manifest_sha256"
    ) != source.get("manifest_sha256"):
        raise ValueError("thermo manifest and analysis disagree")
    return source


def recut(
    resolve: Callable[[str], Path],
    spec: JsonDict,
    manifest: JsonDict,
    source: JsonDict,
    row: JsonDict,
    engine: str,
    window: list[float],
    *,
    first_retained: bool = False,
) -> JsonDict:
    batch = engine == "gromacs" and "gromacs_runs" in source
    suffix = "-seeds" if batch else ""
    if manifest.get("schema_version") != f"chem.compute.md.{engine}-thermo{suffix}.v1":
        raise ValueError("wrong engine or unsupported thermo manifest")
    if len(window) != 2 or not np.isfinite(window).all() or not 0 <= window[0] < window[1]:
        raise ValueError("require increasing nonnegative thermo_window_ps")
    name = "dynamics.csv"
    if engine == "openmm" or batch:
        if type(row["seed"]) is not int or row["seed"] < 1:
            raise ValueError("invalid archived thermo seed")
        name = f"seed-{row['seed']}.csv"
    path = resolve(str(Path(spec["path"]).with_name(name)))
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > 64 * 1024**2:
            raise ValueError("thermo CSV exceeds 64 MiB")
        raw = handle.read(size + 1)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != size or digest != manifest["file_sha256"].get(name):
        raise ValueError("thermo CSV SHA-256 mismatch")

    column = source["column"]
    skip = row["discarded_rows"]
    count = skip + row["row_count"]
    if not 0 <= skip < count <= MAX_ROWS:
        raise ValueError("invalid archived thermo row count or more than 250000 observations")
    data = np.empty((count, 2))
    n = 0
    for i, record in enumerate(csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))):
        if i >= count or record["selected"] != str(i >= skip):
            raise ValueError("inconsistent archived production selection")
        data[i] = float(record["time_ps"]), float(record[column])
        n += 1
    del raw
    times = data[:, 0]
    if (
        n != count
        or not np.isfinite(data).all()
        or np.any(np.diff(times) <= 0)
        or [times[skip], times[-1]] != row["time_range_ps"]
    ):
        raise ValueError("inconsistent thermo CSV clock or observations")
    if (
        engine == "openmm"
        and column != manifest["column"]
        and not math.isclose(
            float(data[skip:, 1].mean()), row["means"][column], rel_tol=1e-12, abs_tol=1e-12
        )
    ):
        raise ValueError("archived OpenMM column disagrees with its retained mean")
    # Never bring back observations excluded from the original report.
    lo, hi = window
    clock = {}
    if first_retained:
        # Use the reported decimal ps labels; 0.1 + 0.2 must not exclude
        # an observation at 0.3 on a closed boundary.
        origin = Decimal(str(float(times[skip])))
        lo, hi = (float(origin + Decimal(str(offset))) for offset in window)
        clock = dict(first_retained_ps=float(origin), requested_absolute_window_ps=[lo, hi])
    if lo < times[skip] or hi > times[-1]:
        raise ValueError("window outside retained production interval")
    start = int(np.searchsorted(times, lo))
    stop = int(np.searchsorted(times, hi, side="right"))
    if stop - start < 2:
        raise ValueError("need at least two real observations per requested window")
    selected = data[start:stop]
    if first_retained:
        clock["observed_elapsed_ps"] = [
            float(Decimal(str(float(t))) - origin) for t in selected[[0, -1], 0]
        ]
    estimate = sampling_diagnostics(
        selected,
        sample_count=len(selected),
        source_sha256=hashlib.sha256(
            json.dumps([digest, column, start, stop]).encode()
        ).hexdigest(),
        metadata=dict(xaxis="Time (ps)", yaxis=source["unit"]),
        legends={0: column},
    )
    return dict(
        row_count=len(selected),
        seed=row.get("seed"),
        time_range_ps=[float(times[start]), float(times[stop - 1])],
        mean=float(selected[:, 1].mean()),
        sampling_diagnostics=estimate,
        manifest_sha256=row["manifest_sha256"],
        csv_sha256=digest,
        first_data_row=start,
        last_data_row=stop - 1,
        **clock,
    )


def replica_values(measurements: list[JsonDict]) -> tuple[float, float | None]:
    means = [row["mean"] for row in measurements]
    n = len(means)
    if n != len({row["seed"] for row in measurements}) or n != len(
        {row["manifest_sha256"] for row in measurements}
    ):
        raise ValueError("repeated thermo replica source")
    return float(np.mean(means)), float(np.std(means, ddof=1) / math.sqrt(n)) if n > 1 else None
