"""Verify upstream online density moments without fabricating block traces."""

import hashlib
import json
from pathlib import Path

import numpy as np


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _identity(path):
    p = Path(path).resolve(strict=True)
    stat = p.stat()
    return [
        str(p),
        stat.st_size,
        str(stat.st_mtime_ns),
        str(stat.st_ctime_ns),
        str(stat.st_dev),
        str(stat.st_ino),
    ]


def _paired(prefixes, final, width, stride, index):
    """Invert consecutive Welford means, checking the independent M2 recurrence."""
    if not isinstance(prefixes, list) or len(prefixes) + 1 != final["selected"] // width:
        raise ValueError("missing_density_block")
    previous = np.zeros_like(final["mean"], dtype=float)
    variance_sum = np.zeros_like(previous)
    samples = []
    dt = final["interval"]
    if not np.isfinite(dt) or dt <= 0 or stride < 1:
        raise ValueError("invalid_density_interval")
    for i, record in enumerate([*prefixes, final], 1):
        state = dict(record)
        if (
            state.pop("state_sha256") != _digest(state)
            or state["config"] != final["config"]
            or not state["files"]
            or state["files"] != final["files"][: len(state["files"])]
            or state["selected"] != i * width
            or state["first_time"] != final["first_time"]
            or not np.isclose(state["interval"], dt, rtol=1e-6, atol=0)
            or state["total"] != final["total"] - (final["selected"] - i * width) * stride
            or np.any(state.get("pending", 0))
        ):
            raise ValueError("inconsistent_density_prefix")
        mean = np.asarray(state["mean"])
        if mean.shape != previous.shape or np.shape(state["m2"]) != previous.shape:
            raise ValueError("invalid_density_prefix_shape")
        sample = previous + i * (mean - previous)
        variance_sum += (sample - previous) * (sample - mean)
        if (
            not np.isfinite(sample).all()
            or sample.min() < -1e-12
            or not np.allclose(variance_sum, state["m2"], rtol=1e-8, atol=1e-14)
        ):
            raise ValueError("inconsistent_density_prefix_moments")
        samples.append(np.maximum(sample[:, index], 0))
        previous = mean
    return np.asarray(samples)


def stream_density(md, cfg):
    source = md["result"]
    args = dict(md["stream_request"])
    topology = _identity(args.pop("topology"))
    paths = args.pop("paths")
    seed = args.pop("seed", None)
    replicas = [dict(seed=seed, paths=paths), *args.pop("replicas", [])]
    ref = md.get("independent_replicas_ref")
    if ref is not None and (len(replicas) < 2 or not isinstance(ref, str) or not ref.strip()):
        raise ValueError("invalid_replica_evidence")
    if "replicas" in source and (
        source.get("weighting")
        != "equal per replica; independent seeds declared, independence not verified"
        or source.get("failed_replicas")
        or any(type(r["seed"]) is not int or r["seed"] <= 0 for r in replicas)
    ):
        raise ValueError("invalid_stream_replica_context")
    if (
        args.pop("detail") != "density"
        or source["status"] != "ok"
        or source.get("blockers")
        or source.get("readiness", {}).get("blockers")
        or cfg.exposure
        or (cfg.independent_blocks_ref and ("block_prefixes" not in md or len(replicas) != 1))
        or not isinstance(md["sampling_ref"], str)
        or not md["sampling_ref"].strip()
        or len({r["seed"] for r in replicas}) != len(replicas)
    ):
        raise ValueError("verified_density_only_no_frame_or_block_inference")
    discard = args.pop("discard_ps")
    stride = args.pop("stride")
    for k in (
        "chunk_frames",
        "resume_state",
        "rebuild_changed",
        "expected_last_step",
        "isolate_failures",
    ):
        args.pop(k, None)
    args = {k: v for k, v in args.items() if not k.endswith("_ref")}
    edges = args["edges_nm"]
    if source["edges_nm"] != edges or not np.all(np.diff(edges) > 0):
        raise ValueError("stream_bin_mismatch")
    index = [edges[i : i + 2] for i in range(len(edges) - 1)].index(cfg.bin_nm)
    records = source.get("replicas", [source])
    means = []
    seen = set()
    evidence = []
    for run, spec in zip(records, replicas, strict=True):
        seed = spec["seed"]
        files = [_identity(p) for p in spec["paths"]]
        for file in files:
            identity = tuple(file[-2:])
            if identity in seen:
                raise ValueError("duplicate_stream_file")
            seen.add(identity)
        state = source["resume_state"]
        state = dict(state[str(seed)] if "replicas" in source else state)
        digest = state.pop("state_sha256")
        n = run["blocks"]
        if (
            digest != _digest(state)
            or run.get("status", "ok") != "ok"
            or run.get("blockers")
            or not files
            or state["files"] != files
            or run.get("seed") != seed
            or state["config"] != _digest([topology, discard, stride, seed, args])
            or run["edges_nm"] != edges
            or run["frames"] != state["selected"]
            or n < 2
            or run["frames"] != n * args["block_frames"]
            or run["pending_frames"]
            or run.get("pending_bytes")
            or not 0 <= run["new_frames"] <= run["frames"]
        ):
            raise ValueError("stream_identity_or_incomplete_blocks")
        average = np.asarray(state["mean"])
        m2 = np.asarray(state["m2"])
        if (
            average.shape != (2, len(edges) - 1)
            or m2.shape != average.shape
            or np.any(m2 < 0)
            or np.any(average < 0)
        ):
            raise ValueError("invalid_stream_moments")
        sem = np.sqrt(m2 / (n * (n - 1)))
        for i, label in enumerate(("C", "N")):
            for field, value in (
                ("mol_L", average[i]),
                ("number_nm3", average[i] * 0.602214076),
                ("block_sem_mol_L", sem[i]),
            ):
                actual = run[label][field]
                if np.shape(actual) != value.shape or not np.allclose(
                    actual, value, atol=1e-12, rtol=1e-9
                ):
                    raise ValueError("stream_moments_mismatch")
        # Bound every individual complete-block mean using its squared deviation sum.
        radius = np.sqrt(m2[:, index] * (n - 1) / n)
        low, high = np.maximum(0, average[:, index] - radius), average[:, index] + radius
        trace = {}
        if "block_prefixes" in md:
            prefixes = md["block_prefixes"]
            if len(replicas) > 1:
                if set(prefixes) != {str(r["seed"]) for r in replicas}:
                    raise ValueError("missing_replica_prefixes")
                prefixes = prefixes[str(seed)]
            paired = _paired(
                prefixes, dict(state, state_sha256=digest), args["block_frames"], stride, index
            )
            low, high = paired.min(0), paired.max(0)
            trace = dict(
                prefix_sha256=[s["state_sha256"] for s in prefixes],
                block_duration_ps=state["interval"] * stride * args["block_frames"],
                paired_CN_mol_L=paired.tolist(),
            )
        if np.any(high > cfg.max_mol_L):
            raise ValueError("stream_dilute_range_not_established")
        means.append(average)
        evidence.append(
            dict(
                seed=seed,
                frames=run["frames"],
                blocks=n,
                state_sha256=digest,
                paths=spec["paths"],
                new_frames=run["new_frames"],
                block_bounds_mol_L={
                    k: [float(a), float(b)] for k, a, b in zip("CN", low, high, strict=True)
                },
                **trace,
            )
        )
    if len(means) > 1:
        for i, label in enumerate(("C", "N")):
            values = np.asarray(means)[:, i, :]
            for key, expected in (
                ("mol_L", values.mean(0)),
                ("replica_sem_mol_L", values.std(0, ddof=1) / np.sqrt(len(values))),
            ):
                actual = source["ensemble"][label][key]
                if np.shape(actual) != expected.shape or not np.allclose(
                    actual, expected, atol=1e-12, rtol=1e-9
                ):
                    raise ValueError("stream_replica_mismatch")
    single_trace = len(means) == 1 and "block_prefixes" in md
    values = (
        np.asarray(evidence[0]["paired_CN_mol_L"])
        if single_trace
        else np.asarray(means)[:, :, index]
    )
    return values, dict(
        paired_blocks=single_trace,
        sampling_ref=md["sampling_ref"],
        topology=topology[0],
        replicas=evidence,
        independent_replicas_ref=md.get("independent_replicas_ref"),
        weighting="equal_replica_complete_blocks",
        snapshot_checked=False,
    )
