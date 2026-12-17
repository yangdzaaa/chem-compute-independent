"""Bounded kmos/kmcos cross-checks of a compiled finite lattice."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from .kinetic_handoff import Input
from .lattice_kmc_backends import input_receipt, native_runtime, probe_backends
from .lattice_kmc_diagnostics import (
    DiagnosticHistory,
    competition_report,
    prepare_diagnostics,
    record_event,
)
from .lattice_kmc_interactions import compile_interactions, corrected_rate
from .lattice_kmc_model import Model, PeriodicLattice, Positive, Seconds, compile_model, digest
from .lattice_kmc_observables import Layout, Residence, aggregate_window, window_values
from .lattice_kmc_products import selectivity_report
from .lattice_kmc_sampling import Sampling, block_errors

NATIVE_CONTRACT = "chem.compute.lattice-kmc-native-result.v1"
NATIVE_CHECKPOINT = "chem.compute.lattice-kmc-native-checkpoint.v1"
NATIVE_ADAPTER = "finite-cell.local_smart.v1"
MAX_SITES = 16
MAX_STATES = 32
MAX_PROCESSES = 256
MAX_REPLICAS = 8
MAX_EVENTS_PER_REPLICA = 20_000
TIMEOUT_S = 90
_ARTIFACT_LIMIT = 12 * 1024 * 1024
_CACHE_ENTRIES = 2
_CACHE_LOCK = Lock()
_BUILDS = OrderedDict()
_WORKER = Path(__file__).with_name("lattice_kmc_native_worker.py").resolve()


class NativePrefix(Input):
    events: Annotated[int, Field(ge=0, le=MAX_EVENTS_PER_REPLICA)]
    time_s: Seconds
    trace_sha256: str


class NativeCheckpoint(Input):
    contract_version: Literal[NATIVE_CHECKPOINT]
    backend: Literal["kmos", "kmcos"]
    backend_version: str
    input_sha256: str
    xml_sha256: str
    replicas: list[NativePrefix] = Field(min_length=1, max_length=MAX_REPLICAS)
    payload_sha256: str


NativeEvent = tuple[Positive, Annotated[int, Field(ge=0, lt=MAX_PROCESSES)]]


class NativeTrace(Input):
    events: list[NativeEvent] = Field(max_length=MAX_EVENTS_PER_REPLICA)
    crossing: NativeEvent | None
    reason: Literal["absorbed", "event_budget", "horizon"]
    state: list[str] = Field(min_length=1, max_length=MAX_SITES)


_TRACES = TypeAdapter(Annotated[list[NativeTrace], Field(min_length=1, max_length=MAX_REPLICAS)])


@dataclass(frozen=True)
class BuildArtifact:
    files: tuple[tuple[str, bytes], ...]
    sha256: str

    def restore(self, root):
        root.mkdir()
        for name, data in self.files:
            (root / name).write_bytes(data)


@dataclass(frozen=True)
class NativeObservations:
    seed: int
    time_s: float
    counts: list[list[int]]
    diagnostics: DiagnosticHistory | None


def _catalog(model, compiled, interactions):
    states = sorted({state for labels in model.site_types.values() for state in labels})
    if len(states) > MAX_STATES:
        raise ValueError("lattice_native_state_limit")
    names = {state: f"s{index:04d}" for index, state in enumerate(states)}
    initial = [site.initial for site in compiled.sites]
    rows = []
    for embedding, instance in enumerate(compiled.instances):
        correction = interactions.corrections[embedding] if interactions else None
        neighbors = correction.neighbors if correction else ()
        rate = compiled.rates[instance.rule_index]
        directions = [(False, rate.forward), (True, rate.reverse)]
        size = math.prod(len(values) for _, values in neighbors)
        if len(rows) + size * sum(value > 0 for _, value in directions) > MAX_PROCESSES:
            raise ValueError("lattice_native_process_limit")
        for reverse, base in directions:
            if base == 0:
                continue
            before, after = (instance.after, instance.before) if reverse else (
                instance.before, instance.after
            )
            for environment in product(*(values for _, values in neighbors)):
                context = tuple(
                    (site, names[state]) for (site, _), state in zip(neighbors, environment, strict=True)
                )
                value = base
                if correction is not None:
                    delta = math.fsum(
                        (correction.constant, *(
                            values[state] for (_, values), state in zip(
                                neighbors, environment, strict=True
                            )
                        ))
                    )
                    factor = correction.reverse_factor if reverse else correction.forward_factor
                    value = corrected_rate(base, factor, delta)
                if not 1e-100 <= value <= 1e100:
                    raise ValueError("lattice_native_rate_out_of_range")
                rows.append({
                    "name": f"p{len(rows):04d}",
                    "conditions": (*zip(instance.sites, map(names.get, before), strict=True), *context),
                    "actions": (*zip(instance.sites, map(names.get, after), strict=True), *context),
                    "rate": value, "rule_index": instance.rule_index, "reverse": reverse,
                    "embedding": embedding,
                })
    if not rows:
        raise ValueError("lattice_native_catalog_has_no_positive_rates")
    return names, rows, [names[state] for state in initial]


def _stage(argv, directory, label, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError(f"lattice_native_{label}_timeout")
    path = directory / f"{label}.log"
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        with path.open("wb") as log, subprocess.Popen(
            argv, cwd=directory, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True, env=env,
        ) as process:
            try:
                code = process.wait(timeout=remaining)
            except BaseException:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"lattice_native_{label}_timeout") from exc
    except OSError as exc:
        raise ValueError(f"lattice_native_{label}_unavailable:{type(exc).__name__}") from exc
    if code:
        raise ValueError(f"lattice_native_{label}_failed:{code}:{_log_tail(path)}")


def _log_tail(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 768))
        return " ".join(stream.read(768).decode("utf-8", "replace").split())


def _runtime_signature(command, interpreter):
    def identity(name):
        path = Path(name)
        if not path.is_file():
            return (name,)
        stat = path.stat()
        return (name, str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    return (
        identity(command), identity(interpreter), identity(_WORKER),
        tuple(os.environ.get(key) for key in (
            "PATH", "CC", "FC", "CFLAGS", "FFLAGS", "LDFLAGS", "SDKROOT",
            "F2PY_FCOMPILER", "MACOSX_DEPLOYMENT_TARGET",
        )),
    )


def _compiled_artifact(command, directory, deadline):
    _stage([command, "export", "-b", "local_smart", "model.xml", "build"], directory, "build", deadline)
    build = directory / "build"
    settings = build / "kmc_settings.py"
    binaries = tuple(build.glob("kmc_model*.so"))
    if not settings.is_file() or len(binaries) != 1:
        raise ValueError(f"lattice_native_build_output_missing:{_log_tail(directory / 'build.log')}")
    paths = (settings, binaries[0])
    if any(path.is_symlink() for path in paths):
        raise ValueError("lattice_native_build_output_not_regular")
    if sum(path.stat().st_size for path in paths) > _ARTIFACT_LIMIT:
        return None
    files = tuple((path.name, path.read_bytes()) for path in paths)
    return BuildArtifact(files, digest([
        [name, hashlib.sha256(data).hexdigest()] for name, data in files
    ]))


def _drop_build(key, future):
    with _CACHE_LOCK:
        if _BUILDS.get(key) is future:
            del _BUILDS[key]


def _get_build(key, command, work, deadline):
    with _CACHE_LOCK:
        future = _BUILDS.get(key)
        owner = future is None
        if owner:
            _BUILDS[key] = future = Future()
        _BUILDS.move_to_end(key)
    if owner:
        try:
            artifact = _compiled_artifact(command, work, deadline)
        except BaseException as exc:
            future.set_exception(exc)
            _drop_build(key, future)
            raise
        future.set_result(artifact)
        with _CACHE_LOCK:
            if artifact is None:
                _BUILDS.pop(key, None)
            while len(_BUILDS) > _CACHE_ENTRIES:
                oldest = next((name for name, job in _BUILDS.items() if job.done()), None)
                if oldest is None:
                    break
                _BUILDS.pop(oldest)
        return artifact, future, False
    try:
        artifact = future.result(timeout=max(0.0, deadline - time.monotonic()))
    except TimeoutError as exc:
        raise ValueError("lattice_native_build_wait_timeout") from exc
    if artifact is None:
        return _compiled_artifact(command, work, deadline), future, False
    artifact.restore(work / "build")
    return artifact, future, True


def _load_prefix(raw, backend, fingerprint, model, horizon):
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("contract_version") != NATIVE_CHECKPOINT:
        raise ValueError("lattice_native_checkpoint_version_mismatch")
    checkpoint = NativeCheckpoint.model_validate(raw)
    if checkpoint.payload_sha256 != digest(checkpoint.model_dump(exclude={"payload_sha256"})):
        raise ValueError("lattice_native_checkpoint_integrity_mismatch")
    if (checkpoint.backend, checkpoint.input_sha256, len(checkpoint.replicas)) != (
        backend, fingerprint, len(model.seeds),
    ):
        raise ValueError("lattice_native_checkpoint_model_mismatch")
    if any(row.time_s > horizon for row in checkpoint.replicas):
        raise ValueError("stop_time_precedes_lattice_checkpoint")
    return checkpoint


def _read_json(path, maximum):
    try:
        if path.stat().st_size > maximum:
            raise ValueError("lattice_native_output_size_limit")
        return json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("lattice_native_output_unreadable") from exc


def _read_traces(path):
    try:
        if path.stat().st_size > 8_000_000:
            raise ValueError("lattice_native_output_size_limit")
        return _TRACES.validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ValueError("lattice_native_trajectory_invalid") from exc


def _read_trace(raw, prefix, horizon, budget, names, catalog, compiled, sampling, layout,
                seed, diagnostics):
    events, crossing, reason = raw.events, raw.crossing, raw.reason
    if (
        len(events) > budget
        or (reason == "absorbed") != (crossing is None)
        or (reason == "event_budget" and len(events) != budget)
        or (crossing and (crossing[0] >= horizon) != (reason == "horizon"))
    ):
        raise ValueError("lattice_native_invalid_termination")
    previous_count = prefix.events if prefix else 0
    if prefix and (
        len(events) < previous_count
        or digest(events[:previous_count]) != prefix.trace_sha256
        or (previous_count and events[previous_count - 1][0] > prefix.time_s)
        or (len(events) > previous_count and events[previous_count][0] < prefix.time_s)
    ):
        raise ValueError("lattice_native_checkpoint_replay_mismatch")
    lookup = {name: state for state, name in names.items()}
    state = [site.initial for site in compiled.sites]
    residence = Residence(layout, compiled, state)
    integrals = [[0.0] * layout.size for _ in range(sampling.row_count)]
    counts = [[0] * (2 * len(compiled.rates)) for _ in range(sampling.row_count)]
    history = DiagnosticHistory(
        first=[None] * sampling.row_count, local_matches=[[] for _ in range(sampling.row_count)],
    ) if diagnostics[0] else None
    clock = 0.0

    def enabled(process):
        return all(names[state[site]] == name for site, name in process["conditions"])

    def matched_process(index):
        if index >= len(catalog):
            raise ValueError("lattice_native_invalid_process_index")
        process = catalog[index]
        if not enabled(process):
            raise ValueError("lattice_native_process_condition_mismatch")
        return process

    for event_time, index in events:
        if not clock < event_time < horizon:
            raise ValueError("lattice_native_invalid_event_time")
        process = matched_process(index)
        for row, duration in sampling.spans(clock, event_time):
            residence.accumulate(integrals[row], duration)
        windows = sampling.count_rows(event_time)
        if history is not None:
            record_event(
                history, windows, event_time, compiled.instances[process["embedding"]],
                not process["reverse"], state, compiled, diagnostics,
            )
        for row in windows:
            counts[row][2 * process["rule_index"] + process["reverse"]] += 1
        sites, updated = zip(*process["actions"], strict=True)
        residence.update(sites, tuple(lookup[value] for value in updated))
        clock = event_time
    observed = clock if reason == "event_budget" else horizon
    for row, duration in sampling.spans(clock, observed):
        residence.accumulate(integrals[row], duration)
    final_state = [names[value] for value in state]
    if crossing is not None:
        event_time, index = crossing
        if not clock < event_time < math.inf:
            raise ValueError("lattice_native_invalid_event_time")
        for site, name in matched_process(index)["actions"]:
            final_state[site] = name
    elif any(map(enabled, catalog)):
        raise ValueError("lattice_native_absorption_readback_mismatch")
    if final_state != raw.state:
        raise ValueError("lattice_native_final_state_readback_mismatch")
    observed_seconds = dict(sampling.spans(0.0, observed))
    values = [
        window_values(layout, compiled, observed_seconds.get(i, 0), integral, counts[i])
        for i, integral in enumerate(integrals)
    ]
    metadata = {
        "seed": seed, "trajectory_time_s": observed, "stop_reason": reason, "events_total": len(events),
        "events_this_call": len(events) - previous_count,
        "absorbed_at_s": clock if reason == "absorbed" else None,
    }
    record = {"time_s": observed, "events": len(events), "trace_sha256": digest(events)}
    return values, metadata, record, NativeObservations(seed, observed, counts, history)


def _windows(model, controls, compiled, layout, sampling, observations, diagnostics):
    windows = {}
    row_limit = controls.row_limit if controls.detail == "compact" else None
    definition = controls.selectivity
    competition = controls.diagnostics.competition if controls.diagnostics is not None else None
    for index, name in enumerate(("equilibration", "production")):
        start, end = sampling.windows()[index]
        duration = end - start
        eligible = [
            values[index] for values, metadata, _, _ in observations
            if duration and metadata["trajectory_time_s"] >= end
        ]
        usable = eligible if len(eligible) == len(observations) else []
        result = aggregate_window(
            model, compiled, layout, duration, usable, row_limit, row_offset=controls.row_offset,
        )
        result.update(
            start_s=start, end_s=end, completed_replica_count=len(eligible),
            sampling_status="not_requested" if not duration else "sampled" if usable else "incomplete",
        )
        if definition is not None:
            result["selectivity"] = (
                selectivity_report(definition, usable)
                if usable else {"status": "incomplete" if duration else "not_requested"}
            )
        if duration and competition is not None:
            result["competition"] = competition_report(
                competition, [row[3] for row in observations], [row[1] for row in observations],
                sampling, index, compiled, diagnostics,
            )
        if name == "production" and sampling.boundaries:
            result["block_sampling"] = {
                "status": "complete" if usable else "incomplete",
                "boundaries_s": list(sampling.boundaries),
            }
            if usable:
                block_errors(
                    result, [row[0][2:] for row in observations], compiled, definition,
                    row_offset=controls.row_offset,
                )
        windows[name] = result
    return windows


def run_native_lattice(model: Model, controls, raw_checkpoint):
    if model.network is not None and model.network.potential_protocol is not None:
        raise ValueError("lattice_native_potential_protocol_requires_internal_backend")
    diagnostics = controls.diagnostics
    if (
        controls.rate_study is not None or controls.size_study is not None
        or (diagnostics is not None and (diagnostics.coordination or diagnostics.local_flux))
        or controls.sampling_tolerance is not None
        or controls.rate_update != "local" or model.track_exposure or controls.detail == "replicas"
    ):
        raise ValueError("lattice_native_unsupported_analysis_use_internal")
    lattice = model.lattice
    site_count = (
        math.prod(lattice.shape) * len(lattice.basis)
        if isinstance(lattice, PeriodicLattice) else len(lattice.sites)
    )
    if site_count > MAX_SITES or len(model.seeds) > MAX_REPLICAS:
        raise ValueError("lattice_native_site_or_replica_limit")
    if len(set(model.seeds)) != len(model.seeds):
        raise ValueError("replica_seeds_must_be_unique")
    if any(seed > 2**31 - 1 for seed in model.seeds):
        raise ValueError("lattice_native_requires_31_bit_seeds")
    backend = controls.backend
    horizon = controls.stop_time_s if controls.stop_time_s is not None else model.end_time_s
    if horizon > model.end_time_s:
        raise ValueError("stop_time_exceeds_lattice_end_time")
    document = model.model_dump(mode="json")
    fingerprint = digest(document)
    checkpoint = _load_prefix(raw_checkpoint, backend, fingerprint, model, horizon)
    prefixes = checkpoint.replicas if checkpoint else [None] * len(model.seeds)
    budgets = [controls.event_budget + (prefix.events if prefix else 0) for prefix in prefixes]
    if max(budgets) > MAX_EVENTS_PER_REPLICA:
        raise ValueError("lattice_native_replay_budget_limit")
    command, interpreter = native_runtime(backend)
    if command is None or interpreter is None:
        raise ValueError(f"lattice_native_runtime_unavailable:{backend}")
    root = Path(os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", ""))
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("lattice_native_requires_absolute_evidence_root")
    root = root.resolve()
    repository = next((parent for parent in _WORKER.parents if (parent / ".git").exists()), None)
    if repository is not None and root.is_relative_to(repository):
        raise ValueError("lattice_native_evidence_root_must_be_outside_repository")
    compiled = compile_model(model)
    interactions = compile_interactions(model, compiled)
    prepared_diagnostics = prepare_diagnostics(model, compiled, diagnostics)
    names, catalog, initial = _catalog(model, compiled, interactions)
    sampling, layout = Sampling.build(model), Layout.build(model, compiled)
    if controls.selectivity is not None:
        reservoirs = {name for rate in compiled.rates for name in rate.reservoir_change}
        unknown = controls.selectivity.products.keys() - reservoirs
        if unknown:
            raise ValueError(f"lattice_selectivity_unknown_reservoirs:{','.join(sorted(unknown))}")
    if len(model.seeds) * sampling.row_count * (layout.size + 2 * len(model.rules)) > 4_000_000:
        raise ValueError("lattice_replica_observation_storage_limit_exceeded")
    request = {
        "species": list(names.values()), "initial": initial, "processes": catalog,
        "seeds": model.seeds, "horizon": horizon, "budgets": budgets,
    }
    deadline = time.monotonic() + TIMEOUT_S
    with tempfile.TemporaryDirectory(prefix=f"lattice-{backend}-", dir=root) as scratch:
        work = Path(scratch)
        payload, version_path = work / "input.json", work / "version.json"
        payload.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        _stage(
            [interpreter, "-I", _WORKER, "export", backend, payload, version_path],
            work, "export", deadline,
        )
        version = _read_json(version_path, 1024)
        xml_sha = hashlib.sha256((work / "model.xml").read_bytes()).hexdigest()
        if checkpoint and (checkpoint.backend_version, checkpoint.xml_sha256) != (version, xml_sha):
            raise ValueError("lattice_native_checkpoint_backend_mismatch")
        export_finished = time.monotonic()
        key = (backend, version, xml_sha, _runtime_signature(command, interpreter))
        artifact, build_future, build_reused = _get_build(key, command, work, deadline)
        build_finished = time.monotonic()
        build = work / "build"
        output = work / "trajectory.json"
        try:
            _stage([interpreter, "-I", _WORKER, "execute", backend, payload, output], build, "run", deadline)
            rows = _read_traces(output)
        except ValueError:
            _drop_build(key, build_future)
            raise
    if len(rows) != len(model.seeds):
        raise ValueError("lattice_native_replica_readback_mismatch")
    observations = [
        _read_trace(
            raw, prefix, horizon, budget, names, catalog, compiled, sampling, layout, seed,
            prepared_diagnostics,
        )
        for raw, prefix, budget, seed in zip(rows, prefixes, budgets, model.seeds, strict=True)
    ]
    readback_finished = time.monotonic()
    finished = all(row[1]["trajectory_time_s"] == model.end_time_s for row in observations)
    capabilities = probe_backends() if controls.backend_probe else None
    indices = range(len(model.rules))
    if controls.detail == "compact":
        indices = indices[controls.row_offset : controls.row_offset + controls.row_limit]
    result = {
        "contract_version": NATIVE_CONTRACT, "status": "complete" if finished else "partial",
        "source_mode": "native_execution", "scientific_qualification": "not_evaluated",
        "solver": NATIVE_ADAPTER, "backend": backend, "backend_version": version,
        "input_sha256": fingerprint, "input_receipt": input_receipt(
            document, controls.model_dump(mode="json"), backend_capabilities=capabilities,
            solver=NATIVE_ADAPTER,
        ),
        "native_receipt": {
            "model_xml_sha256": xml_sha, "event_catalog_sha256": digest(catalog),
            "readback_sha256": digest([row.model_dump(mode="json") for row in rows]),
            "native_process_count": len(catalog),
            "build_reused": build_reused,
            "build_artifact_sha256": artifact.sha256 if artifact else None,
            "elapsed_s": {
                "export": export_finished - (deadline - TIMEOUT_S),
                "build": build_finished - export_finished,
                "execution_and_readback": readback_finished - build_finished,
            },
            "readback_verified": True, "checkpoint_method": "same-backend event prefix replay",
        },
        "chemical_balance": compiled.chemistry_report,
        "local_detailed_balance": interactions.report if interactions else None,
        "rates": [
            {
                "rule_id": model.rules[index].id,
                "pathway": model.rules[index].pathway,
                "forward_s_inv": compiled.rates[index].forward,
                "reverse_s_inv": compiled.rates[index].reverse,
                "orientation": model.rules[index].orientation,
                "reservoir_change_forward": compiled.rates[index].reservoir_change,
                "provenance": compiled.rates[index].provenance,
            }
            for index in indices
        ],
        "lattice": {"source": lattice.source, "site_count": site_count, "edge_count": len(compiled.edges)},
        "normalization": {
            "time_unit": "s", "rate_unit": "s^-1 per matching assignment",
            "tof_site_count": compiled.tof_site_count, "window_endpoint_convention": "[start, end)",
        },
        "replicas": [row[1] for row in observations],
        "windows": _windows(model, controls, compiled, layout, sampling, observations, prepared_diagnostics),
    }
    if controls.detail == "compact":
        result.update(
            rate_row_count=len(model.rules), row_offset=controls.row_offset, row_limit=controls.row_limit
        )
        if interactions is not None:
            report = result["local_detailed_balance"]
            report["rule_row_count"] = len(report["rules"])
            report["rules"] = [report["rules"][index] for index in indices]
    if capabilities is not None:
        result["backend_capabilities"] = capabilities
    if not finished or controls.include_checkpoint:
        saved = {
            "contract_version": NATIVE_CHECKPOINT, "backend": backend, "backend_version": version,
            "input_sha256": fingerprint, "xml_sha256": xml_sha,
            "replicas": [row[2] for row in observations],
        }
        result["checkpoint"] = {**saved, "payload_sha256": digest(saved)}
    return result
