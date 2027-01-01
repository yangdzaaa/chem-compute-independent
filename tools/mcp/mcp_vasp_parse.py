"""Invoke VASP parsers on collected snapshots and keep parsing separate from scientific assessment."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from contextlib import ExitStack
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from chem_mcp_shared import JsonDict
from mcp_operation_values import file_sha256 as file_sha256
from mcp_operation_values import optional_string as optional_string
from mcp_project_context import (
    _project_facade_delegated_blocked as _project_facade_delegated_blocked,
)
from mcp_project_context import _project_facade_projection as _project_facade_projection
from mcp_project_context import _project_facade_result_payload as _project_facade_result_payload


def local_vasp_output_names(output_dir: Path, *, neb: bool, parser: str | None = None) -> list[str]:
    """Use the same candidate set for parsing and checking an existing analysis."""
    if parser == "doscar":
        return ["DOSCAR"]
    if not neb:
        return [
            "OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml", "vasp.err",
            "INCAR", "POSCAR", "KPOINTS", "runbook.md",
        ]
    names = ["INCAR", "neb-path.json", "neb.dat", "NEB.dat", "vasp.err"]
    for directory in sorted(output_dir.iterdir()):
        if re.fullmatch(r"[0-9]{2,3}", directory.name) and directory.is_dir():
            names.extend(
                directory.name + "/" + filename
                for filename in ("POSCAR", "CONTCAR", "OUTCAR", "OSZICAR", "vasprun.xml", "vasp.err")
            )
    return names


@lru_cache(maxsize=1)
def _parser_version():
    from mcp_identity import runtime_server_version

    versions = [runtime_server_version(), "vasp.output-alignment.v7"]
    for lib in ("ase", "pymatgen", "pymatgen-core", "numpy"):
        try:
            versions.append(version(lib))
        except PackageNotFoundError:
            versions.append(None)
    return versions


def _digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _restore_prepared_inputs(arguments, task, collection, directory):
    """Add pinned inputs to the private parser view, never to the output receipt."""
    from chem_compute_core.file_output import PinnedOutputDirectory
    from project_tasks import task_directory

    remote = (collection or {}).get("remote_workdir")
    context = task.get("context") or {}
    if (not remote or remote != context.get("remote_workdir")
            or (collection.get("target") and collection["target"] != context.get("target"))):
        return {}
    root, project = task_directory(arguments)
    # A reopened project can have the same authoritative task but a different
    # evidence root. Never follow an earlier session's snapshot pointer.
    workdir = context.get("workdir")
    matching_run = (
        isinstance(workdir, str) and workdir == collection.get("local_dir")
        and collection.get("collection_status") == "completed"
        and context.get("engine") == "vasp" and context.get("target")
        and task.get("task_id") == arguments.get("task_id")
        and Path(workdir).is_relative_to(project) and Path(workdir) != project
    )
    restored = {}
    for name in ("POSCAR", "KPOINTS", "INCAR"):
        if name == "INCAR":
            # The inline text is useful for diagnosis, but endpoint scope
            # requires the actual input bound to this task and collection.
            target = (collection.get("collection_observation") or {}).get("target")
            if (task.get("task_id") != arguments.get("task_id") or context.get("engine") != "vasp"
                    or (target and target != context.get("target"))):
                continue
        item = (task.get("input_identity") or {}).get(name) or {}
        digest = item.get("sha256")
        if ((directory / name).exists()
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or type(item.get("bytes")) is not int or not 0 < item["bytes"] <= 2_000_000):
            continue
        source = root / "inputs" / digest / name
        try:
            if item.get("snapshot_path") == str(source):
                if not source.is_file() or source.resolve() != source or source.stat().st_size != item["bytes"]:
                    continue
                with source.open("rb") as stream:
                    data = stream.read(item["bytes"] + 1)
            elif matching_run and (item.get("snapshot_unavailable") is True or item.get("snapshot_path")):
                with PinnedOutputDirectory(Path(workdir)) as folder:
                    data, _ = folder.read_bytes(name, max_bytes=item["bytes"])
            else:
                continue
        except (OSError, ValueError, NotImplementedError):
            continue
        if len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == digest:
            with (directory / name).open("xb") as stream:
                stream.write(data)
            restored[name] = {"sha256": digest, "bytes": len(data)}
    return restored


def _snapshot_observation(summary):
    """Keep content observations, never paths or receipts of the disposable parser view."""
    if not isinstance(summary, dict):
        return summary
    transient = {"path", "transport_receipt", "transport", "execution_location", "target", "client_workdir"}
    return {key: value for key, value in summary.items() if key not in transient}


def _xml_frame_observation(delegate, directory, identity):
    """Keep only source-bound observations; never persist the parser's transient snapshot paths."""
    parsed = delegate(server="vasp", tool="vasp_parse_vasprun", arguments={
        "path": str(directory / "vasprun.xml"), "compare_local_outputs": True,
    })
    xml = _project_facade_result_payload(parsed)
    check = xml.get("output_crosscheck") or {}
    # A truncated XML can be BLOCK and still contain historical closed steps.
    if (xml.get("source_unchanged") is not True
            or xml.get("source_sha256") != identity["vasprun.xml"]["sha256"]
            or "changed_files" in check):
        return {"frame_alignment": {"status": "unverified", "issues": ["xml_snapshot_unverified"]}}
    alignment = check.get("frame_alignment")
    if alignment is None:
        alignment = {"status": "incomplete", "issues": check.get("issues") or ["xml_final_frame_unverified"]}
    elif any(check.get("source_sha256", {}).get(name) != identity[name]["sha256"]
             for name in ("OUTCAR", "vasprun.xml")):
        return {"frame_alignment": {"status": "unverified", "issues": ["xml_outcar_snapshot_unverified"]}}
    return {
        "frame_alignment": alignment, "ordered_species": xml.get("ordered_species"),
        "source_sha256": xml["source_sha256"],
        "last_complete_ionic_frame": xml.get("last_complete_ionic_frame"),
    }


def _diagnose_snapshot(delegate, options, identity, project_root, task_id, *, pair=None):
    """Serialize identical reads. Never replay an authorization, job or collection receipt."""
    from chem_compute_ops._file_lock import project_file_lock

    def diagnose():
        diagnosis = delegate(server="vasp", tool="vasp_diagnose_convergence", arguments=options)
        if pair and not _project_facade_delegated_blocked(diagnosis):
            result = _project_facade_result_payload(diagnosis)
            observation = _xml_frame_observation(delegate, Path(options["workdir"]), pair)
            return {**diagnosis, "result": {**result, "xml_observation": observation}}
        return diagnosis

    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not identity or not root or not Path(root).is_absolute():
        return diagnose(), False
    directory = Path(root) / "vasp-parses"
    slot = directory / (_digest([str(project_root), task_id]) + ".json")
    key = _digest([_parser_version(), identity, {k: v for k, v in options.items() if k != "workdir"}])
    with ExitStack() as stack:
        try:
            if directory.is_symlink() or slot.is_symlink():
                raise ValueError("unsafe_parse_cache")
            directory.mkdir(mode=0o700, exist_ok=True)
            stack.enter_context(project_file_lock(slot))
        except (OSError, ValueError):
            return diagnose(), False
        try:
            entry = json.loads(slot.read_text(encoding="utf-8"))
            data = entry["diagnosis"]
            if (entry["key"] == key and entry["digest"] == _digest([key, data])
                    and isinstance(data, dict) and data.get("outcar_summary")):
                return {"call_status": "ok", "result_status": "ok", "result": data}, True
        except (OSError, ValueError, TypeError, KeyError):
            pass
        fresh = diagnose()
        result = _project_facade_result_payload(fresh)
        if (fresh.get("call_status", fresh.get("status")) == "ok"
                and not _project_facade_delegated_blocked(fresh)
                and result.get("status", "ok") == "ok" and result.get("outcar_summary")
                and result["outcar_summary"].get("source_unchanged") is not False
                and not result["outcar_summary"].get("truncated")
                and (not pair or result.get("xml_observation", {}).get("source_sha256"))
                and ("OSZICAR" not in identity or result.get("oszicar_summary"))):
            data = {k: _snapshot_observation(result[k]) if k.endswith("_summary") else result[k] for k in (
                "status", "outcar_summary", "oszicar_summary", "contcar_summary", "convergence",
                "failure_class", "trajectory_health", "output_trends", "iteration_limits",
                "suggested_next_action", "structure_issues", "xml_observation",
            ) if k in result}
            # Retain classified runtime evidence without caching user stderr text.
            if result.get("stderr_summary"):
                data["stderr_summary"] = {"markers": result["stderr_summary"].get("markers")}
            temporary = None
            try:
                payload = {"key": key, "diagnosis": data, "digest": _digest([key, data])}
                with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as handle:
                    temporary = Path(handle.name)
                    json.dump(payload, handle, allow_nan=False)
                temporary.replace(slot)
            except (OSError, TypeError, ValueError):
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return fresh, False


def _project_facade_vasp_parse_local_outputs(arguments: JsonDict, *, project_root: Path, task_id: str, workdir: Path, output_dir: Path, backend: str, execute_requested: bool, collection: JsonDict | None=None, internal_authorization: JsonDict | None=None, delegate) -> JsonDict:
    from output_identity import verified_output_snapshot

    if arguments.get("analysis_kind") == "neb":
        return _project_facade_vasp_parse_neb_outputs(
            arguments,
            project_root=project_root,
            task_id=task_id,
            workdir=workdir,
            output_dir=output_dir,
            backend=backend,
            execute_requested=execute_requested,
            collection=collection,
        delegate=delegate)

    names = local_vasp_output_names(output_dir, neb=False, parser=arguments.get("parser"))
    try:
        with verified_output_snapshot(
            [output_dir / name for name in names], collection=collection
        ) as snapshot:
            parse_start = time.monotonic()
            result = _project_facade_vasp_parse_snapshot(
                arguments,
                project_root=project_root,
                task_id=task_id,
                workdir=workdir,
                output_dir=snapshot.directory,
                identity=snapshot.identity,
                backend=backend,
                execute_requested=execute_requested,
                collection=collection,
                internal_authorization=internal_authorization,
            delegate=delegate)
            result["parse_seconds"] = time.monotonic() - parse_start
            geometry = snapshot.directory / "CONTCAR"
            if (
                not _project_facade_delegated_blocked(result)
                and geometry.is_file()
                and 0 < geometry.stat().st_size <= 2_000_000
                and result.get("analysis_result", {}).get("diagnostic_summary", {}).get(
                    "contcar_status"
                ) != "unparsed"
            ):
                result["visualization_structures"] = [
                    {
                        "role": "observed",
                        "format": "vasp",
                        "source_name": "CONTCAR",
                        "data": geometry.read_text(encoding="utf-8"),
                    }
                ]
        if collection is not None:
            # Keep a verified collection even when the parser reports a blocker;
            # a later analysis may use another supported analysis kind.
            result["vasp_collection"] = collection
        if not _project_facade_delegated_blocked(result):
            history = (
                result.get("analysis_result", {})
                .get("oszicar_summary", {})
                .get("electronic_history", {})
            )
            result.update(
                output_identity=snapshot.identity,
                output_origin=snapshot.origin,
                parser_contract="chem.compute.vasp.output.v2",
                parser_parameters={
                    **{
                        key: arguments[key]
                        for key in ("analysis_kind", "task_family", "parser", "dos_projection", "dos_elements",
                                    "adsorbate_indices_1based", "surface_normal", "include_force_reference", "bonds")
                        if key in arguments
                    },
                    **(
                        {
                            "electronic_history_parser": {
                                key: history.get(key)
                                for key in ("schema_version", "status", "upstream_versions")
                            }
                        }
                        if history
                        else {}
                    ),
                },
            )
            kind = optional_string(arguments.get("analysis_kind")) or "output"
            analysis = result.get("analysis_result") or {}
            if analysis.get("xml_observation"):
                # Distinguish pre-crosscheck receipts for identical files and options.
                result["parser_parameters"]["xml_frame_alignment"] = "v1"
            parsed = (
                kind in {"output", "convergence"}
                and snapshot.identity.get("OUTCAR", {}).get("bytes", 0) > 0
                and analysis.get("outcar_summary")
            ) or (
                kind == "dos"
                and snapshot.identity.get(
                    "DOSCAR" if arguments.get("parser") == "doscar" else "vasprun.xml", {}
                ).get("bytes", 0) > 0
                and analysis.get("plot_data")
            )
            if execute_requested and result.get("status") == "ok" and parsed:
                # The parser consumed a local snapshot and its source bytes
                # were rechecked after parsing. No execution or scientific
                # qualification is inferred from that observation.
                result.update(
                    source_mode="real.local",
                    output_collected=True,
                    output_parsed=True,
                )
        return result
    except (ValueError, OSError) as exc:
        code = (
            str(exc)
            if isinstance(exc, ValueError) and str(exc).startswith(("output_", "doscar_", "vasp_dos_"))
            else "output_snapshot_failed"
        )
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine="vasp",
            workdir=workdir,
            backend=backend,
            delegated={"status": "blocked", "blockers": [code]},
            execution_allowed=False,
            execute_requested=execute_requested,
            extra={"output_identity": {}, "output_origin": None},
        )


def _restore_neb_images(project_root, task_id, collection, snapshot):
    """Never reinterpret a collection of internal images as an endpoint-to-endpoint path."""
    from chem_compute_vasp.modeling import NebCandidatePath, review_neb_candidate_path
    from project_tasks import latest_task

    task = latest_task({"project_root": str(project_root), "task_id": task_id}) or {}
    context = task.get("context") or {}
    if not context.get("neb_path"):
        return {}
    receipt = task.get("retained_vasp_collection") or {}
    if (not task.get("calculation_id") or receipt.get("calculation_id") != task["calculation_id"]
            or receipt.get("task_id") != task_id or receipt.get("target") != context.get("target")
            or not collection.get("remote_workdir")
            or receipt.get("remote_workdir") != collection["remote_workdir"]
            or context.get("remote_workdir") != collection["remote_workdir"]):
        raise ValueError("neb_collected_path_binding_mismatch")
    artifacts = {item["name"]: item for item in receipt.get("artifacts", [])}
    for name, identity in snapshot.identity.items():
        saved = artifacts.get(name, {})
        if (saved.get("sha256") != identity["sha256"] or saved.get("bytes") != identity["bytes"]
                or saved.get("remote_sha256") != identity["sha256"]):
            raise ValueError("neb_collected_output_binding_mismatch:" + name)
    reviewed = review_neb_candidate_path(NebCandidatePath.model_validate(context["neb_path"]))
    if reviewed["status"] != "ok":
        raise ValueError("neb_collected_path_review_mismatch")
    actual, restored = task.get("input_identity") or {}, {}
    for image in reviewed["images"]:
        name = image["image_id"] + "/POSCAR"
        source = image["poscar_content"].encode()
        file = snapshot.directory / name
        identity = {"sha256": image["sha256"], "bytes": len(source)}
        if any((actual.get(name) or {}).get(key) != value for key, value in identity.items()):
            raise ValueError("neb_collected_image_hash_mismatch:" + name)
        if file.exists():
            if file_sha256(file) != image["sha256"]:
                raise ValueError("neb_collected_image_hash_mismatch:" + name)
        else:
            file.parent.mkdir(exist_ok=True)
            with file.open("xb") as stream:
                stream.write(source)
            restored[name] = identity
    return restored


def _neb_snapshot_observation(observation: JsonDict, root: Path) -> JsonDict:
    """Represent paths within the verified view, including any reconstructed POSCARs."""
    if not observation.get("requested_workdir"):
        return observation

    def relative(row, keys):
        result = dict(row)
        for key in keys:
            path = row.get(key)
            if path is None:
                continue
            if not isinstance(path, str) or ".." in Path(path).parts or not Path(path).is_relative_to(root):
                raise ValueError("neb_parser_snapshot_path_mismatch")
            result[key] = Path(path).relative_to(root).as_posix()
        return result

    result = relative(observation, ("requested_workdir",))
    result["images"] = [
        relative(row, ("requested_workdir", "resolved_workdir")) for row in observation.get("images", [])
    ]
    if result["requested_workdir"] != "." or any(
        row.get("requested_workdir") != row.get("image_id")
        or row.get("resolved_workdir") not in (None, row.get("image_id")) for row in result["images"]
    ):
        raise ValueError("neb_parser_snapshot_path_mismatch")
    receipt = observation.get("transport_receipt")
    if isinstance(receipt, dict):
        result["transport_receipt"] = {**receipt, "observations": [
            relative(row, ("requested_path", "resolved_path", "local_materialization_path"))
            for row in receipt.get("observations", [])
        ]}
    result["limitations"] = [*observation.get("limitations", []), "paths_relative_to_verified_snapshot"]
    return result


def _neb_internal_readout(observation: JsonDict, image_ids: list[str]) -> JsonDict | None:
    """Expose a same-step diagnostic without accepting a barrier or a damaged snapshot."""
    if observation.get("status") != "partial" or len(image_ids) < 3:
        return None
    rows = observation.get("images") or []
    if (len(rows) != len(image_ids) or any(not isinstance(row, dict) for row in rows)
            or [row.get("image_id") for row in rows] != image_ids):
        return None
    step = rows[1].get("ionic_step")
    if type(step) is not int or step < 1:
        return None
    missing, unfinished, reasons = [], [], []
    for i, row in enumerate(rows):
        image = image_ids[i]
        role = "initial" if i == 0 else "final" if i == len(rows) - 1 else "internal"
        if row.get("role") != role:
            return None
        if role == "internal":
            if (type(row.get("ionic_step")) is not int or row["ionic_step"] != step
                    or row.get("runtime_fatal_status") != "none_observed"
                    or row.get("required_accuracy") not in ("reached", "not_reached")):
                return None
            for key in ("final_energy_ev", "max_force_ev_per_ang"):
                value = row.get(key)
                if type(value) not in (int, float) or not math.isfinite(value):
                    return None
            if row["required_accuracy"] == "not_reached":
                unfinished.append(image)
                reasons.append(f"image:{image}:internal_image_accuracy_not_reached")
        elif row.get("parser_blockers") == ["endpoint_output_missing"]:
            missing.append(image)
            reasons.append(f"image:{image}:endpoint_output_missing")
    if not reasons or reasons != observation.get("parser_blockers"):
        return None
    return {"common_step": step, "internal_image_count": len(rows) - 2,
            "missing_endpoint_outputs": missing, "unconverged_images": unfinished}


def _neb_sampling_review(directory: Path, observation: JsonDict) -> JsonDict:
    """Read a bounded diagnostic from these exact bytes, never replace the terminal observation."""
    from chem_compute_vasp.neb_band import diagnose_band
    from chem_compute_vasp.neb_band_reader import read_band

    internal = [r for r in observation.get("images", []) if r.get("role") == "internal"]
    review = {
        "scope": "internal_images_only_OSZICAR_F_checked_against_OUTCAR_TOTEN",
        "history_steps": 3, "barrier_verified": False, "transition_state_verified": False,
        "terminal_steps": {r["image_id"]: r.get("ionic_step") for r in internal},
        "missing_terminal_optimizer_force": [
            r["image_id"] for r in internal if r.get("neb_optimizer_max_force_ev_per_ang") is None
        ],
        "missing_terminal_tangent_projection": [
            r["image_id"] for r in internal if r.get("tangent_force_ev_per_ang") is None
        ],
    }
    try:
        band = diagnose_band(read_band(directory, history_steps=3, allow_missing_images=True))
    except (ValueError, OSError, TypeError, KeyError, IndexError, ImportError):
        return {**review, "last_common_sample": None, "history_unavailable": True}
    return {**review, "last_common_sample": band["last_common_sample"],
            "last_common_sample_with_tangent": band["last_common_sample_with_tangent"],
            "unverified_atom_projections": band["unverified_atom_projections"],
            "newer_cycle_images": band["image_review"]["newer_cycle_images"]}


def _project_facade_vasp_parse_neb_outputs(arguments: JsonDict, *, project_root: Path, task_id: str, workdir: Path, output_dir: Path, backend: str, execute_requested: bool, collection: JsonDict | None, delegate) -> JsonDict:
    from output_identity import verified_output_snapshot
    from project_neb import safe_neb_artifact_name

    if collection is not None:
        names = list(collection.get("expected") or [])
    else:
        names = local_vasp_output_names(output_dir, neb=True)
    try:
        if not names or len(names) > 1024 or any(not safe_neb_artifact_name(name) for name in names):
            raise ValueError("neb_output_artifact_names_invalid")
        with verified_output_snapshot(
            [output_dir / name for name in names],
            collection=collection,
            relative_root=output_dir,
        ) as snapshot:
            from chem_compute_vasp.calculation_analysis import incar_values
            from chem_compute_vasp.neb_band_reader import declared_image_count

            prepared = _restore_neb_images(project_root, task_id, collection, snapshot) if collection else {}
            incar_path = snapshot.directory / "INCAR"
            incar_text = incar_path.read_text() if incar_path.is_file() else ""
            incar = incar_values(incar_text)
            declared = declared_image_count(incar_text)
            image_ids = sorted(
                (child.name for child in snapshot.directory.iterdir() if child.is_dir() and child.name.isdigit()),
                key=int,
            )
            if declared is not None and declared != len(image_ids) - 2:
                raise ValueError("neb_images_incar_mismatch")
            if image_ids != [f"{index:02d}" for index in range(len(image_ids))]:
                raise ValueError("neb_collected_path_missing_or_misnumbered_images")
            sidecar = snapshot.directory / "neb-path.json"
            if sidecar.is_file():
                from chem_compute_vasp.modeling import NebCandidatePath, review_neb_candidate_path

                path = NebCandidatePath.model_validate_json(sidecar.read_bytes())
                review = review_neb_candidate_path(path)
                if review["status"] != "ok" or image_ids != [item["image_id"] for item in review["images"]]:
                    raise ValueError("neb_collected_path_review_mismatch")
                for image in review["images"]:
                    poscar = snapshot.directory / image["image_id"] / "POSCAR"
                    if not poscar.is_file() or file_sha256(poscar) != image["sha256"]:
                        raise ValueError("neb_collected_image_hash_mismatch")
            if len(image_ids) >= 3:
                consistency = delegate(
                    server="vasp", tool="vasp_neb_input_consistency_gate",
                    arguments={
                        "initial_poscar": str(snapshot.directory / image_ids[0] / "POSCAR"),
                        "final_poscar": str(snapshot.directory / image_ids[-1] / "POSCAR"),
                        "neb_images": len(image_ids) - 2, "incar": incar,
                    },
                )
                if _project_facade_delegated_blocked(consistency):
                    raise ValueError("neb_collected_endpoint_consistency_blocked")
            delegated = delegate(
                server="vasp",
                tool="vasp_parse_neb",
                arguments={"workdir": str(snapshot.directory), "backend": "local"},
            )
            observation = _neb_snapshot_observation(_project_facade_result_payload(delegated), snapshot.directory)
            blockers = list(observation.get("parser_blockers") or [])
            complete = observation.get("status") == "completed" and not blockers
            readout = _neb_internal_readout(observation, image_ids)
            sampling = _neb_sampling_review(snapshot.directory, observation)
            payload = {
                "status": "ok" if complete else "partial" if readout else "blocked",
                "blockers": blockers or ([] if complete else ["neb_parser_observation_incomplete"]),
                "scientific_warnings": ["neb_parser_success_is_not_barrier_qualification"],
            }
            result = _project_facade_projection(
                action="analyze",
                project_root=project_root,
                task_id=task_id,
                engine="vasp",
                workdir=workdir,
                backend=backend,
                delegated=payload,
                execution_allowed=True,
                execute_requested=execute_requested,
                extra={
                    "analysis_result": observation,
                    "source_dir": str(output_dir),
                    "output_identity": snapshot.identity,
                    "output_origin": snapshot.origin,
                    "parser_contract": "chem_compute_vasp.neb_observation.v1",
                    **({"analysis_input_identity": prepared} if prepared else {}),
                    "parser_parameters": {"analysis_kind": "neb"},
                    "neb_sampling_review": sampling,
                    "next_step": "最近共同离子步只比较中间像。核对末步同步、电子收敛、NEB 投影力与两端基准后再评估势垒。",
                    "analyze_executed": True,
                    "source_mode": "real.local",
                    "output_collected": True,
                    "output_parsed": complete or readout is not None,
                    **({
                        "output_parse_scope": "internal_images",
                        "neb_readout": readout,
                        "next_step": "已解析同一步的中间像。请核对两端独立任务的能量和路径收敛情况。暂不能报告势垒。",
                    } if readout else {}),
                    "scientific_qualification_passed": False,
                    "publication_ready": False,
                    **({"vasp_collection": collection} if collection is not None else {}),
                },
            )
        return result
    except (ValueError, OSError) as exc:
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine="vasp",
            workdir=workdir,
            backend=backend,
            delegated={"status": "blocked", "blockers": [str(exc)]},
            execution_allowed=False,
            execute_requested=execute_requested,
            extra={"output_identity": {}, "output_origin": None},
        )


def _project_facade_vasp_parse_snapshot(arguments: JsonDict, *, project_root: Path, task_id: str, workdir: Path, output_dir: Path, backend: str, execute_requested: bool, collection: JsonDict | None=None, internal_authorization: JsonDict | None=None, delegate, identity=None) -> JsonDict:
    from chem_compute_core.execution_mode import (
        ExecutionMode,
        active_execution_mode,
        configured_execution_mode,
        normalize_execution_mode,
    )
    from project_tasks import latest_task

    if arguments.get("parser") == "doscar":
        from chem_compute_vasp.dos import parse_project_doscar

        source = (identity or {}).get("DOSCAR")
        if not source or not source.get("bytes"):
            raise ValueError("doscar_missing")
        plot = parse_project_doscar(output_dir / "DOSCAR", arguments.get("dos_projection", "total"))
        if plot["source_sha256"] != source["sha256"]:
            raise ValueError("output_identity_changed")
        warnings = ["vasp_dos_settings_not_evaluated", "vasp_dos_convergence_not_evaluated"]
        analysis = {
            "analysis_kind": "dos", "plot_data": plot, "scientific_warnings": warnings,
            "files": {"DOSCAR": True}, "observations": ["vasp_dos_raw_curves_observed"],
            "convergence": {"status": "unknown"},
        }
        return _project_facade_projection(
            action="analyze", project_root=project_root, task_id=task_id, engine="vasp",
            workdir=workdir, backend=backend, execute_requested=execute_requested,
            execution_allowed=True, delegated={"status": "ok", "result": analysis},
            extra={"analysis_result": analysis, "scientific_warnings": warnings},
        )
    reference = {"project_root": str(project_root), "task_id": task_id}
    task_context = (
        latest_task(reference)
        if os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
        else None
    )
    saved_incar = ((task_context or {}).get("input_identity", {}).get("INCAR") or {}).get("text")
    prepared = (
        _restore_prepared_inputs(reference, task_context, collection, output_dir)
        if task_context and collection and identity and {"OUTCAR", "OSZICAR"}.intersection(identity) else {}
    )
    mode = normalize_execution_mode(
        arguments.get("execution_mode"), default=active_execution_mode() or configured_execution_mode()
    )
    reusable = (execute_requested and mode != ExecutionMode.CONTROLLED
                and arguments.get("reuse_parsed", True) is True
                and arguments.get("analysis_kind", "output") in {"output", "convergence"})
    diagnosis, reused = _diagnose_snapshot(
        delegate, {
            "workdir": str(output_dir),
            **{k: arguments[k] for k in ("adsorbate_indices_1based", "surface_normal", "include_force_reference", "bonds") if k in arguments},
            **({"incar_text": saved_incar} if saved_incar else {}),
            **(
                {"task_type": arguments["task_family"]}
                if optional_string(arguments.get("task_family"))
                else {}
            ),
        }, {**(identity or {}), **prepared} if reusable else None, project_root, task_id,
        pair=identity if (arguments.get("analysis_kind", "output") in {"output", "convergence"}
                          and {"OUTCAR", "vasprun.xml"}.issubset(identity or {})) else None,
    )
    if _project_facade_delegated_blocked(diagnosis):
        return _project_facade_projection(
            action="analyze",
            project_root=project_root,
            task_id=task_id,
            engine="vasp",
            workdir=workdir,
            backend=backend,
            delegated=diagnosis,
            execution_allowed=backend != "remote" or collection is not None,
            execute_requested=execute_requested,
        )
    result = _project_facade_result_payload(diagnosis)
    oszicar_path = output_dir / "OSZICAR"
    oszicar: JsonDict = dict(result.get("oszicar_summary") or {})
    if oszicar_path.is_file() and not oszicar:
        oszicar_delegated = delegate(
            server="vasp",
            tool="vasp_parse_oszicar",
            arguments={"path": str(oszicar_path)},
        )
        if not _project_facade_delegated_blocked(oszicar_delegated):
            oszicar = _project_facade_result_payload(oszicar_delegated)
    result = {**result, "outcar_summary": _snapshot_observation(result.get("outcar_summary"))}
    analysis_result, scientific_warnings = _project_facade_vasp_analysis_result(
        result,
        oszicar=_snapshot_observation(oszicar),
        output_dir=output_dir,
        collected=collection is not None,
    )
    if result.get("xml_observation") and analysis_result.get("scalar_scope") != "finite_difference_series":
        _include_xml_frame(analysis_result, scientific_warnings, result["xml_observation"])
    if arguments.get("analysis_kind") == "dos":
        analysis_result["analysis_kind"] = "dos"
        xml = output_dir / "vasprun.xml"
        digest = (identity or {}).get("vasprun.xml", {}).get("sha256") or next(
            (
                item.get("local_sha256")
                for item in (collection or {}).get("artifacts", [])
                if item.get("name") == "vasprun.xml"
            ),
            None,
        )
        if not digest and xml.is_file():
            digest = file_sha256(xml)
        dos_result = delegate(
            server="vasp",
            tool="vasp_parse_dos",
            arguments={
                "path": str(xml),
                "source_sha256": digest or "0" * 64,
                "projection": arguments.get("dos_projection", "total"),
                "elements": arguments.get("dos_elements", []),
            },
        )
        dos_payload = _project_facade_result_payload(dos_result)
        if not _project_facade_delegated_blocked(dos_result) and isinstance(
            dos_payload.get("plot_data"), dict
        ):
            analysis_result["plot_data"] = dos_payload["plot_data"]
            analysis_result["observations"].append("vasp_dos_raw_curves_observed")
            # These files/metrics are not required to read DOS from a complete XML.
            # Keep their absence in files/diagnosis, without treating it as a plot failure.
            scientific_warnings = [
                code
                for code in scientific_warnings
                if code
                not in {
                    "vasp_contcar_missing",
                    "vasp_contcar_not_collected",
                    "vasp_force_missing",
                    "vasp_energy_missing",
                    "vasp_output_missing",
                }
            ]
            scientific_warnings.append("vasp_dos_settings_not_evaluated")
            if analysis_result.get("convergence", {}).get("status") not in {
                "converged",
                "not_converged",
            }:
                scientific_warnings.append("vasp_dos_convergence_not_evaluated")
        else:
            scientific_warnings = sorted(set([*scientific_warnings, "vasp_dos_unavailable"]))
            analysis_result["dos_diagnostic"] = (
                dos_payload.get("reason") or "vasp_dos_parser_failed"
            )
        analysis_result["scientific_warnings"] = scientific_warnings
    enriched = {
        **diagnosis,
        "side_effects_executed": bool(collection),
        "result": {
            **result,
            **analysis_result,
            "scientific_warnings": scientific_warnings,
        },
    }
    extra: JsonDict = {
        "parse_reused": reused,
        **({"analysis_input_identity": prepared} if prepared else {}),
        "analysis_result": analysis_result,
        "analysis_feedback": _project_facade_vasp_analysis_feedback(
            analysis_result,
            scientific_warnings=scientific_warnings,
        ),
    }
    if collection is not None:
        extra["vasp_collection"] = collection
    if internal_authorization is not None:
        extra[
            "project_authorization"
            if internal_authorization.get("mode") == "project_lease"
            else "internal_authorization"
        ] = internal_authorization
    projected = _project_facade_projection(
        action="analyze",
        project_root=project_root,
        task_id=task_id,
        engine="vasp",
        workdir=workdir,
        backend=backend,
        delegated=enriched,
        execution_allowed=True,
        execute_requested=execute_requested,
        extra=extra,
    )
    # The shared projection only recognizes cross-engine warning codes.
    projected["scientific_warnings"] = sorted(
        set(projected["scientific_warnings"]).union(scientific_warnings)
    )
    if (analysis_result.get("suggested_next_action")
            and (analysis_result.get("xml_observation") or "vasp_force_constraints_unverified" in scientific_warnings)):
        projected["next_step"] = analysis_result["suggested_next_action"]
    return projected


def _include_xml_frame(analysis, warnings, observation):
    alignment = observation["frame_alignment"]
    frame = observation.get("last_complete_ionic_frame") or {}
    summary = analysis["diagnostic_summary"]
    summary.update(frame_alignment=alignment["status"], xml_last_complete_step=frame.get("step"),
                   xml_max_force_ev_per_ang=frame.get("max_force_ev_per_ang"))
    for key in ("outcar_step", "outcar_last_cycle_ediff_reached", "outcar_ionic_accuracy_marker",
                "max_position_delta_ang"):
        if key in alignment:
            summary[key] = alignment[key]
    analysis["xml_observation"] = observation
    if alignment["status"] == "matched":
        analysis["observations"].append("vasp_xml_outcar_frame_matched")
        if analysis["failure_class"] in {"convergence_unknown", "converged_missing_contcar"}:
            analysis["suggested_next_action"] = (
                "在任务详情 xml_observation 查看对齐的结构和原始力。"
                "继承前另核约束及停止依据。"
            )
        return
    # Keep OUTCAR-only trajectory health, but do not offer a joint terminal frame.
    summary["outcar_latest_frame_confirmed"] = summary["latest_frame_confirmed"]
    summary["latest_frame_confirmed"] = False
    issues = alignment["issues"]
    warnings[:] = sorted(set(warnings).union(issues, {"vasp_output_alignment_unverified"}))
    analysis["scientific_warnings"] = warnings
    if analysis["convergence"].get("status") == "converged":
        analysis["observations"] = [
            "vasp_convergence:unknown" if value == "vasp_convergence:converged" else value
            for value in analysis["observations"]
        ]
        analysis["convergence"] = {
            "status": "unknown", "mode": "output_alignment", "evidence": {"blockers": issues},
            "before_xml_check": analysis["convergence"],
        }
    if analysis["failure_class"] in {"convergence_unknown", "converged", "converged_missing_contcar",
                                    "converged_invalid_contcar"}:
        analysis["failure_class"] = "output_alignment_unverified"
        analysis["suggested_next_action"] = (
            "分开查看 OUTCAR 与 XML 的步号和原始数据。核对同次输出后再使用共同末态。"
        )


def _diagnostic_summary(diagnosis, outcar, health, files):
    """Preserve final and historical evidence when the full frame arrays are omitted."""
    segments = health.get("segments") or []

    def total(field):
        values = [segment.get(field) for segment in segments]
        return sum(values) if values and all(type(v) is int for v in values) else None

    contcar = diagnosis.get("contcar_summary")
    if not files["CONTCAR"]:
        structure = "not_in_snapshot"
    elif "contcar_summary" not in diagnosis:
        structure = "not_evaluated"
    elif not contcar or contcar.get("valid") is False:
        structure = "unparsed"
    else:
        structure = "parsed"
    force_trend = (diagnosis.get("output_trends") or {}).get("force_trend") or {}
    latest = segments[-1] if segments else {}
    history = latest.get("scf_history") or {}
    bonds = latest.get("bond_history") or []
    return {
        **({
            "last_frame_scf": history["latest_status"],
            "trailing_scf_failures": history["trailing_failed_streak"],
            "longest_scf_failure_streak": max(s["scf_history"]["longest_failed_streak"] for s in segments),
            "frame_discontinuities": total("discontinuities"),
            "projected_x_sign_change_frames": total("projected_x_sign_change_frames"),
        } if history else {}),
        **({
            "pairs_outside_at_last_frame": sum(b["last_outside"] is True for b in bonds),
            "pairs_unobserved_at_last_frame": sum(b["last_outside"] is None for b in bonds),
            "pairs_ever_outside": len({(b["i_1based"], b["j_1based"]) for segment in segments
                                       for b in segment.get("bond_history", []) if b["outside_frames"]}),
        } if bonds else {}),
        "outcar_completed": outcar.get("completed"),
        "outcar_error_markers": outcar.get("error_markers"),
        "stderr_markers": (diagnosis.get("stderr_summary") or {}).get("markers"),
        "contcar_status": structure,
        "complete_steps": health.get("complete_steps", outcar.get("complete_force_blocks")),
        "latest_frame_confirmed": health.get("latest_frame_confirmed"),
        "last_scf_converged_step": health.get("last_scf_converged_step"),
        "endpoint_scf_converged": health.get("endpoint_scf_converged"),
        "nonconverged_steps": total("nonconverged_steps"),
        "unknown_scf_steps": total("unknown_scf_steps"),
        "total_scf_iterations": total("total_scf_iterations"),
        "nelm_limit_contacts": (diagnosis.get("iteration_limits") or {}).get("nelm_limit_contacts"),
        "max_force_atom_1based": outcar.get("max_force_atom_1based"),
        "force_ionic_iteration": (outcar.get("force_history") or [{}])[-1].get("ionic_iteration"),
        "fixed_coordinate_conflict_atom_1based": outcar.get("fixed_coordinate_conflict_atom_1based"),
        "active_max_force_ev_per_ang": outcar.get("active_max_force_ev_per_ang"),
        "active_max_force_atom_1based": outcar.get("active_max_force_atom_1based"),
        "force_scope": outcar.get("force_scope"),
        "force_trend": force_trend.get("label"),
        "force_trend_basis": force_trend.get("source_field"),
        "endpoint_force_below_negative_ediffg": health.get("endpoint_force_below_negative_ediffg"),
        "kpoints_status": (health.get("kpoints") or {}).get("status"),
    }


def _project_facade_vasp_analysis_result(
    diagnosis: JsonDict,
    *,
    oszicar: JsonDict,
    output_dir: Path,
    collected: bool = False,
) -> tuple[JsonDict, list[str]]:
    outcar = (
        diagnosis.get("outcar_summary") if isinstance(diagnosis.get("outcar_summary"), dict) else {}
    )
    convergence = (
        diagnosis.get("convergence") if isinstance(diagnosis.get("convergence"), dict) else {}
    )
    files = {
        name: (output_dir / name).is_file()
        for name in ("OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml", "vasp.err")
    }
    from chem_compute_vasp.project_engine import project_endpoint_scalars

    # A compact OUTCAR or OSZICAR-only archive may still have the input
    # for this snapshot. Apply the same displacement scope as the native
    # project engine, without promoting the declaration to execution evidence.
    prepared = None
    scope_source = "OUTCAR"
    source = output_dir / "INCAR"
    if "IBRION" not in (outcar.get("ionic_settings") or {}) and source.is_file():
        from chem_compute_vasp.calculation_analysis import incar_values

        values = incar_values(source.read_text(encoding="utf-8", errors="replace"))
        prepared = {k: int(v) for k, v in values.items()
                    if k in {"NSW", "IBRION"} and re.fullmatch(r"[+-]?[0-9]{1,10}", v)}
        scope_source = "snapshot.INCAR"
    scalars = project_endpoint_scalars(
        outcar, fallback_energy=oszicar.get("last_free_energy"), prepared_settings=prepared,
    )
    energy, max_force = scalars["energy_ev"], scalars["max_force_ev_per_ang"]
    health = diagnosis.get("trajectory_health") or {}
    summary = _diagnostic_summary(diagnosis, outcar, health, files)
    warnings: list[str] = []
    if outcar.get("force_constraint_conflicts"):
        warnings.extend(["vasp_force_constraints_unverified", *outcar["force_constraint_conflicts"]])
    if convergence.get("mode") == "output_alignment":
        warnings.append("vasp_output_alignment_unverified")
        warnings.extend(convergence["evidence"]["blockers"])
    if not files["OUTCAR"] and not files["OSZICAR"]:
        warnings.append("vasp_output_missing")
    if not files["CONTCAR"]:
        warnings.append("vasp_contcar_not_collected" if collected else "vasp_contcar_missing")
    elif summary["contcar_status"] == "unparsed":
        warnings.append("vasp_contcar_unparsed")
        warnings.extend(diagnosis.get("structure_issues") or [])
    if not files["vasprun.xml"]:
        warnings.append("vasp_vasprun_not_collected" if collected else "vasp_vasprun_missing")
    if scalars.get("scalar_scope") == "finite_difference_series":
        warnings.append("vasp_finite_difference_no_endpoint")
        summary["force_scope"] = scalars["scalar_scope"]
        summary["force_scope_source"] = scope_source
    else:
        if energy is None:
            warnings.append("vasp_energy_missing")
        if max_force is None:
            warnings.append("vasp_force_missing")
    if (
        convergence.get("status") == "not_converged"
        or diagnosis.get("failure_class") == "completed_without_required_accuracy"
    ):
        warnings.append("vasp_not_converged")
    elif convergence.get("status") == "unknown" and convergence.get("mode") == "ionic_and_electronic":
        warnings.append("vasp_ionic_convergence_unverified")
    if health.get("endpoint_scf_converged") is False:
        warnings.append("vasp_electronic_not_converged")
    elif any(s.get("nonconverged_steps") for s in health.get("segments", [])):
        warnings.append("vasp_earlier_electronic_nonconvergence")
    elif outcar.get("nelm_reached"):
        warnings.append("vasp_nelm_reached")
    if health.get("kpoints", {}).get("status") == "mismatch":
        warnings.append("vasp_kpoints_mismatch")
    if outcar.get("error_markers") or summary["stderr_markers"]:
        warnings.append("vasp_runtime_error")
    if outcar.get("truncated") or (
        outcar.get("latest_force_block_complete") is False and summary["complete_steps"]
    ):
        warnings.append("vasp_output_incomplete")
    observations: list[str] = []
    if energy is not None:
        observations.append(f"vasp_energy_ev:{energy}")
    if max_force is not None:
        observations.append(f"vasp_max_force_ev_per_ang:{max_force}")
    if convergence.get("status"):
        observations.append(f"vasp_convergence:{convergence['status']}")
    if summary["contcar_status"] == "parsed":
        observations.append("vasp_final_structure_observed")
    return (
        {
            **scalars,
            "convergence": convergence,
            "failure_class": diagnosis.get("failure_class"),
            "suggested_next_action": diagnosis.get("suggested_next_action"),
            "diagnostic_summary": summary,
            "trajectory_health": diagnosis.get("trajectory_health"),
            "output_trends": diagnosis.get("output_trends"),
            "iteration_limits": diagnosis.get("iteration_limits"),
            "outcar_summary": outcar,
            "oszicar_summary": oszicar,
            "files": files,
            "observations": observations,
            "scientific_warnings": sorted(set(warnings)),
            "qualification_ceiling": "engineering_validation",
        },
        sorted(set(warnings)),
    )


def _project_facade_vasp_analysis_feedback(
    analysis_result: JsonDict,
    *,
    scientific_warnings: list[str],
) -> JsonDict:
    convergence = (
        analysis_result.get("convergence")
        if isinstance(analysis_result.get("convergence"), dict)
        else {}
    )
    action = analysis_result.get("suggested_next_action")
    recovery = analysis_result.get("failure_class") in {
        "disk_full", "stderr_runtime_error", "runtime_error_marker",
        "electronic_nonconvergence", "completed_without_required_accuracy",
    }
    return {
        "status": "observed" if not scientific_warnings else "review",
        "observations": list(analysis_result.get("observations") or []),
        "possible_explanation": (
            "VASP 输出提供了能量、力或收敛状态的工程观察; 这些观察仍取决于方法、结构、参考态和采样条件。"
        ),
        "experiment_correspondence": "可与实验能量、结构变化、力学趋势或反应现象进行条件化对照。",
        "uncertainty": sorted(
            set(
                [
                    *scientific_warnings,
                    "method_structure_and_reference_state_not_independently_reviewed",
                    "parser_success_and_convergence_markers_are_not_scientific_qualification",
                ]
            )
        ),
        "next_steps": [
            *([action] if action else []),
            "核对任务类型、交换相关方法、结构和参考态",
            "检查 OUTCAR/OSZICAR/CONTCAR/vasprun.xml 是否完整并复核收敛证据",
            "需要文章或正式证据时再进入严格结果资格和 claim 流程",
        ],
        **({"recovery_tool": {
            "server": "vasp", "tool": "vasp_recovery_advice",
            "required_arguments": ["workdir"],
            "scope": "local original outputs and checkpoints; no automatic restart",
        }} if recovery else {}),
        "convergence_status": convergence.get("status"),
        "can_promote_to_success": False,
        "publication_ready": False,
    }
