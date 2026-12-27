"""Headless adapter for the original Ester numerical backends.

The host supplies owned immutable files, an executable and an isolated work
directory. No desktop lifetime, global module path or bundled binary is used.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import shutil
from pathlib import Path
from typing import Any

from chem_compute_core.molecular_analysis import identity

FAMILIES = {
    "wavefunction": {"charges": ["mulliken", "lowdin", "adch", "hirshfeld", "hirshfeld-i", "cm5", "resp", "scpa", "bader"],
        "bond-orders": ["mayer", "wiberg-lowdin", "mulliken", "laplacian", "fuzzy"], "composition": ["mulliken", "scpa"]},
    "orbitals": ["generate", "export_cube"],
    "surface": ["analyze", "region", "distribution", "generate"],
    "grid": ["generate", "analyze_basins", "analyze_topology"],
    "interaction": ["generate", "contributions"],
    "hirshfeld": ["analyze"],
    "excitation": ["run"],
    "reactivity": ["run"],
}


def capabilities(executable: str | None = None) -> dict[str, Any]:
    executable = executable or os.environ.get("CHEM_COMPUTE_MULTIWFN_EXECUTABLE")
    candidate = shutil.which("Multiwfn") or shutil.which("multiwfn")
    path = Path(executable).expanduser() if executable else None
    if path and path.name == str(executable):
        located = shutil.which(str(executable))
        path = Path(located) if located else None
    available = bool(path and path.is_file() and os.access(path, os.X_OK))
    reason = None if available else (
        "multiwfn_executable_not_configured" if not executable else
        "multiwfn_executable_missing" if not path or not path.is_file() else
        "multiwfn_executable_not_executable")
    return {"backend": "Multiwfn", "adapter_version": "ester-studio.multiwfn.v2.2.3", "result_schema": "molecular.native.v1",
        "artifact_policy": "native-evidence.v6",
        "configured": available, "executable": str(path.absolute()) if path else None,
        "path_candidate": candidate, "configuration_error": reason,
        "configuration_variable": "CHEM_COMPUTE_MULTIWFN_EXECUTABLE", "families": FAMILIES,
        "execution_available": available,
        "native_numeric_validation": "requires configured native executable"}


def inspect_wavefunction(path: str | Path) -> dict[str, Any]:
    from chem_compute_core._ester.orbitals import inspect_wavefunction as inspect

    return inspect(path)


def backend_identity(executable: str | None = None) -> dict[str, Any]:
    configured = capabilities(executable)
    if not configured["configured"]:
        return configured
    path = Path(configured["executable"])
    with path.open("rb") as stream:
        configured["binary_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = path.resolve().parent / "settings.ini"
    directory = os.environ.get("Multiwfnpath")  # noqa: SIM112 - native case-sensitive name
    if not settings.exists() and directory:
        settings = Path(directory) / "settings.ini"
    configured["settings_sha256"] = hashlib.sha256(settings.read_bytes()).hexdigest() if settings.is_file() else None
    return configured


def with_hirshfeld_references(configured, source):
    """Track only the atomic states actually eligible for this wavefunction."""
    from chem_compute_core._ester.wavefunction_analysis import prepare_hirshfeld_densities

    selected, _ = prepare_hirshfeld_densities(
        Path(configured["executable"]).resolve(), inspect_wavefunction(source), None, required=False)
    return {**configured, "atomic_references": selected}


def _jsonable(value, retain_export):
    from chem_compute_core._ester.analysis_result_wire import ExportFile, ExportRows, PackedArray

    if isinstance(value, PackedArray):
        return value.array.tolist()
    if isinstance(value, ExportRows):
        return {"cube_text": "\n".join(value.rows) + "\n"}
    if isinstance(value, ExportFile):
        return {"native_export_path": str(retain_export(value)), "sha256": value.revision}
    if isinstance(value, dict):
        return {str(key): _jsonable(item, retain_export) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, retain_export) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value) if isinstance(value, Path) else value


def material_identity(value):
    """Retain content revisions and scientific settings without temporary paths."""
    if isinstance(value, dict):
        return {
            key: Path(item).suffix.casefold() if key in {"path", "sourcePath"} and isinstance(item, str)
            else material_identity(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [material_identity(item) for item in value]
    return value


def run(request: dict[str, Any], *, workspace: Path, executable: str | None = None) -> dict[str, Any]:
    configured = request.get("_backend_identity") or backend_identity(executable)
    if not configured["configured"]:
        return {"status": "blocked", "blockers": [configured.get("configuration_error") or "multiwfn_executable_not_configured"], "backend": configured}
    family = request["family"]
    operation = request.get("operation", "run")
    if family not in FAMILIES:
        raise ValueError("unsupported_multiwfn_analysis_family")
    supported = ("run",) if family == "wavefunction" else FAMILIES[family]
    if operation not in supported:
        raise ValueError("unsupported_multiwfn_native_operation")
    source = request["source"]
    parameters = dict(request.get("parameters") or {})
    companions = request.get("companions") or {}
    allowed = {"output", "orcaJson", "orcaCis"} if family == "excitation" else set()
    if set(companions) - allowed or any(not isinstance(item, dict) for item in companions.values()):
        raise ValueError("unsupported_native_companion")
    if "resources" in parameters or "resources" in (request.get("analysis_parameters") or {}):
        raise ValueError("native_resources_require_top_level_grant")
    if family == "wavefunction" and parameters.get("method") == "hirshfeld-i" and "atomic_references" not in configured:
        configured = with_hirshfeld_references(configured, source["sourcePath"])
    resources = request.get("resources")
    if (not resources or type(resources.get("threads")) is not int or resources["threads"] < 1
        or type(resources.get("memoryBudgetBytes")) is not int or resources["memoryBudgetBytes"] < 1):
        raise ValueError("explicit_multiwfn_threads_and_memory_budget_required")
    context = dict(source.get("context") or {})
    binary_sha256, settings_sha256 = configured["binary_sha256"], configured["settings_sha256"]
    analysis_id = "analysis." + identity([family, operation, configured.get("artifact_policy"),
        material_identity(source), material_identity(parameters),
        material_identity(request.get("analysis_parameters") or {}),
        resources, binary_sha256, settings_sha256,
        material_identity(companions), configured.get("atomic_references")])
    context.update(sourceId=context.get("sourceId", "source." + source.get("sourceRevision", "")[:16]),
        sourceRevision=source.get("sourceRevision", context.get("sourceRevision")),
        generation=context.get("generation", 0), sourceFrameIndex=context.get("sourceFrameIndex", 0))
    context.setdefault("jobIndex", None)
    stamp = {**context, "analysisId": analysis_id, "requestId": "request." + identity(material_identity(parameters))[:20]}
    source = {**source, "context": context}
    source.setdefault("sourceId", context["sourceId"])
    if family == "grid" and source.get("kind") == "wavefunction":
        source["kind"] = "grid-wavefunction"
    if family == "hirshfeld":
        source = {"kind": "hirshfeld-cluster", "cluster": {**source["cluster"],
            "sourceId": context["sourceId"], "sourceRevision": context["sourceRevision"]}, "context": context}
    workspace.mkdir(parents=True, exist_ok=True)
    opened = {"sessionId": analysis_id, "source": source, "resources": resources,
        "executable": configured["executable"], "workspacePath": str(workspace)}
    closed = None
    retained = {}
    captured = {}
    destination = workspace / "retained"
    destination.mkdir(exist_ok=True)

    def artifact_target(path):
        relative = path.resolve().relative_to(workspace.resolve()).as_posix()
        return destination / (hashlib.sha256(relative.encode()).hexdigest()[:12] + "_" + path.name)

    def retain_export(export):
        path = export.path
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(workspace.resolve()):
            raise ValueError("native_export_source_invalid")
        key = path.resolve()
        if key in retained:
            target, revision = retained[key]
            if export.revision != revision:
                raise ValueError("native_export_revision_mismatch")
            return target
        target = artifact_target(path)
        try:
            revision = export.copy_verified(target)
        except ValueError as exc:
            raise ValueError("native_export_revision_mismatch") from exc
        retained[key] = target, revision
        return target

    def retain_outputs():
        # Both the verified project snapshots and their recipe-named copies
        # are native inputs. Keep their revisions in provenance only.
        grid_inputs = set()
        if family == "grid" and parameters.get("attachments"):
            from chem_compute_core._ester.grid_generation import recipe_attachment_target

            grid_inputs = {recipe_attachment_target(item) for item in parameters["attachments"]}
        for path in list(workspace.rglob("*")):
            if grid_inputs:
                folder, *parts = path.relative_to(workspace).parts
                if folder.startswith("grid-inputs-") or Path(*parts) in grid_inputs:
                    continue
            if (path.is_symlink() or not path.is_file() or path.is_relative_to(destination)
                or path.resolve() in retained
                or path.name in {"source.fchk", "source.fch", "source.molden", "source.wfn", "source.wfx", "settings.ini"}):
                continue
            # The wavefunction worker leaves its originals behind after the
            # bounded callback. Keep one byte-exact copy under the stable name.
            if path.name in captured and path.parent != workspace:
                raw = captured[path.name]
                if path.stat().st_size == len(raw) and path.read_bytes() == raw:
                    continue
            target = artifact_target(path)
            shutil.copyfile(path, target)
            retained[path.resolve()] = target, None

    if family == "wavefunction":
        from chem_compute_core._ester.wavefunction_analysis import analyze

        def capture(evidence):
            for name, text in {"native-output.txt": evidence.get("nativeOutput", ""),
                               **evidence.get("files", {})}.items():
                basename = Path(name).name
                captured[basename] = text.encode("utf-8")
                (workspace / basename).write_bytes(captured[basename])

        result = analyze({**opened, "sourcePath": source["sourcePath"], "referenceIdentity": configured.get("atomic_references"),
            "sourceRevision": source["sourceRevision"], "request": parameters, "captureEvidence": True},
            evidence_callback=capture)
        result = _jsonable(result, retain_export)
        retain_outputs()
    elif family == "orbitals":
        from chem_compute_core._ester.orbitals import MultiwfnSession, OrbitalError

        closed = MultiwfnSession(configured["executable"], source["sourcePath"], parameters["grid"],
            resources["threads"], resources["memoryBudgetBytes"], str(workspace), mode="selected")
        try:
            if source.get("sourceName"):
                closed.metadata["sourceName"] = " ".join(Path(source["sourceName"]).name.splitlines())
            ids = parameters.get("orbital_ids")
            available = {item["id"] for item in closed.metadata["orbitals"]}
            if (not isinstance(ids, list) or not ids
                    or any(not isinstance(key, str) or key not in available for key in ids)
                    or len(set(ids)) != len(ids)):
                raise OrbitalError("orbital-id", "Select distinct orbital IDs present in this source.")
            # Selected mode reserves memory one orbital at a time, including
            # the previous fields cached by this same native session.
            result = []
            for orbital_id in ids:
                result.extend(closed.generate([orbital_id], selected_only=True))
                closed.write_cube(orbital_id, workspace / (orbital_id.replace(":", "_") + ".cube"))
            result = _jsonable(result, retain_export)
            retain_outputs()
        finally:
            closed.close()
        closed = None
    elif family in {"excitation", "reactivity"}:
        module_name, name = ("excitation_analysis", "ExcitationAnalysisService") if family == "excitation" else ("reactivity_analysis", "ReactivityAnalysisService")
        closed = getattr(importlib.import_module("chem_compute_core._ester." + module_name), name)(str(workspace))
        try:
            closed.handle({**companions, **opened, "command": "open"})
            payload = {**parameters, "stamp": stamp}
            if family == "excitation" and parameters.get("operation") == "nto-field":
                # The router owns a fresh native session per request. An NTO
                # generation in another session cannot supply this field.
                precursor = request.get("analysis_parameters") or {}
                if (precursor.get("operation") != "nto" or not parameters.get("state")
                    or precursor.get("state") != parameters["state"] or "generationId" in parameters):
                    raise ValueError("nto_field_requires_same_state_analysis_parameters")
                if (type(parameters.get("pairIndex")) is not int or parameters["pairIndex"] < 1
                    or parameters.get("side") not in ("electron", "hole")):
                    raise ValueError("nto_field_requires_pair_and_side")
                parent = {**stamp, "requestId": stamp["requestId"] + ".nto"}
                closed.handle({"command": "run", "request": {**precursor, "stamp": parent}})
                payload["generationId"] = parent["requestId"]
            result = closed.handle({**(payload if family=="reactivity" else {"request": payload}), "command": "run"})
            result = _jsonable(result, retain_export)
            retain_outputs()
        finally:
            closed.close()
        closed = None
    else:
        module_name, name = {"surface": ("surface_analysis", "SurfaceAnalysisSession"),
            "grid": ("grid_generation", "GridGenerationSession"),
            "interaction": ("interaction_analysis", "InteractionAnalysisSession"),
            "hirshfeld": ("hirshfeld_session", "HirshfeldAnalysisSession")}[family]
        if operation not in FAMILIES[family]:
            raise ValueError("unsupported_multiwfn_operation")
        closed = getattr(importlib.import_module("chem_compute_core._ester." + module_name), name)(opened)
        try:
            # Surface region/distribution/generation depend on its numerical analysis.
            if family == "surface" and operation != "analyze":
                closed.analyze({**request["analysis_parameters"], "stamp": stamp})
            if family == "interaction" and operation == "contributions" and request.get("analysis_parameters"):
                # Contributions already run their own 2x2x2 predecessor.
                # Only generate a second display grid when explicitly requested.
                display = request["analysis_parameters"]
                if any(display.get(key) != parameters.get(key) for key in ("method", "fragments")):
                    raise ValueError("interaction_grid_contribution_source_mismatch")
                closed.generate({**display, "stamp": stamp})
            result = getattr(closed, operation)({**parameters, "stamp": stamp})
            result = _jsonable(result, retain_export)
            retain_outputs()
        finally:
            closed.close()
        closed = None
    return {"status": "analyzed", "analysis_id": analysis_id, "backend": configured,
        "schema_version": "molecular.native.v1", "family":family, "source_sha256":source.get("sourceRevision"),
        "result": result, "native_artifact_paths": [str(path) for path, _ in retained.values()],
        "binary_sha256": binary_sha256, "settings_sha256": settings_sha256,
        "scientific_qualification_passed": False}
