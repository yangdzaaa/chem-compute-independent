"""Stage reviewed native adsorption inputs together, never a submission or approval."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from chem_mcp_shared import JsonDict

from servers.authorization import AuthorizationTicketRootPolicyError, assert_no_reparse_path

_SHARED = {"parameter_reasons", "potential_family", "potential_mapping", "potcar_path",
           "expected_potcar_sha256", "vasp_version", "defer_potcar"}
_ALLOWED = _SHARED | {
    "task_family", "project_root", "workdir", "write", "incar_overrides", "require_task_reasons",
    "adsorption_batch", "expected_batch_sha256", "execution_mode", "decision_context", "execution_binding",
}


def _block(*reasons: str, **detail: object) -> JsonDict:
    return {"status": "BLOCK", "blockers": list(reasons), "files_written": False,
            "can_promote_to_success": False, **detail}


def _selected(arguments: JsonDict, project: Path) -> list[JsonDict]:
    from servers.vasp_recommendations import vasp_recommend_task_settings

    batch = arguments["adsorption_batch"]
    manifest = Path(batch["candidate_manifest_path"])
    if not manifest.is_absolute() or not manifest.resolve().is_relative_to(project):
        raise ValueError("adsorption_batch_manifest_outside_project")
    assert_no_reparse_path(Path(manifest.anchor), manifest)
    result = vasp_recommend_task_settings({
        **batch["settings"], "task_family": "adsorption", "backend": "local",
        "workdir": str(manifest.parent), "candidate_manifest_path": str(manifest),
    })
    if result.get("candidate_manifest_sha256") != batch["candidate_manifest_sha256"]:
        raise ValueError("adsorption_batch_manifest_changed")
    available = {row["manifest_index"]: row for row in result["results"] if row["status"] == "preview"}
    selected = batch["manifest_indices"]
    if not set(selected).issubset(available):
        raise ValueError("adsorption_batch_selected_candidate_not_ready")
    return [available[index] for index in selected]


def _render(
    arguments: JsonDict, directory: Path, rows: list[JsonDict],
    compile_one: Callable[[JsonDict], JsonDict], *, write: bool,
) -> JsonDict:
    shared = {key: arguments[key] for key in _SHARED if key in arguments}
    missing: set[str] = set()
    plans: list[JsonDict] = []
    for row in rows:
        index = row["manifest_index"]
        name = f"{index:02d}_{row['site_type']}"
        params = row["application_plan"]["preview_parameters"]
        result = compile_one({
            **params, **shared, "workdir": str(directory / name),
            "incar_overrides": {**params["incar_overrides"], **arguments.get("incar_overrides", {})},
            "require_task_reasons": True, "write": write,
        })
        if result["status"] not in {"preview", "partial", "compiled"}:
            return _block(*result["blockers"], manifest_index=index)
        missing.update(result["missing_incar_parameter_reasons"])
        child: JsonDict = {
            "manifest_index": index, "site_type": row["site_type"], "directory": name,
            "file_sha256": result["batch_file_sha256"],
            "modeling_source": row["modeling_source"],
            "INCAR": result["files"]["INCAR"]["content"],
            "KPOINTS": result["files"]["KPOINTS"]["content"],
            **({"sampling_review": result["sampling_review"]} if result.get("sampling_review") else {}),
        }
        if write:
            # The compiler has already run the ordinary input check and POTCAR
            # order audit in the private staging tree for complete inputs.
            for key in ("input_summary", "potcar_order"):
                audit = result[key]
                if not shared.get("defer_potcar") and (not audit or audit["status"] != "ok"):
                    return _block("adsorption_batch_readback_invalid", manifest_index=index,
                                  problems=(audit or {}).get("problems", []))
            child["input_check"] = "partial" if shared.get("defer_potcar") else "ok"
        plans.append(child)
    common = {}
    for key in ("INCAR", "KPOINTS"):
        if len({item[key] for item in plans}) == 1:
            common[key] = plans[0][key]
            for item in plans:
                del item[key]
    return {"results": plans, "common": common, "missing_incar_parameter_reasons": sorted(missing)}


def _digest(arguments: JsonDict, plans: JsonDict) -> str:
    evidence = {
        "destination": arguments["workdir"], "source": arguments["adsorption_batch"],
        "files": [item["file_sha256"] for item in plans["results"]],
    }
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()


def compile_adsorption_batch(
    arguments: JsonDict, compile_one: Callable[[JsonDict], JsonDict],
) -> JsonDict:
    """Recheck source, selection and all planned bytes before exposing the new input directory."""
    if arguments["task_family"] != "adsorption" or set(arguments) - _ALLOWED:
        return _block("adsorption_batch_conflicting_parameters")
    if bool(arguments.get("potcar_path")) == bool(arguments.get("defer_potcar")):
        return _block("adsorption_batch_choose_explicit_or_deferred_potcar")
    if not arguments.get("project_root"):
        return _block("adsorption_batch_requires_project_root")
    project = Path(arguments["project_root"]).resolve()
    dest = Path(arguments["workdir"])
    if (not dest.is_absolute() or ".." in dest.parts or not dest.parent.is_dir()
            or not dest.resolve().is_relative_to(project)):
        return _block("adsorption_batch_requires_new_project_directory")
    try:
        assert_no_reparse_path(Path(dest.anchor), dest)
        if dest.exists():
            return _block("local_output_exists")
        rows = _selected(arguments, project)
        plans = _render(arguments, dest / "inputs", rows, compile_one, write=False)
        if plans.get("blockers"):
            return plans
        digest = _digest(arguments, plans)
        boundary = {"workdir": str(dest), "batch_sha256": digest, "can_promote_to_success": False,
                    "deferred_inputs": ["POTCAR"] if arguments.get("defer_potcar") else []}
        if not arguments.get("write"):
            return {**plans, **boundary, "status": "preview", "files_written": False}
        if arguments.get("expected_batch_sha256") != digest:
            return _block("adsorption_batch_preview_missing_or_changed")
        if plans["missing_incar_parameter_reasons"]:
            return _block("missing_incar_parameter_reasons",
                          missing_incar_parameter_reasons=plans["missing_incar_parameter_reasons"])
        with TemporaryDirectory(dir=dest.parent, prefix=".vasp-staging-", ignore_cleanup_errors=True) as tmp:
            stage = Path(tmp) / "inputs"
            checked = _render(arguments, stage, rows, compile_one, write=True)
            if checked.get("blockers"):
                return checked
            if _digest(arguments, checked) != digest:
                return _block("adsorption_batch_staged_inputs_changed")
            # Re-read even the first child after the last one finished. No
            # input directory is exposed at its final path until all agree.
            for item in checked["results"]:
                folder = stage / item["directory"]
                for name, expected in item["file_sha256"].items():
                    path = folder / name
                    assert_no_reparse_path(Path(path.anchor), path)
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            return _block("adsorption_batch_staged_inputs_changed")
            assert_no_reparse_path(Path(dest.anchor), dest)
            dest.mkdir(mode=0o700)
            try:
                stage.rename(dest / "inputs")
            except OSError:
                dest.rmdir()
                raise
        return {**checked, **boundary, "files_written": True,
                "status": "partial" if arguments.get("defer_potcar") else "compiled"}
    except AuthorizationTicketRootPolicyError as exc:
        return _block(exc.code)
    except ValueError as exc:
        reason = str(exc)
        return _block(reason if reason.startswith("adsorption_batch_") and reason.isidentifier()
                      else "adsorption_batch_invalid_parameters")
    except OSError:
        return _block("adsorption_batch_filesystem_error")
