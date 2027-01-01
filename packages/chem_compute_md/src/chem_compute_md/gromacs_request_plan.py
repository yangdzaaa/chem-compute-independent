"""Build bounded GROMACS request and resource plans without executing processes."""

from __future__ import annotations

import math
import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import Any

from chem_compute_core.runtime_support import (
    REMOTE_DEFAULT_TARGET,
    REMOTE_PROJECT_ROOT,
    JsonDict,
    normalize_remote_target,
    optional_string,
    remote_read_path_blocker,
)

from chem_compute_md.msd_profile import GromacsMsdParameters
from chem_compute_md.rdf_profile import GromacsRdfParameters

GROMACS_MAX_NODES = 4


GROMACS_MAX_CPUS = 256


GROMACS_MAX_WALLTIME_SECONDS = 7 * 24 * 60 * 60


GROMACS_DEFAULT_ARTIFACTS = ("{deffnm}.log", "{deffnm}.edr", "{deffnm}.xtc", "{deffnm}.gro")


GROMACS_ANALYSIS_KINDS = {"energy", "msd", "rdf"}


GROMACS_ANALYSIS_SOURCE_SUFFIXES = {
    "energy": frozenset({".edr"}),
    "msd": frozenset({".xtc", ".trr"}),
    "rdf": frozenset({".xtc", ".trr", ".tng"}),
}


_SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")


_SAFE_MODULE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9][A-Za-z0-9_.+-]*)*$")


_JOB_ID_RE = re.compile(r"^[0-9]+(?:_[0-9]+)?$")


def _pipeline(arguments: JsonDict, operation: str) -> tuple[JsonDict, dict[str, str]]:
    from chem_compute_md.stage_chain import stage_plan

    options = arguments["pipeline"]
    if (
        operation not in {"preview", "submit", "collect", "status", "reconcile"}
        or "tpr_path" in arguments
    ):
        raise ValueError("pipeline is exclusive with tpr_path and single-run analysis")
    if not isinstance(options, dict):
        raise ValueError("pipeline must be an object")
    coordinate = options.get("coordinate")
    topology = options.get("topology")
    if not isinstance(coordinate, str) or not isinstance(topology, str):
        raise ValueError("pipeline requires coordinate and topology basenames")
    identities = arguments.get("expected_input_identity")
    if not isinstance(identities, dict) or not {coordinate, topology} <= identities.keys():
        raise ValueError("provide hashes for coordinates, topology and any staged includes")
    if len(identities) > 256:
        raise ValueError("pipeline accepts at most 256 staged input files")
    digests = {}
    for name, identity in identities.items():
        if (
            not _SAFE_BASENAME_RE.fullmatch(name)
            or ".." in name
            or not isinstance(identity, dict)
            or not re.fullmatch(r"[0-9a-f]{64}", str(identity.get("sha256", "")))
        ):
            raise ValueError("pipeline input identities require basenames and SHA-256")
        digests[name] = identity["sha256"]
    workflow = stage_plan(
        {k: v for k, v in options.items() if k not in {"coordinate", "topology"}},
        coordinate,
        topology,
        inspect_existing=operation in {"collect", "status", "reconcile"},
    )
    if workflow.get("plumed") and workflow["plumed"]["input_file"] not in digests:
        raise ValueError("bind the staged PLUMED input SHA-256")
    if sum(len(replica["bash"].encode()) for replica in workflow["replicas"]) > 60_000:
        raise ValueError("pipeline scripts exceed the remote command budget")
    return workflow, digests


def _production_nonbonded(source: JsonDict, identity: JsonDict, production: JsonDict) -> JsonDict:
    """Compare supplied declarations only; never fill omitted MDP or export fields."""
    periodic = identity["export_nonbonded_method"] == "CutoffPeriodic"
    method = production.get("coulombtype")
    rf = source.get("reaction_field_dielectric") if periodic else None
    correction = source.get("use_dispersion_correction") if periodic else None
    if type(rf) not in (float, int) or not 0 < rf < math.inf:
        rf = None
    if type(correction) is not bool:
        correction = None
    identity["export_reaction_field_dielectric"] = rf
    identity["export_use_dispersion_correction"] = correction

    def compare(key: str, value: float | None) -> str:
        try:
            target = float(production[key])
        except (KeyError, ValueError):
            return "unknown"
        if key == "epsilon-rf" and target == 0 and value is not None:
            # GROMACS denotes infinite dielectric by zero.
            return "different"
        if value is None or not 0 < target < math.inf:
            return "unknown"
        return "same_value" if target == value else "different"

    mode = "unknown"
    if periodic and method in ("pme", "ewald", "pme-switch", "pme-user", "p3m-ad"):
        mode = "different"
    elif periodic and method == "reaction-field":
        mode = "same_family_only"
    disp = {"no": False, "ener": True, "enerpres": True}.get(production.get("dispcorr"))
    comparison = dict(
        electrostatics=mode,
        rcoulomb=compare("rcoulomb", identity["export_cutoff_nm"]),
        rvdw=compare("rvdw", identity["export_cutoff_nm"]),
        dispersion_energy="unknown"
        if correction is None or disp is None
        else ("same_switch_only" if disp == correction else "different"),
    )
    if method == "reaction-field":
        comparison["epsilon-rf"] = compare("epsilon-rf", rf)
    return comparison


def openmm_input_review(checked: JsonDict, spec: JsonDict, receipt: Any) -> JsonDict:
    """Compare local files against declared export bytes, not a force-field label."""
    from chem_compute_md.stage_chain import STAGES, _settings

    # NoCutoff in the topology-only OpenMM check is NOT the source dynamics.
    source = receipt if isinstance(receipt, dict) and receipt.get("status") == "verified" else {}
    identity: JsonDict = dict(
        openmm_checkpoint_continuation=False,
        hamiltonian_equivalence_verified=False,
        coordinate_sha256=checked["coordinate_sha256"],
        topology_sha256=checked["topology_sha256"],
    )
    warnings = [
        "New GROMACS input, not an OpenMM checkpoint continuation. "
        "force_field_ref is a label, not proof of equivalent parameters or dynamics. "
        f"Current TOP SHA-256: {checked['topology_sha256']}."
    ]
    for kind, field in (("coordinate", "sha256"), ("topology", "topology_sha256")):
        digest = source.get(field)
        if isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest):
            identity[f"export_{kind}_sha256"] = digest
            matches = digest == checked[f"{kind}_sha256"]
            identity[f"{kind}_matches_export"] = matches
            if not matches:
                warnings.append(f"{kind} SHA-256 differs from the supplied OpenMM export.")
        else:
            identity[f"{kind}_matches_export"] = None

    method = source.get("nonbonded_method")
    cutoff = source.get("cutoff_nm")
    identity["export_nonbonded_method"] = method if method == "CutoffPeriodic" else None
    identity["export_cutoff_nm"] = (
        cutoff if type(cutoff) in (float, int) and 0 < cutoff < math.inf else None
    )
    # Report only explicit MDP terms; absent options are not GROMACS defaults.
    terms = {
        "coulombtype",
        "coulomb-modifier",
        "rcoulomb",
        "vdwtype",
        "vdw-type",
        "vdw-modifier",
        "rvdw",
        "dispcorr",
        "epsilon-rf",
        "epsilon-r",
    }
    declared = {
        stage: {k: v for k, v in _settings(stage, spec["mdp"][stage]).items() if k in terms}
        for stage in STAGES
    }
    identity["declared_nonbonded"] = declared
    production = declared["production"]
    comparison = _production_nonbonded(source, identity, production)
    identity["production_nonbonded_comparison"] = comparison
    different = [k for k, v in comparison.items() if v == "different"]
    unknown = [k for k, v in comparison.items() if v == "unknown"]
    if different:
        warnings.append("Production settings differ: " + ", ".join(different) + ".")
    if unknown:
        warnings.append("Insufficient declarations: " + ", ".join(unknown) + ".")

    def short(key: str) -> str:
        value = production.get(key, "")
        return value if re.fullmatch(r"[a-z0-9.+-]{1,32}", value) else "unspecified/see MDP"

    correction = identity["export_use_dispersion_correction"]
    warnings.append(
        f"Supplied OpenMM method: {identity['export_nonbonded_method'] or 'unknown'}, "
        f"cutoff (nm): {identity['export_cutoff_nm'] or 'unknown'}; "
        f"RF dielectric={identity['export_reaction_field_dielectric'] or 'unknown'}, "
        f"dispersion correction={correction if correction is not None else 'unknown'}; "
        f"GROMACS production MDP only: coulombtype={short('coulombtype')}, rcoulomb={short('rcoulomb')}, "
        f"vdwtype={short('vdw-type' if 'vdw-type' in production else 'vdwtype')}, "
        f"rvdw={short('rvdw')}, DispCorr={short('dispcorr')}. "
        + (
            "CutoffPeriodic uses reaction field; equal cutoffs do not imply equal models. "
            if method == "CutoffPeriodic"
            else ""
        )
        + "Check processed TOP and TPR before comparing trajectories."
    )
    return dict(identity=identity, warnings=warnings)


def checked_pipeline_preview(
    spec: JsonDict, coordinate: str, topology: str, checked: JsonDict
) -> JsonDict:
    """Render staged names for the two files already resolved by OpenMM."""
    if len(checked["topology_sources"]) != 1:
        raise ValueError(
            "local TOP loads additional files; verify and stage the include tree "
            "before rendering a GROMACS pipeline with basenames"
        )
    if not isinstance(spec, dict) or {"coordinate", "topology"}.intersection(spec):
        raise ValueError("use coordinate_ref and topology_ref for the checked files")
    names = dict(coordinate=Path(coordinate).name, topology=Path(topology).name)
    identities = {name: dict(sha256=checked[f"{key}_sha256"]) for key, name in names.items()}
    inputs = dict(pipeline=spec | names, expected_input_identity=identities)
    # Same basename, input-identity and script checks as the actual engine.
    workflow, _ = _pipeline(inputs, "preview")
    workflow["staging"] = dict(
        engine_inputs=inputs,
        files_staged=False,
        scope=(
            "Preview only. Verify GROMACS dependencies and settings. Stage matching files "
            "under these basenames; for project prepare, first import any files outside "
            "the project. This is not an OpenMM checkpoint continuation."
        ),
    )
    return workflow


def _declared_ssh_hosts() -> set[str]:
    """Concrete (non-wildcard) Host aliases from the user's SSH config."""

    config = Path.home() / ".ssh" / "config"
    hosts: set[str] = set()
    try:
        lines = config.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return hosts
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].lower() == "host":
            hosts.update(h for h in parts[1:] if not any(c in h for c in "*?!"))
    return hosts


def pipeline_artifacts(pipeline: JsonDict, deffnm: str) -> list[str]:
    """Production outputs independent of SSH context and requested subsets."""
    suffix = pipeline["interface_inputs"]["paths"][0].rsplit(".", 1)[1]
    artifact_names = [f"{deffnm}.replicas.tsv", pipeline["interface_inputs"]["topology"]]
    artifact_names.extend(pipeline.get("plumed", {}).get("outputs", []))
    for replica in pipeline["replicas"]:
        seed = replica["seed"]
        artifact_names.append(f"r{seed}_stages.log")
        artifact_names.extend(
            f"r{seed}_{stage}.{ext}"
            for stage in ("em", "nvt", "npt", "production")
            for ext in ("log", "edr")
        )
        artifact_names.extend(
            f"r{seed}_production.{ext}" for ext in ("tpr", "cpt", "gro", suffix)
        )
        if replica.get("dhdl_path"):
            artifact_names.append(replica["dhdl_path"])
        if "current_plan" in replica or "thermo_plan" in replica:
            artifact_names.extend(
                name for name in replica["production_artifacts"] if name not in artifact_names
            )
        if (top := replica.get("charge_profile_top")) and top not in artifact_names:
            artifact_names.append(top)
    return artifact_names


def _gromacs_run_plan(arguments: JsonDict, *, run_id: str) -> tuple[JsonDict, list[str]]:
    operation = str(arguments.get("operation") or "").strip().lower()
    target = normalize_remote_target(optional_string(arguments.get("target")))
    remote_workdir = optional_string(arguments.get("remote_workdir"))
    runtime_prefix = arguments.get("runtime_prefix")
    module = optional_string(arguments.get("module")) or (
        None if runtime_prefix is not None else "GROMACS/2022"
    )
    executable = optional_string(arguments.get("executable")) or (
        "gmx" if runtime_prefix is not None else "gmx_mpi"
    )
    requested_tpr_path = optional_string(arguments.get("tpr_path"))
    tpr_path = requested_tpr_path or "md.tpr"
    deffnm = optional_string(arguments.get("deffnm")) or "md"
    job_name = optional_string(arguments.get("job_name")) or deffnm
    blockers: list[str] = []
    raw_resources = arguments.get("resources")
    if raw_resources is not None and not isinstance(raw_resources, dict):
        blockers.append("gromacs_resources_invalid")
        raw_resources = {}
    resources = raw_resources or {}

    remote_root = optional_string(arguments.get("remote_root")) or REMOTE_PROJECT_ROOT
    # Known targets: the configured default, or a Host declared in ~/.ssh/config.
    if target != REMOTE_DEFAULT_TARGET and target not in _declared_ssh_hosts():
        blockers.append("remote_target_unknown")
    if not remote_workdir:
        blockers.append("remote_workdir_required")
        remote_workdir = "/"
    else:
        if _remote_path_has_control_characters(remote_workdir):
            blockers.append("gromacs_remote_workdir_invalid")
        path_blocker = remote_read_path_blocker(remote_workdir, remote_root=remote_root)
        if path_blocker:
            blockers.append(path_blocker)
    if runtime_prefix is not None:
        if operation != "analyze":
            blockers.append("gromacs_runtime_prefix_analysis_only")
        if module:
            blockers.append("gromacs_runtime_module_conflict")
        if (
            not isinstance(runtime_prefix, str)
            or not runtime_prefix.startswith("/")
            or runtime_prefix != runtime_prefix.strip()
            or _remote_path_has_control_characters(runtime_prefix)
            or ".." in runtime_prefix.split("/")
            or "\\" in runtime_prefix
        ):
            blockers.append("gromacs_runtime_prefix_invalid")
        else:
            path_blocker = remote_read_path_blocker(runtime_prefix, remote_root=remote_root)
            if path_blocker:
                blockers.append(path_blocker)
    if module and not _SAFE_MODULE_RE.fullmatch(module):
        blockers.append("gromacs_module_invalid")
    if not _SAFE_BASENAME_RE.fullmatch(executable):
        blockers.append("gromacs_executable_invalid")
    for name, value in (("deffnm", deffnm), ("job_name", job_name)):
        if not _SAFE_BASENAME_RE.fullmatch(value) or ".." in value:
            blockers.append(f"gromacs_{name}_invalid")

    resolved_tpr = _gromacs_remote_path(remote_workdir, tpr_path)
    if resolved_tpr is None:
        blockers.append("gromacs_tpr_path_invalid")
        resolved_tpr = remote_workdir

    expected_identity = arguments.get("expected_input_identity")
    expected_tpr_sha256 = None
    if expected_identity is not None and "pipeline" not in arguments:
        name = PurePosixPath(tpr_path).name
        if (
            not isinstance(expected_identity, dict)
            or set(expected_identity) != {name}
            or not isinstance(expected_identity.get(name), dict)
            or not re.fullmatch(r"[a-f0-9]{64}", str(expected_identity[name].get("sha256") or ""))
        ):
            blockers.append("gromacs_prepared_input_identity_invalid")
        else:
            expected_tpr_sha256 = expected_identity[name]["sha256"]

    resource_plan, resource_blockers = _gromacs_resources(resources)
    blockers.extend(resource_blockers)
    pipeline = None
    input_digests: dict[str, str] = {}
    pipeline_error = None
    if "pipeline" in arguments:
        try:
            pipeline, input_digests = _pipeline(arguments, operation)
        except (ValueError, TypeError) as exc:
            blockers.append("gromacs_pipeline_invalid")
            pipeline_error = str(exc)
    artifact_names = [str(item) for item in arguments.get("artifact_names") or []]
    if not artifact_names:
        artifact_names = [item.format(deffnm=deffnm) for item in GROMACS_DEFAULT_ARTIFACTS]
        if pipeline:
            artifact_names = pipeline_artifacts(pipeline, deffnm)
    if operation == "collect" and pipeline and any(
        "current_plan" in row and not set(row["production_artifacts"]).issubset(artifact_names)
        for row in pipeline["replicas"]
    ):
        blockers.append("gromacs_current_artifacts_missing")
    if operation == "collect" and pipeline and any(
        "thermo_plan" in row and not set(row["production_artifacts"]).issubset(artifact_names)
        for row in pipeline["replicas"]
    ):
        blockers.append("gromacs_thermo_artifacts_missing")
    if operation == "collect" and pipeline and any(
        "charge_profile_top" in row and row["charge_profile_top"] not in artifact_names
        for row in pipeline["replicas"]
    ):
        blockers.append("gromacs_charge_profile_top_missing")
    invalid_artifacts = [name for name in artifact_names if not _SAFE_BASENAME_RE.fullmatch(name)]
    if invalid_artifacts:
        blockers.append("gromacs_artifact_name_invalid")
        artifact_names = []

    job_id = optional_string(arguments.get("job_id"))
    if operation == "status" and (not job_id or not _JOB_ID_RE.fullmatch(job_id)):
        blockers.append("gromacs_job_id_required")
    if (
        operation in {"submit", "collect"}
        and not requested_tpr_path
        and "pipeline" not in arguments
    ):
        blockers.append("gromacs_tpr_path_required")

    analysis_kind = optional_string(arguments.get("analysis_kind"))
    analysis_source_path = optional_string(arguments.get("analysis_source_path"))
    analysis_output_name = optional_string(arguments.get("analysis_output_name"))
    analysis_selection = optional_string(arguments.get("analysis_selection"))
    analysis_index_path = optional_string(arguments.get("analysis_index_path"))
    resolved_analysis_source = None
    resolved_analysis_index = None
    rdf_parameters = None
    msd_parameters = None
    energy_window: dict[str, Any] = {}
    if operation == "analyze":
        if analysis_kind not in GROMACS_ANALYSIS_KINDS:
            blockers.append("gromacs_analysis_kind_required")
        if not analysis_source_path:
            blockers.append("gromacs_analysis_source_required")
        else:
            resolved_analysis_source = _gromacs_remote_path(remote_workdir, analysis_source_path)
            if resolved_analysis_source is None:
                blockers.append("gromacs_analysis_source_invalid")
            elif (
                analysis_kind in GROMACS_ANALYSIS_SOURCE_SUFFIXES
                and Path(analysis_source_path).suffix.lower()
                not in GROMACS_ANALYSIS_SOURCE_SUFFIXES[analysis_kind]
            ):
                blockers.append("gromacs_analysis_source_type_invalid")
        if not analysis_output_name or not _SAFE_BASENAME_RE.fullmatch(analysis_output_name):
            blockers.append("gromacs_analysis_output_name_invalid")
        elif Path(analysis_output_name).suffix.lower() != ".xvg":
            blockers.append("gromacs_analysis_output_type_invalid")
        if not analysis_selection or _remote_path_has_control_characters(analysis_selection):
            blockers.append("gromacs_analysis_selection_invalid")
        if analysis_kind in {"msd", "rdf"} and not requested_tpr_path:
            blockers.append("gromacs_tpr_path_required")
        if analysis_kind == "energy":
            for field in ("analysis_start_ps", "analysis_end_ps"):
                if field not in arguments:
                    continue
                value = arguments[field]
                try:
                    valid = type(value) in (int, float) and math.isfinite(value)
                except OverflowError:
                    valid = False
                if not valid or value < 0 or (field == "analysis_end_ps" and value == 0):
                    blockers.append("gromacs_energy_time_window_invalid")
                else:
                    energy_window[field] = value
            if (
                len(energy_window) == 2
                and energy_window["analysis_end_ps"] <= energy_window["analysis_start_ps"]
            ):
                blockers.append("gromacs_energy_time_window_invalid")
        if analysis_kind == "msd":
            if not requested_tpr_path or Path(requested_tpr_path).suffix.lower() != ".tpr":
                blockers.append("gromacs_msd_tpr_required")
            try:
                msd_parameters = GromacsMsdParameters.model_validate(
                    {key: arguments.get(key) for key in GromacsMsdParameters.model_fields}
                ).observation()
            except ValueError:
                blockers.append("gromacs_msd_parameters_invalid")
        if analysis_kind == "rdf":
            if not requested_tpr_path or Path(requested_tpr_path).suffix.lower() != ".tpr":
                blockers.append("gromacs_rdf_tpr_required")
            try:
                rdf_parameters = GromacsRdfParameters.model_validate(
                    {key: arguments.get(key) for key in GromacsRdfParameters.model_fields}
                ).observation()
            except ValueError:
                blockers.append("gromacs_rdf_parameters_invalid")
        if analysis_index_path:
            if analysis_kind == "energy":
                blockers.append("gromacs_energy_index_not_supported")
            resolved_analysis_index = _gromacs_remote_path(remote_workdir, analysis_index_path)
            if resolved_analysis_index is None:
                blockers.append("gromacs_analysis_index_path_invalid")
        if resolved_analysis_source and analysis_output_name:
            resolved_output = posixpath.join(remote_workdir, analysis_output_name)
            if resolved_output == resolved_analysis_source:
                blockers.append("gromacs_analysis_output_overlaps_source")
        artifact_names = [analysis_output_name] if analysis_output_name else []

    analysis_dir = None
    if operation == "analyze" and remote_root:
        from chem_compute_core.project_runtime_ports import directory_path

        try:
            analysis_dir = str(
                directory_path(
                    remote_root,
                    arguments.get("analysis_dir")
                    or f"analyses/{Path(remote_workdir).name}_{analysis_kind}_01",
                    role="analyses",
                    remote=True,
                )
            )
        except ValueError as exc:
            blockers.append(str(exc))
    plan: JsonDict = {
        "run_id": run_id,
        "operation": operation,
        "target": target,
        "remote_workdir": remote_workdir,
        "remote_root": remote_root,
        "tpr_path": resolved_tpr,
        "expected_tpr_sha256": expected_tpr_sha256,
        **({"pipeline": pipeline, "input_digests": input_digests} if pipeline else {}),
        **({"pipeline_diagnostic": pipeline_error} if pipeline_error else {}),
        "deffnm": deffnm,
        "job_name": job_name,
        "module": module,
        "executable": executable,
        **({"runtime_prefix": runtime_prefix} if runtime_prefix is not None else {}),
        "resources": resource_plan,
        "artifact_names": artifact_names,
        "job_id": job_id,
        "timeout_seconds": int(arguments.get("timeout_seconds") or 120),
        "execution_location": "remote_cluster",
        "local_engine_installation_required": False,
        "analysis_kind": analysis_kind,
        "analysis_source_path": resolved_analysis_source,
        "analysis_output_name": analysis_output_name,
        "analysis_dir": analysis_dir,
        "analysis_selection": analysis_selection,
        "analysis_index_path": resolved_analysis_index,
        **energy_window,
        **({"rdf_parameters": rdf_parameters} if analysis_kind == "rdf" else {}),
        **({"msd_parameters": msd_parameters} if analysis_kind == "msd" else {}),
    }
    return plan, blockers


def _gromacs_remote_path(remote_workdir: str, value: str) -> str | None:
    raw = value.strip()
    if not raw or _remote_path_has_control_characters(raw) or "\\" in raw or ".." in raw.split("/"):
        return None
    if raw.startswith("/"):
        candidate = posixpath.normpath(raw)
    else:
        candidate = posixpath.normpath(posixpath.join(remote_workdir, raw))
    if not (candidate == remote_workdir or candidate.startswith(remote_workdir.rstrip("/") + "/")):
        return None
    return candidate


def lammps_run_plan(arguments: JsonDict, *, run_id: str) -> tuple[JsonDict, list[str]]:
    from chem_compute_md.lammps_project import inspect_deck

    operation = arguments["operation"]
    # Use the same target, path, module and scheduler resource validation.
    base = {
        **arguments,
        "operation": "preview",
        "module": arguments.get("module") or "LAMMPS/2Jul2021",
        "executable": arguments.get("executable") or "lmp",
    }
    base.pop("expected_input_identity", None)
    plan, blockers = _gromacs_run_plan(base, run_id=run_id)
    plan.pop("tpr_path")
    plan.pop("expected_tpr_sha256")
    plan.update(operation=operation, md_engine="lammps")
    job_id = plan["job_id"]
    if operation == "status" and (not job_id or not _JOB_ID_RE.fullmatch(job_id)):
        blockers.append("lammps_job_id_required")
    if operation in {"status", "reconcile"}:
        return plan, blockers
    try:
        deck, filename = arguments["deck"], arguments["input_file"]
        artifacts = arguments["expected_input_identity"]
        if (
            not isinstance(artifacts, dict)
            or not 2 <= len(artifacts) <= 256
            or filename not in artifacts
        ):
            raise ValueError("provide input deck and data or checkpoint identities")
        digests = {}
        for name, item in artifacts.items():
            if (
                not _SAFE_BASENAME_RE.fullmatch(name)
                or ".." in name
                or not isinstance(item, dict)
                or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", "")))
            ):
                raise ValueError("expected_input_identity requires basenames and SHA-256")
            digests[name] = item["sha256"]
        protocol = inspect_deck(deck, digests, arguments.get("first_step", 0))
        if protocol["source"] == filename or protocol["deck_sha256"] != digests[filename]:
            raise ValueError("input_file digest must match the checked LAMMPS deck")
        outputs = [name for name in protocol["outputs"] if name not in {"stdout", "stderr"}]
        outputs.extend(f"{plan['deffnm']}{suffix}" for suffix in (".slurm.out", ".slurm.err"))
        if set(outputs).intersection(digests):
            raise ValueError("LAMMPS input and scheduler output paths overlap")
        plan.update(
            input_digests=digests,
            lammps={**protocol, "input_file": filename},
            artifact_names=outputs,
        )
    except (ValueError, TypeError, KeyError) as exc:
        blockers.append("lammps_invalid_staged_deck")
        plan["lammps_diagnostic"] = str(exc)
    return plan, blockers


def _gromacs_resources(resources: JsonDict) -> tuple[JsonDict, list[str]]:
    blockers: list[str] = []
    nodes = _positive_resource(resources.get("nodes"), default=1)
    cpu_values = [
        _positive_resource(resources[key], default=1)
        for key in ("cpus_per_task", "cpus", "ntasks")
        if key in resources
    ]
    cpus = cpu_values[0] if cpu_values else 1
    if len(set(cpu_values)) > 1:
        blockers.append("gromacs_resource_cpus_conflicting")
    walltime = str(resources.get("walltime", resources.get("time", "00:10:00")))
    requested = _walltime_seconds(walltime)
    if (
        "time" in resources
        and "walltime" in resources
        and _walltime_seconds(str(resources["time"])) != requested
    ):
        blockers.append("gromacs_walltime_conflicting")
    node = resources.get("nodelist")
    if node is not None and (
        not isinstance(node, str) or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", node)
    ):
        blockers.append("gromacs_nodelist_invalid")
        node = None
    immediate = resources.get("immediate", False)
    if not isinstance(immediate, bool):
        blockers.append("gromacs_immediate_invalid")
    if "exclusive" in resources and not isinstance(resources["exclusive"], bool):
        blockers.append("gromacs_exclusive_invalid")
    # Slurm rounds up to whole minutes. Send that same budget to the
    # authorization, queue and scheduler layers in unambiguous HH:MM:SS.
    minutes = (requested + 59) // 60
    seconds = minutes * 60
    if seconds:
        walltime = f"{minutes // 60:02d}:{minutes % 60:02d}:00"
    if nodes <= 0:
        blockers.append("gromacs_resource_nodes_invalid")
    elif nodes > GROMACS_MAX_NODES:
        blockers.append("gromacs_resource_nodes_exceeded")
    if cpus <= 0:
        blockers.append("gromacs_resource_cpus_invalid")
    elif cpus > GROMACS_MAX_CPUS:
        blockers.append("gromacs_resource_cpus_exceeded")
    if seconds <= 0:
        blockers.append("gromacs_walltime_invalid")
    elif seconds > GROMACS_MAX_WALLTIME_SECONDS:
        blockers.append("gromacs_resource_walltime_exceeded")
    partition = optional_string(resources.get("partition"))
    if partition and not _SAFE_BASENAME_RE.fullmatch(partition):
        blockers.append("gromacs_partition_invalid")
        partition = None
    memory = optional_string(resources.get("mem"))
    if memory and not re.fullmatch(r"[1-9]\d*[KMGT](?:B)?", memory, re.I):
        blockers.append("gromacs_memory_invalid")
    if memory:
        memory = memory.upper().removesuffix("B")
    return (
        {
            "nodes": nodes,
            "cpus_per_task": cpus,
            "walltime": walltime,
            "walltime_seconds": seconds,
            **({"requested_walltime_seconds": requested} if requested != seconds else {}),
            "partition": partition,
            **({"nodelist": node} if node else {}),
            **({"immediate": True} if immediate is True else {}),
            **({"exclusive": resources["exclusive"]} if isinstance(resources.get("exclusive"), bool) else {}),
            **({"mem": memory} if memory else {}),
        },
        blockers,
    )


def _positive_resource(value: object, *, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return 0
    if isinstance(value, str) and not value.strip().isdigit():
        return 0
    try:
        parsed = int(value)
    except ValueError:
        return 0
    return parsed if parsed > 0 else 0


def _walltime_seconds(value: str) -> int:
    """Parse sbatch --time. Only a days prefix makes a two-field clock HH:MM."""
    match = re.fullmatch(r"(?:([0-9]{1,8})-)?([0-9]{1,8}(?::[0-9]{1,2}){0,2})", value.strip())
    if not match:
        return 0
    days, clock = match.groups()
    numbers = [int(part) for part in clock.split(":")]
    if days is None and len(numbers) < 3:
        minutes, seconds = numbers if len(numbers) == 2 else (numbers[0], 0)
        return minutes * 60 + seconds if seconds < 60 else 0
    hours, minutes, seconds = numbers + [0] * (3 - len(numbers))
    if minutes >= 60 or seconds >= 60:
        return 0
    return (int(days or 0) * 24 + hours) * 3600 + minutes * 60 + seconds


def _gromacs_resource_scope(plan: JsonDict) -> JsonDict:
    resources = dict(plan.get("resources") or {})
    if resources.get("cpus_per_task") is not None:
        resources["ntasks"] = resources["cpus_per_task"]
    return resources


def _remote_path_has_control_characters(value: str) -> bool:
    return any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)
