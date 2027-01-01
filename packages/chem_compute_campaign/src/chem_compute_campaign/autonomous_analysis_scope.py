"""Resolve caller-declared quantum and MD analysis locations and readiness."""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from chem_compute_campaign.autonomous_models import AutonomousResearchRequest
from chem_compute_campaign.autonomous_values import (
    _md_path_invalid,
    _plan_id_for_request,
    _scope_string,
)
from chem_compute_campaign.research_decision import ResearchQuestionModel
from chem_compute_campaign.research_goal_classification import (
    _conformer_thermal_excluded,
    _gas_conformer_stability,
    _goal_has_term,
    _positive_goal,
)

_QUANTUM_OUTPUT_FIELDS = (
    "project_root",
    "task_id",
    "engine",
    "workdir",
    "remote_workdir",
    "backend",
    "target",
    "analysis_kind",
    "log_path",
    "gaussian_log_name",
    "vasp_output_dir",
    "artifact_names",
    "parser",
    "local_dir",
    "resources",
    "timeout_seconds",
    "run_id",
    "execution_mode",
    "dos_projection",
    "dos_elements",
    "analyze_arguments",
    "project_lease_path",
    "lease_id",
    "logical_task_id",
    "authorization_ticket_path",
)


def _quantum_existing_analysis_scope(
    request: AutonomousResearchRequest,
    question: ResearchQuestionModel,
) -> tuple[dict[str, Any], list[str]]:
    """Resolve an existing-output view, leaving path/content checks to its facade."""
    scope = deepcopy(request.available_resources)
    missing: list[str] = []
    nested = scope.get("analyze_arguments")
    if nested is not None and not isinstance(nested, dict):
        return scope, ["quantum_analyze_arguments_mapping_required"]
    for key, value in (nested or {}).items():
        if key in scope and key != "analyze_arguments" and scope[key] != value:
            missing.append(f"quantum_analysis_argument_conflict:{key}")
        elif key in _QUANTUM_OUTPUT_FIELDS:
            scope[key] = deepcopy(value)
    goal_engines: Any = question.target_system.get("requested_quantum_output_engines") or []
    if len(goal_engines) > 1:
        missing.append("multiple_quantum_output_engines_required")
    engine = _scope_string(scope, "engine")
    if engine and goal_engines and engine not in goal_engines:
        missing.append("quantum_output_engine_conflict")
    engine = engine or (goal_engines[0] if len(goal_engines) == 1 else None)
    if engine not in {"vasp", "gaussian", "orca"}:
        missing.append("quantum_output_engine_required")
        return scope, missing
    scope["engine"] = engine
    goal = _positive_goal(request.research_question)
    if engine == "gaussian" and not _conformer_thermal_excluded(goal) and (
        _gas_conformer_stability(goal)
        or any(term in goal for term in ("自由能", "free energy", "gibbs", "热化学", "thermochemistry"))
    ):
        options = scope.setdefault("analyze_arguments", {})
        checks = options.get("checks", [])
        if not isinstance(checks, list) or not all(isinstance(check, str) for check in checks):
            missing.append("gaussian_log_checks_invalid")
        elif "thermochemistry" not in checks:
            options["checks"] = [*checks, "thermochemistry"]
    requested: Any = question.target_system.get("requested_quantum_output_analyses") or []
    # The existing VASP DOS facade retains the general output/convergence
    # observations and adds DOS from the same verified source snapshot.
    joint_dos = engine == "vasp" and set(requested) == {"dos", "convergence"}
    if len(requested) > 1 and not joint_dos:
        missing.append("multiple_quantum_output_analyses_required")
    kind = _scope_string(scope, "analysis_kind")
    if kind and requested and kind not in requested:
        missing.append("quantum_requested_observable_conflicts_with_analysis_kind")
    if joint_dos and kind not in {None, "dos"}:
        missing.append("quantum_joint_output_requires_dos_analysis")
    kind = kind or (
        "dos"
        if joint_dos
        else requested[0]
        if len(requested) == 1
        else "log"
        if engine in {"gaussian", "orca"}
        else "output"
    )
    scope["analysis_kind"] = kind
    if kind not in (
        {"output", "convergence", "dos"} if engine == "vasp" else {"log", "output", "convergence"}
    ):
        missing.append(f"{engine}_output_analysis_kind_required")
    if engine == "gaussian" and scope.get("parser") not in (None, "", "text_summary"):
        missing.append("gaussian_log_parser_required")
    if engine == "orca" and (kind not in {"log", "output"} or scope.get("parser")
                             or scope.get("gaussian_log_name") or scope.get("artifact_names")):
        missing.append("orca_local_summary_required")
    backend = _scope_string(scope, "backend") or (
        "remote" if scope.get("remote_workdir") else "local"
    )
    scope["backend"] = backend
    if engine == "orca" and backend != "local":
        return scope, [*missing, "orca_existing_output_local_only"]
    if engine == "vasp" and kind == "dos":
        text = _positive_goal(request.research_question)
        if _goal_has_term(text, "doscar") and "vasprun.xml" not in text and scope.get("parser") != "vaspkit":
            if scope.get("parser") not in (None, "", "doscar"):
                missing.append("doscar_parser_conflict")
            scope["parser"] = "doscar"
        if scope.get("parser") == "doscar":
            if backend != "local" or joint_dos:
                missing.append("doscar_local_dos_only")
            if _goal_has_term(text, "pdos") or "分波态密度" in text or "投影态密度" in text:
                scope.setdefault("dos_projection", "spd")
            if scope.get("dos_projection") == "element_spd" or scope.get("dos_elements"):
                missing.append("doscar_element_requires_structure")
    if not _scope_string(scope, "project_root", "workspace_root"):
        missing.append("project_root_required")
    local_field = "vasp_output_dir" if engine == "vasp" else "log_path"
    other_field = "log_path" if engine == "vasp" else "vasp_output_dir"
    if scope.get(other_field) or (scope.get(local_field) and scope.get("remote_workdir")):
        missing.append("quantum_output_source_scope_conflict")
    if "local_outputs" in scope:
        outputs = scope["local_outputs"]
        if (
            not _gas_conformer_stability(goal) or backend != "local"
            or engine not in {"gaussian", "orca"} or kind != "log"
            or any(key in scope for key in (
                "log_path", "task_id", "logical_task_id", "remote_workdir", "workdir",
                "run_id", "local_dir", "gaussian_log_name", "artifact_names",
            ))
        ):
            missing.append("quantum_output_source_scope_conflict")
        if (
            not isinstance(outputs, dict) or len(outputs) != 2
            or not all(
                isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", key)
                and isinstance(path, str) and path.strip() and not Path(path).is_absolute()
                and ".." not in Path(path).parts
                for key, path in outputs.items()
            )
            or len(set(map(Path, outputs.values()))) != 2
        ):
            missing.append("two_distinct_local_conformer_logs_required")
        return scope, missing
    if backend == "local":
        if scope.get("remote_workdir"):
            missing.append("quantum_output_source_scope_conflict")
        if not _scope_string(scope, local_field):
            missing.append(
                "vasp_output_dir_required" if engine == "vasp" else f"{engine}_log_path_required"
            )
    elif backend in {"remote", engine, f"{engine}-slurm", f"{engine}_slurm"}:
        if scope.get(local_field):
            missing.append("quantum_output_source_scope_conflict")
        if not _scope_string(scope, "remote_workdir"):
            missing.append("remote_workdir_required")
        if not _scope_string(scope, "target", "cluster"):
            missing.append("target_required")
        if engine == "vasp" and not scope.get("artifact_names"):
            missing.append("vasp_artifact_names_required_for_read_only_collection")
        if engine == "gaussian" and not _scope_string(scope, "gaussian_log_name"):
            missing.append("gaussian_log_name_required")
    else:
        missing.append(f"{engine}_output_backend_required")
    return scope, missing


_MD_ANALYSIS_FIELDS = (
    "analysis_kind",
    "analysis_source_path",
    "analysis_output_name",
    "analysis_selection",
)


_MD_MSD_FIELDS = (
    "analysis_start_ps",
    "analysis_end_ps",
    "msd_restart_ps",
    "msd_max_lag_ps",
    "msd_fit_start_ps",
    "msd_fit_end_ps",
)


_MD_RDF_FIELDS = (
    "analysis_reference",
    "rdf_bin_width_nm",
    "rdf_max_radius_nm",
    "analysis_start_ps",
    "analysis_end_ps",
    "rdf_use_exclusions",
)


def _md_existing_analysis_needs_information(request: AutonomousResearchRequest) -> list[str]:
    """Analyze declared existing output, never implicitly start a simulation."""
    scope = request.available_resources
    if scope.get("analysis_kind") not in {"rdf", "energy", "msd"}:
        return ["gromacs_existing_output_analysis_route_required"]
    fields: tuple[str, ...] = (*_MD_ANALYSIS_FIELDS, "remote_workdir")
    if scope["analysis_kind"] in {"rdf", "msd"}:
        fields += (
            *(_MD_RDF_FIELDS if scope["analysis_kind"] == "rdf" else _MD_MSD_FIELDS),
            "tpr_path",
        )
    missing = [
        f"gromacs_{key}_required"
        for key in fields
        if scope.get(key) is None or scope.get(key) == ""
    ]
    if not _scope_string(scope, "target", "cluster"):
        missing.append("target_required")
    if not isinstance(scope.get("resources"), dict) or not scope["resources"]:
        missing.append("md_resources_required")
    if str(scope.get("backend") or "remote").lower() not in {
        "remote",
        "gromacs",
        "gromacs-slurm",
        "gromacs_slurm",
    }:
        missing.append("md_gromacs_remote_backend_required")
    return missing


def _md_input_locations(
    scope: Mapping[str, Any], materials: Sequence[str]
) -> tuple[list[tuple[str, str]], list[str]]:
    """Resolve prepared inputs on the remote POSIX filesystem, without staging."""
    root = _scope_string(scope, "remote_workdir") or ""
    if _md_path_invalid(root) or not root.startswith("/"):
        return [], ["md_remote_workdir_invalid"]
    root = posixpath.normpath(root)
    locations: list[tuple[str, str]] = []
    missing: list[str] = []
    directories: set[str] = set()
    for material in materials:
        if _md_path_invalid(material):
            missing.append("md_input_path_invalid")
            continue
        path = posixpath.normpath(posixpath.join(root, material))
        if not path.startswith(root.rstrip("/") + "/"):
            missing.append("md_input_path_outside_workdir")
            continue
        directory, filename = posixpath.split(path)
        if directory == root or directory in directories:
            missing.append("md_independent_workdirs_required")
        directories.add(directory)
        locations.append((directory, filename))
    return locations, missing


def _md_scope_needs_information(
    request: AutonomousResearchRequest,
    materials: Sequence[str],
) -> list[str]:
    """Admit only the prepared-input route, without inventing MD scientific choices."""
    scope = request.available_resources
    missing = []
    if len(materials) > 1:
        _, path_missing = _md_input_locations(scope, materials)
        missing.extend(path_missing)
        for key in ("analysis_source_path", "analysis_index_path"):
            value = scope.get(key)
            if value is not None and (
                not isinstance(value, str) or _md_path_invalid(value) or value.startswith("/")
            ):
                missing.append("md_branch_analysis_path_invalid")
    if not materials or any(not item.lower().endswith(".tpr") for item in materials):
        missing.append("md_prepared_tpr_required")
    concurrency = scope.get("max_concurrent_tasks", 1)
    if type(concurrency) is not int or concurrency <= 0:
        missing.append("md_max_concurrent_tasks_invalid")
    for key, aliases in (
        ("target", ("target", "cluster")),
        ("remote_workdir", ("remote_workdir",)),
    ):
        if not _scope_string(scope, *aliases):
            missing.append(f"{key}_required")
    if not isinstance(scope.get("resources"), dict) or not scope["resources"]:
        missing.append("md_resources_required")
    if str(scope.get("backend") or "remote").strip().lower() not in {
        "remote",
        "gromacs",
        "gromacs-slurm",
        "gromacs_slurm",
    }:
        missing.append("md_gromacs_remote_backend_required")
    if any(scope.get(key) is not None for key in (*_MD_ANALYSIS_FIELDS, "analysis_index_path")):
        missing.extend(
            f"gromacs_{key}_required"
            for key in _MD_ANALYSIS_FIELDS
            if not _scope_string(scope, key)
        )
        kind = _scope_string(scope, "analysis_kind")
        if kind and kind not in {"energy", "msd", "rdf"}:
            missing.append("gromacs_analysis_kind_unsupported")
        if kind in {"rdf", "msd"}:
            fields = _MD_RDF_FIELDS if kind == "rdf" else _MD_MSD_FIELDS
            missing.extend(f"gromacs_{key}_required" for key in fields if scope.get(key) is None)
    return missing


_QUANTUM_MATERIAL_FIELDS = frozenset(
    {
        "workdir",
        "remote_workdir",
        "module",
        "executable",
        "job_name",
        "parameters",
        "resources",
        "scientific_spec",
        "mpi_library",
        "mpi_type",
        "launcher",
        "manifest_path",
        "logical_task_id",
        "campaign_root",
        "remote_input_sources",
        "local_bundle_dir",
        "input_bundle_arguments",
        "materialize_arguments",
        "preflight_arguments",
        "live_probe",
        "artifact_names",
        "submit_arguments",
        "background_monitor",
        "scheduler_dependency",
        "authorized_nodes",
        "include_scheduler",
        "include_progress",
        "collect_arguments",
        "local_dir",
        "analyze_arguments",
        "analysis_kind",
        "parser",
        "gaussian_log_name",
        "log_path",
        "vasp_output_dir",
        "dos_projection",
        "dos_elements",
        "analysis_source_path",
        "analysis_output_name",
        "analysis_selection",
        "analysis_index_path",
    }
)


def _quantum_material_scopes(
    request: AutonomousResearchRequest, materials: Sequence[str], *, engine: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve exact caller-selected configurations inside the shared project scope."""
    scope = request.available_resources
    if "material_settings" not in scope:
        return [], []
    settings = scope["material_settings"]
    if not isinstance(settings, dict):
        return [], ["quantum_material_settings_invalid"]
    if set(settings) != set(materials):
        return [], ["quantum_material_settings_keys_mismatch"]
    concurrency = scope.get("max_concurrent_tasks", 1)
    missing = []
    if type(concurrency) is not int or concurrency < 1:
        missing.append("quantum_max_concurrent_tasks_invalid")
    root = _scope_string(scope, "remote_root") or ""
    if _md_path_invalid(root) or not root.startswith("/") or root == "/":
        return [], [*missing, "quantum_remote_root_required"]
    root = posixpath.normpath(root)
    branches = []
    directories: list[str] = []
    local_directories: list[tuple[int, Path]] = []
    project = Path(_scope_string(scope, "project_root", "workspace_root") or ".").expanduser()
    project = project.resolve()
    base_task_id = _scope_string(scope, "task_id", "logical_task_id") or (
        "research-" + _plan_id_for_request(request).rsplit(".", 1)[-1][:12]
    )
    for index, material in enumerate(materials):
        if (
            engine == "gaussian"
            and not material.startswith("smiles:")
            and (
                _md_path_invalid(material)
                or material.startswith("/")
                or posixpath.normpath(material) != material
                or posixpath.splitext(material)[1].lower()
                not in {".gjf", ".com", ".xyz", ".mol", ".sdf"}
            )
        ):
            missing.append("quantum_gaussian_material_handle_invalid")
        selected = settings[material]
        if not isinstance(selected, dict):
            missing.append("quantum_material_settings_invalid")
            continue
        invalid = set(selected) - _QUANTUM_MATERIAL_FIELDS
        if invalid:
            missing.extend(
                "quantum_material_setting_not_allowed:" + str(key)
                for key in sorted(invalid, key=str)
            )
            continue
        branch = deepcopy({**scope, **selected})
        branch.pop("material_settings", None)
        directory = _scope_string(branch, "remote_workdir") or ""
        if _md_path_invalid(directory) or not directory.startswith("/"):
            missing.append("quantum_remote_workdir_invalid")
        else:
            directory = posixpath.normpath(directory)
            if not directory.startswith(root.rstrip("/") + "/"):
                missing.append("quantum_remote_workdir_outside_root")
            if any(
                directory == old
                or directory.startswith(old + "/")
                or old.startswith(directory + "/")
                for old in directories
            ):
                missing.append("quantum_independent_workdirs_required")
            directories.append(directory)
            branch["remote_workdir"] = directory
        task_id = f"{base_task_id}-{index + 1}" if len(materials) > 1 else base_task_id
        workdir = branch.get("workdir", branch.get("task_workdir"))
        local_values = [
            workdir if workdir is not None else f".chem-compute/tasks/{task_id}",
            branch.get("local_dir", f".chem-compute/collected/{task_id}"),
            branch.get("local_dir", f".chem-compute/{engine}/{task_id}"),
        ]
        if engine in {"vasp", "gaussian"}:
            bundle = branch.get("input_bundle_arguments")
            bundle = bundle if isinstance(bundle, dict) else {}
            if branch.get("local_bundle_dir") is not None or bundle.get("workdir") is not None:
                local_values.append(branch.get("local_bundle_dir") or bundle.get("workdir"))
        for value in local_values:
            if not isinstance(value, str) or not value.strip():
                missing.append("quantum_local_dir_invalid")
                continue
            local = Path(value).expanduser()
            if ".." in local.parts:
                missing.append("quantum_local_dir_invalid")
                continue
            local = (project / local).resolve()
            if not local.is_relative_to(project):
                missing.append("quantum_local_dir_outside_project")
            if any(
                owner != index
                and (local == old or local.is_relative_to(old) or old.is_relative_to(local))
                for owner, old in local_directories
            ):
                missing.append("quantum_independent_local_dirs_required")
            local_directories.append((index, local))
        branches.append(branch)
    return branches, missing


def conformer_conditions_match(question: str, temperature_k: float, pressure_atm: float) -> bool:
    """Veto explicit unit-bearing conflicts; never choose conditions from prose."""
    # Exact unit definitions, not engine defaults; planning needs no SciPy extra.
    atm, bar, zero_Celsius = 101325, 100000, 273.15
    torr = atm / 760

    scale_pa = {
        "atm": atm, "atmosphere": atm, "atmospheres": atm, "标准大气压": atm, "大气压": atm,
        "pa": 1, "帕": 1, "帕斯卡": 1, "kpa": 1000, "千帕": 1000, "mpa": 1e6, "兆帕": 1e6,
        "bar": bar, "bars": bar, "巴": bar, "mbar": bar / 1000, "毫巴": bar / 1000,
        "torr": torr, "托": torr, "mmhg": torr,
    }
    number = r"(?<![\d.])([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)\s*"
    goal = _positive_goal(question)
    for value, unit in re.findall(
        number + r"(kelvin|k|开尔文|开氏度|摄氏度|°\s*c|℃|celsius)(?![a-z])", goal
    ):
        kelvin = float(value) + (0 if unit in {"kelvin", "k", "开尔文", "开氏度"} else zero_Celsius)
        if not math.isclose(kelvin, temperature_k, rel_tol=1e-12):
            return False
    for value, unit in re.findall(number + "(" + "|".join(scale_pa) + ")(?![a-z])", question, re.I):
        # SI milli- and mega- prefixes are distinct even in otherwise English prose.
        factor = scale_pa[unit.casefold()]
        if unit.casefold() == "mpa":
            if unit not in {"mPa", "MPa"}:
                return False
            factor = 0.001 if unit == "mPa" else 1e6
        if not math.isclose(float(value) * factor / atm, pressure_atm, rel_tol=1e-12):
            return False
    return True


def _conformer_comparison_missing(
    request: AutonomousResearchRequest, materials: Sequence[str],
) -> list[str]:
    """Check the effective preparation settings, never infer a method or rewrite decks."""
    missing = []
    if len(materials) < 2 or any(
        not name.lower().endswith((".xyz", ".mol", ".sdf")) for name in materials
    ):
        missing.append("conformer_geometries_required")
    branches, errors = _quantum_material_scopes(request, materials, engine="gaussian")
    if errors:
        return missing  # The shared quantum scope check already reports these.
    scope = request.available_resources
    if not branches or scope.get("backend") != "remote" or not _scope_string(scope, "target", "cluster"):
        missing.append("conformer_execution_scope_required")
    reference = None
    for branch in branches or [scope]:
        spec = branch.get("scientific_spec")
        if not isinstance(spec, dict) or not all(
            type(spec.get(key)) in (int, float) and 0 < spec[key] < math.inf
            for key in ("temperature", "pressure")
        ):
            missing.append("conformer_conditions_required")
            break
        if (
            not conformer_conditions_match(request.research_question, spec["temperature"], spec["pressure"])
            or scope.get("temperature_k", spec["temperature"]) != spec["temperature"]
            or scope.get("pressure_atm", spec["pressure"]) != spec["pressure"]
            or (reference is not None and any(
                reference.get(key) != spec.get(key)
                for key in (reference.keys() | spec.keys()) - {"title", "checkpoint"}
            ))
        ):
            missing.append("conformer_settings_conflict")
            break
        reference = spec
    return missing


def _quantum_scope_needs_information(
    request: AutonomousResearchRequest, materials: Sequence[str], *, engine: str
) -> list[str]:
    if "material_settings" in request.available_resources:
        return _quantum_material_scopes(request, materials, engine=engine)[1]
    if len(materials) < 2:
        return []
    scope = request.available_resources
    missing = []
    if any(scope.get(key) for key in ("workdir", "task_workdir", "remote_workdir")):
        missing.append("quantum_independent_workdirs_required")
    if any(
        scope.get(key)
        for key in (
            "input_bundle_arguments",
            "materialize_arguments",
            "preflight_arguments",
            "remote_input_sources",
            "local_bundle_dir",
            "manifest_path",
        )
    ):
        missing.append("quantum_per_material_input_settings_required")
    return missing


def _quantum_stage_arguments(
    scope: Mapping[str, Any], arguments: dict[str, Any]
) -> tuple[dict[str, Any], ...]:
    """Bind declared settings to their public stage, not to every tool call.

    Prepare persists runtime scope in the existing task authority. Later calls
    hydrate it there, so a redacted derived plan never becomes a remote path.
    Stage-only options remain on their own calls and never alter the caller.
    """
    identity = {
        key: value
        for key, value in arguments.items()
        if key in {"project_root", "task_id", "engine", "workdir", "target", "backend", "execute"}
    }
    controls = {
        key: scope[key]
        for key in ("run_id", "timeout_seconds", "execution_mode")
        if scope.get(key) is not None
    }
    lease = {key: scope[key] for key in ("project_lease_path", "lease_id") if scope.get(key)}
    prepare = {
        **arguments,
        **controls,
        **lease,
        **{
            key: scope[key]
            for key in (
                "input_paths",
                "remote_root",
                "remote_workdir",
                "module",
                "executable",
                "job_name",
                "parameters",
                "scientific_spec",
                "mpi_library",
                "mpi_type",
                "launcher",
                "manifest_path",
                "logical_task_id",
                "campaign_root",
                "remote_input_sources",
                "local_bundle_dir",
                "input_bundle_arguments",
                "materialize_arguments",
                "preflight_arguments",
                "live_probe",
            )
            if scope.get(key) is not None
        },
    }
    stages = []
    for fields in (
        (
            "resources",
            "artifact_names",
            "submit_arguments",
            "background_monitor",
            "scheduler_dependency",
            "authorized_nodes",
        ),
        ("include_scheduler", "include_progress"),
        ("resources", "artifact_names", "collect_arguments", "local_dir"),
        (
            "resources",
            "artifact_names",
            "analyze_arguments",
            "local_dir",
            "analysis_kind",
            "parser",
            "gaussian_log_name",
            "log_path",
            "vasp_output_dir",
            "dos_projection",
            "dos_elements",
            "analysis_source_path",
            "analysis_output_name",
            "analysis_selection",
            "analysis_index_path",
            *_MD_RDF_FIELDS,
            *_MD_MSD_FIELDS,
        ),
    ):
        stages.append(
            {
                **identity,
                **controls,
                **(lease if "include_scheduler" not in fields else {}),
                **{key: scope[key] for key in fields if scope.get(key) is not None},
            }
        )
    if arguments.get("input_bundle_arguments"):
        prepare["input_bundle_arguments"] = {
            **dict(scope.get("input_bundle_arguments") or {}),
            **arguments["input_bundle_arguments"],
        }
    if arguments.get("engine") == "gaussian" and arguments.get("task_family") == "thermochemistry":
        analysis = stages[-1]
        options = deepcopy(analysis.get("analyze_arguments", {}))
        if isinstance(options, dict):
            checks = options.get("checks", [])
            if isinstance(checks, list) and "thermochemistry" not in checks:
                options["checks"] = [*checks, "thermochemistry"]
                analysis["analyze_arguments"] = options
    # Each stage owns nested resources/options; no branch or request shares them.
    return tuple(deepcopy(stage) for stage in (prepare, *stages))
