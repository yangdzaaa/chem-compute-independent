"""VASP queue strategy, canonical directory checks and scheduler selection."""

from __future__ import annotations

import importlib.util
import json
import re
from datetime import UTC, datetime
from heapq import nsmallest
from pathlib import Path

from chem_compute_core.slurm_queue import (
    SLURM_TERMINAL_STATES,
    idle_cpu_upper_bound,
    workdir_conflict_reason,
)
from chem_compute_ops.remote_observation import complete_remote_receipt
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.input_validation import positive_int as positive_int
from chem_compute_vasp.input_validation import (
    vasp_submit_resource_policy as vasp_submit_resource_policy,
)
from chem_compute_vasp.text_output import parse_poscar_summary
from chem_mcp_shared import (
    JsonDict,
    normalize_remote_target,
    optional_string,
    quote_linux,
    quote_linux_args,
    run_remote_process,
)

from servers.slurm_node_memory import MEMORY_EXCEEDED, NodeMemory, node_memory_request


def _invalid_cost_inputs(arguments: JsonDict) -> list[str]:
    issues = []
    atoms = arguments.get("atom_count")
    if atoms is not None and (type(atoms) is not int or atoms <= 0):
        issues.append("invalid_atom_count")
    meshes = [
        arguments[key] for key in ("kpoints", "kpoints_mesh", "kpoint_mesh")
        if arguments.get(key) is not None
    ]
    if any(
        not isinstance(mesh, (list, tuple)) or len(mesh) != 3
        or any(type(n) is not int or n <= 0 for n in mesh)
        for mesh in meshes
    ):
        issues.append("invalid_kpoints_mesh")
    elif len({tuple(mesh) for mesh in meshes}) > 1:
        issues.append("conflicting_kpoints_mesh")
    return issues


def vasp_cost_queue_strategy(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_compute_audit import parse_vasp_audit_kpoints, parse_vasp_audit_poscar
    from servers.vasp_recovery import explicit_kpoints_mesh, normalize_vasp_resource_hints
    from servers.vasp_remote_audit import incomplete_snapshot, snapshot_gap
    from servers.vasp_values import is_remote_backend, path_display

    remote_backend = is_remote_backend(arguments.get("backend"))
    raw_workdir = str(arguments["workdir"])
    if issues := _invalid_cost_inputs(arguments):
        return {
            "status": "BLOCK", "workdir": raw_workdir, "blockers": issues,
            "cost_score": None, "can_promote_to_success": False,
        }
    explicit_mesh = explicit_kpoints_mesh(arguments)
    needed = tuple(
        name for name, value in (("POSCAR", arguments.get("atom_count")), ("KPOINTS", explicit_mesh))
        if value is None
    )
    target = normalize_remote_target(optional_string(arguments.get("target"))) if remote_backend else None
    if target is not None and needed:
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=raw_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
            prefix="chem_compute_vasp_cost_",
            remote_root=optional_string(arguments.get("remote_root")),
            selected_files=needed,
        )
        observed = {row.get("name") for row in snapshot.get("files", [])}
        if incomplete_snapshot(snapshot) or not snapshot.get("local_workdir") or not observed.issuperset(needed):
            return {**snapshot_gap(snapshot, raw_workdir, target), "cost_score": None,
                    "can_promote_to_success": False}
        local_arguments = dict(arguments)
        local_arguments["backend"] = "local"
        local_arguments["workdir"] = str(snapshot["local_workdir"])
        result = vasp_cost_queue_strategy(local_arguments)
        result["backend"] = "remote"
        result["target"] = target
        result["workdir"] = raw_workdir
        result["source_workdir"] = raw_workdir
        result["snapshot_workdir"] = str(snapshot["local_workdir"])
        result["remote"] = {
            "status": snapshot["status"],
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        return result
    workdir = Path(raw_workdir).resolve() if not remote_backend else None
    family = normalize_task_family(str(arguments.get("task_family") or "static"))
    parsed_poscar = parse_vasp_audit_poscar(workdir / "POSCAR") if workdir and "POSCAR" in needed else {}
    parsed_kpoints = parse_vasp_audit_kpoints(workdir / "KPOINTS") if workdir and "KPOINTS" in needed else {}
    missing_inputs = []
    if arguments.get("atom_count") is None and not parsed_poscar.get("atom_count"):
        missing_inputs.append("POSCAR")
    if explicit_mesh is None and not parsed_kpoints.get("mesh"):
        missing_inputs.append("KPOINTS")
    atom_count = int(arguments.get("atom_count") or parsed_poscar.get("atom_count") or 0)
    mesh = [int(value) for value in explicit_mesh or parsed_kpoints.get("mesh") or []]
    if missing_inputs:
        unparseable = [
            name for name, parsed in (("POSCAR", parsed_poscar), ("KPOINTS", parsed_kpoints))
            if name in missing_inputs and parsed.get("exists")
        ]
        return {
            "status": "REVIEW",
            "workdir": path_display(raw_workdir, workdir),
            "backend": "remote" if remote_backend else "local",
            "task_family": family,
            "atom_count": atom_count,
            "kpoints_mesh": mesh,
            "kpoint_count": 0,
            "missing_inputs": [name for name in missing_inputs if name not in unparseable],
            "unparseable_inputs": unparseable,
            "family_multiplier": None,
            "resource_assumption": {},
            "cost_score": None,
            "queue_strategy": {
                "priority_class": "unknown",
                "recommendation": "provide POSCAR atom count and KPOINTS mesh before queue strategy is treated as actionable",
                "requires_manual_budget_review": True,
            },
            "can_promote_to_success": False,
        }
    kpoint_count = max(1, mesh[0] * mesh[1] * mesh[2]) if len(mesh) >= 3 else 1
    resources = normalize_vasp_resource_hints(arguments)
    family_multiplier = {
        "static": 1.0,
        "relax": 1.8,
        "slab": 2.2,
        "adsorption": 2.5,
        "dos_band": 1.6,
        "charge_post": 0.4,
        "soc_magnetism": 3.0,
        "hybrid": 8.0,
        "neb": 5.0,
        "phonon": 4.0,
        "aimd": 6.0,
        "defect": 2.8,
        "elastic_eos": 3.5,
        "restart": 1.2,
    }.get(family, 1.5)
    node_count = positive_int(resources.get("nodes"), default=1)
    ntasks = positive_int(resources.get("ntasks") or resources.get("cores"), default=0)
    per_node = positive_int(resources.get("cores_per_node_assumption"), default=32)
    task_units = max(1, atom_count) * max(1, kpoint_count) * family_multiplier
    parallel_units = ntasks or node_count * per_node
    cost_score = round(task_units / parallel_units, 3)
    if family in {"hybrid", "neb", "aimd", "phonon"} or cost_score >= 25:
        priority = "very_expensive"
        queue_hint = "use idle/long queue with explicit walltime and restart plan"
    elif cost_score >= 8 or family in {"adsorption", "slab", "elastic_eos", "soc_magnetism"}:
        priority = "expensive"
        queue_hint = "prefer normal queue after input and dependency audit pass"
    else:
        priority = "standard"
        queue_hint = "short or normal queue is appropriate after audit pass"
    return {
        "status": "ok",
        **({"target": target, "source_workdir": raw_workdir, "remote": {"status": "not_requested", "files": []}}
           if remote_backend else {}),
        "workdir": path_display(raw_workdir, workdir),
        "backend": "remote" if remote_backend else "local",
        "task_family": family,
        "atom_count": atom_count,
        "kpoints_mesh": mesh,
        "kpoint_count": kpoint_count,
        "missing_inputs": [],
        "family_multiplier": family_multiplier,
        "resource_assumption": {
            "nodes": node_count,
            "ntasks": ntasks or None,
            "cores_per_node_assumption": per_node if resources.get("cores_per_node_assumption") is not None
            or not ntasks else None,
        },
        "cost_score": cost_score,
        "queue_strategy": {
            "priority_class": priority,
            "recommendation": queue_hint,
            "requires_manual_budget_review": priority == "very_expensive",
        },
        "can_promote_to_success": False,
    }


def vasp_canonical_directory_check(arguments: JsonDict) -> JsonDict:
    from servers.vasp_compute_audit import (
        add_audit_finding,
        canonical_task_name,
        find_duplicate_logical_task_dirs,
        highest_audit_risk,
        read_vasp_metadata,
        resolve_naming_policy,
    )
    from servers.vasp_values import (
        is_remote_backend,
        join_path,
        path_display,
        path_name,
        path_parent,
    )

    remote_backend = is_remote_backend(arguments.get("backend"))
    raw_workdir = str(arguments["workdir"])
    workdir = Path(raw_workdir).resolve() if not remote_backend else None
    metadata = {} if remote_backend else read_vasp_metadata(workdir, arguments.get("metadata_path"))
    family = normalize_task_family(
        str(arguments.get("task_family") or metadata.get("task_family") or "")
    )
    logical_task_id = (
        optional_string(arguments.get("logical_task_id"))
        or optional_string(metadata.get("logical_task_id"))
        or optional_string(metadata.get("task_id"))
        or path_name(raw_workdir)
    )
    naming_policy = resolve_naming_policy(arguments, metadata, path_name(raw_workdir))
    canonical_name = canonical_task_name(str(logical_task_id), naming_policy)
    canonical_workdir = join_path(path_parent(raw_workdir), canonical_name)
    campaign_root_raw = str(arguments.get("campaign_root") or path_parent(raw_workdir))
    campaign_root = Path(campaign_root_raw).resolve() if not remote_backend else None
    duplicate_dirs = (
        []
        if remote_backend
        else find_duplicate_logical_task_dirs(
            campaign_root=campaign_root,
            workdir=workdir,
            logical_task_id=str(logical_task_id),
            canonical_name=canonical_name,
            naming_policy=naming_policy,
        )
    )
    findings: list[JsonDict] = []
    derived_static_layout = (
        family == "static"
        and path_name(raw_workdir).lower() == "static"
        and canonical_name.endswith("-static")
    )
    is_canonical = path_name(raw_workdir) == canonical_name or derived_static_layout
    if derived_static_layout:
        canonical_workdir = raw_workdir
    if not is_canonical:
        add_audit_finding(
            findings,
            "canonical_directory",
            "canonical.noncanonical_directory_name",
            "REVIEW",
            path_display(raw_workdir, workdir),
            path_name(raw_workdir),
            canonical_name,
            "Directory name does not match the logical task canonical slug.",
        )
    if duplicate_dirs:
        add_audit_finding(
            findings,
            "canonical_directory",
            "canonical.duplicate_logical_task_dirs",
            "BLOCK",
            path_display(campaign_root_raw, campaign_root),
            duplicate_dirs,
            "one logical task maps to one canonical directory",
            "Multiple branches can split artifacts, status, and provenance.",
        )
    status = highest_audit_risk([finding["risk"] for finding in findings])
    return {
        "status": status,
        "workdir": path_display(raw_workdir, workdir),
        "backend": "remote" if remote_backend else "local",
        "campaign_root": path_display(campaign_root_raw, campaign_root),
        "logical_task_id": str(logical_task_id),
        "naming_policy": naming_policy,
        "canonical_name": canonical_name,
        "canonical_workdir": str(canonical_workdir.resolve())
        if isinstance(canonical_workdir, Path)
        else canonical_workdir,
        "is_canonical": is_canonical,
        "canonical_layout": "derived_static_subdir" if derived_static_layout else "task_slug",
        "duplicate_dirs": duplicate_dirs,
        "findings": findings,
        "can_promote_to_success": False,
    }


def resource_shape_blockers(resources: JsonDict, *, explicit: bool) -> list[str]:
    """Preflight may recommend omitted resources, never reinterpret an invalid request."""
    blockers = []
    whole = resources.get("whole_node") is True
    if any(resources.get(field) for field in ("node", "nodelist", "req_node_list")):
        blockers.append("vasp_node_binding_requires_reviewed_script")
    excluded = resources.get("exclude_nodes", [])
    if not isinstance(excluded, list) or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name)
        for name in excluded
    ):
        blockers.append("exclude_nodes_invalid")
    for key in ("whole_node", "exclusive"):
        if key in resources and type(resources[key]) is not bool:
            blockers.append(f"{key}_must_be_boolean")
    if whole:
        if resources.get("exclusive") is False:
            blockers.append("whole_node_requires_exclusive")
        if "ntasks" in resources:
            blockers.append("whole_node_uses_max_ntasks_instead_of_ntasks")
        if resources.get("nodes", 1) != 1:
            blockers.append("whole_node_requires_single_node")
    for key in ("nodes", "max_ntasks" if whole else "ntasks"):
        if (explicit or key in resources or key == "max_ntasks") and (
            type(resources.get(key)) is not int or resources[key] < 1
        ):
            blockers.append(f"explicit_{key}_required")
    threads = resources.get("cpus_per_task", 1)
    if type(threads) is not int or threads < 1 or (whole and threads != 1):
        blockers.append("cpus_per_task_invalid")
    if not blockers and "ntasks" in resources and resources["ntasks"] < resources.get("nodes", 1):
        blockers.append("ntasks_must_cover_requested_nodes")
    if (explicit or "partition" in resources) and not re.fullmatch(
        r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:,[A-Za-z0-9_][A-Za-z0-9_.-]*)*", str(resources.get("partition") or "")
    ):
        blockers.append("partition_invalid")
    return blockers


def vasp_node_memory(resources: JsonDict, cpus: int, *, jobsub: bool = False) -> NodeMemory:
    memory = node_memory_request(resources)
    # Only fixed single-host requests can be converted to a whole --mem
    # amount for both the script and its authorization budget.
    if memory.per_cpu and (resources.get("whole_node") or resources.get("nodes", 1) != 1 or jobsub):
        raise ValueError("explicit_node_memory_required")
    amount = memory.total(cpus)
    if amount is not None and not amount.is_integer():
        raise ValueError("memory_must_be_positive_whole_megabytes")
    return NodeMemory(amount, False)


def required_node_cpus(tasks: int, nodes: int, cpus_per_task: object) -> int:
    """Each rank and all its CPUs have to fit on one host."""
    return ((tasks + nodes - 1) // nodes) * positive_int(cpus_per_task, default=1)


def node_cpu_capacity(row: JsonDict) -> int:
    """Keep advertised CPUs as an upper bound when effective capacity is unknown."""
    cpus = positive_int(row.get("cpus"), default=0)
    effective = row.get("effective_cpus")
    return min(cpus, effective) if type(effective) is int and effective >= 0 else cpus


def node_cpu_availability(row: JsonDict, required: int, exclusive: bool) -> str:
    """CPU fit at observation time only. A fit is not a scheduler start promise."""
    idle = row.get("schedulable_idle_cpus")
    capacity = node_cpu_capacity(row)
    nominal = positive_int(row.get("cpus"), default=0)
    ceiling = idle_cpu_upper_bound(row.get("cpu_state"), nominal, capacity)
    if required and ceiling is not None and ceiling < (capacity if exclusive else required):
        return "queue_required"
    if (type(idle) is not int or not 0 <= idle <= capacity or not required
            or (ceiling is not None and idle > ceiling)):
        return "unknown"
    if idle < required or (exclusive and (
        str(row.get("state") or "").lower() != "idle" or idle < capacity
    )):
        return "queue_required"
    return "fits_idle_cpus"


CPU_AVAILABILITY_RANK = {"fits_idle_cpus": 0, "unknown": 1, "queue_required": 2}


def recommend_hosts(
    groups: list[set[str]], count: int, availability: dict[str, str], memory: dict[str, JsonDict],
) -> list[str]:
    """Rank the least available member first across feasible MPI allocations."""
    def quality(name: str) -> tuple[int, bool]:
        return CPU_AVAILABILITY_RANK[availability[name]], memory[name]["memory_capacity"] == "unknown"

    return min(
        (nsmallest(count, group, key=lambda name: (quality(name), name)) for group in groups if len(group) >= count),
        key=lambda names: ([quality(name) for name in reversed(names)], names),
        default=[],
    )


def partition_denied(row: JsonDict, eligible: list[str] | None, requested: set[str]) -> bool:
    """An unpinned script cannot apply a host exclusion to just one partition."""
    if eligible is None or not eligible:
        return eligible == []
    raw = row.get("partitions")
    if not raw or raw == eligible:
        return False
    return any(p in requested and p not in eligible for p in raw)


def mpi_partition_hosts(rows: list[JsonDict], requested: set[str], count: int) -> dict[str, set[str]]:
    """Slurm may choose a partition, but cannot pool disjoint candidate partitions."""
    from servers.remote_cluster import node_partitions

    hosts: dict[str, set[str]] = {}
    for row in rows:
        for partition in node_partitions(row) or []:
            if not requested or partition in requested:
                hosts.setdefault(partition, set()).add(str(row["node"]))
    return {partition: names for partition, names in hosts.items() if len(names) >= count}


def select_vasp_submit_node(
    arguments: JsonDict, *, backend: str, target: str | None, family: str,
    scheduler_snapshot: tuple[list[JsonDict], list[JsonDict], JsonDict] | None = None,
) -> JsonDict:
    resource_policy = vasp_submit_resource_policy(family)
    resources = dict(arguments.get("resources") or {})
    blockers = resource_shape_blockers(resources, explicit=False)
    if blockers:
        return {"status": "blocked", "blockers": blockers, "resource_policy": resource_policy}
    whole = resources.get("whole_node") is True
    requested_cpus = positive_int(resources.get("ntasks") or resources.get("cores"), default=0)
    requested_nodes = positive_int(resources.get("nodes"), default=1)
    required_cpus_per_node = required_node_cpus(requested_cpus, requested_nodes, resources.get("cpus_per_task"))
    resource_policy["recommended_min_cpus"] = resource_policy["min_cpus"]
    resource_policy["requested_cpus"] = requested_cpus * positive_int(resources.get("cpus_per_task"), default=1) or None
    resource_policy["requested_nodes"] = requested_nodes
    resource_policy["hard_min_cpus_per_node"] = required_cpus_per_node or None
    resource_policy["hard_partition"] = optional_string(resources.get("partition"))
    try:
        memory = vasp_node_memory(resources, required_cpus_per_node)
        resource_policy["requested_memory_mib_per_node"] = memory.total(required_cpus_per_node)
    except ValueError as exc:
        return {"status": "blocked", "blockers": [str(exc)], "resource_policy": resource_policy}
    authorized_nodes = [str(node) for node in arguments.get("authorized_nodes") or [] if str(node)]
    if not authorized_nodes:
        return {
            "status": "blocked",
            "blockers": ["authorized_nodes_required"],
            "reason": "submission requires an explicit authorized node whitelist",
            "resource_policy": resource_policy,
        }
    node_rows, queue_rows, execution = scheduler_snapshot or collect_vasp_scheduler_snapshot(arguments, backend, target)
    if "node_status" in execution and not complete_remote_receipt(
        execution.get("node_status") or {}, allow_fixture=True, require_exit_code=False
    ):
        return {"status": "blocked", "blockers": ["scheduler_observation_failed"], "execution": execution}
    authorized = {node for node in authorized_nodes}
    missing = authorized.difference(row.get("node") for row in node_rows)
    if missing:
        return {
            "status": "blocked", "blockers": ["authorized_nodes_missing_from_scheduler_snapshot"],
            "missing_authorized_nodes": sorted(missing), "authorized_nodes": authorized_nodes,
            "resource_policy": resource_policy, "execution": execution,
        }
    excluded = set(resources.get("exclude_nodes") or [])
    from servers.remote_cluster import active_jobs_by_node, node_partitions, submission_node_rows

    active_by_node = active_jobs_by_node(queue_rows, authorized)
    requested = (arguments.get("resources") or {}).get("partition")
    partitions = set(str(requested).split(",") if requested else arguments.get("partition_candidates") or [])
    candidates = []
    rejected_memory = {}
    rejected_partitions = {}
    for row in submission_node_rows(node_rows):
        node = str(row.get("node") or "")
        if node not in authorized or node in excluded:
            continue
        state = str(row.get("state") or "").lower()
        if state not in {"idle", "mixed", "mix"}:
            continue
        cpus = positive_int(row.get("cpus"), default=0)
        capacity = node_cpu_capacity(row)
        if not capacity or capacity < required_cpus_per_node or (whole and cpus > resources["max_ntasks"]):
            continue
        availability = node_cpu_availability(
            row, capacity if whole else required_cpus_per_node, whole or bool(resources.get("exclusive"))
        )
        row_partitions = node_partitions(row)
        if row_partitions is None:
            # Legacy CPU heuristics cannot establish co-membership for MPI.
            if requested_nodes > 1 or not select_vasp_partition(arguments, row, family):
                rejected_partitions[node] = "partition_unknown"
                continue
        elif not row_partitions:
            rejected_partitions[node] = "no_eligible_partitions"
            continue
        elif partitions and partitions.isdisjoint(row_partitions):
            rejected_partitions[node] = "partition_mismatch"
            continue
        elif requested and partition_denied(row, row_partitions, partitions):
            rejected_partitions[node] = "partition_scope_conflict"
            continue
        check = memory.check(row, required_cpus_per_node)
        if check["memory_capacity"] == "insufficient":
            rejected_memory[node] = check
            continue
        state_score = 0 if "idle" in state else 1 if "mix" in state else 2
        queue_penalty = active_by_node.get(node, 0)
        cpu_shortfall = max(0, int(resource_policy["recommended_min_cpus"]) - capacity)
        if resource_policy["prefer_high_cpu"]:
            cpu_score = -capacity * 2
        else:
            cpu_score = max(0, capacity - int(resource_policy["min_cpus"]))
        candidates.append(
            {
                "node": node,
                "state": state,
                "cpus": cpus,
                "cpu_state": row.get("cpu_state"),
                "effective_cpus": row.get("effective_cpus"),
                "schedulable_idle_cpus": row.get("schedulable_idle_cpus"),
                "cpu_availability": availability,
                **check,
                "score": state_score * 10000
                + queue_penalty * 1000
                + cpu_shortfall * 500
                + cpu_score,
                "active_jobs": queue_penalty,
                "cpu_shortfall": cpu_shortfall,
                "eligible_partitions": sorted(row_partitions or []),
                "partition_evidence": "unknown" if row_partitions is None else "observed",
            }
        )
    if requested_nodes > 1:
        viable = mpi_partition_hosts(candidates, partitions, requested_nodes)
        for row in candidates:
            row["eligible_partitions"] = [p for p in row["eligible_partitions"] if p in viable]
            if not row["eligible_partitions"]:
                rejected_partitions[row["node"]] = "no_common_partition"
        candidates = [row for row in candidates if row["eligible_partitions"]]
    if len({item["node"] for item in candidates}) < requested_nodes:
        return {
            "status": "blocked",
            "memory_rejections": rejected_memory,
            "partition_rejections": rejected_partitions,
            "blockers": [
                *([MEMORY_EXCEEDED] if rejected_memory else []),
                *(["no_partition_satisfies_explicit_resources"] if rejected_partitions else []),
                "no_authorized_node_satisfies_explicit_resources"
                if requested_cpus or optional_string(resources.get("partition"))
                else "no_authorized_idle_or_mixed_node"
            ],
            "authorized_nodes": authorized_nodes,
            "nodes": node_rows,
            "queue": queue_rows,
            "execution": execution,
            "resource_policy": resource_policy,
        }
    if requested_nodes > 1:
        by_name = {row["node"]: row for row in candidates}
        recommended = recommend_hosts(
            list(viable.values()), requested_nodes,
            {name: row["cpu_availability"] for name, row in by_name.items()}, by_name,
        )
        selected = dict(by_name[recommended[0]], eligible_partitions=[
            p for p, hosts in viable.items() if hosts.issuperset(recommended)
        ])
        allocation = [by_name[name] for name in recommended]
    else:
        selected = min(candidates, key=lambda row: (
            row["partition_evidence"] == "unknown",
            CPU_AVAILABILITY_RANK[row["cpu_availability"]], row["memory_capacity"] == "unknown",
            row["score"], str(row["node"]),
        ))
        recommended = [selected["node"]]
        allocation = [selected]
    partition = select_vasp_partition(arguments, selected, family)
    if not partition:
        return {
            "status": "blocked",
            "blockers": ["no_partition_satisfies_explicit_resources"],
            "authorized_nodes": authorized_nodes,
            "candidates": candidates,
            "resource_policy": resource_policy,
            "execution": execution,
        }
    return {
        "status": "ok",
        "node": selected["node"],
        "partition": partition,
        "recommended_nodes": recommended,
        "allocation_cpu_availability": max(
            (member["cpu_availability"] for member in allocation), key=CPU_AVAILABILITY_RANK.__getitem__
        ),
        "allocation_memory_capacity": (
            "unknown" if any(member["memory_capacity"] == "unknown" for member in allocation)
            else selected["memory_capacity"]
        ),
        "partition_evidence": selected["partition_evidence"],
        "partition_rejections": rejected_partitions,
        "cpus": selected["cpus"],
        "effective_cpus": selected["effective_cpus"],
        "schedulable_idle_cpus": selected["schedulable_idle_cpus"],
        "cpu_availability": selected["cpu_availability"],
        **memory.check(selected, required_cpus_per_node),
        "memory_rejections": rejected_memory,
        "authorized_nodes": authorized_nodes,
        "candidates": candidates,
        "resource_policy": resource_policy,
        "reason": (
            f"selected {selected['node']} because it is {selected['state']} within the "
            f"authorized whitelist with {selected['cpus']} advertised CPUs, "
            f"CPU availability {selected['cpu_availability']} and "
            f"{selected['active_jobs']} active jobs in the snapshot. "
            f"{family} policy priority is {resource_policy['priority_class']}"
        ),
        "execution": execution,
    }


def collect_vasp_scheduler_snapshot(
    arguments: JsonDict, backend: str, target: str | None
) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    from servers.vasp_values import is_remote_backend

    remote_cluster = importlib.import_module("servers.remote_cluster")
    if arguments.get("fixture_sinfo_stdout") is not None:
        return remote_cluster.submission_scheduler_fixture(arguments)
    if not is_remote_backend(backend):
        return [], [], {"status": "missing_fixture"}
    node_payload = remote_cluster.remote_node_status({"target": target})
    queue_payload = remote_cluster.remote_slurm_queue({"target": target})
    observation = dict(node_payload.get("execution") or {})
    if not remote_cluster.submission_node_snapshot_complete(node_payload):
        observation["failure_class"] = observation.get("failure_class") or "node_snapshot_incomplete"
    return (
        list(node_payload.get("nodes") or []),
        list(queue_payload.get("jobs") or []),
        {"node_status": observation, "queue": queue_payload.get("execution"),
         "queue_complete": queue_payload.get("status") in {"ok", "no_jobs"}
         and queue_payload.get("completeness") == "complete"},
    )


def vasp_active_submit_conflict(
    arguments: JsonDict,
    *,
    backend: str,
    target: str | None,
    workdir: str,
    logical_task_id: str,
    scheduler_snapshot: tuple[list[JsonDict], list[JsonDict], JsonDict] | None = None,
) -> JsonDict:
    from mcp_operation_values import execution_status_ok

    _nodes, jobs, execution = (
        scheduler_snapshot
        if scheduler_snapshot is not None
        else collect_vasp_scheduler_snapshot(arguments, backend, target)
    )
    if execution.get("status") == "missing_fixture":
        return {"status": "PASS", "blockers": [], "jobs": [], "execution": execution}
    conflicts = []
    for job in jobs:
        if target and job.get("target") and job["target"] != target:
            continue
        state = str(job.get("state") or "").upper()
        if state in SLURM_TERMINAL_STATES:
            continue
        reason = workdir_conflict_reason(workdir, str(job.get("workdir") or ""))
        job_name = str(job.get("name") or "")
        same_logical_id = bool(logical_task_id and job_name == logical_task_id)
        if reason or same_logical_id:
            conflict = dict(job)
            conflict["match_reason"] = reason or "same_logical_task_id"
            conflicts.append(conflict)
    blockers = []
    if not execution_status_ok(execution):
        blockers.append("queue_snapshot_unavailable")
    if any(job.get("match_reason") == "workdir_ambiguous" for job in conflicts):
        blockers.append("scheduler_workdir_ambiguous")
    if any(job.get("match_reason") == "same_workdir" for job in conflicts):
        blockers.append("existing_active_job_same_workdir")
    if any(job.get("match_reason") == "same_logical_task_id" for job in conflicts):
        blockers.append("existing_active_job_same_logical_task_id")
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "workdir": workdir,
        "logical_task_id": logical_task_id,
        "jobs": conflicts,
        "blockers": blockers,
        "execution": execution,
    }


def select_vasp_partition(arguments: JsonDict, selected: JsonDict, family: str) -> str:
    from servers.remote_cluster import node_partitions

    resources = dict(arguments.get("resources") or {})
    eligible = node_partitions(selected)
    if eligible == []:
        return ""
    if eligible:
        if resources.get("partition"):
            return ",".join(p for p in str(resources["partition"]).split(",") if p in eligible)
        candidates = arguments.get("partition_candidates")
        choices = candidates or vasp_submit_resource_policy(family)["partition_preferences"]
        return next((p for p in choices if p in eligible), "" if candidates else eligible[0])
    if resources.get("partition"):
        partition = str(resources["partition"])
        cpus = positive_int(selected.get("cpus"), default=0)
        return ",".join(p for p in partition.split(",") if partition_matches_node_cpus(p, cpus))
    candidates = [str(partition) for partition in arguments.get("partition_candidates") or []]
    if candidates:
        cpus = positive_int(selected.get("cpus"), default=0)
        for partition in candidates:
            if partition_matches_node_cpus(partition, cpus):
                return partition
        return ""
    policy = vasp_submit_resource_policy(family)
    for partition in policy["partition_preferences"]:
        if partition_matches_node_cpus(partition, positive_int(selected.get("cpus"), default=0)):
            return partition
    cpus = positive_int(selected.get("cpus"), default=0)
    if cpus >= 64:
        return "64cores"
    if cpus >= 52:
        return "52cores"
    return "compute"


def partition_matches_node_cpus(partition: str, cpus: int) -> bool:
    match = re.fullmatch(r"([1-9][0-9]{0,8})cores[0-9]*", partition, flags=re.I)
    if not match:
        return partition.lower() == "compute"
    return cpus >= int(match.group(1))


def build_vasp_sbatch_command(
    *,
    workdir: str,
    script_path: str,
    node: str,
    partition: str,
    runtime: JsonDict,
    job_name: str,
) -> str:
    return quote_linux_args(
        [
            "sbatch",
            f"--chdir={workdir}",
            f"--nodelist={node}",
            "-p",
            partition,
            "-N",
            str(runtime["nodes"]),
            "-n",
            str(runtime["ntasks"]),
            "-J",
            job_name,
            script_path,
        ]
    )


def build_vasp_submit_provenance(
    arguments: JsonDict,
    *,
    logical_task_id: str,
    family: str,
    preflight: JsonDict,
    runtime: JsonDict,
    node: str,
    partition: str,
    submitted_at: str,
    job_id: str | None,
) -> JsonDict:
    parent_workdir = optional_string(arguments.get("parent_workdir"))
    decision_source = dict(preflight["decision_source"])
    structure_preflight = dict(preflight["structure_preflight"])
    structure_package = dict(preflight["structure_package"])
    input_bundle = dict(preflight["input_bundle"])
    parameter_reason_coverage = dict(preflight["parameter_reason_coverage"])
    submit_chain_consistency = dict(preflight["submit_chain_consistency"])
    return {
        "stage_id": optional_string(arguments.get("stage_id")) or family,
        "logical_task_id": logical_task_id,
        "parent_stage": "relax" if family == "static" and parent_workdir else None,
        "input_source": parent_workdir or optional_string(arguments.get("input_source")),
        "structure_preflight": structure_preflight,
        "structure_package": structure_package,
        "input_bundle": input_bundle,
        "decision_source": decision_source,
        "parameter_reason_coverage": parameter_reason_coverage,
        "submit_chain_consistency": submit_chain_consistency,
        "node": node,
        "partition": partition,
        "job_id": job_id,
        "runtime": runtime,
        "submitted_at": submitted_at,
        "completed_at": None,
        "can_promote_to_success": False,
    }


def write_remote_vasp_provenance(
    arguments: JsonDict,
    *,
    target: str | None,
    workdir: str,
    provenance_name: str,
    provenance: JsonDict,
) -> JsonDict:
    from servers.vasp_values import join_path

    remote_provenance = join_path(workdir, provenance_name)
    command = "\n".join(
        [
            "set -euo pipefail",
            f"cd {quote_linux(workdir)}",
            f"cat > {quote_linux(remote_provenance)} <<'EOF'",
            json.dumps(provenance, indent=2),
            "EOF",
        ]
    )
    return run_remote_process(
        target=target,
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        tool_id="remote-vasp-provenance-write",
        side_effect_level="P4_remote_write",
    )


def vasp_submit_boundary(payload: JsonDict, *, status: str) -> JsonDict:
    return {
        "status": status,
        "scheduler_completed": False if status == "submitted" else None,
        "vasp_normal_termination": None,
        "scientific_gate_status": "unknown",
        "publication_ready": False,
        "can_promote_to_success": False,
        "side_effect_level": "P5_remote_scheduler_write",
        **payload,
    }


def vasp_job_name(logical_task_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", logical_task_id).strip("_.-")
    return (name or "vasp")[:120]


def parse_sbatch_job_id(stdout: str) -> str | None:
    match = re.search(r"(?:Submitted\s+batch\s+job\s+|^|\s)(\d{2,})", stdout)
    return match.group(1) if match else None


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def poscar_symbols(path: Path) -> list[str]:
    summary = parse_poscar_summary(path)
    return [str(symbol) for symbol in (summary or {}).get("symbols", [])]
