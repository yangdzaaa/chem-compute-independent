"""Read a saved sweep projection for the project's plot and table writers."""

import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Literal, Protocol


class _ReadOnlySnapshot(Protocol):
    def page(
        self, token: str, page: dict[str, Any], detail_ids: list[str],
    ) -> dict[str, Any]: ...


class _OpenSnapshot(Protocol):
    def __call__(self, task: dict[str, Any], *, index_only: bool) -> _ReadOnlySnapshot: ...


def recorded_inspection(
    task: dict[str, Any], project: Path, projection: Literal["kinetic_sweep", "kinetic_channel"], *, table: bool = False,
) -> dict[str, Any]:
    """Use the same read-only projection as bridge_batch, never the replay entry."""
    from .bridge_snapshot import Snapshot

    if project.resolve() != Path(os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or Path.cwd()).resolve():
        raise ValueError(f"{projection}_project_mismatch")
    page = task.get("snapshot_page")
    if (
        task.get("task_family") != "bridge_batch"
        or task.get("changes_only") is not True
        or not task.get("since_token")
        or task.keys() - {
            "task_family", "changes_only", "project_id", "source_ref", "batch_ref", "system_ref",
            "since_token", "snapshot_page",
        }
        or not isinstance(page, dict) or set(page) != {"inspect"}
        or not isinstance(inspect := page["inspect"], dict)
        or set(inspect) != {"task_id", projection}
        or not isinstance(inspect[projection], dict)
    ):
        raise ValueError(f"expected_recorded_{projection}_inspection")
    request = page
    if projection == "kinetic_sweep":
        if inspect[projection].get("candidate_pages"):
            raise ValueError("choose_one_candidate_for_sweep_artifact")
        options = dict(inspect[projection], include_plot=not table, include_table=table)
        request = {"inspect": dict(inspect, kinetic_sweep=options)}
    open_snapshot: _OpenSnapshot = Snapshot
    return open_snapshot(task, index_only=True).page(task["since_token"], request, [])


def sweep_artifact(
    task: dict[str, Any], project: Path, *, table: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    reply = recorded_inspection(task, project, "kinetic_sweep", table=table)
    report = reply.get("kinetic_sweep")
    if not report or not report["usable_conditions"]:
        raise ValueError("no_recorded_kinetic_sweep_points_for_selection")
    receipt = {
        key: report[key] for key in (
            "status", "grid_sha256", "usable_conditions", "total_conditions", "missing_ranges",
            "failed_indices", "conflict_indices", "barrier_contrast", "excluded_pages", "omitted_reasons",
            "comparison", "neb_trace",
        ) if key in report
    }
    for key in ("local_order", "local_activation_ev"):
        if response := report.get(key):
            receipt[key] = {k: v for k, v in response.items() if k != "points"}
            receipt[key]["indices"] = [point["index"] for point in response["points"]]
    if "barrier_hypothesis" in report["condition_context"]:
        receipt["barrier_hypothesis"] = report["condition_context"]["barrier_hypothesis"]
    receipt.update(snapshot_token=reply["snapshot_token"], solver_invocations=reply["solver_invocations"])
    if "kinetic_evidence" in reply:
        receipt["kinetic_evidence"] = reply["kinetic_evidence"]
    return report, receipt


def _cell(value: Any) -> Any:
    # Keep numbers numeric. Encode nested metadata and formula-like free text
    # as JSON literals rather than executable spreadsheet expressions.
    if isinstance(value, (list, dict)) or (
        isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return value


def sweep_csv(report: dict[str, Any], token: str) -> str:
    """Retain original grid indices and failed rows; never fill holes with zeros."""
    fields = [
        "index", "status", "reason", "temperature_k", "potential_v", "potential_scale", "ph",
        "native_potential_v", "native_potential_scale", "reservoir", "value", "steady_window",
    ]
    shared = {k: report[k] for k in (
        "species", "metric", "value_unit", "basis", "products", "electron_equivalents", "denominator_unit",
    ) if k in report}
    if any(row.get("temperature_evidence") is not None for row in report["table"]):
        fields.append("temperature_evidence")
    if "neb_reference" in report:
        shared["neb_sources"] = {
            name: {k: channel[k] for k in ("qualification_id", "network_forward_source_direction")}
            for name, channel in report["neb_reference"]["channels"].items()
        }
        if trace := report.get("neb_trace"):
            shared["neb_network_task_id"] = trace["network_task_id"]
            shared["neb_sources"].update(trace["channels"])
            if "reason" in trace:
                shared["neb_trace_reason"] = trace["reason"]
        if any("neb_barriers_ev" in row for row in report["table"]):
            fields.append("neb_barriers_ev")
    if report.get("axis") == "activity":
        fields.append("activity")
        shared.update(activity_species=report["activity_species"], activity_unit=report["axis_unit"])
    thermal = "local_activation_ev" in report
    key = "local_activation" if thermal else "local_order"
    value_column = "local_activation_ev" if thermal else key
    sides = ("left_ev", "right_ev") if thermal else ("left_slope", "right_slope")
    response = report.get(value_column)
    if response:
        fields.extend(["flux_resolution_per_site_s", "review_status", key + "_point", value_column, *sides])
        shared[key + "_indices"] = [point["index"] for point in response["points"]]
        shared[key + "_reason"] = response.get("reason")
        if "round_trip_potential_v" in response:
            shared["round_trip_potential_v"] = response["round_trip_potential_v"]
    references = {}
    if response and "reference_ts" in response:
        shared.update(reference_ts=response["reference_ts"], barrier_basis=response["barrier_basis"])
        if "reference_task_id" in response:
            shared["reference_task_id"] = response["reference_task_id"]
        fields.extend(["reference_forward_ev", "reference_reverse_ev", "reference_barrier"])
        references = {p["index"]: p["reference_barrier"] for p in response["points"] if "reference_barrier" in p}
    if "barrier_contrast" in report:
        fields.extend(["baseline", "variant"])
        shared.update({k: report["barrier_contrast"][k] for k in (
            "hypothesis_ref",
            "scope", "direction", "baseline_task_id", "variant_task_id", "variant_grid_sha256",
            "variant_source_sha256", "barriers_ev",
        ) if k in report["barrier_contrast"]})
    if "transition_state" in report:
        shared.update(definition=report["definition"], target=report["target"])
        fields.extend(["transition_state", "review_status", "step_ev", "net_molar_products"])
        if any("control_probe" in row for row in report["table"]):
            fields.extend(["baseline_net_per_site_s", "baseline_resolution_per_site_s",
                           "lowered_net_per_site_s", "raised_net_per_site_s", "control_probe", "perturbation_failure"])
    if "basis" in shared and "barrier_contrast" not in report:
        fields.extend([
            "leader", "lead_status", "sampled_endpoints_support", "net_per_site_s",
            "gross_formation_per_site_s", "denominator_per_site_s", "selectivity_sigma", "split",
        ])
    comparison = report.get("comparison")
    if comparison:
        shared.update({"comparison_" + key: comparison.get(key) for key in (
            "axis", "axis_unit", "from_index", "to_index", "direction", "status", "reason",
            "sampled_endpoints_support", "barrier_errors", "uncertainty_status",
        )})
        fields.extend(["comparison_endpoint", "delta_percentage_points", "sigma_percentage_points"])
    shares = {}
    if report.get("overlay_products"):
        roles = ["baseline", "variant"] if "barrier_contrast" in report else [""]
        for role in roles:
            prefix = f"{role}_" if role else ""
            for name in report["products"]:
                shares[f"{prefix}fraction:{name}"] = (role, name)
        fields.extend(shares)
    context = report["condition_context"]
    if "control_source" not in context and any("control_source" in row for row in report["table"]):
        fields.append("control_source")
    if "site_pool" in report:
        shared.update({k: context[k] for k in ("site_pool", "pool_unit", "pool_capacity", "site_weights")})
        if "barrier_contrast" not in report:
            fields.extend(["surface_amount", "pool_amount", "pool_residual", "pool_contributions"])
    shared.update({k: context[k] for k in (
        "control_source", "barrier_hypothesis", "reference_state", "potential_reference_v", "potential_reference_scale", "ph_reference",
    ) if k in context})
    shared.update(
        time_s=context["time_s"], grid_sha256=report["grid_sha256"], snapshot_token=token,
        total_conditions=report["total_conditions"], report_status=report["status"],
        source_sha256=context["source_sha256"],
    )
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow([*fields, *shared])
    for row in report["table"]:
        split = row.get("split", {})
        selected = {
            key: split.get(key, {}).get(report["species"])
            for key in ("net_per_site_s", "gross_formation_per_site_s", "selectivity_sigma")
        }
        values = {**split, **row, **selected}
        if ref := references.get(row["index"]):
            values.update(reference_forward_ev=ref.get("forward_ev"), reference_reverse_ev=ref.get("reverse_ev"),
                          reference_barrier=ref)
        if comparison:
            roles = [side for side in ("from", "to") if row["index"] == comparison[side + "_index"]]
            values["comparison_endpoint"] = ",".join(roles)
            if "to" in roles and comparison["status"] == "evaluated":
                for name in ("delta_percentage_points", "sigma_percentage_points"):
                    values[name] = comparison.get(name)
        for column, (role, name) in shares.items():
            member = (row.get(role) or {}) if role else row
            values[column] = member.get("split", {}).get("fractions", {}).get(name)
        if response and response["status"] == "ok":
            indices = shared[key + "_indices"]
            if row["index"] == indices[1]:
                values[value_column] = response["value"]
                values.update({side: response[side] for side in sides})
            if row["index"] in indices:
                values[key + "_point"] = ("low", "center", "high")[indices.index(row["index"])]
        writer.writerow([*(_cell(values.get(k)) for k in fields), *map(_cell, shared.values())])
    return buf.getvalue()
