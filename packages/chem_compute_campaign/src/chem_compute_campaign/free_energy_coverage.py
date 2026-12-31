"""Whole-cell adsorption and finite increments for explicitly selected configurations."""

import math
from collections import defaultdict
from typing import Annotated, Any, Literal

from chem_compute_core.energy_evidence import same_evidence_value
from pydantic import BaseModel, ConfigDict, Field

from .free_energy_checks import check_energy_context, formula_counts

Positive = Annotated[int, Field(gt=0)]
Row = dict[str, Any]


class CoverageSeries(BaseModel):
    """Declared site capacity and adsorbate identity, not inferred from a geometry or state label."""

    model_config = ConfigDict(extra="forbid", strict=True)
    unit_formula: str
    sites_per_cell: Positive
    sites_per_adsorbate: Positive
    site_basis_ref: str = Field(pattern=r"\S")
    adsorbate_counts: dict[str, Positive] = Field(min_length=1, max_length=24)
    plot: Literal["cell_g_ev", "average_g_ev", "incremental_g_ev"] | None = Field(
        default=None, description="Editable scatter of one Gibbs metric against occupied fraction "
        "for the explicit CHE conditions only. Save coverage_energy_table.plot.document "
        "with visualization_scientific_plot; export format=csv for source points.",
    )
    predecessors: dict[str, str] = Field(
        default_factory=dict, description="State ID to selected state at exactly one fewer adsorbate. "
        "Required for an increment if several previous configurations were selected.",
    )


def _check_series(
    cfg: CoverageSeries, rows: dict[str, Row], consumption: dict[str, tuple[int, int]], reference: str,
) -> Row:
    """Compare a single conserved cell and an unchanged per-adsorbate reservoir."""
    check_energy_context(rows.values())
    first = next(iter(rows.values()))
    support = first.get("static_sources", {}).get("support")
    if not support or not support.get("geometry_hash") or not support.get("origin") or not support.get("cell_ang"):
        raise ValueError("coverage_requires_bound_bare_cell")
    unit = formula_counts(cfg.unit_formula, "coverage_invalid_unit_formula")
    n0 = cfg.adsorbate_counts[first["state_id"]]
    for name, row in rows.items():
        n = cfg.adsorbate_counts[name]
        static = row.get("static_sources", {})
        if (
            not same_evidence_value(support, static.get("support"))
            or not same_evidence_value(support["cell_ang"], static["adsorbed"].get("cell_ang"))
            or not isinstance(row.get("sites"), dict) or not row["sites"] or type(row.get("charge")) is not int
            or any(not k.strip() or type(v) is not int or v <= 0 for k, v in row["sites"].items())
            or row.get("converged") is not True or type(row.get("imaginary_modes")) is not int
            or row["imaginary_modes"] != 0
            or any(row.get(k) != first.get(k) for k in ("sites", "charge", "system_ref", "support_id",
                                                          "method_profile", "temperature_k"))
            or row.get("reference_state") != reference
        ):
            raise ValueError(f"coverage_cell_or_site_basis_mismatch:{name}")
        if formula_counts(row.get("net_formula"), "missing_net_formula") != {k: v * n for k, v in unit.items()}:
            raise ValueError(f"coverage_composition_mismatch:{name}")
        prior = first["reference_stoichiometry"]
        terms = row["reference_stoichiometry"]
        if (
            terms.keys() != prior.keys()
            or any(not math.isclose(terms[k]/n, prior[k]/n0, rel_tol=0, abs_tol=1e-12) for k in prior)
            or not math.isclose(row["delta_reference_ev"]/n, first["delta_reference_ev"]/n0,
                                rel_tol=0, abs_tol=1e-9)
            or any(a*n0 != b*n for a, b in zip(consumption[name], consumption[first["state_id"]], strict=True))
        ):
            raise ValueError(f"coverage_per_unit_reference_mismatch:{name}")
    return dict(support)


def coverage_table(
    cfg: CoverageSeries, lookup: dict[str, Row], consumption: dict[str, tuple[int, int]],
    series: list[Row], reference: Row, reference_ref: str, temperature: float,
) -> Row:
    counts = cfg.adsorbate_counts
    if any(n*cfg.sites_per_adsorbate > cfg.sites_per_cell for n in counts.values()):
        raise ValueError("coverage_exceeds_declared_site_capacity")
    if any(name not in counts or prev not in counts or counts[prev] + 1 != counts[name]
           for name, prev in cfg.predecessors.items()):
        raise ValueError("coverage_predecessor_requires_one_fewer_adsorbate")
    groups: dict[int, list[str]] = defaultdict(list)
    for name in sorted(counts):
        groups[counts[name]].append(name)
    rows = {key: lookup[key] for key in sorted(counts, key=lambda k: (counts[k], k)) if key in lookup}
    missing = sorted(counts.keys() - rows.keys())
    if not rows:
        return dict(status="unavailable", missing_states=missing, rows=[])
    support = _check_series(cfg, rows, consumption, reference_ref)
    # Reuse already shifted levels. The reference itself needs no CHE shift.
    levels = [(entry["condition"], dict(zip(lookup, entry["energies_ev"], strict=True))) for entry in series]
    if not any(condition == reference for condition, _ in levels):
        levels.insert(0, (reference, {k: v["delta_g_ev"] for k, v in rows.items()}))
    output = []
    partial = bool(missing)
    for key, row in rows.items():
        n = counts[key]
        choices = groups[n - 1]
        prev = cfg.predecessors.get(key, choices[0] if len(choices) == 1 else None)
        if n == 1:
            status = "from_bare_support"
        elif not choices:
            status = "missing_previous_count"
        elif prev is None:
            status = "choose_previous_configuration"
        elif prev not in rows:
            status = "previous_state_unavailable"
        else:
            status = "selected_pair"
        partial |= n > 1 and prev not in rows
        static = row["delta_static_ev"]
        previous = rows.get(prev) if prev is not None else None
        delta = static if n == 1 else None
        if previous:
            delta = static - previous["delta_static_ev"]
        conditions = []
        for condition, g in levels:
            change = g[key] if n == 1 else None
            if prev is not None and prev in rows:
                change = g[key] - g[prev]
            conditions.append(dict(condition=condition, cell_g_ev=g[key], average_g_ev=g[key] / n,
                                   incremental_g_ev=change))
        output.append(dict(
            state_id=key, adsorbate_count=n, occupied_fraction=n*cfg.sites_per_adsorbate/cfg.sites_per_cell,
            from_state=prev, increment_status=status, previous_candidates=choices,
            cell_static_ev=static, average_static_ev=static/n,
            incremental_static_ev=delta, conditions=conditions,
            artifact_sha256=row["static_sources"]["adsorbed"]["artifact_sha256"],
        ))
    return dict(status="partial" if partial else "ok", scope="selected_configurations_not_ground_state_search",
                unit="eV", temperature_k=temperature, reference_ref=reference_ref, support=support,
                selection=cfg.model_dump(exclude_none=True), rows=output, missing_states=missing)
