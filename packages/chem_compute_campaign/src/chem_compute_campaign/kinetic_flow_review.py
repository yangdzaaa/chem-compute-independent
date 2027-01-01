"""Read-only comparison of supplied molar flows across one reactor boundary."""

import csv
import io
import math
from typing import Literal

from pydantic import Field

from .free_energy_checks import formula_counts
from .kinetic_handoff import Input, Name
from .open_kinetics import net_product_selectivity


class Inlet(Input):
    formula: Name = Field(pattern=r"^[A-Z][a-zA-Z0-9()]*$")
    inlet: float = Field(ge=0)


class Flow(Inlet):
    outlet: float = Field(ge=0)


class FractionFlow(Inlet):
    outlet_mole_fraction: float = Field(ge=0, le=1)


class OutletReconstruction(Input):
    """Only for independently established steady tracer conservation at the reported boundary."""

    internal_standard: Name
    inlet_basis: Literal["dry", "wet"]
    outlet_basis: Literal["dry", "wet"]
    composition_basis: Literal["full_stream_mole_fraction"]
    conservation: Literal["inert_no_addition_loss_or_accumulation"]
    evidence: Name = Field(description="Source of the conservation premise, not inferred from the tracer name.")


class FlowTable(Input):
    """One condition in project CSV: condition_id,temperature_k,boundary,species,formula,inlet,outlet,unit
    and optional internal_standard (species name repeated across the condition). With outlet_reconstruction use
    outlet_mole_fraction in place of outlet and include internal_standard.
    """

    path: Name = Field(pattern=r"\.[cC][sS][vV]$")
    condition_id: Name
    sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


class FlowReview(Input):
    """Same boundary, interval and molar unit for all species. No inventory correction."""

    model: Literal["flow_review"]
    source: Name
    boundary: Name
    unit: Name = Field(pattern=r"^(kmol|mol|mmol|umol|µmol|μmol|nmol)/(s|min|h)$")
    reactant: Name = Field(description="Carbon-containing reference reactant")
    products: list[Name] = Field(min_length=1, description="Listed products for normalization")
    species: dict[Name, Flow | FractionFlow] | None = Field(default=None, min_length=2)
    outlet_reconstruction: OutletReconstruction | None = None
    flow_table: FlowTable | None = Field(default=None, description="Instead of species; pin SHA256 across conditions.")


def _from_table(request, read):
    table = request.flow_table
    sheet = read(table.path)
    if table.sha256 and table.sha256 != sheet["hash"]:
        raise ValueError("flow_table_sha256_mismatch")
    reader = csv.DictReader(io.StringIO(sheet["content"].removeprefix("\ufeff"), newline=""), strict=True)
    headers = reader.fieldnames or []
    required = {"condition_id", "temperature_k", "boundary", "species", "formula", "inlet", "outlet", "unit"}
    recon = request.outlet_reconstruction
    if recon:
        required = (required - {"outlet"}) | {"outlet_mole_fraction", "internal_standard"}
    elif "internal_standard" in headers:
        required.add("internal_standard")
    if len(set(headers)) != len(headers) or set(headers) != required:
        raise ValueError("expected_flow_table_headers")
    flows, records, conditions = {}, [], set()
    for i, row in enumerate(reader, 1):
        if None in row or None in row.values() or not row["condition_id"].strip():
            raise ValueError(f"invalid_flow_row:{i}")
        if row["condition_id"].strip() != table.condition_id:
            continue
        if row["unit"].strip() != request.unit or row["boundary"].strip() != request.boundary:
            raise ValueError(f"flow_unit_or_boundary_mismatch:{i}")
        name = row["species"].strip()
        if not name or name in flows:
            raise ValueError(f"missing_or_duplicate_flow_species:{i}")
        temperature = float(row["temperature_k"])
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"invalid_flow_temperature:{i}")
        conditions.add((temperature, row.get("internal_standard", "").strip()))
        if recon:
            flows[name] = FractionFlow(formula=row["formula"], inlet=float(row["inlet"]),
                                       outlet_mole_fraction=float(row["outlet_mole_fraction"]))
        else:
            flows[name] = Flow(formula=row["formula"], inlet=float(row["inlet"]), outlet=float(row["outlet"]))
        records.append(i)
    if len(conditions) != 1:
        raise ValueError("missing_flow_condition_or_mixed_temperature_or_standard")
    temperature, standard = conditions.pop()
    check = "not_declared"
    if recon:
        if standard != recon.internal_standard:
            raise ValueError("flow_table_standard_mismatch")
        check = "conservation_supplied_not_measured"
    elif standard:
        tracer = flows.get(standard)
        if not tracer or not tracer.inlet:
            check = "missing_standard_flow_or_zero_inlet"
        else:
            check = "equal_reported_flows" if tracer.inlet == tracer.outlet else "standard_flow_mismatch_check_basis"
    return flows, dict(path=table.path, sha256=sheet["hash"], condition_id=table.condition_id, records=records,
                       temperature_k=temperature, internal_standard=standard or None, standard_check=check)


def _recover_outlet(request, flows):
    recon = request.outlet_reconstruction
    if recon.inlet_basis != recon.outlet_basis:
        raise ValueError("matching_dry_or_wet_basis_required")
    if not all(isinstance(row, FractionFlow) for row in flows.values()):
        raise ValueError("outlet_mole_fraction_required_for_each_flow")
    name = recon.internal_standard
    if name in [request.reactant, *request.products]:
        raise ValueError("distinct_inert_standard_required")
    tracer = flows.get(name)
    if not tracer or not tracer.inlet or not tracer.outlet_mole_fraction:
        raise ValueError("positive_standard_inlet_and_outlet_fraction_required")
    fractions = {k: row.outlet_mole_fraction for k, row in flows.items()}
    reported = math.fsum(fractions.values())
    if reported > 1 + 1e-12:
        raise ValueError("outlet_mole_fraction_sum_above_one")
    total = tracer.inlet / tracer.outlet_mole_fraction
    if not math.isfinite(total):
        raise ValueError("outlet_total_out_of_range")
    recovered = {}
    for k, row in flows.items():
        if (recon.outlet_basis == "dry" and (row.inlet or fractions[k])
                and formula_counts(row.formula, "invalid_species_flow_formula") == {"H": 2, "O": 1}):
            raise ValueError("water_in_dry_flow_basis")
        recovered[k] = Flow(formula=row.formula, inlet=row.inlet,
                            outlet=row.inlet if k == name else total * fractions[k])
    return recovered, dict(**recon.model_dump(), outlet_total=total, unit=request.unit,
                           outlet_mole_fractions=fractions, reported_fraction_sum=reported,
                           basis="inlet_standard_over_outlet_fraction_not_independent_standard_check")


def review_flows(data, *, read=None):
    request = FlowReview.model_validate(data)
    if (request.species is None) == (request.flow_table is None):
        raise ValueError("choose_species_or_flow_table")
    extra = {}
    flows = request.species
    if request.flow_table:
        if read is None:
            raise ValueError("project_flow_table_reader_required")
        try:
            flows, extra["flow_table"] = _from_table(request, read)
        except csv.Error as exc:
            raise ValueError("invalid_flow_table_csv") from exc
    ref, products = request.reactant, request.products
    if len(set(products)) != len(products) or ref in products:
        raise ValueError("distinct_flow_reactant_and_products_required")
    if not {ref, *products} <= flows.keys():
        raise ValueError("missing_species_flow")

    if request.outlet_reconstruction:
        flows, extra["outlet_reconstruction"] = _recover_outlet(request, flows)
    elif not all(isinstance(row, Flow) for row in flows.values()):
        raise ValueError("explicit_outlet_reconstruction_required")

    rows = {}
    for name, flow in flows.items():
        count = formula_counts(flow.formula, "invalid_species_flow_formula").get("C", 0)
        delta = flow.outlet - flow.inlet
        if not math.isfinite(count * delta):
            raise ValueError("carbon_flow_out_of_range")
        rows[name] = dict(**flow.model_dump(), carbon_atoms=count, net=delta, net_carbon=count * delta)
    if not rows[ref]["carbon_atoms"]:
        raise ValueError("carbon_reference_reactant_required")

    # Single-pass disappearance is independent of the listed products and carbon closure.
    inlet = rows[ref]["inlet"]
    loss = -rows[ref]["net"] or 0.0
    conversion = dict(basis="inlet_minus_outlet_over_inlet_assuming_no_accumulation",
                      denominator=inlet, unit=request.unit, status="zero_reactant_inlet", fraction=None)
    if inlet:
        fraction = loss / inlet
        if math.isfinite(fraction):
            conversion.update(status="net_reactant_formation" if loss < 0 else "resolved", fraction=fraction)
        else:
            conversion.update(status="ratio_out_of_range")

    carbon_unit = request.unit.replace("mol/", "mol_C/")
    carbon = [k for k in products if rows[k]["carbon_atoms"]]
    consumed = -rows[ref]["net_carbon"] or 0.0
    net = {k: rows[k]["net_carbon"] for k in carbon}

    # The solver's normalization is unit-independent. Do not expose its per-site label.
    def share(names, field, unit):
        rates = {k: rows[k][field] for k in names}
        result = net_product_selectivity(rates, names, dict.fromkeys(names, 0.0))
        return dict(status=result["status"], values=result["values"], species=names,
                    denominator=result["denominator_per_site_s"], unit=unit)

    relative = dict(denominator=consumed, unit=carbon_unit, status="resolved", values=None)
    if consumed <= 0:
        relative["status"] = "no_net_reference_consumption"
    elif not net:
        relative["status"] = "no_listed_carbon_product"
    elif min(net.values()) < 0:
        relative["status"] = "negative_net_product"
    else:
        relative["values"] = {k: v / consumed for k, v in net.items()}
        if not all(math.isfinite(v) for v in relative["values"].values()):
            raise ValueError("carbon_ratio_out_of_range")

    # Unlike product shares, a signed per-inlet ratio remains defined for a
    # measured product even if a different co-fed product is consumed.
    inlet_carbon = inlet * rows[ref]["carbon_atoms"]
    if not math.isfinite(inlet_carbon):
        raise ValueError("carbon_flow_out_of_range")
    ratios = {k: v / inlet_carbon for k, v in net.items()} if inlet_carbon and net else None
    if ratios and not all(math.isfinite(v) for v in ratios.values()):
        raise ValueError("carbon_ratio_out_of_range")
    return dict(
        **extra, listed_carbon_per_inlet_reference=dict(
            denominator=inlet_carbon, unit=carbon_unit, values=ratios,
            status="zero_reactant_inlet" if not inlet_carbon else "resolved" if net else "no_listed_carbon_product",
            basis="signed_net_carbon_over_reference_inlet_carbon_not_source_attribution",
            carbon_cofeeds=[k for k, row in rows.items() if k != ref and row["carbon_atoms"] and row["inlet"]],
        ),
        type="flow_review", source=request.source, boundary=request.boundary, solver_invocations=0,
        unit=request.unit, carbon_unit=carbon_unit, species=rows, reactant=ref, reactant_conversion=conversion,
        net_consumed_species=[k for k in rows if rows[k]["net"] < 0],
        listed_molar_share=share(products, "net", request.unit),
        listed_carbon_share=share(carbon, "net_carbon", carbon_unit),
        listed_carbon_per_consumed_reference=relative,
        tracked_carbon_in_minus_out=-math.fsum(row["net_carbon"] for row in rows.values()),
        scope="reported_flows_only_not_carbon_closure_or_source_attribution",
        assumptions="outlet_minus_inlet_equals_net_formation_only_without_accumulation; measurement_uncertainty_not_assessed",
    )
