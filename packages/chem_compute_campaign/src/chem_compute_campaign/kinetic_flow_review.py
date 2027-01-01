"""Read-only comparison of supplied molar flows across one reactor boundary."""

import math
from typing import Literal

from pydantic import Field

from .free_energy_checks import formula_counts
from .kinetic_handoff import Input, Name
from .open_kinetics import net_product_selectivity


class Flow(Input):
    formula: Name = Field(pattern=r"^[A-Z][a-zA-Z0-9()]*$")
    inlet: float = Field(ge=0)
    outlet: float = Field(ge=0)


class FlowReview(Input):
    """Same boundary, interval and molar unit for all species. No inventory correction."""

    model: Literal["flow_review"]
    source: Name
    boundary: Name
    unit: Name = Field(pattern=r"^(kmol|mol|mmol|umol|µmol|μmol|nmol)/(s|min|h)$")
    reactant: Name = Field(description="Carbon-containing reference reactant")
    products: list[Name] = Field(min_length=1, description="Listed products for normalization")
    species: dict[Name, Flow] = Field(min_length=2, description="All tracked flows, including cofeeds")


def review_flows(data):
    request = FlowReview.model_validate(data)
    ref, products = request.reactant, request.products
    if len(set(products)) != len(products) or ref in products:
        raise ValueError("distinct_flow_reactant_and_products_required")
    if not {ref, *products} <= request.species.keys():
        raise ValueError("missing_species_flow")

    rows = {}
    for name, flow in request.species.items():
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

    return dict(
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
