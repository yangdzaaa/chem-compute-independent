"""Read-only comparison of supplied molar flows across one reactor boundary."""

import csv
import io
import math
from typing import Annotated, Literal

from pydantic import Field, field_validator
from scipy.constants import physical_constants

from .free_energy_checks import formula_counts
from .kinetic_handoff import Input, Name
from .open_kinetics import net_product_selectivity

MOL = {"kmol": 1e3, "mol": 1., "mmol": 1e-3, "umol": 1e-6, "µmol": 1e-6, "μmol": 1e-6, "nmol": 1e-9}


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


class FaradaicBasis(Input):
    amount_basis: Literal["net_amounts_mol", "constant_flow", "window_mean_flow"]
    amount_source: Name = Field(description="Evidence for signed net amounts or representative flows without accumulation.")
    electron_equivalents: dict[Name, Annotated[int, Field(gt=0)]]
    electron_source: Name = Field(description="Overall electron counts per product from the declared feed.")


class TableCharge(FaradaicBasis):
    """Repeat potential_v, potential_scale, collection_start_s, collection_end_s, charge_start_s,
    charge_end_s, absolute_charge_c and charge_source for the selected condition in flow_table.
    For continuous flow with net_amounts_mol add net_amount_mol per product row.
    For batch_net_amounts use condition_id,boundary,species,net_amount,unit plus the above charge columns.
    Net amounts must already exclude product initially present or added; blank means unmeasured.
    """

    charge_from: Literal["flow_table"]


class FaradaicReview(FaradaicBasis):
    """Single electrode, direction and boundary. Both windows are [start, end] in s from the same origin."""

    collection_window_s: list[float] = Field(min_length=2, max_length=2)
    charge_window_s: list[float] = Field(min_length=2, max_length=2)
    absolute_charge_c: float = Field(ge=0, description="Magnitude of integrated charge in coulombs, not current.")
    charge_source: Name
    net_amounts_mol: dict[Name, float] | None = None
    condition_id: Name | None = Field(default=None, description="Repeat the selected condition for a flow_table.")

    @field_validator("net_amounts_mol", mode="before")
    @classmethod
    def distinct_products(cls, value):
        return Input.distinct_kinetic_keys(value)


class FlowReview(Input):
    """Same boundary, interval and molar unit for all species. No inventory correction."""

    model: Literal["flow_review"]
    mode: Literal["flow", "batch_net_amounts"] = "flow"
    source: Name
    boundary: Name
    unit: Name = Field(pattern=r"^(kmol|mol|mmol|umol|µmol|μmol|nmol)(/(s|min|h))?$")
    reactant: Name | None = Field(default=None, description="Carbon-containing reference reactant for flow only")
    products: list[Name] = Field(min_length=1, description="Listed products for normalization")
    species: dict[Name, Flow | FractionFlow] | None = Field(default=None, min_length=2)
    outlet_reconstruction: OutletReconstruction | None = None
    faradaic: FaradaicReview | TableCharge | None = None
    flow_table: FlowTable | None = Field(default=None, description="Instead of species; pin SHA256 across conditions.")


def _from_table(request, read):
    table = request.flow_table
    sheet = read(table.path)
    if table.sha256 and table.sha256 != sheet["hash"]:
        raise ValueError("flow_table_sha256_mismatch")
    reader = csv.DictReader(io.StringIO(sheet["content"].removeprefix("\ufeff"), newline=""), strict=True)
    headers = reader.fieldnames or []
    required = {"condition_id", "temperature_k", "boundary", "species", "formula", "inlet", "outlet", "unit"}
    batch = request.mode == "batch_net_amounts"
    recon = request.outlet_reconstruction
    if batch:
        required = {"condition_id", "boundary", "species", "net_amount", "unit"}
    elif recon:
        required = (required - {"outlet"}) | {"outlet_mole_fraction", "internal_standard"}
    elif "internal_standard" in headers:
        required.add("internal_standard")
    cfg = request.faradaic
    from_sheet = isinstance(cfg, TableCharge)
    readings, amounts = set(), {}
    if from_sheet:
        required.update({"potential_v", "potential_scale", "collection_start_s", "collection_end_s",
                         "charge_start_s", "charge_end_s", "absolute_charge_c", "charge_source"})
        if not batch and cfg.amount_basis == "net_amounts_mol":
            required.add("net_amount_mol")
    if len(set(headers)) != len(headers) or set(headers) != required:
        raise ValueError("expected_flow_table_headers")
    flows, records, conditions, seen = {}, [], set(), set()
    for i, row in enumerate(reader, 1):
        if None in row or None in row.values() or not row["condition_id"].strip():
            raise ValueError(f"invalid_flow_row:{i}")
        if row["condition_id"].strip() != table.condition_id:
            continue
        if row["unit"].strip() != request.unit or row["boundary"].strip() != request.boundary:
            raise ValueError(f"flow_unit_or_boundary_mismatch:{i}")
        name = row["species"].strip()
        if not name or name in seen:
            raise ValueError(f"missing_or_duplicate_flow_species:{i}")
        seen.add(name)
        if batch:
            if name in request.products and row["net_amount"].strip():
                amounts[name] = float(row["net_amount"]) * MOL[request.unit]
        else:
            temperature = float(row["temperature_k"])
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError(f"invalid_flow_temperature:{i}")
            conditions.add((temperature, row.get("internal_standard", "").strip()))
            if recon:
                flows[name] = FractionFlow(formula=row["formula"], inlet=float(row["inlet"]),
                                           outlet_mole_fraction=float(row["outlet_mole_fraction"]))
            else:
                flows[name] = Flow(formula=row["formula"], inlet=float(row["inlet"]), outlet=float(row["outlet"]))
        if from_sheet:
            readings.add((float(row["potential_v"]), row["potential_scale"].strip(),
                          float(row["collection_start_s"]), float(row["collection_end_s"]),
                          float(row["charge_start_s"]), float(row["charge_end_s"]),
                          float(row["absolute_charge_c"]), row["charge_source"].strip()))
            if "net_amount_mol" in row and name in request.products:
                amounts[name] = float(row["net_amount_mol"])
        records.append(i)
    source = dict(path=table.path, sha256=sheet["hash"], condition_id=table.condition_id, records=records)
    if not batch:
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
        source.update(temperature_k=temperature, internal_standard=standard or None, standard_check=check)
    if from_sheet:
        # Charge is one integral per condition, not a separate charge for every product.
        if len(readings) != 1:
            raise ValueError("mixed_potential_window_or_charge_in_flow_condition")
        potential, scale, start, end, q_start, q_end, charge, ref = readings.pop()
        if not math.isfinite(potential) or not scale:
            raise ValueError("flow_condition_potential_and_scale_required")
        source.update(potential_v=potential, potential_scale=scale, charge_from="flow_table")
        cfg = FaradaicReview(**cfg.model_dump(exclude={"charge_from"}), condition_id=table.condition_id,
                             collection_window_s=[start, end], charge_window_s=[q_start, q_end],
                             absolute_charge_c=charge, charge_source=ref, net_amounts_mol=amounts or None)
    return flows, source, cfg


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


def _faradaic(request, rows, table, cfg):
    source = cfg.model_dump(exclude_none=True)

    def unavailable(reason):
        return dict(status="unavailable", reason=reason, source=source)

    start, end = cfg.collection_window_s
    duration = end - start
    if cfg.collection_window_s != cfg.charge_window_s or not math.isfinite(duration) or duration <= 0:
        return unavailable("matching_positive_collection_and_charge_window_required")
    if table and cfg.condition_id != table["condition_id"]:
        return unavailable("matching_flow_table_condition_required")
    if not cfg.absolute_charge_c:
        return unavailable("zero_charge")
    if cfg.electron_equivalents.keys() != set(request.products):
        return unavailable("electron_counts_must_match_listed_products")
    missing = []
    if cfg.amount_basis == "net_amounts_mol":
        amounts = cfg.net_amounts_mol
        if request.mode == "batch_net_amounts":
            missing = [name for name in request.products if name not in (amounts or {})]
            if not amounts:
                return dict(unavailable("no_measured_net_amounts"), missing_products=missing)
        elif not amounts or amounts.keys() != set(request.products):
            return unavailable("net_amounts_must_match_listed_products")
    else:
        if cfg.net_amounts_mol is not None:
            return unavailable("choose_net_amounts_or_representative_flows")
        if request.outlet_reconstruction and cfg.amount_basis != "constant_flow":
            # A ratio of mean fractions need not equal the mean outlet flow.
            return unavailable("tracer_reconstruction_requires_constant_flows")
        if table and table["standard_check"] in {
            "missing_standard_flow_or_zero_inlet", "standard_flow_mismatch_check_basis",
        }:
            return unavailable("check_internal_standard_before_integrating_flows")
        amount_unit, time_unit = request.unit.split("/")
        factor = MOL[amount_unit] * duration / {"s": 1, "min": 60, "h": 3600}[time_unit]
        amounts = {k: rows[k]["net"] * factor for k in request.products}

    faraday = physical_constants["Faraday constant"][0]
    try:
        charge = {k: n * faraday * cfg.electron_equivalents[k] for k, n in amounts.items()}
        signed = {k: q / cfg.absolute_charge_c for k, q in charge.items()}
        total = math.fsum(signed.values())
        gap = cfg.absolute_charge_c - math.fsum(charge.values())
    except (OverflowError, ValueError):
        return unavailable("charge_balance_out_of_range")
    if not all(map(math.isfinite, [total, gap, *signed.values()])):
        return unavailable("charge_balance_out_of_range")
    warnings = ["missing_product_amounts"] if missing else []
    negative = [k for k, n in amounts.items() if n < 0]
    if negative:
        warnings.append("net_consumption_not_product_efficiency")
        if sum(max(v, 0.) for v in signed.values()) > 1 + 1e-12 and total <= 1 + 1e-12:
            warnings.append("positive_products_alone_exceed_charge")
    if not math.isclose(total, 1.0, rel_tol=1e-12):
        warnings.append("unassigned_charge" if gap > 0 else "charge_excess")
    return dict(
        status="review" if warnings else "evaluated", warnings=warnings, source=source,
        **({"missing_products": missing} if missing else {}),
        faraday_c_per_mol=faraday, net_amounts_mol=amounts, signed_charge_c=charge,
        signed_fractions=signed, net_consumed_products=negative,
        efficiency_fractions={k: None if k in negative else v for k, v in signed.items()},
        signed_fraction_sum=total, charge_minus_signed_products_c=gap,
        scope="listed_products_only_no_renormalization_or_mechanism_assignment",
    )


def review_flows(data, *, read=None):
    request = FlowReview.model_validate(data)
    batch = request.mode == "batch_net_amounts"
    if batch:
        if (request.reactant is not None or request.outlet_reconstruction or request.species or not request.flow_table
                or request.unit not in MOL or not isinstance(request.faradaic, TableCharge)
                or request.faradaic.amount_basis != "net_amounts_mol"):
            raise ValueError("batch_requires_net_amount_unit_and_table_charge_without_flow_inputs")
    elif not request.reactant or "/" not in request.unit:
        raise ValueError("flow_requires_reactant_and_molar_flow_unit")
    if (request.species is None) == (request.flow_table is None):
        raise ValueError("choose_species_or_flow_table")
    extra = {}
    flows = request.species
    cfg = request.faradaic
    if isinstance(cfg, TableCharge) and not request.flow_table:
        raise ValueError("charge_from_flow_table_requires_flow_table")
    if request.flow_table:
        if read is None:
            raise ValueError("project_flow_table_reader_required")
        try:
            flows, extra["flow_table"], cfg = _from_table(request, read)
        except csv.Error as exc:
            raise ValueError("invalid_flow_table_csv") from exc
    ref, products = request.reactant, request.products
    if len(set(products)) != len(products) or ref in products:
        raise ValueError("distinct_flow_reactant_and_products_required")
    if batch:
        return dict(type="batch_net_amounts", source=request.source, boundary=request.boundary, unit=request.unit,
                    products=products, solver_invocations=0, **extra,
                    faradaic=_faradaic(request, {}, extra["flow_table"], cfg))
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

    if cfg:
        extra["faradaic"] = _faradaic(request, rows, extra.get("flow_table"), cfg)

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
